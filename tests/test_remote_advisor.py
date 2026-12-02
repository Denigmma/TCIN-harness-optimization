"""Check private queue isolation, recovery, calibration payloads and transport authentication."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from cryptography.exceptions import InvalidTag

from scripts.remote_advisor import Broker
from scripts.remote_advisor_kaggle import create_stage
from tcin_harness.remote_advisor import (
    AdvisorQueue,
    AdvisorTimeout,
    RemoteAdvisor,
    canonical,
    request,
)
from tcin_harness.remote_advisor_crypto import (
    cipher,
    new_key,
    open_packet,
    public,
    seal,
)
from tcin_harness.workbench import schemas
from testing.bench.run_v2 import DATA


def visible():
    case = json.loads((DATA / "original/cases.jsonl").read_text().splitlines()[0])
    return {
        "context": "Goal: "
        + case["messages"][0]
        + '\nCurrent result: {"observation":{}}',
        "tools": schemas(case["world"]),
    }


def answered(item):
    return {
        "id": item["id"],
        "value": {"tool": "NO_TOOL", "feedback": "", "intervene": False},
        "gpu_seconds": 0.2,
        "gpu": "test-device",
    }


def test_only_registered_workbench_records_and_tiers():
    record = visible()
    a = request("harrier-0.6b", record)
    assert a != request("qwen3-8b", record)
    assert request("harrier-0.6b", {**record, "unrelated_secret": "never export"}) == a
    with pytest.raises(ValueError):
        request("harrier-0.6b", {**record, "context": "private document"})
    with pytest.raises(ValueError):
        request(
            "harrier-0.6b",
            {**record, "tools": [{**record["tools"][0], "description": "different"}]},
        )


def test_complete_frozen_panel_observable_prefixes_are_accepted_across_user_turns():
    from collections import Counter

    from tcin_harness import run_turn
    from tcin_harness.remote_advisor import TIERS

    counts = Counter()
    for line in (DATA / "original/cases.jsonl").read_text().splitlines():
        case = json.loads(line)
        history, state = [], case["world"]
        for turn, message in enumerate(case["messages"], 1):

            def validate(record, turn_number=turn):
                for tier in TIERS:
                    request(tier, record)
                counts[turn_number] += 1
                return {"feedback": "", "intervene": False}

            result = run_turn(
                message=message,
                history=history,
                state=state,
                actor_id="offline-scripted",
                harness_id="native",
                advisor=validate,
            )
            history, state = result["history"], result["state"]
    assert set(counts) == {1, 2} and min(counts.values()) >= 80


def test_durable_timeout_reuse_and_stale_lease(tmp_path):
    record = visible()
    a = RemoteAdvisor("harrier-0.6b", tmp_path, timeout=0)
    with pytest.raises(AdvisorTimeout):
        a(record)
    q = AdvisorQueue(tmp_path)
    items = q.claim("abandoned", 10, lease=-1)
    assert q.claim("new", 10) == items
    from tcin_harness.remote_advisor import AdvisorUnavailable

    with pytest.raises(AdvisorUnavailable):
        q.finish("abandoned", [answered(items[0])])
    q.finish("new", [answered(items[0])])
    q.finish("new", [answered(items[0])])
    both = a.predict_batch([record, record])
    assert len(both) == 2 and both[0] == both[1]
    timing = both[0]["remote_advisor"]
    assert (
        timing["cache_hit"]
        and timing["gpu_seconds"] == 0
        and timing["origin_gpu_seconds"] == 0.2
        and timing["queue_seconds"] == 0
        and timing["origin_queue_seconds"] >= 0
    )
    assert q.status() == {"done": 1}


def test_concurrent_distinct_episodes_and_restart(tmp_path):
    q = AdvisorQueue(tmp_path)
    a = RemoteAdvisor("harrier-0.6b", tmp_path, timeout=3, poll=0.01)
    first, second = visible(), visible()
    second["context"] += " more"
    for r in (first, second):
        q.submit([request("harrier-0.6b", r)])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(a, r) for r in (second, first)]
        jobs = q.claim("w", 32)
        assert len(jobs) == 2
        q.finish("w", [answered(r) for r in reversed(jobs)])
        for f, r in zip(futures, (second, first), strict=True):
            metrics = f.result()["remote_advisor"]
            assert metrics["id"] == request("harrier-0.6b", r)["id"]
            assert metrics["queue_seconds"] >= 0
    assert AdvisorQueue(tmp_path).status() == {"done": 2}


def test_exchange_is_confined_and_bound_to_private_attestation(tmp_path):
    q = AdvisorQueue(tmp_path)
    item = request("qwen3-8b", visible())
    q.submit([item])
    host, client = new_key(), new_key()
    broker = Broker(q, "a1", host, tmp_path, 3, 1)
    aead = cipher(client, public(host), "a1")

    def exchange(data):
        ticket = seal(aead, canonical(data).encode(), b"request:a1")
        envelope = {"session": "a1", "worker": public(client), "packet": ticket}
        assert item["record"]["context"] not in str(envelope)
        reply = broker.handle(envelope)
        return json.loads(
            open_packet(aead, reply["packet"], ("reply:" + ticket).encode())
        )

    with pytest.raises(PermissionError):
        exchange({"op": "claim"})
    broker.attest(public(client))
    with pytest.raises(InvalidTag):
        broker.handle(
            {
                "session": "a1",
                "worker": public(client),
                "packet": seal(aead, b"{}", b"wrong label"),
            }
        )
    with pytest.raises(ValueError):
        exchange({"op": "read_file", "path": "/etc/passwd"})
    cmd = exchange({"op": "claim"})
    assert cmd == {"op": "work", "items": [item]}
    assert exchange({"op": "claim"}) == cmd
    assert exchange({"op": "finish", "outputs": [answered(item)]}) == {"op": "stop"}
    assert q.status() == {"done": 1}


def test_finite_private_package(tmp_path, monkeypatch):
    import io
    import re
    from base64 import b64decode
    from zipfile import ZipFile

    sentinel = "fake-provider-key-for-local-test"
    monkeypatch.setenv("OPENROUTER_API_KEY", sentinel)
    create_stage(
        {"mode": "batch", "session": "test", "items": [request("qwen3-8b", visible())]},
        tmp_path,
    )
    meta = json.loads((tmp_path / "kernel-metadata.json").read_bytes())
    assert (
        meta["is_private"]
        and meta["enable_gpu"]
        and len(meta["kernel_sources"]) == 2
        and not meta["dataset_sources"]
    )
    code = "".join(
        json.loads((tmp_path / meta["code_file"]).read_bytes())["cells"][1]["source"]
    )
    encoded = re.search(r'blob = base64.b64decode\("([A-Za-z0-9+/=]+)"\)', code)[1]
    with ZipFile(io.BytesIO(b64decode(encoded))) as z:
        assert all(
            not n.startswith(".") and not n.endswith((".env", ".key"))
            for n in z.namelist()
        )
        assert all(sentinel.encode() not in z.read(n) for n in z.namelist())


def test_official_batch_retry_pins_version_and_tail(tmp_path):
    from scripts.remote_advisor import atomic
    from scripts.remote_advisor_batch import reconcile_batch

    q = AdvisorQueue(tmp_path)
    item = request("qwen3-8b", visible())
    q.submit([item])
    args = SimpleNamespace(
        min_batch=8,
        batch_size=32,
        flush=False,
        queue_seconds=2,
        max_seconds=2,
        recover_version=None,
    )
    submitted = []
    calls = []

    def launch(stage, seconds):
        submitted.append((stage, seconds))
        return 7

    def kaggle(*argv):
        calls.append(argv)
        assert argv[2] == "owner/worker/7"
        if argv[1] == "output" and len(calls) == 2:
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(
            returncode=0, stdout="KernelWorkerStatus.COMPLETE", stderr=""
        )

    options = {
        "launch": launch,
        "collect_receipt": lambda h, s: {"outputs": [answered(item)]},
        "kaggle_call": kaggle,
        "handle": "owner/worker",
        "persist": atomic,
    }
    reconcile_batch(args, q, **options)
    assert not submitted
    args.flush = True
    with pytest.raises(RuntimeError, match="without a new job"):
        reconcile_batch(args, q, **options)
    assert q.status() == {"leased": 1}
    reconcile_batch(args, q, **options)
    assert q.status() == {"done": 1} and len(submitted) == 1


def test_unattended_batch_drain_flushes_small_wave(tmp_path, monkeypatch):
    from scripts import remote_advisor_batch as batch

    q = AdvisorQueue(tmp_path)
    item = request("qwen3-8b", visible())
    q.submit([item])
    (tmp_path / "batch-drain").touch()
    sizes = []

    def finish(args, queue):
        assert args.flush
        jobs = queue.claim("private-batch", args.batch_size)
        sizes.append(len(jobs))
        queue.finish("private-batch", [answered(j) for j in jobs])

    monkeypatch.setattr(batch, "reconcile_batch", finish)
    args = SimpleNamespace(
        min_batch=8,
        batch_size=48,
        flush=False,
        queue_seconds=2,
        max_seconds=2,
        idle_seconds=200,
        coalesce_seconds=100,
    )
    batch.dispatch_batches(args, q)
    assert sizes == [1] and q.status() == {"done": 1}


def test_submission_is_free_only_and_demands_explicit_admission(tmp_path, monkeypatch):
    from scripts import remote_advisor as controller
    from scripts.remote_advisor_kaggle import SubmissionRefused

    stage = tmp_path / "stage"
    stage.mkdir()
    paid = True
    monkeypatch.setattr(controller, "quota_snapshot", lambda: {"pay_to_scale": paid})
    reply = "Kernel push error: Maximum batch GPU session count"
    calls = []

    def cli(*args):
        calls.append(args)
        return SimpleNamespace(stdout=reply, stderr="", returncode=0)

    monkeypatch.setattr(controller, "kaggle", cli)
    with pytest.raises(SubmissionRefused, match="pay-to-scale"):
        controller.submit(stage, 300)
    assert not calls
    paid = False
    with pytest.raises(SubmissionRefused, match="Maximum batch"):
        controller.submit(stage, 300)
    reply = "Kernel version 7 successfully pushed. Please check progress."
    assert controller.submit(stage, 300) == 7


def test_standby_spends_only_on_pending_demand_and_honors_drain(tmp_path):
    from scripts.remote_advisor import await_next_demand

    q = AdvisorQueue(tmp_path)
    assert not await_next_demand(q, 0)
    q.submit([request("qwen3-8b", visible())])
    assert await_next_demand(q, 0)
    (tmp_path / "serve-drain").touch()
    assert not await_next_demand(q, 0)


def test_readiness_avoids_expiring_idle_window_before_first_paid_turn():
    from scripts.remote_advisor import ready_now
    from tcin_harness.remote_advisor import TIERS

    state = {
        "phase": "connected",
        "warmed_tiers": list(TIERS),
        "last_seen": 1050,
        "last_work": 1000,
        "idle_seconds": 480,
        "first_running_at": 900,
        "max_seconds": 18_000,
    }
    assert ready_now(state, now=1060)
    assert not ready_now({**state, "last_seen": 1475}, now=1475)
    assert not ready_now({**state, "max_seconds": 120}, now=1060)


def test_warm_recovery_protects_active_and_releases_terminal(tmp_path, monkeypatch):
    from scripts import remote_advisor as controller

    q = AdvisorQueue(tmp_path)
    item = request("harrier-0.6b", visible())
    q.submit([item])
    q.claim("sess-1", 1)
    path = tmp_path / "current.json"
    controller.atomic(
        path, {"phase": "submitted", "mode": "warm", "session": "sess-1", "version": 7}
    )
    phase = "QUEUED"

    def status(*argv):
        assert argv == ("kernels", "status", controller.HANDLE + "/7")
        return SimpleNamespace(
            returncode=0, stdout="KernelWorkerStatus." + phase, stderr=""
        )

    monkeypatch.setattr(controller, "kaggle", status)
    with pytest.raises(RuntimeError, match="unresolved"):
        controller.recover_warm(q)
    assert q.status() == {"leased": 1}
    phase = "ERROR"
    controller.recover_warm(q)
    assert (
        q.status() == {"pending": 1}
        and json.loads(path.read_bytes())["phase"] == "failed"
    )


def test_complete_checkpoint_map_is_immutable():
    from scripts.remote_advisor_kaggle import ROOT
    from tcin_harness.remote_advisor import TIERS, verify_weights

    rows = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_bytes()
    )
    maps = {
        r["encoder"]: {k: v["sha256"] for k, v in r["checkpoint"]["files"].items()}
        for r in rows
        if r["encoder"] in TIERS and r["variant"] == "full"
    }
    verify_weights(maps)
    maps[TIERS[0]]["heads.safetensors"] = "0" * 64
    with pytest.raises(ValueError):
        verify_weights(maps)


def test_smoke_verifier_requires_two_authenticated_waves_and_shared_inputs(tmp_path):
    from scripts.remote_advisor import smoke_items
    from scripts.remote_advisor_kaggle import ROOT
    from scripts.remote_advisor_verify import smoke_report
    from tcin_harness.remote_advisor import TIERS

    q = AdvisorQueue(tmp_path)
    sample = smoke_items()
    for pair in (sample[:2], sample[2:]):
        q.submit(pair)
        leased = q.claim("smoke", 2)
        outputs = []
        for item in leased:
            answer = answered(item)
            answer["value"].update(
                strategy="CONTINUE",
                aspects={"a": 0.1, "b": 0.2, "c": 0.4, "d": 0.6},
                strategies={
                    "CONTINUE": 0.4,
                    "GATHER": 0.3,
                    "REPLAN": 0.2,
                    "RETRY": 0.1,
                },
                tools={
                    "CONTINUE": {
                        x: 0.1
                        for x in [
                            "NO_TOOL",
                            *[s["name"] for s in item["record"]["tools"]],
                        ]
                    }
                },
            )
            outputs.append(answer)
        q.finish("smoke", outputs)
    registered = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_bytes()
    )
    maps = {
        r["encoder"]: {k: v["sha256"] for k, v in r["checkpoint"]["files"].items()}
        for r in registered
        if r["encoder"] in TIERS and r["variant"] == "full"
    }
    meta = {
        "phase": "complete",
        "version": 1,
        "session": "smoke",
        "receipt": {
            "sha256": maps,
            "completed": 4,
            "session": "smoke",
            "mode": "warm",
            "wall_seconds": 2.0,
        },
    }
    with pytest.raises(ValueError, match="two consecutive"):
        smoke_report(q, meta, "Scored 4 private requests")
    report = smoke_report(
        q, meta, "Scored 2 private requests\nScored 2 private requests"
    )
    assert len(report["predictions"]) == 4 and report["distinct_states"] == 2
    from scripts.remote_advisor_kaggle import PREDICTION_HASH
    from scripts.remote_advisor_verify import LiveProbe

    live = LiveProbe(sample)
    broker = SimpleNamespace(
        session="smoke", peer="verified-public", queue=q, version=2
    )
    for stage, group in enumerate(live.ids):
        body = {
            "outputs": [{"id": key} for key in group],
            "probe": {
                "ids": group,
                "stage": stage,
                "session": "smoke",
                "worker_public": "verified-public",
                "sha256": maps,
                "predictor_source": PREDICTION_HASH,
                "wall_seconds": 4.0,
            },
        }
        with pytest.raises(ValueError):
            live.finish(
                broker,
                {**body, "probe": {**body["probe"], "worker_public": "different"}},
            )
        assert live.next_ids() == group
        live.finish(broker, body)
        live.finish(broker, body)
        if stage == 0:
            assert live.evidence is None
    assert live.next_ids() is None
    assert len(live.evidence["predictions"]) == 4 and live.evidence["version"] == 2


def test_cold_ordinary_state_cannot_precede_held_back_probe(tmp_path):
    from scripts.remote_advisor import smoke_items

    q = AdvisorQueue(tmp_path)
    regular = request("qwen3-8b", visible())
    q.submit([regular])
    probe = smoke_items("distinct")[:2]
    q.submit(probe)
    leased = q.claim("w", 48, only_ids=[r["id"] for r in probe])
    assert {r["id"] for r in leased} == {r["id"] for r in probe}
