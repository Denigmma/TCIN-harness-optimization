"""Verify wave admission, durable completion provenance, and private liveness without GPU billing."""

import fcntl
import json
import time
from types import SimpleNamespace

import pytest

from scripts import remote_advisor_supervisor as waves
from scripts.remote_advisor import atomic, smoke_items
from scripts.remote_advisor_kaggle import PREDICTION_HASH, ROOT, create_stage
from tcin_harness.remote_advisor import MODEL_FILES_HASH, TIERS, AdvisorQueue


def registry():
    rows = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_bytes()
    )
    return {
        "checkpoints": {
            r["encoder"]: {
                "sha256": {k: v["sha256"] for k, v in r["checkpoint"]["files"].items()}
            }
            for r in rows
            if r["encoder"] in TIERS and r["variant"] == "full"
        }
    }


def registered_home(path):
    queue = AdvisorQueue(path)
    owner = "a" * 32
    home = path / "sessions" / owner
    home.mkdir(parents=True)
    proof = {
        "version": 2,
        "session": owner,
        "worker_public": "fixture-public",
        "predictor_source": PREDICTION_HASH,
        "checkpoint_files_sha256": MODEL_FILES_HASH,
        "wave_sizes": [2, 2],
        "distinct_states": 2,
        "predictions": [
            {
                "id": s["id"],
                "tier": s["tier"],
                "gpu": "Tesla T4",
                "predictor_seconds": 0.1,
            }
            for s in smoke_items("prewarm")
        ],
    }
    atomic(home / "verified-smoke.json", proof)
    meta = {
        "version": 2,
        "session": owner,
        "worker_public": "fixture-public",
        "phase": "complete",
        "prewarm_receipt_sha256": waves.digest(proof),
    }
    atomic(home / "controller.json", meta)
    atomic(path / "current.json", meta)
    return queue, owner


def finish(q, owner, job):
    out = {
        "id": job["id"],
        "gpu": "test-device",
        "gpu_seconds": 0.2,
        "value": {"tool": "NO_TOOL", "intervene": False, "feedback": ""},
    }
    q.finish(owner, [out])


def test_result_is_visible_only_after_transaction_and_pinned_session(tmp_path):
    q, owner = registered_home(tmp_path)
    job, old = smoke_items("actual")[:2]
    q.submit([old])
    q.claim(owner, 1)
    finish(q, owner, old)
    waves.install_clock(q.home)
    q.submit([job])
    assert waves.verify_result(q.home, job["id"], job["tier"]) is None
    with pytest.raises(waves.WaveUnavailable):
        waves.verify_result(q.home, "missing", job["tier"])
    with pytest.raises(waves.WaveUnavailable):
        waves.verify_result(q.home, job["id"], old["tier"])
    q.claim(owner, 1)
    finish(q, owner, job)
    v = waves.verify_result(q.home, job["id"], job["tier"])
    assert v["version"] == 2 and v["session"] == owner and v["gpu_seconds"] == 0.2
    assert (
        v["completed_at"] <= time.time() + 0.1
        and v["observed_to_completion_seconds"] >= 0
    )
    assert waves.verify_result(q.home, old["id"], old["tier"])["completed_at"] is None
    proof = q.home / "sessions" / owner / "verified-smoke.json"
    tampered = waves.read(proof)
    tampered["predictor_source"] = "changed"
    atomic(proof, tampered)
    with pytest.raises(waves.WaveUnavailable):
        waves.verify_result(q.home, job["id"], job["tier"])


def test_frontier_requires_all_pending_and_fresh_registered_ids(tmp_path):
    q, _ = registered_home(tmp_path)
    jobs = smoke_items("actual")
    q.submit(jobs)
    ids = {j["id"] for j in jobs}
    assert waves.wave_kind(q.home, ids, 4, time.time()) == "backlog"
    assert waves.wave_kind(q.home, ids, 160, time.time()) is None
    with pytest.raises(waves.WaveUnavailable):
        waves.publish_frontier(q.home, 1, ["unknown"])
    waves.publish_frontier(q.home, 1, sorted(ids)[1:])
    assert waves.wave_kind(q.home, ids, 160, time.time()) is None
    waves.publish_frontier(q.home, 1, list(ids) + list(ids))
    assert waves.read(q.home / "wave-frontier.json")["parked_jobs"] == 8
    assert waves.wave_kind(q.home, ids, 160, time.time()) == "tail"
    assert waves.wave_kind(q.home, ids, 160, time.time() + 50) is None
    waves.clear_frontier(q.home)
    assert not (q.home / "wave-frontier.json").exists()


def test_probe_ids_do_not_trigger_natural_batch(tmp_path):
    q, owner = registered_home(tmp_path)
    probes = smoke_items("prewarm")
    actual = smoke_items("actual")[0]
    q.submit([actual, *probes[:2]])
    create_stage(
        {
            "mode": "batch",
            "session": owner,
            "items": probes,
            "transport": waves.FILE_TRANSPORT,
            "probe_ids": [[r["id"] for r in probes[:2]], [r["id"] for r in probes[2:]]],
        },
        q.home / "sessions" / owner / "stage",
    )
    assert waves.natural_pending(q.home) == {actual["id"]}


def test_supervisor_verification_requires_local_lock_signature_free_quota_and_real_proof(
    tmp_path,
):
    q, owner = registered_home(tmp_path)
    quota = {
        "pay_to_scale": False,
        "observed_at": time.time(),
        "reported_unreserved_seconds": 20000,
    }
    hb = waves.Heartbeat(q.home, 160, 300, waves.checked_proof(q.home, owner), quota)
    with (q.home / "wave-supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hb.start()
        try:
            assert (
                waves.verify_supervisor(q.home, registry())["last_attestation"][
                    "version"
                ]
                == 2
            )
            envelope = waves.read(q.home / "wave-supervisor.json")
            envelope["state"]["minimum_pending"] = 2
            atomic(q.home / "wave-supervisor.json", envelope)
            with pytest.raises(waves.WaveUnavailable):
                waves.verify_supervisor(q.home, registry())
            hb.update(quota={**quota, "pay_to_scale": True})
            with pytest.raises(waves.WaveUnavailable):
                waves.verify_supervisor(q.home, registry())
        finally:
            hb.stop()
    with pytest.raises(waves.WaveUnavailable):
        waves.verify_supervisor(q.home, registry())


def test_supervisor_dispatches_only_real_demand_bounded_and_stops(
    tmp_path, monkeypatch
):
    q, owner = registered_home(tmp_path)
    jobs = smoke_items("actual")
    q.submit(jobs)
    quota = {
        "pay_to_scale": False,
        "observed_at": time.time(),
        "reported_unreserved_seconds": 2400,
    }
    monkeypatch.setattr(waves, "quota_snapshot", lambda: quota)
    starts = []

    def fake_start(args, **kwargs):
        starts.append(args)
        assert "OPENROUTER_API_KEY" not in kwargs["env"]
        assert "batch" in args and args[args.index("--max-seconds") + 1] == "1200"
        assert args[args.index("--batch-size") + 1] == "4"
        for item in q.claim(owner, 10):
            finish(q, owner, item)
        (q.home / "wave-stop").touch()
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(waves.subprocess, "Popen", fake_start)
    args = SimpleNamespace(
        queue_dir=q.home,
        min_pending=4,
        reserve_seconds=300,
        probe_marker=tmp_path / "shared-proof.json",
    )
    waves.supervise(args)
    assert len(starts) == 1 and q.status() == {"done": 4}
    assert (
        waves.worker_args(q.home, args.probe_marker, "backlog", 4, 0, 1799, 300) is None
    )
    assert "--stop-after" not in waves.worker_args(
        q.home, args.probe_marker, "tail", 1, 5, 2200, 300
    )
