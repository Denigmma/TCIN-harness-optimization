"""Verify the frozen Baidu arm can wait while its paired block and GPU queue drain."""

import sqlite3
from collections import Counter
from types import SimpleNamespace

import pytest
import test_paid_price_refusal as transport
import test_variant_a_waves as gpu

from tcin_harness import paid_transport as billing
from tcin_harness.remote_advisor import AdvisorQueue
from testing.bench import journal
from testing.bench import variant_a_runner as runner
from testing.bench import variant_a_waves as waves
from testing.bench.variant_a_gate import SCOPE_FIELDS, no_send_proof

local_supervisor = gpu.local_supervisor
ledger = transport.ledger
timed_ledger = transport.timed_ledger
BAIDU = transport.price.ACTOR


def test_audited_route_isolation_releases_only_exact_non_send(
    timed_ledger, monkeypatch
):
    old, clock = timed_ledger
    db = old.with_name("billing.sqlite3")
    old.rename(db)
    transport.refusal(monkeypatch, db)
    sibling = transport.t.client(db, episode="cross-provider")
    with pytest.raises(billing.AwaitingOtherBilling):
        sibling.post_chat(transport.t.BODY)
    scope = dict(zip(SCOPE_FIELDS, sibling.scope, strict=True))
    receipt = {
        "turns": [
            {
                "status": "infrastructure_error",
                "error_class": "AwaitingOtherBilling",
                "metrics": {"model_calls": 0},
            }
        ]
    }
    assert no_send_proof(db.parent, scope, receipt, []) is None
    monkeypatch.setattr(
        transport.finance,
        "_exact_pair",
        lambda *_: {"generation_http": 404, "content_http": 404},
    )
    monkeypatch.setattr(
        transport.price, "public_endpoint", lambda: transport.quote(clock[0])
    )

    def reconcile():
        return billing.reconcile_pending_price_refusal(
            db, api_key=transport.t.KEY, wait=False
        )

    assert reconcile()["status"] == "awaiting_second_snapshot"
    assert no_send_proof(db.parent, scope, receipt, []) is None
    clock[0] += 61
    assert reconcile()["status"] == transport.price.STATUS
    proof = no_send_proof(db.parent, scope, receipt, [])
    assert proof["ordinal"] == 1 and proof["endpoint"] == "chat/completions"
    assert (
        no_send_proof(db.parent, {**scope, "condition": "changed"}, receipt, []) is None
    )
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM paid_requests").fetchone()[0] == 1
        con.execute("DELETE FROM paid_audits WHERE event=?", (transport.price.STATUS,))
    assert no_send_proof(db.parent, scope, receipt, []) is None


def test_price_gate_verifies_saved_gpu_prefix_and_preserves_known_outcomes(
    tmp_path, monkeypatch
):
    job = BAIDU, "native", "qwen3-8b", "invoice-audit-06"
    hold = {"source_request_id": 956}
    monkeypatch.setattr(billing, "price_hold", lambda *_: hold)
    value = runner.route_price_parking(tmp_path, job)
    assert value == {
        "source_request_id": 956,
        "receipt_status": "unstarted",
        "gpu_state_id": None,
    }
    assert runner.route_price_parking(tmp_path, ("another", *job[1:])) is None
    path = runner.arm_dir(tmp_path, *job[:3]) / "receipts" / (job[3] + ".json")
    journal.durable_directory(path.parent)
    for status in ("actor_failure", "completed"):
        journal.save(path, {"status": status})
        assert runner.route_price_parking(tmp_path, job) is None
    rows = [
        {
            "id": 72,
            "ordinal": 1,
            "endpoint": "responses",
            "payload_sha256": "a" * 64,
            "status": "settled",
        }
    ]
    monkeypatch.setattr(runner, "_requests", lambda *_: rows)
    cp = {
        "turn": 1,
        "job": list(job),
        "request_id": "filed",
        "prefix": waves.payment_prefix(rows),
    }
    actual = {"status": "awaiting_gpu", "turns": [{}], "wave_checkpoint": cp}
    journal.save(path, actual)
    assert runner.route_price_parking(tmp_path, job)["gpu_state_id"] == "filed"
    cp["prefix"][0][-1] = "b" * 64
    with pytest.raises(ValueError, match="funded prefix"):
        runner.route_price_parking(tmp_path, job, actual)
    assert journal.read_json(path)["wave_checkpoint"]["prefix"][0][-1] == "a" * 64


def test_price_waits_without_workers_advancing_block_or_stranding_gpu(
    tmp_path, monkeypatch, local_supervisor
):
    class EndOfflineRun(BaseException):
        pass

    q = AdvisorQueue(tmp_path / "advisor")
    q.submit([{"id": "held-gpu", "tier": gpu.CHECK}])
    actors = [key for key in billing.ROUTES if key != BAIDU]
    assert len(actors) == 4
    jobs = [
        (BAIDU, "native", cond, case)
        for cond, case in [
            ("silence", "fresh"),
            (gpu.CHECK, "parked"),
            ("silence", "already-known"),
            ("silence", "inflight"),
        ]
    ]
    jobs.extend(
        (actor, "native", gpu.CHECK, f"good-{i}") for i, actor in enumerate(actors)
    )
    stamp = [1000.0]
    waits, events, frontiers, indexed, snapshots = [], [], [], [], []
    calls = Counter()

    def inspect(job, record):
        if job[0] != BAIDU or job[-1] == "already-known":
            return None
        if job[-1] == "inflight" and not record:
            return None
        return {
            "source_request_id": 956,
            "receipt_status": (record or {}).get(
                "status", "awaiting_gpu" if job[-1] == "parked" else "unstarted"
            ),
            "gpu_state_id": "held-gpu" if job[-1] == "parked" else None,
        }

    def execute(job):
        case = job[-1]
        assert case not in {"fresh", "parked"}
        calls[case] += 1
        if case == "inflight":
            return {"status": "infrastructure_error", "problem": "RoutePriceHold"}
        if case == "good-0" and calls[case] == 1:
            q.submit([{"id": "healthy-gpu", "tier": gpu.CHECK}])
            return {
                "status": "awaiting_gpu",
                "wave_checkpoint": {"request_id": "healthy-gpu"},
            }
        return {"status": "completed"}

    def tail(path, block, ids):
        assert (
            path == tmp_path / "advisor"
            and block == 1
            and all(calls[f"good-{i}"] for i in range(4))
        )
        frontiers.append(ids)
        gpu.populate(q)

    def advance(seconds):
        waits.append(seconds)
        if seconds == 60:
            snapshots.append(journal.read_json(tmp_path / "price-parking.json"))
            if len(snapshots) == 2:
                raise EndOfflineRun()
        stamp[0] += seconds

    monkeypatch.setattr(
        waves, "time", SimpleNamespace(time=lambda: stamp[0], sleep=advance)
    )
    local_supervisor.publish_frontier = tail
    with pytest.raises(EndOfflineRun):
        waves.schedule(
            tmp_path,
            {},
            1,
            3,
            jobs,
            execute,
            lambda s, j, r: indexed.append((j[-1], r["status"])),
            lambda s, e, **kw: events.append((e, kw)),
            price_gate=inspect,
            poll=0.01,
        )
    assert frontiers == [["healthy-gpu", "held-gpu"]]
    assert calls == {
        "already-known": 1,
        "inflight": 1,
        "good-0": 2,
        "good-1": 1,
        "good-2": 1,
        "good-3": 1,
    }
    assert snapshots[1]["utc"] - snapshots[0]["utc"] == 60
    assert waits[-2:] == [60, 60]
    assert all(
        v["known_episodes"] == 5
        and v["phase"] == "waiting_for_route"
        and v["pending_gpu_states"] == []
        for v in snapshots
    )
    assert {v["job"][-1] for v in snapshots[0]["held"]} == {
        "inflight",
        "fresh",
        "parked",
    }
    assert ("inflight", "infrastructure_error") in indexed
    assert not any(e == "episode_hold" for e, _ in events)
    assert (
        journal.read_json(tmp_path / "price-parking.json")["phase"]
        == "dispatcher_stopped"
    )
