"""Exercise bounded, financially attested physical retries through the ordinary runner."""

import json
import sqlite3
import time
from types import SimpleNamespace

import pytest
import test_variant_a_recovery as recovery
import test_variant_a_waves as wave_fixtures
from test_variant_a_recovery import IDENT, KEY, MODEL, TIER
from test_variant_a_waves import populate

from tcin_harness import paid_transport as billing
from tcin_harness import remote_advisor
from testing.bench import variant_a_runner as runner
from testing.bench import variant_a_waves as waves
from testing.bench.run_v2 import DATA, corpus

# Reuse the read-only supervisor and network-isolated ledger fixtures.
isolated_ledger = recovery.study
local_supervisor = wave_fixtures.local_supervisor


def rate_limit(generation_id):
    """Return a structured pre-output refusal with a new provider generation ID."""
    body = {
        "id": generation_id,
        "error": {
            "code": 429,
            "message": "Too many requests",
            "metadata": {
                "provider_name": "DeepInfra",
                "limit_source": "upstream_provider_shared_pool",
            },
        },
    }
    return 429, body, billing._wire_evidence({}, json.dumps(body).encode(), body, 429)


@pytest.fixture
def local_clock(monkeypatch):
    stamp = [time.time()]

    def unplanned_sleep(seconds):
        pytest.fail(f"A waiting actor worker would have slept for {seconds} seconds")

    clock = SimpleNamespace(time=lambda: stamp[0], sleep=unplanned_sleep)
    monkeypatch.setattr(billing, "time", clock)
    monkeypatch.setattr(runner, "time", clock)
    monkeypatch.setattr(
        billing, "_exact_generation_status", lambda *_: {"http_status": 404}
    )
    monkeypatch.setattr(billing, "_activity_status", lambda *_: {"available": False})
    return stamp


def quarantine(db, row_id, clock):
    """Persist both independent lookup observations before allowing another reservation."""
    assert (
        billing.reconcile_429(db, row_id, api_key=KEY)["status"]
        == "awaiting_second_snapshot"
    )
    clock[0] += 61
    assert billing.reconcile_429(db, row_id, api_key=KEY)["status"] == "quarantined_429"
    deadline = billing.retry_not_before_utc(db, row_id)
    assert deadline is not None
    return deadline


def test_four_physical_rows_restore_one_logical_decision_and_park_gpu(
    isolated_ledger, local_clock, local_supervisor
):
    root, db, provider = isolated_ledger
    _, cases, outcomes = corpus(DATA)
    job = (MODEL, "native", TIER, IDENT)
    queue = remote_advisor.AdvisorQueue(root / "advisor")
    provider.failure.update(
        {k: rate_limit(f"gen-fixture-strong-{k}") for k in (1, 2, 3)}
    )

    def run():
        return runner.run_job(
            root, job, cases, outcomes, 95, retry_rejected_429=True, wave_design={}
        )

    receipt = run()
    full_reserve = billing._route_ceiling(billing.ROUTES[MODEL], 1536)
    for i in (1, 2, 3):
        assert receipt["problem"] == "PaidError" and len(provider.raw) == i
        assert runner.pending_rate_limit(root, job, receipt) is None
        assert run() == receipt
        deadline = quarantine(db, i, local_clock)
        assert runner.pending_rate_limit(root, job, receipt) == (i, deadline)
        if i >= 2:
            assert deadline > local_clock[0] + (800 if i == 2 else 3450)
            assert run() == receipt and len(provider.raw) == i
        assert billing.totals(db)["reserved_usd"] == pytest.approx(
            i * full_reserve / billing.SCALE
        )
        local_clock[0] = max(local_clock[0], deadline + 1)
        receipt = run()
    assert len(provider.raw) == 4 and len(set(provider.raw)) == 1
    assert receipt["status"] == "awaiting_gpu"
    cp = receipt["wave_checkpoint"]
    assert cp["prefix"] == [
        [
            4,
            1,
            "chat/completions",
            runner._requests(root, "ordinary", *job, 1)[0]["payload_sha256"],
        ]
    ]
    audit_order = [
        (e["last_request_id"], e["last_ordinal"], e["last_physical_attempt"])
        for e in receipt["recovery"]
    ]
    assert audit_order == [(1, 1, 1), (2, 1, 2), (3, 1, 3)]
    with sqlite3.connect(db) as con:
        physical = con.execute(
            "SELECT id,ordinal FROM paid_requests ORDER BY id"
        ).fetchall()
        assert physical == [(1, 1), (2, -1), (3, -1000001), (4, -2000001)]
        stored = con.execute(
            "SELECT details_json FROM paid_audits WHERE event='retry_429' AND request_id=4"
        ).fetchone()[0]
        con.execute(
            "UPDATE paid_audits SET details_json='{}' WHERE event='retry_429' AND request_id=4"
        )
    with pytest.raises(ValueError, match="source audit"):
        run()
    assert len(provider.raw) == 4
    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE paid_audits SET details_json=? WHERE event='retry_429' AND request_id=4",
            (stored,),
        )
    while receipt["status"] == "awaiting_gpu":
        assert populate(queue)
        receipt = run()
    assert receipt["status"] == "completed" and receipt["metrics"]["model_calls"] == 4
    assert len(provider.raw) == 7 and len(set(provider.raw)) == 4
    assert billing.totals(db)["reserved_usd"] == pytest.approx(
        3 * full_reserve / billing.SCALE
    )
    assert billing.totals(db)["incurred_usd"] == pytest.approx(4 * 0.00001)
    assert run() == receipt and len(provider.raw) == 7


def test_sibling_no_send_can_prove_only_latest_physical_retry(
    isolated_ledger, local_clock, local_supervisor
):
    root, db, provider = isolated_ledger
    _, cases, outcomes = corpus(DATA)
    target = (MODEL, "native", "silence", IDENT)
    sibling = (*target[:3], "stock-reconcile-02")
    provider.failure.update(
        {k: rate_limit(f"gen-fixture-denial-{k}") for k in (1, 2, 3)}
    )

    def run(job, retry=True):
        return runner.run_job(
            root, job, cases, outcomes, 95, retry_rejected_429=retry, wave_design={}
        )

    for i in (1, 2):
        assert run(target)["problem"] == "PaidError"
        deadline = quarantine(db, i, local_clock)
        local_clock[0] = max(local_clock[0], deadline + 1)
    assert run(sibling)["problem"] == "PaidError"
    # Provider-wide backoff elapses; the sibling still has an unresolved charge.
    local_clock[0] = billing.retry_not_before_utc(db, 2) + 1
    held = run(target)
    assert held["problem"] == "AwaitingOtherBilling" and len(provider.raw) == 3
    assert runner.pending_rate_limit(root, target, held) is None
    quarantine(db, 3, local_clock)
    assert runner.pending_rate_limit(root, target, held)[0] == 2
    assert run(target, retry=False) == held
    done = run(target)
    assert done["status"] == "completed"
    denial = next(e["no_send"] for e in done["recovery"] if e.get("no_send"))
    assert denial["retry_source_request_id"] == 2 and denial["ordinal"] == 1
    assert provider.raw[0] == provider.raw[1] == provider.raw[3]
    assert billing.totals(db)["quarantined_429"] == 3


def test_other_cases_and_gpu_frontier_progress_during_a_scoped_pause(
    tmp_path, local_supervisor, monkeypatch
):
    jobs = [(MODEL, "native", "silence", name) for name in ("paused", "gpu", "other")]
    queue = remote_advisor.AdvisorQueue(tmp_path / "advisor")
    calls = []
    stamp = [1000.0]
    deadline = stamp[0] + 900
    monkeypatch.setattr(
        waves, "time", SimpleNamespace(time=lambda: stamp[0], sleep=time.sleep)
    )

    def run(job):
        name = job[-1]
        calls.append(name)
        if name == "paused" and calls.count(name) == 1:
            return {"status": "infrastructure_error", "problem": "PaidError"}
        if name == "gpu" and calls.count(name) == 1:
            queue.submit([{"id": "gpu-1", "tier": TIER}])
            return {
                "status": "awaiting_gpu",
                "wave_checkpoint": {"request_id": "gpu-1"},
            }
        if name == "gpu" and calls.count(name) == 2:
            stamp[0] = deadline
        return {"status": "completed"}

    def tail(path, block, ids):
        assert ids == ["gpu-1"]
        populate(queue)

    local_supervisor.publish_frontier = tail
    result = waves.schedule(
        tmp_path,
        {},
        1,
        1,
        jobs,
        run,
        lambda *_: None,
        lambda *_, **__: None,
        poll=0.001,
        billing_delay=lambda *_: (388, deadline),
    )
    assert result == (3, [])
    assert calls == ["paused", "gpu", "other", "gpu", "paused"]


def test_budget_denial_after_two_strong_refusals_remains_terminal(
    isolated_ledger, local_clock, local_supervisor, monkeypatch
):
    root, db, provider = isolated_ledger
    _, cases, outcomes = corpus(DATA)
    job = (MODEL, "native", "silence", IDENT)
    provider.failure.update(
        {k: rate_limit(f"gen-fixture-headroom-{k}") for k in (1, 2)}
    )

    def run():
        return runner.run_job(
            root, job, cases, outcomes, 95, retry_rejected_429=True, wave_design={}
        )

    for i in (1, 2):
        assert run()["problem"] == "PaidError"
        deadline = quarantine(db, i, local_clock)
        local_clock[0] = max(local_clock[0], deadline + 1)
    with monkeypatch.context() as mod:
        mod.setattr(billing, "HARD", 1)
        closed = run()
    assert closed["problem"] == "PaidError" and len(provider.raw) == 2
    assert runner.pending_rate_limit(root, job, closed) is None
    assert run() == closed and len(provider.raw) == 2
