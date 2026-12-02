"""Recover a single non-delivered timeout independently of the model's task outcome."""

import copy
import json
import sqlite3

import pytest
import test_variant_a_recovery as recovery
import test_variant_a_waves as wave_fixtures
from test_variant_a_physical_retry import local_clock as clock_fixture

from tcin_harness import paid_transport as billing
from tcin_harness import paid_undelivered
from testing.bench import journal
from testing.bench import variant_a_runner as runner
from testing.bench.run_v2 import DATA, corpus

isolated_ledger = recovery.study
local_clock = clock_fixture
local_supervisor = wave_fixtures.local_supervisor
MODEL = recovery.MODEL


def timeout(generation):
    """Build the same HTTP 200 / JSON error 504 shape with no usable model data."""
    body = {"id": generation, "error": {"code": 504, "message": "Upstream timed out"}}
    wire = billing._wire_evidence(
        {"content-type": "application/json"}, json.dumps(body).encode(), body, 200
    )
    return 200, body, wire


@pytest.mark.parametrize("harness", ["native", "langgraph"])
def test_first_decision_of_turn_two_prevents_tool_or_turn_one_reexecution(
    harness, isolated_ledger, local_clock, local_supervisor, monkeypatch
):
    """Preserve the funded first turn, restore five no-sends, and charge one new decision."""
    study, ledger, provider = isolated_ledger
    monkeypatch.setattr(paid_undelivered, "time", billing.time)
    probes = []

    def observe(key, gen):
        assert key == recovery.KEY and gen == "gen-isolated-timeout"
        probes.append(gen)
        return {"generation_http": 404, "content_http": 404}

    monkeypatch.setattr(paid_undelivered, "_exact_pair", observe)
    _, cases, outcomes = corpus(DATA)
    jobs = [(MODEL, harness, "silence", f"stock-reconcile-{i:02}") for i in range(1, 7)]
    target, *others = jobs

    def run(job, *, rate=False, timeout_retry=False):
        return runner.run_job(
            study,
            job,
            cases,
            outcomes,
            95,
            retry_rejected_429=rate,
            retry_undelivered_504=timeout_retry,
            wave_design={},
        )

    class StopAtFirstTurn(BaseException):
        pass

    save = journal.save

    def stop_after_turn(path, value):
        save(path, value)
        if value.get("status") == "ready" and len(value.get("turns", [])) == 1:
            raise StopAtFirstTurn

    with monkeypatch.context() as mod:
        mod.setattr(journal, "save", stop_after_turn)
        for job in [target, others[0]]:
            with pytest.raises(StopAtFirstTurn):
                run(job)
    target_file = (
        runner.arm_dir(study, *target[:3]) / "receipts" / (target[-1] + ".json")
    )
    first = copy.deepcopy(journal.read_json(target_file)["turns"][0])
    assert len(provider.raw) == 4 and first["metrics"]["model_calls"] == 2

    # Start a sibling, then fail the target between the sibling's first and second decisions.
    # This leaves one funded sibling prefix as well as a separate completed user turn.
    decide = runner.ChatActor.decide
    seen = []

    def interleave(self, history, schemas):
        seen.append(True)
        if len(seen) == 2:
            provider.failure[len(provider.raw) + 1] = timeout("gen-isolated-timeout")
            assert run(target)["problem"] == "PaidError"
        return decide(self, history, schemas)

    with monkeypatch.context() as mod:
        mod.setattr(runner.ChatActor, "decide", interleave)
        assert run(others[1])["problem"] == "AwaitingOtherBilling"
    for job in [others[0], *others[2:]]:
        assert run(job)["problem"] == "AwaitingOtherBilling"
    failed = journal.read_json(target_file)
    assert failed["turns"][0] == first
    assert len(provider.raw) == 6 and not failed["turns"][1]["metrics"]["model_calls"]
    assert run(target, rate=True, timeout_retry=True) == failed
    assert not runner.pending_rate_limit(study, target, failed, allow_504=True)
    assert (
        billing.reconcile_pending_undelivered_504(ledger, wait=False)["status"]
        == "awaiting_second_snapshot"
    )
    local_clock[0] += 61
    assert (
        billing.reconcile_pending_undelivered_504(ledger, wait=False)["status"]
        == paid_undelivered.STATUS
    )
    assert len(probes) == 2
    source = 6
    deadline = billing.retry_undelivered_504_not_before_utc(ledger, source)
    assert deadline > local_clock[0] + 800
    assert runner.pending_rate_limit(study, target, failed, allow_504=True) == (
        source,
        deadline,
        "undelivered_504_deferred",
    )
    assert run(target, rate=True) == run(target, timeout_retry=True) == failed
    assert len(provider.raw) == 6

    for job in others:
        outcome = run(job)
        assert outcome["status"] == "completed"
        assert outcome["recovery"][-1]["no_send"]["source_audit_id"]
    assert len(provider.raw) == 6 + 20 - 3
    assert run(target, rate=True) == failed
    before = len(provider.raw)
    local_clock[0] = deadline + 1
    final = run(target, timeout_retry=True)
    assert final["status"] == "completed" and final["turns"][0] == first
    assert final["recovery"][-1]["retry_policy"] == "retry_undelivered_504"
    assert final["recovery"][-1]["last_request_id"] == source
    assert len(provider.raw) == before + 2 and provider.raw[before] == provider.raw[5]
    assert run(target, rate=True, timeout_retry=True) == final
    with sqlite3.connect(ledger) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT id,ordinal,status,cost_pico,reserved_pico,turn FROM paid_requests WHERE episode_id=? ORDER BY id",
            (runner.episode_key("ordinary", *target),),
        ).fetchall()
        assert [(r["turn"], r["ordinal"]) for r in rows] == [
            (1, 1),
            (1, 2),
            (2, 1),
            (2, -1),
            (2, 2),
        ]
        assert (
            rows[2]["status"] == paid_undelivered.STATUS
            and rows[2]["cost_pico"] is None
        )
        assert rows[2]["reserved_pico"] >= billing._route_ceiling(
            billing.ROUTES[MODEL], 1536
        )
        assert rows[3]["status"] == "settled"
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event='retry_undelivered_504'"
            ).fetchone()[0]
            == 1
        )
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event='retry_429'"
            ).fetchone()[0]
            == 0
        )
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event='scope_no_send'"
            ).fetchone()[0]
            == 5
        )


def test_later_decisions_cannot_force_reexecution_of_a_tool():
    rows = [{"ordinal": 1}]
    closed = {
        "status": "completed",
        "metrics": {"tool_calls": 1},
        "trace": [{"event": "tool"}],
    }
    fresh = {
        "status": "infrastructure_error",
        "metrics": {"tool_calls": 0, "model_calls": 0},
        "trace": [],
    }
    receipt = {"turns": [closed, fresh]}
    assert runner._clean_504_boundary(receipt, rows, "native")
    assert not runner._clean_504_boundary(receipt, rows, "codex-cli")
    assert not runner._clean_504_boundary(receipt, [*rows, {"ordinal": 2}], "native")
    fresh["trace"].append({"event": "tool"})
    assert not runner._clean_504_boundary(receipt, rows, "native")
