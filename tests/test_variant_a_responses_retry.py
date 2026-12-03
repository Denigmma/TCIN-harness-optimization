"""Exercise an undelivered Responses decision with two real Codex turns and mock IO."""

import copy
import shutil
import sqlite3

import pytest
import test_paid_responses as transport
import test_paid_transport as billing_fixture
import test_variant_a_waves as gpu

from tcin_harness import paid_transport as billing
from tcin_harness.remote_advisor import AdvisorQueue
from testing.bench import journal
from testing.bench import variant_a_runner as runner
from testing.bench.run_v2 import DATA, corpus
from testing.bench.variant_a_design import CONFIG

ledger = billing_fixture.ledger
timed_ledger = billing_fixture.timed_ledger
local_supervisor = gpu.local_supervisor


@pytest.mark.skipif(not shutil.which("codex"), reason="Requires the official Codex CLI")
def test_sealed_responses_retry_rechecks_both_turns_and_next_park(
    timed_ledger, local_supervisor, monkeypatch
):
    """Reach a new reservation only after validating the full earlier two-turn boundary."""
    db, clock = timed_ledger
    path = db.parent
    db = db.rename(path / "billing.sqlite3")
    monkeypatch.setenv("OPENROUTER_API_KEY", billing_fixture.KEY)
    monkeypatch.setenv("TCIN_ACTORS_CONFIG", str(CONFIG))
    _, cases, outcomes = corpus(DATA)
    queue = AdvisorQueue(path / "advisor")
    job = (gpu.MODEL, "codex-cli", gpu.CHECK, gpu.ID)
    sibling = (gpu.MODEL, "native", "silence", "stock-reconcile-02")
    folder = runner.arm_dir(path, *job[:3])
    receipt = folder / "receipts" / (gpu.ID + ".json")
    sends = []

    def send(key, api, raw):
        assert key == billing_fixture.KEY
        sends.append(raw)
        if len(sends) == 5:
            # Parse an actual HTTP 200 via the provider adapter with an in-memory wire.
            assert api == "responses"
            with monkeypatch.context() as mod:
                requests = transport.network(mod, transport.failure(model=gpu.MODEL))
                reply = billing._http_post(key, api, raw)
                assert requests == [raw]
                return reply
        return gpu.answer("sk-or-wave-test-placeholder", api, raw)

    monkeypatch.setattr(billing, "_http_post", send)

    def run(pair=job, *, retry=False):
        return runner.run_job(
            path,
            pair,
            cases,
            outcomes,
            95,
            wave_design={},
            retry_rejected_429=True,
            retry_undelivered_504=True,
            retry_undelivered_responses=retry,
        )

    for turn in (1, 1, 2):
        parked = run()
        assert parked["status"] == "awaiting_gpu"
        assert parked["wave_checkpoint"]["turn"] == turn
        assert len(gpu.populate(queue)) == 1
    failed = run()
    assert failed["problem"] == "PaidError" and len(sends) == 5
    assert run(sibling)["problem"] == "AwaitingOtherBilling"
    assert run(retry=True) == failed
    checks = transport.quarantine(db, clock, monkeypatch)
    deadline = billing.retry_undelivered_responses_not_before_utc(db, 5)
    assert deadline > clock[0]
    assert run(retry=True) == failed
    clock[0] = deadline + 1
    assert run() == failed
    assert run(sibling)["status"] == "completed"
    before = len(sends)

    # Mutations are confined to a temporary receipt. Each attempt must stop before
    # asking the provider for the final pre-dispatch lookup or a further decision.
    for field in ("world", "history", "proof", "delivered"):
        changed = copy.deepcopy(failed)
        first, second = changed["turns"]
        if field == "world":
            second["state"]["unexpected"] = True
        elif field == "history":
            second["history"].pop()
        elif field == "proof":
            event = next(e for e in first["trace"] if e["event"] == "tool")
            event["advisor"]["remote_advisor"]["wave_provenance"]["session"] = "other"
        else:
            event = next(e for e in second["trace"] if e["event"] == "codex_transport")
            event["requests"][-1]["response_id"] = "already-delivered"
        journal.save(receipt, changed)
        try:
            blocked = run(retry=True)
        except ValueError:
            pass
        else:
            assert blocked["problem"] == "ValueError"
        assert len(sends) == before and len(checks) == 2
    journal.save(receipt, failed)
    parked = run(retry=True)
    assert parked["status"] == "awaiting_gpu"
    assert len(sends) == before + 1 and sends[-1] == sends[4]
    assert len(checks) == 3 and parked["turns"][0] == failed["turns"][0]
    event = parked["recovery"][-1]
    assert event["retry_policy"] == "retry_undelivered_responses"
    assert event["archive_sha256"] == journal.digest(failed)
    assert event["last_request_id"] == 5
    assert len(gpu.populate(queue)) == 1
    restored = run()
    assert restored["status"] == "completed" and run(retry=True) == restored
    assert len(sends) == before + 2
    with sqlite3.connect(db) as con:
        statuses = con.execute(
            "SELECT ordinal,status FROM paid_requests WHERE turn=2 AND harness_id='codex-cli' ORDER BY id"
        ).fetchall()
        assert statuses == [
            (1, "settled"),
            (2, "quarantined_undelivered_responses"),
            (-2, "settled"),
            (3, "settled"),
        ]
