"""Non-delivery, financial provision, exact identity and one-replacement invariants."""

import json
import sqlite3

import pytest
import test_paid_transport as t

from tcin_harness import paid_transport as p
from tcin_harness import paid_undelivered as u

ledger = t.ledger
timed_ledger = t.timed_ledger


def actor(db, *, retry=False, old=False, harness="native", case="service-amend-05"):
    return p.PaidClient(
        db,
        actor_id=t.ACTOR,
        episode_id=f"variant-a-v1/ordinary/{t.ACTOR}/{harness}/silence/{case}",
        turn=2,
        harness_id=harness,
        condition="silence",
        phase="ordinary",
        max_output_tokens=600,
        retry_undelivered_504=retry,
        retry_rejected_429=old,
        api_key=t.KEY,
    )


def error_body(gen, **extra):
    body = {"id": gen, "error": {"code": 504, "message": "Provider timeout"}, **extra}
    return (
        200,
        body,
        p._wire_evidence(
            {"content-type": "application/json"}, json.dumps(body).encode(), body, 200
        ),
    )


def failed(db, monkeypatch, body=None):
    monkeypatch.setattr(p, "_http_post", lambda *_: body or error_body("gen-504-first"))
    with pytest.raises(p.PaidError, match="Ambiguous"):
        actor(db).post_chat(t.BODY)


def quarantine(db, clock, monkeypatch):
    queries = []

    def pair(_, ident):
        queries.append((ident, clock[0]))
        return {"generation_http": 404, "content_http": 404}

    monkeypatch.setattr(u, "_exact_pair", pair)
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == "awaiting_second_snapshot"
    )
    clock[0] += 59
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == "awaiting_second_snapshot"
        and len(queries) == 1
    )
    clock[0] += 2
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == u.STATUS
    )
    assert len(queries) == 2 and queries[1][1] - queries[0][1] >= 60
    return queries


def test_separated_timeouts_keep_original_unknown_and_allow_only_one_exact_send(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    start = clock[0]
    failed(db, monkeypatch)
    assert not p.retryable_429(db, 1)
    assert (
        p.reconcile_pending_429(db, api_key=t.KEY, wait=False)["status"]
        == "ineligible_blocking_request"
    )
    queries = quarantine(db, clock, monkeypatch)
    full = p._route_ceiling(p.ROUTES[t.ACTOR], 600)
    assert t.status(db) == [(1, u.STATUS, full, None)]
    assert (
        p.totals(db)["blocking_uncertain"] == 0
        and p.totals(db)["reserved_usd"] == full / p.SCALE
    )
    assert p.retry_undelivered_504_not_before_utc(db, 1) == start + 900
    assert p.retryable_undelivered_504(db, 1) and not p.retryable_429(db, 1)
    monkeypatch.setattr(p, "_http_post", lambda *_: t.reply("gen-next-neighbor"))
    actor(db, case="calendar-book-07").post_chat(t.BODY)
    with pytest.raises(p.PaidError, match="terminal"):
        actor(db, old=True).post_chat(t.BODY)
    with pytest.raises(p.PaidError, match="Mutation"):
        actor(db, retry=True).post_chat(
            {**t.BODY, "messages": [{"role": "user", "content": "changed"}]}
        )
    clock[0] = start + 900
    monkeypatch.setattr(p, "_http_post", lambda *_: t.reply("gen-second-physical"))
    ok = actor(db, retry=True).post_chat(t.BODY)
    assert len(queries) == 3 and queries[-1][1] == start + 900
    monkeypatch.setattr(p, "_http_post", lambda *_: pytest.fail("Replay never sends"))
    assert actor(db).post_chat(t.BODY) == ok and not p.retryable_undelivered_504(db, 1)
    assert p.totals(db)["reserved_usd"] == full / p.SCALE
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM paid_requests ORDER BY id").fetchall()
        assert p.isolated_undelivered_504(con, rows[0]) and rows[-1]["ordinal"] == -1
        assert rows[-1]["payload_sha256"] == rows[0]["payload_sha256"]
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event=?", (u.RETRY,)
            ).fetchone()[0]
            == 1
        )
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event='retry_429'"
            ).fetchone()[0]
            == 0
        )


@pytest.mark.parametrize(
    "extra",
    [
        {"choices": [{"message": {"content": "partial"}}]},
        {"usage": {"cost": 0}},
        {"output_text": "partial"},
    ],
)
def test_partial_or_existing_usage_stays_blocked(timed_ledger, monkeypatch, extra):
    db, _ = timed_ledger
    failed(db, monkeypatch, error_body("gen-partial", **extra))
    monkeypatch.setattr(u, "_exact_pair", lambda *_: pytest.fail("Ineligible"))
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == "ineligible_blocking_request"
    )
    assert p.totals(db)["blocking_uncertain"] == 1


@pytest.mark.parametrize(
    "records",
    [
        {
            "generation_http": 200,
            "content_http": 404,
            "metadata": {
                "total_cost": 0.00002,
                "provider_name": "DeepInfra",
                "model": t.ACTOR,
                "native_tokens_completion": 2,
            },
        },
        {"generation_http": 404, "content_http": 200},
    ],
)
def test_late_exact_content_or_charge_permanently_closes_replacement(
    timed_ledger, monkeypatch, records
):
    db, clock = timed_ledger
    failed(db, monkeypatch)
    quarantine(db, clock, monkeypatch)
    clock[0] += 901
    monkeypatch.setattr(u, "_exact_pair", lambda *_: records)
    monkeypatch.setattr(
        p, "_http_post", lambda *_: pytest.fail("A found original cannot be repeated")
    )
    with pytest.raises(p.PaidError, match="became available"):
        actor(db, retry=True).post_chat(t.BODY)
    assert len(t.status(db)) == 1 and p.totals(db)["blocking_uncertain"] == 1
    assert p.totals(db)["incurred_usd"] == records.get("metadata", {}).get(
        "total_cost", 0
    )
    assert not p.retryable_undelivered_504(db, 1)
    assert t.status(db)[0][1] == "audit_hold"


def test_second_timeout_isolated_but_has_no_third_send(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    failed(db, monkeypatch)
    quarantine(db, clock, monkeypatch)
    clock[0] += 900
    monkeypatch.setattr(p, "_http_post", lambda *_: error_body("gen-504-second"))
    with pytest.raises(p.PaidError, match="Ambiguous"):
        actor(db, retry=True).post_chat(t.BODY)
    quarantine(db, clock, monkeypatch)
    monkeypatch.setattr(p, "_http_post", lambda *_: pytest.fail("No third send"))
    for opts in ({"retry": True}, {"old": True}, {"retry": True, "old": True}):
        with pytest.raises(p.PaidError, match="terminal"):
            actor(db, **opts).post_chat(t.BODY)
    assert not p.retryable_undelivered_504(db, 2) and not p.retryable_429(db, 2)
    assert (
        p.totals(db)["reserved_usd"]
        == 2 * p._route_ceiling(p.ROUTES[t.ACTOR], 600) / p.SCALE
    )
    with sqlite3.connect(db) as dbs:
        assert (
            dbs.execute(
                "SELECT count(*) FROM paid_audits WHERE event=?", (u.HOLD,)
            ).fetchone()[0]
            == 1
        )


def test_capacity_or_mutated_dispatch_identity_never_isolates(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    failed(db, monkeypatch)
    monkeypatch.setattr(
        u, "_exact_pair", lambda *_: {"generation_http": 404, "content_http": 404}
    )
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == "awaiting_second_snapshot"
    )
    with sqlite3.connect(db) as con:
        con.execute("UPDATE paid_requests SET payload_sha256=? WHERE id=1", ("a" * 64,))
    clock[0] += 61
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == "awaiting_second_snapshot"
    )
    monkeypatch.setattr(
        p, "read_credit_status", lambda _: {"available": True, "remaining": 0.00001}
    )
    clock[0] += 61
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == "insufficient_headroom"
    )
    assert p.totals(db)["blocking_uncertain"] == 1


def test_only_pinned_historical_signature_qualifies_without_new_features(
    timed_ledger, monkeypatch
):
    db, _ = timed_ledger
    code, body, wire = error_body("gen-legacy")
    for k in (
        "timeout_receipt_version",
        "usable_actor_output",
        "conflicting_generation_ids",
        "usage_present",
    ):
        del wire[k]
    failed(db, monkeypatch, (code, body, wire))
    monkeypatch.setattr(
        u,
        "_exact_pair",
        lambda *_: pytest.fail("Never probe unregistered historical data"),
    )
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == "ineligible_blocking_request"
    )


@pytest.mark.parametrize(
    "extra",
    [{"provider": "Other"}, {"model": "other/model"}, {"reasoning_content": "partial"}],
)
def test_conflicting_model_provider_or_reasoning_never_replaces(
    timed_ledger, monkeypatch, extra
):
    db, _ = timed_ledger
    failed(db, monkeypatch, error_body("gen-conflicting", **extra))
    monkeypatch.setattr(
        u, "_exact_pair", lambda *_: pytest.fail("Never probe conflicting evidence")
    )
    assert (
        p.reconcile_pending_undelivered_504(db, api_key=t.KEY, wait=False)["status"]
        == "ineligible_blocking_request"
    )
    assert not p.retryable_undelivered_504(db, 1)


def test_second_timeout_then_429_never_receives_third_different_kind(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    failed(db, monkeypatch)
    quarantine(db, clock, monkeypatch)
    clock[0] += 900
    error = {
        "id": "gen-rate-second",
        "error": {
            "code": 429,
            "metadata": {
                "provider_name": "DeepInfra",
                "limit_source": "upstream_provider_shared_pool",
            },
        },
    }
    monkeypatch.setattr(
        p, "_http_post", lambda *_: (429, error, p._wire_evidence({}, b"", error, 429))
    )
    with pytest.raises(p.PaidError):
        actor(db, retry=True).post_chat(t.BODY)
    monkeypatch.setattr(p, "_exact_generation_status", lambda *_: {"http_status": 404})
    assert (
        p.reconcile_pending_429(db, api_key=t.KEY, wait=False)["status"]
        == "awaiting_second_snapshot"
    )
    clock[0] += 61
    assert (
        p.reconcile_pending_429(db, api_key=t.KEY, wait=False)["status"]
        == "quarantined_429"
    )
    assert not p.retryable_undelivered_504(db, 2) and not p.retryable_429(db, 2)
    assert p.totals(db)["blocking_uncertain"] == 0 and len(t.status(db)) == 2
