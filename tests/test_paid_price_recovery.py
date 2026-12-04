"""Baidu tariff tests use synthetic receipts and HTTP mocks throughout."""

import hashlib
import json
import sqlite3

import pytest
import test_paid_price_refusal as refusal
import test_paid_transport as t

from tcin_harness import paid_price_refusal as price
from tcin_harness import paid_transport as p
from tcin_harness import paid_undelivered as finance

ledger = t.ledger
timed_ledger = t.timed_ledger
BODY = {
    "model": price.ACTOR,
    "input": "Read the latest receipt.",
    "max_output_tokens": 1536,
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def client(db, case="service-amend-05", *, retry=False, rate=False):
    return p.PaidClient(
        db,
        actor_id=price.ACTOR,
        episode_id=f"variant-a-v1/ordinary/{price.ACTOR}/codex-cli/qwen3-8b/{case}",
        harness_id="codex-cli",
        turn=1,
        phase="ordinary",
        condition="qwen3-8b",
        api_key=t.KEY,
        retry_price_refusal=retry,
        retry_rejected_429=rate,
    )


def ok(generation="gen-recovered", cost=0.000001):
    return (
        200,
        {
            "model": price.ACTOR,
            "provider": "Baidu",
            "id": generation,
            "output": [],
            "usage": {"input_tokens": 50, "output_tokens": 12, "cost": cost},
        },
        None,
    )


def market(clock, *, old=False):
    a, b = (".0507", ".2028") if old else (".30", "1.20")
    return {
        **refusal.quote(clock[0], a, b),
        "endpoint_status": 0,
        "pricing_per_token": {
            "prompt": "0.0000000507" if old else "0.00000030",
            "completion": "0.0000002028" if old else "0.00000120",
            "request": "0",
            "input_cache_read": "0.00000001",
        },
    }


@pytest.fixture
def isolated(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    monkeypatch.setattr(p, "_http_post", lambda *_: ok("gen-historical"))
    client(db, "calendar-book-07").post_responses(BODY)
    with sqlite3.connect(db) as c:
        c.execute("UPDATE paid_requests SET id=955 WHERE id=1")
        c.execute("UPDATE paid_audits SET request_id=955 WHERE request_id=1")
    sent = []

    def fail(_, api, wire):
        assert api == "responses"
        sent.append(wire)
        body = {
            "id": "gen-legacy-price",
            "error": {
                "code": 404,
                "message": "No endpoints match the requested price bound.",
            },
        }
        raw = json.dumps(body).encode().ljust(3473)
        monkeypatch.setattr(price, "LEGACY_BODY", digest(raw))
        monkeypatch.setattr(price, "LEGACY_PAYLOAD", digest(wire))
        monkeypatch.setattr(price, "LEGACY_GENERATION", digest(body["id"].encode()))
        return (
            404,
            body,
            p._wire_evidence({"content-type": "application/json"}, raw, body, 404),
        )

    monkeypatch.setattr(p, "_http_post", fail)
    with pytest.raises(p.PaidError, match="Ambiguous"):
        client(db).post_responses(BODY)
    monkeypatch.setattr(p, "_http_post", lambda *_: pytest.fail("Unapproved dispatch"))
    monkeypatch.setattr(price, "public_endpoint", lambda: market(clock))
    monkeypatch.setattr(
        finance, "_exact_pair", lambda *_: {"generation_http": 404, "content_http": 404}
    )
    assert (
        p.reconcile_pending_price_refusal(db, api_key=t.KEY, wait=False)["status"]
        == "awaiting_second_snapshot"
    )
    clock[0] += 61
    assert (
        p.reconcile_pending_price_refusal(db, api_key=t.KEY, wait=False)["status"]
        == price.STATUS
    )
    clock[0] += 901
    return db, clock, sent


def approve(db, doc=None):
    return p.authorize_price_recovery(db, api_key=t.KEY, approval=doc)


def test_default_closed_and_amendment_is_exact(isolated):
    db, _, _ = isolated
    with pytest.raises(p.PaidError):
        approve(db)
    for field, value in (
        ("request_id", 955),
        ("route_tag", "elsewhere"),
        ("user_approved", False),
        ("output_usd_per_million", "1.21"),
        ("hard_usd", 41),
        ("ordinary_usd", 37),
        ("payload_sha256", "0" * 64),
    ):
        with pytest.raises(p.PaidError):
            approve(db, {**p.price_approval_document(), field: value})
    assert p.price_hold(db, price.ACTOR) and not p.retryable_price_refusal(db, 956)


@pytest.mark.parametrize("old", [True, False])
def test_returned_or_amended_price_preserves_both_identities(
    isolated, monkeypatch, old
):
    db, clock, sent = isolated
    monkeypatch.setattr(price, "public_endpoint", lambda: market(clock, old=old))
    # An already parked neighbor must retain its original request when admitted.
    with pytest.raises(p.RoutePriceHold):
        client(db, "stock-reconcile-03").post_responses(BODY)
    approval = None if old else p.price_approval_document()
    result = approve(db, approval)
    assert approve(db, approval) == result and p.price_hold(db, price.ACTOR) is None
    assert p.retryable_price_refusal(db, 956)
    assert not p.retryable_price_refusal(db, 955)
    assert not p.retryable_429(db, 956)
    assert client(db, "calendar-book-07").post_responses(BODY)["id"] == "gen-historical"
    with pytest.raises(p.PaidError, match="Mutation"):
        client(db, "stock-reconcile-03").post_responses({**BODY, "input": "different"})
    with pytest.raises(p.PaidError, match="Mutation"):
        client(db, retry=True).post_responses({**BODY, "input": "different"})
    with pytest.raises(p.PaidError, match="terminal"):
        client(db).post_responses(BODY)

    def send(_, api, wire):
        sent.append(wire)
        return ok()

    monkeypatch.setattr(p, "_http_post", send)
    answer = client(db, retry=True).post_responses(BODY)
    assert client(db).post_responses(BODY) == answer and len(sent) == 2
    original = json.loads(sent[0])
    new = json.loads(sent[1])
    assert (sent[0] == sent[1]) == old
    if not old:
        original["provider"]["max_price"].update(prompt=0.30, completion=1.20)
    assert new == original
    assert p.verify_replay_payload(db, 955, sent[0]) and p.verify_replay_payload(
        db, 957, sent[0]
    )
    assert not p.retryable_price_refusal(db, 956)
    assert (
        p.totals(db)["reserved_usd"]
        == p._route_ceiling(p.ROUTES[price.ACTOR], 1536) / p.SCALE
    )
    with sqlite3.connect(db) as c:
        c.row_factory = sqlite3.Row
        assert p.isolated_price_refusal(
            c, c.execute("SELECT * FROM paid_requests WHERE id=956").fetchone()
        )
        row = c.execute(
            "SELECT * FROM paid_request_tariffs WHERE request_id=957"
        ).fetchone()
        assert row["canonical_sha256"] == digest(sent[0]) and row[
            "wire_sha256"
        ] == digest(sent[1])
        historic = c.execute("SELECT * FROM paid_requests WHERE id=955").fetchone()
        assert p.projected_cost_pico(c, historic) == (1000000 if old else 29400000)
        c.execute(
            "UPDATE paid_request_tariffs SET wire_sha256='invalid' WHERE request_id=957"
        )
    with pytest.raises(p.PaidError):
        client(db).post_responses(BODY)


def test_verified_429_on_price_replacement_pins_new_wire_and_both_reserves(
    isolated, monkeypatch
):
    db, clock, sent = isolated
    approve(db, p.price_approval_document())

    def rate(_, api, wire):
        sent.append(wire)
        body = {
            "id": "gen-throttled",
            "error": {
                "code": 429,
                "metadata": {
                    "provider_name": "Baidu",
                    "limit_source": "upstream_provider_shared_pool",
                },
            },
        }
        return (
            429,
            body,
            p._wire_evidence(
                {"content-type": "application/json"},
                json.dumps(body).encode(),
                body,
                429,
            ),
        )

    monkeypatch.setattr(p, "_http_post", rate)
    monkeypatch.setattr(p, "_exact_generation_status", lambda *_: {"http_status": 404})
    monkeypatch.setattr(p.time, "sleep", lambda x: clock.__setitem__(0, clock[0] + x))
    with pytest.raises(p.PaidError, match="Ambiguous"):
        client(db, retry=True).post_responses(BODY)
    assert p.reconcile_pending_429(db, api_key=t.KEY)["status"] == "quarantined_429"
    assert not p.retryable_price_refusal(db, 956) and p.retryable_429(db, 957)
    assert p.retry_not_before_utc(db, 957) > clock[0] + 700
    with sqlite3.connect(db) as c:
        current = p.active_route(c, price.ACTOR)
    assert (
        p.totals(db)["reserved_usd"]
        == (
            p._route_ceiling(current, 1536)
            + p._route_ceiling(p.ROUTES[price.ACTOR], 1536)
        )
        / p.SCALE
    )
    clock[0] += 901

    def send(_, api, wire):
        sent.append(wire)
        return ok()

    monkeypatch.setattr(p, "_http_post", send)
    with pytest.raises(p.PaidError, match="terminal"):
        client(db, retry=True).post_responses(BODY)
    assert client(db, rate=True).post_responses(BODY) == client(db).post_responses(BODY)
    assert len(sent) == 3 and sent[1] == sent[2] != sent[0]
    assert not p.retryable_429(db, 957)


def test_late_generation_and_nonzero_fees_block_replacement(isolated, monkeypatch):
    db, clock, _ = isolated
    q = market(clock)
    q["pricing_per_token"]["request"] = "0.00001"
    monkeypatch.setattr(price, "public_endpoint", lambda: q)
    with pytest.raises(p.PaidError):
        approve(db, p.price_approval_document())
    q["pricing_per_token"]["request"] = "0"
    for invalid in (-0.01, 1.01, "NaN", None, True):
        q["pricing_per_token"]["discount"] = invalid
        with pytest.raises(p.PaidError):
            approve(db, p.price_approval_document())
    q["pricing_per_token"]["discount"] = 0.832
    approve(db, p.price_approval_document())
    monkeypatch.setattr(
        finance, "_exact_pair", lambda *_: {"generation_http": 404, "content_http": 200}
    )
    with pytest.raises(p.PaidError, match="became available"):
        client(db, retry=True).post_responses(BODY)
    assert p.totals(db)["blocking_uncertain"] == 1


def test_new_full_route_bound_is_used_at_wallet_gate(isolated, monkeypatch):
    db, _, _ = isolated
    approve(db, p.price_approval_document())
    monkeypatch.setattr(
        p, "read_credit_status", lambda _: {"available": True, "remaining": 0.16}
    )
    with pytest.raises(p.PaidError, match="account allowance"):
        client(db, retry=True).post_responses(BODY)


def test_receipted_charge_above_new_per_token_ceiling_requires_review(
    isolated, monkeypatch
):
    db, _, _ = isolated
    approve(db, p.price_approval_document())
    monkeypatch.setattr(p, "_http_post", lambda *_: ok(cost=0.000030))
    with pytest.raises(p.PaidError, match="study envelope"):
        client(db, retry=True).post_responses(BODY)
    with sqlite3.connect(db) as c:
        assert c.execute(
            "SELECT status,cost_pico FROM paid_requests WHERE id=957"
        ).fetchone() == ("audit_hold", 30_000_000)
    assert p.totals(db)["blocking_uncertain"] == 1


def test_second_price_increase_needs_its_own_quote_and_cannot_reopen(
    isolated, monkeypatch
):
    db, clock, _ = isolated
    approve(db, p.price_approval_document())

    def refuse(*_):
        data = {
            "id": "gen-next-refusal",
            "error": {
                "code": 404,
                "message": "No endpoints match the requested price bound.",
            },
        }
        return (
            404,
            data,
            p._wire_evidence(
                {"content-type": "application/json"},
                json.dumps(data).encode(),
                data,
                404,
            ),
        )

    monkeypatch.setattr(p, "_http_post", refuse)
    with pytest.raises(p.PaidError, match="Ambiguous"):
        client(db, retry=True).post_responses(BODY)

    def isolate():
        return p.reconcile_pending_price_refusal(db, api_key=t.KEY, wait=False)[
            "status"
        ]

    assert isolate() == "route_price_unverified"

    def increased():
        q = market(clock)
        q["input_usd_per_million"] = ".40"
        q["pricing_per_token"]["prompt"] = "0.0000004"
        return q

    monkeypatch.setattr(price, "public_endpoint", increased)
    assert isolate() == "awaiting_second_snapshot"
    clock[0] += 61
    assert isolate() == price.STATUS
    assert p.price_hold(db, price.ACTOR)["source_request_id"] == 957
    assert not p.retryable_price_refusal(db, 956) and not p.retryable_price_refusal(
        db, 957
    )
    with pytest.raises(p.RoutePriceHold):
        client(db, "stock-reconcile-03").post_responses(BODY)


def test_missing_final_recheck_prevents_free_replay(isolated, monkeypatch):
    db, _, _ = isolated
    approve(db, p.price_approval_document())
    monkeypatch.setattr(p, "_http_post", lambda *_: ok())
    client(db, retry=True).post_responses(BODY)
    with sqlite3.connect(db) as c:
        c.execute("DELETE FROM paid_audits WHERE event='price_refusal_pre_dispatch'")
    monkeypatch.setattr(p, "_http_post", lambda *_: pytest.fail("No duplicate POST"))
    with pytest.raises(p.PaidError, match="replacement evidence"):
        client(db).post_responses(BODY)
