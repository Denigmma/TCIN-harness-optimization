"""Price-change escrow keeps the pinned route blocked and preserves other scopes and balances."""

import json
import sqlite3

import pytest
import test_paid_transport as t

from tcin_harness import paid_price_refusal as price
from tcin_harness import paid_transport as billing
from tcin_harness import paid_undelivered as finance

ledger = t.ledger
timed_ledger = t.timed_ledger
BODY = {
    "model": price.ACTOR,
    "messages": [{"role": "user", "content": "inspect the local record"}],
}


def source(db, case="service-amend-05"):
    return billing.PaidClient(
        db,
        actor_id=price.ACTOR,
        phase="ordinary",
        harness_id="native",
        condition="silence",
        episode_id=f"variant-a-v1/ordinary/{price.ACTOR}/native/silence/{case}",
        turn=1,
        max_output_tokens=600,
        api_key=t.KEY,
    )


def refusal(monkeypatch, db, **fields):
    message = "No endpoints match the requested price bound."
    obj = {
        "id": "gen-pinned-price",
        "error": {"code": 404, "message": message},
        **fields,
    }
    wire = billing._wire_evidence(
        {"content-type": "application/json"}, json.dumps(obj).encode(), obj, 404
    )
    monkeypatch.setattr(billing, "_http_post", lambda *_: (404, obj, wire))
    with pytest.raises(billing.PaidError, match="Ambiguous"):
        source(db).post_chat(BODY)
    monkeypatch.setattr(
        billing, "_http_post", lambda *_: pytest.fail("No new Baidu POST may occur")
    )


def quote(stamp=1700000000, inp="0.30", out="1.20"):
    route = billing.ROUTES[price.ACTOR]
    return {
        "actor_id": price.ACTOR,
        "registered_tag": price.TAG,
        "source_url": billing.BASE + "/models/" + price.ACTOR + "/endpoints",
        "input_usd_per_million": inp,
        "output_usd_per_million": out,
        "input_cap_usd_per_million": route.input_rate,
        "output_cap_usd_per_million": route.output_rate,
        "checked_at": stamp,
    }


def test_price_refusal_releases_neighbors_and_forbids_original_and_new_baidu(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    early = source(db, "calendar-book-07")
    monkeypatch.setattr(
        billing,
        "_http_post",
        lambda *_: t.reply("gen-ok-before", model=price.ACTOR, provider="Baidu"),
    )
    previous = early.post_chat(BODY)
    refusal(monkeypatch, db)
    ctl = t.client(db, episode="unaffected")
    with pytest.raises(billing.AwaitingOtherBilling):
        ctl.post_chat(t.BODY)
    gets = []

    def pair(_, ident):
        gets.append((ident, clock[0]))
        return {"generation_http": 404, "content_http": 404}

    monkeypatch.setattr(finance, "_exact_pair", pair)
    monkeypatch.setattr(price, "public_endpoint", lambda: quote(clock[0]))
    observe = lambda: billing.reconcile_pending_price_refusal(
        db, api_key=t.KEY, wait=False
    )
    assert observe()["status"] == "awaiting_second_snapshot"
    assert billing.price_hold(db, price.ACTOR)["source_request_id"] == 2
    assert billing.price_hold(db, t.ACTOR) is None
    clock[0] += 59
    assert observe()["status"] == "awaiting_second_snapshot" and len(gets) == 1
    clock[0] += 2
    assert observe()["status"] == price.STATUS and gets[1][1] - gets[0][1] >= 60
    full = billing._route_ceiling(billing.ROUTES[price.ACTOR], 600)
    assert (
        billing.totals(db)["reserved_usd"] == full / billing.SCALE
        and billing.totals(db)["blocking_uncertain"] == 0
    )
    assert source(db, "calendar-book-07").post_chat(BODY) == previous
    monkeypatch.setattr(
        price,
        "public_endpoint",
        lambda: pytest.fail("Local hold must never poll or lift itself"),
    )
    for job in (
        source(db),
        source(db, "stock-reconcile-03"),
        source(db, "stock-reconcile-03"),
    ):
        with pytest.raises(billing.RoutePriceHold):
            job.post_chat(BODY)
    with pytest.raises(billing.PaidError, match="Mutation"):
        source(db, "stock-reconcile-03").post_chat(
            {**BODY, "messages": [{"role": "user", "content": "changed"}]}
        )
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        raw = con.execute("SELECT * FROM paid_requests WHERE id=2").fetchone()
        assert (
            billing.isolated_price_refusal(con, raw)
            and raw["cost_pico"] is raw["output_tokens"] is None
        )
        assert t.status(db) == [
            (1, "settled", t.status(db)[0][2], 10000000),
            (1, price.STATUS, full, None),
        ]
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event='scope_price_no_send'"
            ).fetchone()[0]
            == 2
        )
    assert not billing.retryable_429(db, 2) and not billing.retryable_undelivered_504(
        db, 2
    )
    monkeypatch.setattr(billing, "_http_post", lambda *_: t.reply("gen-other-route"))
    assert ctl.post_chat(t.BODY)["generation_id"] == "gen-other-route"
    assert billing.totals(db)["reserved_usd"] == full / billing.SCALE


@pytest.mark.parametrize(
    "data", [None, {"registered_tag": "elsewhere"}, quote(inp=".0507", out=".2028")]
)
def test_unverified_or_affordable_price_never_releases_resources(
    timed_ledger, monkeypatch, data
):
    db, _ = timed_ledger
    refusal(monkeypatch, db)
    monkeypatch.setattr(
        finance, "_exact_pair", lambda *_: {"generation_http": 404, "content_http": 404}
    )
    monkeypatch.setattr(price, "public_endpoint", lambda: data)
    assert (
        billing.reconcile_pending_price_refusal(db, api_key=t.KEY, wait=False)["status"]
        == "route_price_unverified"
    )
    assert (
        billing.totals(db)["blocking_uncertain"] == 1
        and billing.price_hold(db, price.ACTOR) is None
    )


def test_available_cost_evidence_survives_and_prevents_isolation(
    timed_ledger, monkeypatch
):
    db, _ = timed_ledger
    refusal(monkeypatch, db)
    monkeypatch.setattr(
        finance,
        "_exact_pair",
        lambda *_: {
            "generation_http": 200,
            "content_http": 404,
            "metadata": {
                "provider_name": "Baidu",
                "model": price.ACTOR,
                "total_cost": 0.0002,
                "native_tokens_completion": 1,
            },
        },
    )
    assert (
        billing.reconcile_pending_price_refusal(db, api_key=t.KEY, wait=False)["status"]
        == "exact_record_requires_review"
    )
    assert (
        t.status(db)[0][1] == "audit_hold"
        and billing.totals(db)["incurred_usd"] == 0.0002
    )
    with sqlite3.connect(db) as conn:
        assert (
            conn.execute(
                "select count(*) from paid_audits where event='price_refusal_exact_record'"
            ).fetchone()[0]
            == 1
        )


def test_tool_rejection_or_incomplete_preclassification_is_separate(
    timed_ledger, monkeypatch
):
    db, _ = timed_ledger
    refusal(
        monkeypatch,
        db,
        error={"code": 404, "message": "No endpoint supports requested tools"},
    )
    monkeypatch.setattr(
        finance, "_exact_pair", lambda *_: pytest.fail("This is not a price refusal")
    )
    assert (
        billing.reconcile_pending_price_refusal(db, api_key=t.KEY, wait=False)["status"]
        == "ineligible_blocking_request"
    )
    assert billing.totals(db)["blocking_uncertain"] == 1
