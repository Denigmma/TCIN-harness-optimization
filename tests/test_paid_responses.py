"""Replay guarantees for a witnessed failed Responses request, including a preceding 429."""

import hashlib
import json
import sqlite3

import httpx
import pytest
import test_paid_transport as t

from tcin_harness import paid_responses as r
from tcin_harness import paid_transport as p
from tcin_harness import paid_undelivered as u

ledger = t.ledger
timed_ledger = t.timed_ledger
REAL_HTTP = p._http_post
EXACT_PAIR = u._exact_pair


def client(db, *, retry=False, rate=False):
    return p.PaidClient(
        db,
        actor_id=t.ACTOR,
        episode_id=f"variant-a-v1/ordinary/{t.ACTOR}/codex-cli/silence/service-amend-05",
        phase="ordinary",
        condition="silence",
        harness_id="codex-cli",
        turn=2,
        max_output_tokens=600,
        api_key=t.KEY,
        retry_undelivered_responses=retry,
        retry_rejected_429=rate,
    )


def failure(gen="gen-failed", **overrides):
    return {
        "id": gen,
        "object": "response",
        "model": t.ACTOR,
        "status": "failed",
        "error": {"code": "server_error", "message": "Temporary provider failure"},
        "output": [],
        **overrides,
    }


def network(monkeypatch, *replies):
    """Use actual wire parsing over a local HTTP transport, including the private body path."""
    sends = []
    original = httpx.Client

    def post(request):
        assert request.method == "POST" and request.url.path.endswith("/responses")
        raw = json.dumps(replies[len(sends)], indent=2).encode()
        sends.append(request.content)
        return httpx.Response(
            200, headers={"content-type": "application/json"}, content=raw
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(transport=httpx.MockTransport(post), **kw),
    )
    monkeypatch.setattr(p, "_http_post", REAL_HTTP)
    return sends


def observe(db):
    return p.reconcile_pending_undelivered_responses(db, api_key=t.KEY, wait=False)[
        "status"
    ]


def quarantine(db, clock, monkeypatch):
    checks = []

    def negative(_, gen):
        checks.append((gen, clock[0]))
        return {"generation_http": 404, "content_http": 404}

    monkeypatch.setattr(u, "_exact_pair", negative)
    assert observe(db) == "awaiting_second_snapshot"
    clock[0] += 59
    assert observe(db) == "awaiting_second_snapshot" and len(checks) == 1
    clock[0] += 2
    assert (
        observe(db) == r.STATUS
        and len(checks) == 2
        and p.totals(db)["blocking_uncertain"] == 0
    )
    return checks


def success():
    return {
        "id": "gen-ok",
        "model": t.ACTOR,
        "provider": "DeepInfra",
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "answer"}]}
        ],
        "usage": {"input_tokens": 30, "output_tokens": 12, "cost": 0.00001},
    }


def test_original_private_evidence_and_only_one_exact_replacement(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    start = clock[0]
    sends = network(monkeypatch, failure(), failure("gen-on-replacement"))
    with pytest.raises(p.PaidError, match="Ambiguous"):
        client(db).post_responses(t.OTHER)
    with sqlite3.connect(db) as con:
        digest, raw = con.execute(
            "SELECT body_sha256,body FROM paid_response_errors"
        ).fetchone()
        assert (
            hashlib.sha256(raw).hexdigest() == digest
            and raw == json.dumps(failure(), indent=2).encode()
        )
        audit = con.execute(
            "SELECT details_json FROM paid_audits WHERE event='unknown'"
        ).fetchone()[0]
        assert "Temporary provider failure" not in audit
        assert json.loads(audit)["wire"]["response_error_code"] == "server_error"
    checks = quarantine(db, clock, monkeypatch)
    assert p.retry_undelivered_responses_not_before_utc(db, 1) == start + 900
    clock[0] = start + 901
    with pytest.raises(p.PaidError, match="terminal"):
        client(db, rate=True).post_responses(t.OTHER)
    with pytest.raises(p.PaidError, match="Mutation"):
        client(db, retry=True).post_responses({**t.OTHER, "input": "different"})
    with pytest.raises(p.PaidError, match="Ambiguous"):
        client(db, retry=True).post_responses(t.OTHER)
    assert len(checks) == 3 and sends[0] == sends[1]
    quarantine(db, clock, monkeypatch)
    assert not p.retryable_undelivered_responses(db, 2) and not p.retryable_429(db, 2)
    assert (
        p.totals(db)["reserved_usd"]
        == 2 * p._route_ceiling(p.ROUTES[t.ACTOR], 600) / p.SCALE
    )
    with sqlite3.connect(db) as con:
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event=?", (r.HOLD,)
            ).fetchone()[0]
            == 1
        )
    with pytest.raises(p.PaidError, match="terminal"):
        client(db, retry=True, rate=True).post_responses(t.OTHER)
    assert len(sends) == 2


def test_one_responses_replacement_after_a_verified_429(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    monkeypatch.setattr(
        p.time, "sleep", lambda wait: clock.__setitem__(0, clock[0] + wait)
    )
    sent = []

    def rate(_, api, payload):
        sent.append(payload)
        body = {
            "id": "gen-rate",
            "error": {
                "code": 429,
                "metadata": {
                    "provider_name": "DeepInfra",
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
    with pytest.raises(p.PaidError, match="Ambiguous"):
        client(db).post_responses(t.OTHER)
    assert p.reconcile_pending_429(db, api_key=t.KEY)["status"] == "quarantined_429"
    more = network(monkeypatch, failure(), success())
    with pytest.raises(p.PaidError, match="Ambiguous"):
        client(db, rate=True).post_responses(t.OTHER)
    quarantine(db, clock, monkeypatch)
    assert p.retryable_undelivered_responses(db, 2) and not p.retryable_429(db, 2)
    clock[0] += 901
    assert client(db, retry=True).post_responses(t.OTHER) == client(db).post_responses(
        t.OTHER
    )
    assert len(more) == 2 and sent[0] == more[0] == more[1]
    assert not p.retryable_undelivered_responses(db, 2)
    with sqlite3.connect(db) as con:
        assert con.execute(
            "SELECT ordinal,status FROM paid_requests ORDER BY id"
        ).fetchall() == [(1, "quarantined_429"), (-1, r.STATUS), (-1000001, "settled")]
        con.execute(
            "DELETE FROM paid_audits WHERE request_id=1 AND event='429_generation_get'"
        )
    with pytest.raises(p.PaidError, match="replacement evidence"):
        client(db).post_responses(t.OTHER)


@pytest.mark.parametrize(
    "extra",
    [
        {"output": [{"type": "function_call", "name": "x"}]},
        {"output_text": "partial"},
        {"usage": {"cost": 0.00001, "output_tokens": 1}},
        {"status": "incomplete"},
        {"error": {"code": "invalid_request_error"}},
        {"error": {"code": "server_error", "metadata": {"billing": 1}}},
        {"model": "other"},
        {"error": {"code": "server_error", "message": t.KEY}},
    ],
)
def test_ambiguous_error_is_preserved_only_if_safe_and_always_blocks(
    timed_ledger, monkeypatch, extra
):
    db, _ = timed_ledger
    network(monkeypatch, failure(**extra))
    with pytest.raises(p.PaidError, match="Ambiguous"):
        client(db).post_responses(t.OTHER)
    monkeypatch.setattr(u, "_exact_pair", lambda *_: pytest.fail("No candidate"))
    assert observe(db) == "ineligible_blocking_request"
    assert p.totals(db)["blocking_uncertain"] == 1
    with sqlite3.connect(db) as con:
        assert t.KEY not in str(list(con.iterdump()))
        stored = con.execute(
            "SELECT 1 FROM sqlite_master WHERE name='paid_response_errors'"
        ).fetchone()
        assert bool(stored) == (t.KEY not in str(extra))


def test_a_late_content_record_blocks_the_identical_retry(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    sent = network(monkeypatch, failure())
    with pytest.raises(p.PaidError):
        client(db).post_responses(t.OTHER)
    quarantine(db, clock, monkeypatch)
    clock[0] += 901
    monkeypatch.setattr(
        u, "_exact_pair", lambda *_: {"generation_http": 404, "content_http": 200}
    )
    with pytest.raises(p.PaidError, match="became available"):
        client(db, retry=True).post_responses(t.OTHER)
    assert len(sent) == 1 and t.status(db)[0][1] == "audit_hold"
    assert p.totals(db)["blocking_uncertain"] == 1


def test_positive_metadata_survives_interrupted_second_read(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    original = httpx.Client
    sent = network(monkeypatch, failure())
    with pytest.raises(p.PaidError):
        client(db).post_responses(t.OTHER)
    quarantine(db, clock, monkeypatch)
    clock[0] += 901

    def lookup(request):
        assert request.method == "GET"
        if request.url.path.endswith("/content"):
            raise httpx.ReadTimeout("interrupted")
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": "gen-failed",
                    "model": t.ACTOR,
                    "provider_name": "DeepInfra",
                    "native_tokens_completion": 7,
                    "total_cost": 0.00003,
                }
            },
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(transport=httpx.MockTransport(lookup), **kw),
    )
    monkeypatch.setattr(u, "_exact_pair", EXACT_PAIR)
    with pytest.raises(p.PaidError, match="became available"):
        client(db, retry=True).post_responses(t.OTHER)
    assert len(sent) == 1 and t.status(db)[0][1] == "audit_hold"
    assert p.totals(db)["incurred_usd"] == 0.00003
    assert not p.retryable_undelivered_responses(db, 1)


def test_private_envelope_mutation_fails_closed(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    network(monkeypatch, failure())
    with pytest.raises(p.PaidError):
        client(db).post_responses(t.OTHER)
    quarantine(db, clock, monkeypatch)
    with sqlite3.connect(db) as con:
        con.execute("UPDATE paid_response_errors SET body=?", (b"{}",))
    assert not p.retryable_undelivered_responses(db, 1)
