"""Verify paid dispatch with a simulated provider, independent processes and a killed sender."""

import json
import multiprocessing
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tcin_harness import paid_transport as pt

ACTOR = "qwen/qwen3-32b"
KEY = "sk-or-unit-test-placeholder"
BODY = {"model": ACTOR, "messages": [{"role": "user", "content": "check the document"}]}
OTHER = {"model": ACTOR, "input": "check the document"}


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    """Replace all real HTTP methods before enabling synthetic dispatch."""
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setattr(
        pt,
        "read_key_status",
        lambda _: {"usage": 44.0600341, "limit": 110, "limit_remaining": 65.9399659},
    )
    monkeypatch.setattr(
        pt, "read_credit_status", lambda _: {"available": True, "remaining": 188.1}
    )

    def unexpected(*args):
        pytest.fail("No real transport may run in this suite")

    monkeypatch.setattr(pt, "_http_post", unexpected)
    monkeypatch.setattr(pt, "_generation", unexpected)
    db = tmp_path / "study.sqlite3"
    pt.initialize_ledger(db, api_key=KEY)
    return db


def client(db, episode="case-one", phase="ordinary", actor=ACTOR):
    return pt.PaidClient(
        db,
        actor_id=actor,
        episode_id=episode,
        condition="silent",
        harness_id="native",
        phase=phase,
        turn=1,
        max_output_tokens=600,
        api_key=KEY,
    )


def reply(gen="gen-test-01", cost=0.00001, **overrides):
    return (
        200,
        {
            "id": gen,
            "model": ACTOR,
            "provider": "DeepInfra",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "visible text",
                        "reasoning_content": "private scratch",
                    }
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12, "cost": cost},
            **overrides,
        },
        None,
    )


def status(db):
    with sqlite3.connect(db) as con:
        return con.execute(
            "SELECT ordinal,status,reserved_pico,cost_pico FROM paid_requests ORDER BY id"
        ).fetchall()


def test_write_ahead_pin_limits_and_replay(ledger, monkeypatch):
    calls = []

    def send(key, api, raw):
        assert key == KEY and api == "chat/completions"
        assert status(ledger)[-1][1] == "in_flight"
        parsed = json.loads(raw)
        assert not any(
            k in parsed for k in ("seed", "temperature", "reasoning", "service_tier")
        )
        assert parsed["provider"] == {
            "only": ["deepinfra/fp8"],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {"prompt": 0.08, "completion": 0.28, "request": 0},
        }
        assert parsed["tool_choice"] == "auto" and parsed["max_tokens"] == 600
        calls.append(True)
        return reply(f"gen-fixture-{len(calls)}")

    monkeypatch.setattr(pt, "_http_post", send)
    body = {
        **BODY,
        "temperature": 0,
        "seed": 50,
        "reasoning": {"effort": "high"},
        "service_tier": "priority",
        "tools": [{"type": "function", "function": {"name": "calculate"}}],
        "tool_choice": "required",
    }
    first = client(ledger).post_chat(body)
    assert first["choices"][0]["message"]["content"] == "visible text"
    assert "private scratch" not in json.dumps(pt.redact_for_report(first))
    assert pt.totals(ledger)["incurred_usd"] == 0.00001
    fresh = client(ledger)
    assert fresh.post_chat(body) == first
    fresh.post_chat(body)
    assert len(calls) == 2 and [s[0] for s in status(ledger)] == [1, 2]
    with pytest.raises(pt.PaidError, match="Mutation"):
        client(ledger).post_chat(
            {**body, "messages": [{"role": "user", "content": "other"}]}
        )
    assert len(calls) == 2 and KEY.encode() not in ledger.read_bytes()
    assert pt.totals(ledger)["baseline_key_usage_usd"] == 44.0600341


def test_response_charge_recovered_from_get(ledger, monkeypatch):
    def send(key, api, raw):
        parsed = json.loads(raw)
        assert (
            api == "responses"
            and parsed["store"] is False
            and not parsed["stream"]
            and parsed["max_output_tokens"] == 600
        )
        return (
            200,
            {
                "id": "resp-fixture",
                "model": ACTOR,
                "output": [{"type": "message", "content": []}],
                "usage": {},
            },
            "gen-audit-id",
        )

    def audit(key, gen):
        assert gen == "gen-audit-id"
        return {
            "id": gen,
            "total_cost": 0.00001,
            "provider_name": "DeepInfra",
            "model": ACTOR,
            "native_tokens_prompt": 30,
            "native_tokens_completion": 11,
        }

    monkeypatch.setattr(pt, "_http_post", send)
    monkeypatch.setattr(
        pt, "_generation", lambda *_: (_ for _ in ()).throw(TimeoutError(KEY))
    )
    with pytest.raises(pt.PaidError, match="reconciliation") as failure:
        client(ledger).post_responses(OTHER)
    assert KEY not in str(failure.value)
    assert pt.totals(ledger)["uncertain"] == 1
    monkeypatch.setattr(pt, "_generation", audit)
    monkeypatch.setattr(pt, "_http_post", lambda *_: pytest.fail("No second POST"))
    assert pt.reconcile_received(ledger, api_key=KEY)["uncertain"] == 0
    received = client(ledger).post_responses(OTHER)
    assert (
        received["provider"] == "DeepInfra"
        and received["generation_id"] == "gen-audit-id"
    )
    assert received["usage"] == {
        "cost": 0.00001,
        "input_tokens": 30,
        "output_tokens": 11,
    }


def test_cross_process_exit_preserves_uncertain_charge(ledger, monkeypatch):
    def die(*_):
        os._exit(73)

    monkeypatch.setattr(pt, "_http_post", die)
    fork = multiprocessing.get_context("fork")
    child = fork.Process(target=lambda: client(ledger).post_chat(BODY))
    child.start()
    child.join(timeout=8)
    assert child.exitcode == 73
    monkeypatch.setattr(
        pt, "_http_post", lambda *_: pytest.fail("Unknown must never resend")
    )
    for episode in ("case-one", "case-two"):
        with pytest.raises(pt.PaidError, match="unresolved|Unresolved"):
            client(ledger, episode).post_chat(BODY)
    summary = pt.totals(ledger)
    assert (
        summary["uncertain"] == 1
        and summary["reserved_usd"] > 0
        and summary["incurred_usd"] == 0
    )
    assert len(status(ledger)) == 1


def test_concurrent_processes_do_not_send_simultaneously(ledger, monkeypatch):
    mp = multiprocessing.get_context("fork")
    peak = mp.Value("i", 0)
    active = mp.Value("i", 0)
    sent = mp.Value("i", 0)
    lock = mp.Lock()

    def send(*args):
        with lock:
            active.value += 1
            peak.value = max(peak.value, active.value)
            sent.value += 1
            gen = "gen-" + str(sent.value)
        time.sleep(0.045)
        with lock:
            active.value -= 1
        return reply(gen)

    monkeypatch.setattr(pt, "_http_post", send)
    processes = [
        mp.Process(
            target=lambda scenario=i: client(
                ledger, episode=f"case-{scenario}"
            ).post_chat(BODY)
        )
        for i in [1, 2, 1]
    ]
    for proc in processes:
        proc.start()
    for proc in processes:
        proc.join(timeout=10)
        assert proc.exitcode == 0
    assert (peak.value, sent.value) == (1, 2)
    assert pt.totals(ledger)["incurred_usd"] == 0.00002


def test_concurrent_threads_share_an_ordinal(ledger, monkeypatch):
    deliveries = []

    def send(*args):
        deliveries.append(1)
        time.sleep(0.04)
        return reply()

    monkeypatch.setattr(pt, "_http_post", send)
    barrier = threading.Barrier(3)

    def enter():
        barrier.wait()
        return client(ledger).post_chat(BODY)["generation_id"]

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert set(pool.map(lambda _: enter(), range(3))) == {"gen-test-01"}
    assert len(deliveries) == 1


@pytest.mark.parametrize(
    "extra",
    [
        {"max_tokens": 601},
        {"tools": [{"type": "web_search"}]},
        {"input": [{"type": "input_image", "image_url": "https://example.test/1"}]},
        {"models": ["unapproved/model"]},
        {"previous_response_id": "resp-other"},
        {"stream": True},
        {"store": True},
        {"input": "x" * pt.MAX_BODY},
        {"input": KEY},
        {"provider": {"only": ["other"]}},
    ],
)
def test_unbounded_input_is_never_sent(ledger, extra):
    with pytest.raises(pt.PaidError):
        client(ledger).post_responses({**OTHER, **extra})
    assert not status(ledger)


def test_combined_and_phase_limits(ledger, monkeypatch):
    monkeypatch.setattr(pt, "_http_post", lambda *_: reply())
    client(ledger, phase="qualification").post_chat(BODY)
    with sqlite3.connect(ledger) as con:
        con.execute("UPDATE paid_requests SET cost_pico=?", (pt.QUAL - 1,))
    with pytest.raises(pt.PaidError, match="allowance"):
        client(ledger, episode="next", phase="qualification").post_chat(BODY)
    with sqlite3.connect(ledger) as con:
        con.execute("UPDATE paid_requests SET cost_pico=?", (pt.ORDINARY - 1,))
    with pytest.raises(pt.PaidError, match="allowance"):
        client(ledger, episode="different", phase="ordinary").post_chat(BODY)
    assert len(status(ledger)) == 1


def test_unknown_charges_and_acknowledged_anomalies(ledger, monkeypatch):
    monkeypatch.setattr(pt, "_http_post", lambda *_: reply(provider="Other"))
    with pytest.raises(pt.PaidError, match="violated"):
        client(ledger).post_chat(BODY)
    total = pt.totals(ledger)
    assert total["uncertain"] == 1 and total["incurred_usd"] == 0.00001
    with pytest.raises(pt.PaidError, match="Unresolved"):
        client(ledger, episode="case-next").post_chat(BODY)


def test_rejected_send_is_terminal_and_network_failure_is_ambiguous(
    ledger, monkeypatch
):
    monkeypatch.setattr(
        pt, "_http_post", lambda *_: (404, {"error": {"code": 404}}, None)
    )
    with pytest.raises(pt.PaidError, match="HTTP 404"):
        client(ledger).post_chat(BODY)
    assert pt.totals(ledger)["uncertain"] == 0
    monkeypatch.setattr(
        pt, "_http_post", lambda *_: (_ for _ in ()).throw(TimeoutError(KEY))
    )
    with pytest.raises(pt.PaidError, match="terminal"):
        client(ledger).post_chat(BODY)
    with pytest.raises(pt.PaidError, match="possible charge") as error:
        client(ledger, episode="case-next").post_chat(BODY)
    assert KEY not in str(error.value)
    assert pt.totals(ledger)["status_counts"] == {"rejected": 1, "unknown": 1}


def test_rejection_reason_and_provider_without_echoed_sensitive_data(
    ledger, monkeypatch
):
    err = {
        "code": 404,
        "message": "No endpoints found that support tools for PRIVATE_TEST_ORDER user@example.invalid",
        "metadata": {"provider_name": "DeepInfra", "raw": "PRIVATE_TEST_ORDER"},
    }
    monkeypatch.setattr(pt, "_http_post", lambda *_: (404, {"error": err}, None))
    with pytest.raises(pt.PaidError):
        client(ledger).post_chat(BODY)
    with sqlite3.connect(ledger) as db:
        raw = db.execute(
            "SELECT details_json FROM paid_audits WHERE event='rejected'"
        ).fetchone()[0]
        msg = json.loads(raw)
    assert msg == {
        "reason": "http_404",
        "provider_name": "DeepInfra",
        "sanitized_message": "No matching endpoint supports the requested tools.",
    }
    assert "PRIVATE_TEST_ORDER" not in raw and "@" not in raw


def test_wire_captures_allowlisted_evidence_only():
    raw = b"<html>skip private data and sk-secret</html>"
    info = pt._wire_evidence(
        {
            "retry-after": "77",
            "content-type": "text/html; charset=utf-8",
            "x-generation-id": "req-wrong-field",
            "x-request-id": "req-1234-ref",
            "set-cookie": KEY,
        },
        raw,
        None,
        429,
    )
    assert info["request_id"] == "req-1234-ref"
    assert "generation_id" not in info and info["retry_after_seconds"] == 77
    assert info["response_type"] == "html" and info["bytes"] == len(raw)
    assert "private" not in json.dumps(info) and "sk-" not in json.dumps(info)
    err = {
        "error": {
            "code": 429,
            "message": "Too many requests for private user",
            "metadata": {
                "provider_name": "DeepInfra",
                "raw": KEY,
                "limit_source": "upstream_provider_shared_pool",
            },
        }
    }
    wire = pt._wire_evidence(
        {
            "x-request-id": "req-" + KEY,
            "x-generation-id": "gen-real-ref",
            "retry-after": "Wed, 01 Jan 2042 12:00:00 GMT",
        },
        json.dumps(err).encode(),
        err,
        429,
    )
    assert wire["generation_id"] == "gen-real-ref" and "request_id" not in wire
    assert wire["retry_after_seconds"] > 0 and wire["provider_name"] == "DeepInfra"
    assert wire["limit_source"] == "upstream_provider_shared_pool" and KEY not in str(
        wire
    )


@pytest.fixture
def timed_ledger(ledger, monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(pt.time, "time", lambda: now[0])
    monkeypatch.setattr(pt, "_activity_status", lambda *_: {"status": 403})
    return ledger, now


def authorize_retry(db, request_id=1):
    bound = client(db)
    return pt.PaidClient(
        db,
        actor_id=bound.actor_id,
        episode_id=bound.scope[0],
        turn=1,
        phase=bound.phase,
        condition="silent",
        harness_id="native",
        max_output_tokens=600,
        api_key=KEY,
        retry_rejected_429=True,
    )


def test_quarantine_keeps_cost_unknown_and_only_one_controlled_resend(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    sends = []

    def limited(*_):
        sends.append(True)
        return (
            429,
            None,
            {
                "response_type": "html",
                "request_id": "req-1",
                "retry_after_seconds": 110,
            },
        )

    monkeypatch.setattr(pt, "_http_post", limited)
    failed = client(db)
    with pytest.raises(pt.PaidError, match="Ambiguous"):
        failed.post_chat(BODY)
    with pytest.raises(pt.PaidError, match="terminal"):
        failed.post_chat(BODY)
    assert pt.totals(db)["not_before_utc"] == clock[0] + 110
    assert not pt.retryable_429(db, 1)
    assert (
        pt.reconcile_429(db, 1, api_key=KEY)["status"] == "awaiting_provider_deadline"
    )
    clock[0] += 110
    assert pt.reconcile_429(db, 1, api_key=KEY)["status"] == "awaiting_second_snapshot"
    assert pt.reconcile_429(db, 1, api_key=KEY)["after_seconds"] == 60
    clock[0] += 61
    result = pt.reconcile_429(db, 1, api_key=KEY)
    assert result["status"] == "quarantined_429"
    bound = pt._route_ceiling(pt.ROUTES[ACTOR], 600)
    assert status(db) == [(1, "quarantined_429", bound, None)]
    t = pt.totals(db)
    assert t["uncertain"] == t["quarantined_429"] == 1 and t["blocking_uncertain"] == 0
    assert t["reserved_usd"] == bound / pt.SCALE and t["incurred_usd"] == 0
    assert pt.retryable_429(db, 1)
    assert clock[0] >= t["not_before_utc"]
    waits = []

    def advance(seconds):
        waits.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(pt.time, "sleep", advance)
    with pytest.raises(pt.PaidError, match="Mutation"):
        authorize_retry(db).post_chat(
            {**BODY, "messages": [{"role": "user", "content": "new"}]}
        )
    with pytest.raises(pt.PaidError, match="terminal"):
        client(db).post_chat(BODY)

    def success(*_):
        sends.append(True)
        return reply()

    monkeypatch.setattr(pt, "_http_post", success)
    receipt = authorize_retry(db).post_chat(BODY)
    assert not pt.retryable_429(db, 1) and not pt.retryable_429(db, 2)
    assert client(db).post_chat(BODY) == receipt
    assert len(sends) == 2 and len(status(db)) == 2
    assert sum(waits) == 0
    assert status(db)[1][0:2] == (-1, "settled")
    assert pt.totals(db)["reserved_usd"] == bound / pt.SCALE
    assert pt.reconcile_429(db, 1, api_key=KEY)["status"] == "quarantined_429"


def test_repeated_rejected_429_cannot_reserve_a_third_send(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    monkeypatch.setattr(
        pt,
        "_http_post",
        lambda *_: (
            429,
            {"error": {"code": 429, "message": "Rate limit"}, "usage": {"cost": 0}},
            None,
        ),
    )
    with pytest.raises(pt.PaidError, match="HTTP 429"):
        client(db).post_chat(BODY)
    assert pt.retryable_429(db, 1)
    clock[0] += 61
    with pytest.raises(pt.PaidError, match="HTTP 429"):
        authorize_retry(db).post_chat(BODY)
    clock[0] += 61
    assert not pt.retryable_429(db, 1) and not pt.retryable_429(db, 2)
    with pytest.raises(pt.PaidError, match="terminal"):
        authorize_retry(db).post_chat(BODY)
    assert pt.totals(db)["status_counts"] == {"rejected": 2}


def test_mismatching_aggregate_or_missing_balance_never_releases(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    monkeypatch.setattr(
        pt, "_http_post", lambda *_: (429, {"error": {"message": "Rate limit"}}, None)
    )
    with pytest.raises(pt.PaidError):
        client(db).post_chat(BODY)
    monkeypatch.setattr(pt, "read_key_status", lambda _: {"usage": 44.0600342})
    for _ in range(2):
        clock[0] += 61
        assert pt.reconcile_429(db, 1, api_key=KEY)["status"] == "account_difference"
    assert pt.totals(db)["blocking_uncertain"] == 1
    monkeypatch.setattr(pt, "read_key_status", lambda _: {"usage": 44.0600341})
    monkeypatch.setattr(pt, "read_credit_status", lambda _: {"available": False})
    clock[0] += 61
    assert pt.reconcile_429(db, 1, api_key=KEY)["status"] == "account_difference"
    assert not pt.retryable_429(db, 1)


def test_quarantine_reserve_enforced_in_qualification_and_ordinary(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    monkeypatch.setattr(pt, "_http_post", lambda *_: (429, None, None))
    with pytest.raises(pt.PaidError):
        client(db, phase="qualification").post_chat(BODY)
    pt.reconcile_429(db, 1, api_key=KEY)
    clock[0] += 61
    pt.reconcile_429(db, 1, api_key=KEY)
    with sqlite3.connect(db) as con:
        con.execute("UPDATE paid_requests SET reserved_pico=? WHERE id=1", (pt.QUAL,))
    with pytest.raises(pt.PaidError, match="allowance"):
        client(db, episode="new", phase="qualification").post_chat(BODY)
    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE paid_requests SET reserved_pico=? WHERE id=1", (pt.ORDINARY,)
        )
    with pytest.raises(pt.PaidError, match="allowance"):
        client(db, episode="new", phase="ordinary").post_chat(BODY)


def test_identified_or_reported_cost_429_requires_specific_financial_evidence(
    timed_ledger, monkeypatch
):
    db, _ = timed_ledger
    monkeypatch.setattr(
        pt,
        "_http_post",
        lambda *_: (
            429,
            {"error": {"code": 429}, "usage": {"cost": 0.001}},
            {"generation_id": "gen-linked"},
        ),
    )
    with pytest.raises(pt.PaidError):
        client(db).post_chat(BODY)
    with pytest.raises(pt.PaidError, match="Only a recorded"):
        pt.reconcile_429(db, 1, api_key=KEY)
    assert pt.totals(db)["incurred_usd"] == 0.001 and not pt.retryable_429(db, 1)


def test_responses_provider_from_selected_route_ignores_alternatives(
    ledger, monkeypatch
):
    metadata = {
        "endpoints": {
            "available": [
                {"provider": "unselected", "selected": False},
                {"provider": "DeepInfra", "selected": True},
            ]
        }
    }
    body = {
        "id": "gen-route-metadata",
        "model": ACTOR,
        "object": "response",
        "output": [],
        "usage": {"input_tokens": 3985, "output_tokens": 208, "cost": 0.00052812},
        "openrouter_metadata": metadata,
    }
    monkeypatch.setattr(pt, "_http_post", lambda *_: (200, body, None))
    answer = client(ledger).post_responses(OTHER)
    assert answer["generation_id"] == body["id"] and answer["provider"] == "DeepInfra"
    assert pt.totals(ledger)["uncertain"] == 0


def test_reconciliation_marker_requires_exact_audit_and_is_idempotent(
    ledger, monkeypatch
):
    body = {
        "id": "gen-received",
        "model": ACTOR,
        "usage": {"input_tokens": 124, "output_tokens": 9, "cost": 0.0001},
    }
    monkeypatch.setattr(pt, "_http_post", lambda *_: (200, body, None))
    monkeypatch.setattr(
        pt,
        "_generation",
        lambda *_: (_ for _ in ()).throw(pt.PaidError("Not published yet")),
    )
    with pytest.raises(pt.PaidError, match="reconciliation"):
        client(ledger).post_responses(OTHER)
    assert (
        pt.reconcile_received(ledger, api_key=KEY, request_id=99)["blocking_uncertain"]
        == 1
    )
    monkeypatch.setattr(
        pt, "_http_post", lambda *_: pytest.fail("No paid replay during reconciliation")
    )
    monkeypatch.setattr(
        pt,
        "_generation",
        lambda _, gen: {
            "id": gen,
            "model": ACTOR,
            "provider_name": "DeepInfra",
            "total_cost": 0.0001,
            "native_tokens_prompt": 124,
            "native_tokens_completion": 9,
        },
    )
    pt.reconcile_received(ledger, api_key=KEY, request_id=1)
    pt.reconcile_received(ledger, api_key=KEY, request_id=1)
    with sqlite3.connect(ledger) as c:
        rows = c.execute(
            "SELECT a.details_json,p.generation_id,p.payload_sha256 FROM paid_audits a JOIN paid_requests p ON p.id=a.request_id WHERE a.event='reconciled_received'"
        ).fetchall()
    assert len(rows) == 1
    marker, gen, digest = rows[0]
    assert json.loads(marker) == {"generation_id": gen, "payload_sha256": digest}
    assert client(ledger).post_responses(OTHER)["generation_id"] == gen


def test_generation_cost_conflict_never_issues_reconciled_marker(ledger, monkeypatch):
    body = {
        "id": "gen-disagree",
        "model": ACTOR,
        "usage": {"input_tokens": 23, "output_tokens": 7, "cost": 0.0001},
    }
    monkeypatch.setattr(pt, "_http_post", lambda *_: (200, body, None))
    monkeypatch.setattr(
        pt,
        "_generation",
        lambda _, gen: {
            "id": gen,
            "model": ACTOR,
            "provider_name": "DeepInfra",
            "total_cost": 0.0002,
            "native_tokens_prompt": 23,
            "native_tokens_completion": 7,
        },
    )
    with pytest.raises(pt.PaidError, match="violated"):
        client(ledger).post_responses(OTHER)
    assert pt.totals(ledger)["status_counts"] == {"audit_hold": 1}
    with sqlite3.connect(ledger) as c:
        assert (
            c.execute(
                "SELECT count(*) FROM paid_audits WHERE event='reconciled_received'"
            ).fetchone()[0]
            == 0
        )


def limited_upstream(monkeypatch, db, **wire_overrides):
    """Simulate a structured provider rate-limit response with its own generation reference."""
    error = {
        "code": 429,
        "message": "Too many requests",
        "metadata": {
            "provider_name": "DeepInfra",
            "limit_source": "upstream_provider_shared_pool",
        },
    }
    body = {"id": "gen-rate-reference", "error": error}
    wire = pt._wire_evidence({}, json.dumps(body).encode(), body, 429)
    wire.update(wire_overrides)
    monkeypatch.setattr(pt, "_http_post", lambda *_: (429, body, wire))
    with pytest.raises(pt.PaidError, match="Ambiguous"):
        client(db).post_chat(BODY)
    monkeypatch.setattr(
        pt, "_http_post", lambda *_: pytest.fail("Reconciliation must never generate")
    )


def test_identified_404_reserves_full_context_while_account_has_other_activity(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    limited_upstream(monkeypatch, db)
    generation_gets = []

    def missing(_, gen):
        assert gen == "gen-rate-reference"
        generation_gets.append(gen)
        return {"http_status": 404}

    monkeypatch.setattr(pt, "_exact_generation_status", missing)
    monkeypatch.setattr(
        pt,
        "read_key_status",
        lambda _: {"usage": 44.06003410646, "limit_remaining": 60.0},
    )
    monkeypatch.setattr(
        pt, "read_credit_status", lambda _: {"available": True, "remaining": 170.1234}
    )
    monkeypatch.setattr(
        pt.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay)
    )
    result = pt.reconcile_pending_429(db, api_key=KEY)
    assert result["status"] == "quarantined_429" and len(generation_gets) == 2
    assert pt.retryable_429(db, 1)
    with sqlite3.connect(db) as con:
        r = con.execute(
            "SELECT generation_id,cost_pico,reserved_pico FROM paid_requests"
        ).fetchone()
        assert r == (
            "gen-rate-reference",
            None,
            pt._route_ceiling(pt.ROUTES[ACTOR], 600),
        )
        evidence = json.loads(
            con.execute(
                "SELECT details_json FROM paid_audits WHERE event='quarantined_429'"
            ).fetchone()[0]
        )
        assert (
            evidence["key_residual_pico"] == 6460
            and evidence["account_residual_pico"] > 0
        )
        assert (
            evidence["generation_identified"]
            and len(
                list(
                    con.execute(
                        "SELECT id FROM paid_audits WHERE event='429_generation_get'"
                    )
                )
            )
            == 2
        )
    assert pt.reconcile_pending_429(db, api_key=KEY)["status"] == "no_blocking_request"


@pytest.mark.parametrize(
    ("amount", "status", "retryable"),
    [(0, "rejected", True), (0.0001, "rejected", False), (1, "audit_hold", False)],
)
def test_exact_429_zero_charge_and_anomaly_are_distinct(
    timed_ledger, monkeypatch, amount, status, retryable
):
    db, _ = timed_ledger
    limited_upstream(monkeypatch, db)
    monkeypatch.setattr(
        pt,
        "_exact_generation_status",
        lambda _, gen: {
            "http_status": 200,
            "generation_id": gen,
            "provider_name": "DeepInfra",
            "model": ACTOR,
            "native_tokens_prompt": 0,
            "native_tokens_completion": 0,
            "total_cost": amount,
        },
    )
    outcome = pt.reconcile_pending_429(db, api_key=KEY)
    assert outcome["status"] == status and pt.totals(db)["incurred_usd"] == amount
    assert pt.retryable_429(db, 1) is retryable
    assert pt.totals(db)["blocking_uncertain"] == int(status == "audit_hold")


def test_unknown_without_id_or_failed_metadata_get_stays_blocked(
    timed_ledger, monkeypatch
):
    db, _ = timed_ledger
    limited_upstream(monkeypatch, db)
    monkeypatch.setattr(pt, "_exact_generation_status", lambda *_: {"http_status": 503})
    assert (
        pt.reconcile_pending_429(db, api_key=KEY)["status"] == "generation_unavailable"
    )
    with sqlite3.connect(db) as con:
        con.execute("UPDATE paid_requests SET generation_id=NULL WHERE id=1")
    assert (
        pt.reconcile_pending_429(db, api_key=KEY)["status"]
        == "ineligible_blocking_request"
    )
    assert pt.totals(db)["blocking_uncertain"] == 1


def test_awaiting_neighbor_is_not_a_physical_send_and_pins_payload(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    limited_upstream(monkeypatch, db)
    clock[0] += 61
    with pytest.raises(pt.AwaitingOtherBilling):
        client(db, episode="neighbor").post_chat(BODY)
    with pytest.raises(pt.AwaitingOtherBilling):
        client(db, episode="neighbor").post_chat(BODY)
    with sqlite3.connect(db) as con:
        rows = con.execute(
            "SELECT request_id,details_json FROM paid_audits WHERE event='scope_no_send'"
        ).fetchall()
        assert len(rows) == 1 and rows[0][0] is None
        e = json.loads(rows[0][1])
        assert (
            e["blocking_request_ids"] == [1]
            and e["episode_id"] == "neighbor"
            and e["ordinal"] == 1
        )
        assert len(e["payload_sha256"]) == 64 and e["phase"] == "ordinary"
    monkeypatch.setattr(
        pt,
        "_exact_generation_status",
        lambda _, gen: {"http_status": 200, "generation_id": gen, "total_cost": 0},
    )
    pt.reconcile_pending_429(db, api_key=KEY)
    with pytest.raises(pt.PaidError, match="Mutation"):
        client(db, episode="neighbor").post_chat(
            {**BODY, "messages": [{"role": "user", "content": "different"}]}
        )
    assert len(status(db)) == 1
    monkeypatch.setattr(pt, "_http_post", lambda *_: reply())
    client(db, episode="neighbor").post_chat(BODY)
    assert len(status(db)) == 2


def test_zero_cost_with_observed_completion_does_not_repeat(timed_ledger, monkeypatch):
    db, _ = timed_ledger
    limited_upstream(monkeypatch, db)
    monkeypatch.setattr(
        pt,
        "_exact_generation_status",
        lambda _, gen: {
            "http_status": 200,
            "generation_id": gen,
            "provider_name": "DeepInfra",
            "model": ACTOR,
            "total_cost": 0,
            "native_tokens_completion": 1,
            "completed_generation": True,
        },
    )
    result = pt.reconcile_pending_429(db, api_key=KEY)
    assert result[
        "error_code"
    ] == "http_429_generation_observed" and not pt.retryable_429(db, 1)


def test_stable_dispatches_authorize_only_fully_reserved_404_despite_rounding(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    limited_upstream(monkeypatch, db)
    monkeypatch.setattr(pt, "_exact_generation_status", lambda *_: {"http_status": 404})
    monkeypatch.setattr(
        pt,
        "read_key_status",
        lambda _: {"usage": 44.060034079548, "limit_remaining": 60.0},
    )
    first = pt.reconcile_pending_429(db, api_key=KEY, wait=False)
    assert (
        first["status"] == "awaiting_second_snapshot"
        and first["snapshot"]["key_delta_pico"] == -20452
    )
    clock[0] += 61
    monkeypatch.setattr(
        pt, "read_key_status", lambda _: {"usage": 44.0900341, "limit_remaining": 59.97}
    )
    result = pt.reconcile_pending_429(db, api_key=KEY, wait=False)
    assert result["status"] == "quarantined_429"
    with sqlite3.connect(db) as con:
        proof = json.loads(
            con.execute(
                "select details_json from paid_audits where event='quarantined_429'"
            ).fetchone()[0]
        )
        assert proof["key_increased_over_1e-8_usd_with_unchanged_dispatches"] is True
        assert proof["key_change_between_snapshots_pico"] == 30000020452
        assert con.execute("select cost_pico from paid_requests").fetchone()[0] is None
    assert (
        pt.totals(db)["reserved_usd"]
        == pt._route_ceiling(pt.ROUTES[ACTOR], 600) / pt.SCALE
    )


def test_key_or_wallet_shortage_keeps_429_blocking(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    limited_upstream(monkeypatch, db)
    monkeypatch.setattr(pt, "_exact_generation_status", lambda *_: {"http_status": 404})
    monkeypatch.setattr(
        pt,
        "read_key_status",
        lambda _: {"usage": 44.060034079548, "limit_remaining": 0.001},
    )
    pt.reconcile_pending_429(db, api_key=KEY, wait=False)
    clock[0] += 61
    assert (
        pt.reconcile_pending_429(db, api_key=KEY, wait=False)["status"]
        == "insufficient_headroom"
    )
    assert (
        pt.totals(db)["blocking_uncertain"] == 1
        and pt.totals(db)["reserved_usd"]
        == pt._route_ceiling(pt.ROUTES[ACTOR], 600) / pt.SCALE
    )
    assert not pt.retryable_429(db, 1)


def test_changed_dispatch_set_requires_two_new_snapshots(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    limited_upstream(monkeypatch, db)
    monkeypatch.setattr(pt, "_exact_generation_status", lambda *_: {"http_status": 404})
    pt.reconcile_pending_429(db, api_key=KEY, wait=False)
    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE paid_requests SET payload_sha256='changed-for-test' WHERE id=1"
        )
    clock[0] += 61
    assert (
        pt.reconcile_pending_429(db, api_key=KEY, wait=False)["status"]
        == "awaiting_second_snapshot"
    )
    assert pt.totals(db)["blocking_uncertain"] == 1 and not pt.retryable_429(db, 1)


def repeated_provider_fixture(db, clock, monkeypatch):
    sends = []
    queries = []

    def error(_, endpoint, raw):
        assert endpoint == "chat/completions"
        num = len(sends) + 1
        gen = f"gen-separate-physical-{num}"
        sends.append(raw)
        body = {
            "id": gen,
            "error": {
                "code": 429,
                "metadata": {
                    "provider_name": "DeepInfra",
                    "limit_source": "upstream_provider_shared_pool",
                },
            },
        }
        headers = (
            {"x-ratelimit-reset": str(round((clock[0] + 4200) * 1000))}
            if num == 3
            else {}
        )
        return (
            429,
            body,
            pt._wire_evidence(headers, json.dumps(body).encode(), body, 429),
        )

    def lookup(_, gen):
        queries.append((gen, clock[0]))
        return {"http_status": 404}

    monkeypatch.setattr(pt, "_http_post", error)
    monkeypatch.setattr(pt, "_exact_generation_status", lookup)
    monkeypatch.setattr(
        pt.time, "sleep", lambda wait: clock.__setitem__(0, clock[0] + wait)
    )
    return sends, queries


def one_quarantine(db, clock, attempt):
    with pytest.raises(pt.PaidError, match="Ambiguous"):
        (client(db) if attempt == 1 else authorize_retry(db)).post_chat(BODY)
    first = pt.reconcile_pending_429(db, api_key=KEY, wait=False)
    if first["status"] == "awaiting_provider_deadline":
        clock[0] = first["not_before_utc"]
        first = pt.reconcile_pending_429(db, api_key=KEY, wait=False)
    assert first["status"] == "awaiting_second_snapshot"
    clock[0] += 61
    result = pt.reconcile_pending_429(db, api_key=KEY, wait=False)
    assert result["status"] == "quarantined_429"
    return result["request_id"]


def test_four_identified_failures_independent_money_provenance_clock_and_terminal_hold(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    sends, queries = repeated_provider_fixture(db, clock, monkeypatch)
    full = pt._route_ceiling(pt.ROUTES[ACTOR], 600)
    starts = []
    for attempt in range(1, 5):
        starts.append(clock[0])
        rid = one_quarantine(db, clock, attempt)
        assert pt.totals(db)["reserved_usd"] == attempt * full / pt.SCALE
        assert pt.totals(db)["incurred_usd"] == 0
        assert sum(q[0] == f"gen-separate-physical-{attempt}" for q in queries) == 2
        if attempt == 4:
            assert (
                not pt.retryable_429(db, rid)
                and pt.retry_not_before_utc(db, rid) is None
            )
            break
        assert pt.retryable_429(db, rid) and not pt.retryable_429(db, rid - 1)
        deadline = pt.retry_not_before_utc(db, rid)
        if attempt >= 2:
            minimum = 900 if attempt == 2 else 4200
            assert starts[-1] + minimum < deadline <= starts[-1] + minimum + 5.001
            raw, n_in, n_out, reserve = pt._prepared(
                BODY, ACTOR, pt.ROUTES[ACTOR], "chat/completions", 600
            )
            if clock[0] < deadline:
                with pytest.raises(pt.ProviderCooldown) as deferred:
                    authorize_retry(db)._begin(
                        "chat/completions", raw, n_in, n_out, reserve, 1
                    )
                assert deferred.value.not_before_utc == deadline
        clock[0] = max(clock[0], deadline)
    assert len(set(sends)) == 1 and len(sends) == 4
    assert [r[0] for r in status(db)] == [1, -1, -1_000_001, -2_000_001]
    assert all(r[1:] == ("quarantined_429", full, None) for r in status(db))
    assert pt.totals(db)["decisions_held_after_four_rate_limits"] == 1
    with pytest.raises(pt.PaidError, match="terminal"):
        authorize_retry(db).post_chat(BODY)
    assert len(sends) == 4


def test_third_success_replays_and_keeps_other_logical_decisions_independent(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    sends, _ = repeated_provider_fixture(db, clock, monkeypatch)
    one_quarantine(db, clock, 1)
    rid = one_quarantine(db, clock, 2)
    clock[0] = pt.retry_not_before_utc(db, rid)

    def success(*args):
        sends.append(args[-1])
        return reply("gen-success-" + str(len(sends)))

    monkeypatch.setattr(pt, "_http_post", success)
    actor = authorize_retry(db)
    answer = actor.post_chat(BODY)
    assert client(db).post_chat(BODY) == answer
    actor.post_chat(BODY)
    assert [r[0] for r in status(db)] == [1, -1, -1_000_001, 2]
    assert len(sends) == 4
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM paid_requests ORDER BY id").fetchall()
        assert {k: r["id"] for k, r in pt.effective_rows(rows).items()} == {1: 3, 2: 4}
        con.execute(
            "UPDATE paid_audits SET details_json=json_set(details_json,'$.attempt', 99) WHERE request_id=3 AND event='retry_429'"
        )
    with pytest.raises(pt.PaidError, match="source"):
        client(db).post_chat(BODY)
    assert len(sends) == 4


def test_two_physical_negatives_require_two_specific_spaced_negative_lookups(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    sends, _ = repeated_provider_fixture(db, clock, monkeypatch)
    one_quarantine(db, clock, 1)
    rid = one_quarantine(db, clock, 2)
    assert pt.retryable_429(db, rid)
    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE paid_audits SET created_utc=? WHERE request_id=? AND event='429_generation_get'",
            (clock[0], rid),
        )
    assert not pt.retryable_429(db, rid)
    with pytest.raises(pt.PaidError, match="terminal"):
        authorize_retry(db).post_chat(BODY)
    assert len(sends) == 2


def test_repeated_429_requires_current_wallet_headroom_and_no_output(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    sends, _ = repeated_provider_fixture(db, clock, monkeypatch)
    one_quarantine(db, clock, 1)
    rid = one_quarantine(db, clock, 2)
    clock[0] = pt.retry_not_before_utc(db, rid)
    monkeypatch.setattr(
        pt, "read_credit_status", lambda _: {"available": True, "remaining": 0.001}
    )
    with pytest.raises(pt.PaidError, match="current account"):
        authorize_retry(db).post_chat(BODY)
    assert len(sends) == 2 and len(status(db)) == 2
    body = {"id": "gen-rate", "usage": {"output_tokens": 5}, "error": {"code": 429}}
    assert pt._wire_evidence({}, b"", body, 429)["has_output"]


def test_additional_physical_attempts_are_one_scientific_decision():
    from testing.bench.variant_a_report import costs

    base = {
        "phase": "ordinary",
        "actor_id": ACTOR,
        "harness_id": "native",
        "condition": "silent",
        "episode_id": "case",
        "turn": 1,
        "status": "quarantined_429",
        "reserved_pico": 200,
        "cost_pico": None,
        "input_tokens": None,
        "output_tokens": None,
    }
    value = costs([{**base, "ordinal": p} for p in (1, -1, -1000001, -2000001, 2)])
    assert (
        value["dispatched_requests"],
        value["unique_billing_decisions"],
        value["retry_send_reservations"],
    ) == (5, 2, 3)


def test_ordinary_reserve_uses_persisted_ceiling_without_account_polls(
    ledger, monkeypatch
):
    def no_account(*_):
        pytest.fail("A normal dispatch cannot add two account GETs per POST")

    monkeypatch.setattr(pt, "read_key_status", no_account)
    monkeypatch.setattr(pt, "read_credit_status", no_account)
    monkeypatch.setattr(pt, "_http_post", lambda *_: reply())
    assert client(ledger).post_chat(BODY)["generation_id"] == "gen-test-01"


def test_conflicting_second_generation_id_remains_fully_held(timed_ledger, monkeypatch):
    db, clock = timed_ledger
    repeated_provider_fixture(db, clock, monkeypatch)
    one_quarantine(db, clock, 1)
    previous = "gen-separate-physical-1"
    error = {
        "code": 429,
        "metadata": {
            "provider_name": "DeepInfra",
            "limit_source": "upstream_provider_shared_pool",
        },
    }
    body = {"id": previous, "error": error}
    monkeypatch.setattr(
        pt, "_http_post", lambda *_: (429, body, pt._wire_evidence({}, b"", body, 429))
    )
    with pytest.raises(pt.PaidError, match="Ambiguous"):
        authorize_retry(db).post_chat(BODY)
    with sqlite3.connect(db) as con:
        row = con.execute(
            "SELECT status,error_code,generation_id,reserved_pico FROM paid_requests WHERE id=2"
        ).fetchone()
        assert row == (
            "unknown",
            "conflicting_rate_limit_generation",
            None,
            pt._route_ceiling(pt.ROUTES[ACTOR], 600),
        )
    assert (
        pt.reconcile_pending_429(db, api_key=KEY)["status"]
        == "ineligible_blocking_request"
    )
    assert not pt.retryable_429(db, 2) and pt.totals(db)["blocking_uncertain"] == 1


def test_partial_without_id_never_uses_legacy_aggregate_release(
    timed_ledger, monkeypatch
):
    db, _ = timed_ledger
    body = {"output": [{"type": "message"}], "error": {"code": 429}}
    monkeypatch.setattr(
        pt, "_http_post", lambda *_: (429, body, pt._wire_evidence({}, b"", body, 429))
    )
    with pytest.raises(pt.PaidError, match="Ambiguous"):
        client(db).post_chat(BODY)
    with pytest.raises(pt.PaidError, match="output"):
        pt.reconcile_429(db, 1, api_key=KEY)
    assert not pt.retryable_429(db, 1) and pt.totals(db)["blocking_uncertain"] == 1


def test_old_rate_refusal_adjusts_cash_only_with_exact_evidence(monkeypatch):
    """Keep stale, ambiguous or unmatched charges fully provisioned."""
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE paid_requests(id, status, error_code, generation_id, reserved_pico,
            created_utc, cost_pico, response_json, usage_json);
        CREATE TABLE paid_audits(id INTEGER PRIMARY KEY, request_id, event, details_json, created_utc);
    """)
    monkeypatch.setattr(pt, "study_offsets", lambda _: (1, 0))
    db.execute(
        "INSERT INTO paid_requests VALUES(1,'quarantined_429','unexpected_http_429','gen-a',300000000000,0,NULL,NULL,NULL)"
    )
    wire = {
        "http_status": 429,
        "error_code": 429,
        "has_output": False,
        "limit_source": "upstream_provider_shared_pool",
        "generation_id": "gen-a",
    }
    pt._audit(db, 1, "unknown", {"wire": wire})
    for at in (1, 62):
        db.execute(
            "INSERT INTO paid_audits VALUES(NULL,1,'429_generation_get',?,?)",
            (json.dumps({"http_status": 404, "generation_id": "gen-a"}), at),
        )
    assert pt.historical_wallet_offset(db, 0) == 150000000000
    assert pt.historical_wallet_offset(db, 2000000) == 0
    db.execute("UPDATE paid_requests SET id=22931")
    db.execute("UPDATE paid_audits SET request_id=22931")
    assert pt.historical_wallet_offset(db, 0) == 0
    db.execute(
        "INSERT INTO paid_audits VALUES(NULL,22931,'serial_cash_generation_get',?,?)",
        (json.dumps({"http_status": 404, "generation_id": "gen-a"}), 22000),
    )
    assert pt.historical_wallet_offset(db, 0) == 150000000000
    db.execute("UPDATE paid_requests SET id=1")
    db.execute("UPDATE paid_audits SET request_id=1")
    db.execute(
        "UPDATE paid_audits SET details_json=? WHERE event='unknown'",
        (json.dumps({"wire": {**wire, "has_output": True}}),),
    )
    assert pt.historical_wallet_offset(db, 0) == 0
    assert (
        db.execute("SELECT reserved_pico FROM paid_requests").fetchone()[0]
        == 300000000000
    )
    db.close()


def test_serial_key_lag_must_match_a_recent_settled_suffix():
    """Reserve every delayed debit and reject gaps or old charges."""
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE paid_requests(id,status,cost_pico,ended_utc)")
    for rid, cost in [(71143, 80000000), (71144, 20000000)]:
        db.execute(
            "INSERT INTO paid_requests VALUES(?, 'settled', ?, ?)",
            (rid, cost, time.time()),
        )
    assert pt.recent_unposted(db, 100000000, 100000000) == 0
    assert pt.recent_unposted(db, 100000000, 80000000) == 20000000
    assert pt.recent_unposted(db, 100000000, 0) == 100000000
    assert pt.recent_unposted(db, 100000000, 20000000) is None
    assert pt.recent_unposted(db, 100000000, 120000000) is None
    db.execute("UPDATE paid_requests SET ended_utc=0")
    assert pt.recent_unposted(db, 100000000, 0) is None
    db.close()
