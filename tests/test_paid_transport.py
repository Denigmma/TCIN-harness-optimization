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
