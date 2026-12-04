"""Exercise the ordinary dispatch window against an offline provider and real SQLite."""

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import test_paid_transport as t

from tcin_harness import paid_transport as p

ledger = t.ledger


def test_thirty_concurrent_then_refill_and_replay(ledger, monkeypatch):
    """Force 30 concurrent sends, retain a slow one and refill without a batch barrier."""
    full = threading.Barrier(30, timeout=15)
    refilled = threading.Event()
    lock = threading.Lock()
    calls = []

    def send(*_):
        with lock:
            i = len(calls)
            calls.append(i)
        if i < 30:
            full.wait()
        if i == 0:
            assert refilled.wait(15)
        if i == 30:
            refilled.set()
        return t.reply(f"gen-test-{i}")

    monkeypatch.setattr(p, "_http_post", send)

    def run(i):
        return t.client(ledger, f"case-{i}").post_chat(t.BODY)["generation_id"]

    with p.parallel_dispatch(ledger, 30), ThreadPoolExecutor(35) as ex:
        first = list(ex.map(run, range(65)))
        assert list(ex.map(run, range(65))) == first
    assert len(set(first)) == len(calls) == 65
    with sqlite3.connect(ledger) as con:
        assert con.execute("pragma integrity_check").fetchone() == ("ok",)
        records = [
            json.loads(r[0])
            for r in con.execute(
                "select details_json from paid_audits where event='reserve'"
            )
        ]
    assert max(r["parallel"]["other_open"] for r in records) == 29
    assert all(
        r["parallel"]["exposure_before_pico"] + r["reserved_pico"] <= p.ORDINARY
        for r in records
    )
    assert p.totals(ledger)["incurred_usd"] == 0.00065


def test_racing_same_decision_buys_once(ledger, monkeypatch):
    """A duplicate entry reuses the first answer and a changed body fails."""
    calls = []

    def send(*_):
        calls.append(1)
        return t.reply()

    monkeypatch.setattr(p, "_http_post", send)
    with p.parallel_dispatch(ledger, 30), ThreadPoolExecutor(12) as pool:
        results = list(
            pool.map(lambda _: t.client(ledger).post_chat(t.BODY), range(24))
        )
        assert all(row == results[0] for row in results)
        with pytest.raises(p.PaidError, match="Mutation"):
            t.client(ledger).post_chat(
                {**t.BODY, "messages": [{"role": "user", "content": "different"}]}
            )
    assert len(calls) == 1


def test_capacity_waits_and_releases_only_after_settlement(ledger, monkeypatch):
    """The second request must wait for a real bill when only one envelope fits."""
    cap = p._route_ceiling(p.ROUTES[t.ACTOR], 600)
    monkeypatch.setattr(p, "ORDINARY", cap + p._money(0.00001))
    started = threading.Event()
    finish = threading.Event()
    calls = []

    def send(*_):
        i = len(calls)
        calls.append(i)
        if not i:
            started.set()
            assert finish.wait(10)
        return t.reply(f"gen-wait-{i}")

    monkeypatch.setattr(p, "_http_post", send)
    with p.parallel_dispatch(ledger, 30), ThreadPoolExecutor(2) as pool:
        a = pool.submit(t.client(ledger).post_chat, t.BODY)
        assert started.wait(5)
        b = pool.submit(t.client(ledger, "two").post_chat, t.BODY)
        try:
            with pytest.raises(TimeoutError):
                b.result(timeout=0.1)
            assert len(t.status(ledger)) == 1
        finally:
            finish.set()
        a.result()
        b.result()
        with pytest.raises(p.PaidError, match="Insufficient"):
            t.client(ledger, "three").post_chat(t.BODY)
    assert len(calls) == 2


def test_interruption_blocks_new_sends_but_keeps_sibling(ledger, monkeypatch):
    """Drain other already funded requests and retain an ambiguous charge across restart."""
    both = threading.Barrier(2, timeout=5)
    failed = threading.Event()
    calls = []

    def send(*_):
        i = len(calls)
        calls.append(i)
        both.wait()
        if i == 0:
            raise TimeoutError
        assert failed.wait(10)
        return t.reply()

    monkeypatch.setattr(p, "_http_post", send)

    def run(i):
        try:
            t.client(ledger, f"case-{i}").post_chat(t.BODY)
        except p.PaidError:
            failed.set()
            raise

    with p.parallel_dispatch(ledger, 2), ThreadPoolExecutor(2) as pool:
        fs = [pool.submit(run, i) for i in range(2)]
        assert sum(isinstance(f.exception(), p.PaidError) for f in fs) == 1
    with p.parallel_dispatch(ledger, 30), pytest.raises(p.AwaitingOtherBilling):
        t.client(ledger, "new").post_chat(t.BODY)
    assert len(calls) == 2
    assert sorted(r[1] for r in t.status(ledger)) == ["settled", "unknown"]
    assert (
        p.totals(ledger)["reserved_usd"]
        == p._route_ceiling(p.ROUTES[t.ACTOR], 600) / p.SCALE
    )


def test_stale_in_flight_is_never_adopted(ledger, monkeypatch):
    """Simulate a process loss between the reservation and its response."""
    monkeypatch.setattr(p, "_http_post", lambda *_: t.reply())
    t.client(ledger).post_chat(t.BODY)
    with sqlite3.connect(ledger) as con:
        con.execute("update paid_requests set status='in_flight', response_json=null")
    with p.parallel_dispatch(ledger, 30), pytest.raises(p.AwaitingOtherBilling):
        t.client(ledger, "other").post_chat(t.BODY)
    assert len(t.status(ledger)) == 1


def test_exhausted_responses_keeps_charge_and_replays_once(ledger, monkeypatch):
    """A contradictory zero-token bill cannot erase a genuine length stop."""
    actor = "openai/gpt-6-luna"
    body = {"model": actor, "input": "check the document"}
    reply = {
        "id": "gen-length-stop",
        "object": "response",
        "model": actor,
        "max_output_tokens": 600,
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "reasoning"}],
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost": 0},
        "openrouter_metadata": {
            "endpoints": {
                "available": [
                    {
                        "provider": "OpenAI",
                        "selected": True,
                        "model": p.ROUTES[actor].canonical,
                    }
                ]
            }
        },
    }
    sends = []

    def client():
        return p.PaidClient(
            ledger,
            actor_id=actor,
            episode_id="length",
            phase="ordinary",
            turn=1,
            condition="silence",
            harness_id="codex-cli",
            max_output_tokens=600,
            api_key=t.KEY,
        )

    def post(*_):
        sends.append(1)
        return 200, reply, None

    monkeypatch.setattr(p, "_http_post", post)
    assert client().post_responses(body) == reply
    assert client().post_responses(body) == reply
    assert sends == [1]
    totals = p.totals(ledger)
    assert totals["blocking_uncertain"] == 0 and totals[p.INCOMPLETE] == 1
    assert totals["reserved_usd"] == p._route_ceiling(p.ROUTES[actor], 600) / p.SCALE
    for patch in (
        {"status": "completed"},
        {"output": [{"type": "function_call"}]},
        {"openrouter_metadata": {}},
        {"id": "gen-wrong"},
        {"usage": {}},
    ):
        assert not p._terminal_limit({**reply, **patch}, reply["id"], actor, 600)
    with sqlite3.connect(ledger) as con:
        con.execute("UPDATE paid_requests SET reserved_pico=0")
    with pytest.raises(p.PaidError, match="evidence"):
        client().post_responses(body)


def test_opaque_continuation_stays_intact_and_fully_priced():
    """Only opaque Luna reasoning may extend the byte envelope."""
    actor = "openai/gpt-6-luna"
    route = p.ROUTES[actor]
    item = {"type": "reasoning", "encrypted_content": "a" * 120000}
    raw, prompt, limit, bound = p._prepared(
        {"input": [item]}, actor, route, "responses", 600
    )
    assert json.loads(raw)["input"] == [item]
    assert prompt == min(route.context_limit, len(raw) * 2 + 8192)
    assert bound == p._wire_bounds(raw, route, limit, opaque=120000)[1]
    for other in (
        [{**item, "type": "message"}],
        [item, {"text": "b" * 100000}],
        [{**item, "encrypted_content": "x" * 1000001}],
    ):
        with pytest.raises(p.PaidError, match="envelope"):
            p._prepared({"input": other}, actor, route, "responses", 600)
    with pytest.raises(p.PaidError, match="envelope"):
        p._prepared({"input": [item]}, t.ACTOR, p.ROUTES[t.ACTOR], "responses", 600)
