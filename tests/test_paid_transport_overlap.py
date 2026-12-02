"""Simulate ordinary 429, sibling and controller with no external transport or real waiting."""

import sqlite3

import pytest
import test_paid_transport as t

from tcin_harness import paid_transport as p

ledger = t.ledger
timed_ledger = t.timed_ledger


@pytest.mark.parametrize(
    "guidance,expected_gate",
    [
        ({}, 0),
        ({"retry-after": "70"}, 70),
        ({"x-ratelimit-reset": "relative"}, 90),
        ({"retry-after": "not-a-date"}, 60),
    ],
)
def test_two_checks_and_scoped_lock_without_early_post(
    timed_ledger, monkeypatch, guidance, expected_gate
):
    db, clock = timed_ledger
    start = clock[0]
    if guidance.get("x-ratelimit-reset") == "relative":
        guidance = {"x-ratelimit-reset": str(round((start + 90) * 1000))}
    budget = p._route_ceiling(p.ROUTES[t.ACTOR], 600)

    def sleep(sec):
        # The financial mutex and the SQLite write lock are released at every wait.
        import fcntl

        with open(str(db) + ".lock", "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with sqlite3.connect(db, timeout=0) as cx:
                cx.execute("BEGIN IMMEDIATE")
        clock[0] += sec

    monkeypatch.setattr(p.time, "sleep", sleep)
    tx = []

    def post(*args):
        tx.append(clock[0])
        if len(tx) > 1:
            return t.reply("gen-ok")
        err = {
            "error": {
                "code": 429,
                "metadata": {
                    "provider_name": "DeepInfra",
                    "limit_source": "upstream_provider_shared_pool",
                },
            },
            "id": "gen-exact-rate",
        }
        return 429, err, p._wire_evidence(guidance, b"", err, 429)

    monkeypatch.setattr(p, "_http_post", post)
    probe = []

    def get(kind, out):
        def read(*args):
            probe.append((kind, clock[0]))
            return out

        return read

    with pytest.raises(p.PaidError, match="Ambiguous"):
        t.client(db).post_chat(t.BODY)
    assert (
        p.totals(db)["blocking_uncertain"] == 1
        and p.totals(db)["reserved_usd"] == budget / p.SCALE
    )
    monkeypatch.setattr(
        p, "_exact_generation_status", get("exact", {"http_status": 404})
    )
    monkeypatch.setattr(p, "_activity_status", get("activity", {"status": 403}))
    monkeypatch.setattr(
        p, "read_key_status", get("key", {"usage": 44.0600341, "limit_remaining": 65})
    )
    monkeypatch.setattr(
        p, "read_credit_status", get("credit", {"available": True, "remaining": 188.1})
    )
    early_body = (
        p.reconcile_pending_429(db, api_key=t.KEY, wait=False) if guidance else None
    )
    if guidance:
        assert early_body["status"] == "awaiting_provider_deadline" and not probe
    with pytest.raises(p.AwaitingOtherBilling):
        t.client(db, episode="neighbor").post_chat(t.BODY)
    neighbor = clock[0] - start
    assert neighbor == pytest.approx(expected_gate, abs=0.002)
    assert tx == [start]
    reconciled = p.reconcile_pending_429(db, api_key=t.KEY)
    assert (
        reconciled["status"] == "quarantined_429"
        and p.totals(db)["reserved_usd"] == budget / p.SCALE
    )
    exact = [at for kind, at in probe if kind == "exact"]
    assert len(exact) == 2 and exact[1] - exact[0] >= 60
    assert min(at for _, at in probe) >= start + expected_gate - 0.002
    x = t.client(db, episode="neighbor").post_chat(t.BODY)
    assert (
        x["generation_id"] == "gen-ok"
        and len(tx) == 2
        and tx[1] >= start + max(60, expected_gate) - 0.002
    )
    assert tx[1] >= exact[-1]
    assert p.retryable_429(db, 1)


def test_unrecognized_rate_source_keeps_the_old_order_and_all_reserves(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    start = clock[0]
    monkeypatch.setattr(p.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    e = {
        "id": "gen-alt",
        "error": {
            "code": 429,
            "metadata": {
                "provider_name": "DeepInfra",
                "limit_source": "openrouter_key_limit",
            },
        },
    }
    monkeypatch.setattr(
        p, "_http_post", lambda *_: (429, e, p._wire_evidence({}, b"", e, 429))
    )
    with pytest.raises(p.PaidError):
        t.client(db).post_chat(t.BODY)
    monkeypatch.setattr(
        p, "_exact_generation_status", lambda *_: pytest.fail("No unverified exact GET")
    )
    with pytest.raises(p.AwaitingOtherBilling):
        t.client(db, episode="other").post_chat(t.BODY)
    assert clock[0] - start == 60
    with pytest.raises(p.PaidError, match="evidence"):
        p.reconcile_pending_429(db, api_key=t.KEY)
    assert p.totals(db)["blocking_uncertain"] == 1


def test_forwarded_provider_hints_never_shorten_either_deadline(monkeypatch):
    stamp = 1900000000
    monkeypatch.setattr(p.time, "time", lambda: stamp)
    body = {
        "error": {
            "code": 429,
            "metadata": {
                "headers": {
                    "X-RateLimit-Reset": str((stamp + 192) * 1000),
                    "Retry-After": "120",
                    "OTHER": "sensitive-ignore",
                }
            },
        }
    }
    w = p._wire_evidence(
        {"retry-after": "70", "x-ratelimit-reset": str((stamp + 80) * 1000)},
        b"",
        body,
        429,
    )
    assert (
        w["explicit_wait_header_present"] is True
        and w["rate_limit_reset_utc"] == stamp + 192
        and w["retry_after_seconds"] == 120
    )
    assert "sensitive-ignore" not in str(w)


def test_legacy_wire_without_header_observation_keeps_previous_no_send_time(
    timed_ledger, monkeypatch
):
    db, clock = timed_ledger
    start = clock[0]
    monkeypatch.setattr(p.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    e = {
        "id": "gen-historical",
        "error": {
            "code": 429,
            "metadata": {
                "provider_name": "DeepInfra",
                "limit_source": "upstream_provider_shared_pool",
            },
        },
    }
    wire = p._wire_evidence({}, b"", e, 429)
    del wire["explicit_wait_header_present"]
    monkeypatch.setattr(p, "_http_post", lambda *_: (429, e, wire))
    with pytest.raises(p.PaidError, match="Ambiguous"):
        t.client(db).post_chat(t.BODY)
    with pytest.raises(p.AwaitingOtherBilling):
        t.client(db, episode="neighbor").post_chat(t.BODY)
    assert clock[0] - start == 60
    assert len(t.status(db)) == 1 and p.totals(db)["blocking_uncertain"] == 1
