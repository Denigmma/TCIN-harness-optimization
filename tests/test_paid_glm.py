"""Exercise the final GLM tariff, replay and interrupted-decision proof offline."""

import json
import sqlite3
import time

import pytest

from tcin_harness import paid_glm as g
from tcin_harness import paid_tariff as tariff
from tcin_harness import paid_transport as pt


def quote():
    """Return a synthetic public catalogue entry at the frozen prices."""
    return {
        "url": g.URL,
        "utc": time.time(),
        "entry": {
            "model_id": g.ACTOR,
            "name": "SiliconFlow | " + g.CANONICAL,
            "tag": g.TARGET,
            "provider_name": "SiliconFlow",
            "quantization": "fp8",
            "status": 0,
            "context_length": 1048576,
            "max_completion_tokens": 262144,
            "supported_parameters": ["max_tokens", "tools", "tool_choice"],
            "supports_tool_choice": {"auto": True},
            "pricing": {
                "prompt": "0.0000001",
                "completion": "0.0000004",
                "input_cache_read": "0.00000003",
                "discount": 0,
            },
        },
    }


@pytest.fixture
def db(monkeypatch):
    """Register an isolated in-memory grant with no network side effects."""
    monkeypatch.setitem(pt.ROUTES, g.ACTOR, g.original())
    monkeypatch.setattr(
        g.httpx, "Client", lambda **kw: pytest.fail("Unexpected network")
    )
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(pt._SCHEMA)
    con.execute(
        "CREATE TABLE paid_request_tariffs(request_id PRIMARY KEY, canonical_sha256,wire_sha256,rate_sha256,input_rate,output_rate)"
    )
    grant = {
        "actor": g.ACTOR,
        "first": g.CASE,
        "source": g.ORIGINAL,
        "target": g.TARGET,
        "after_request": g.CUT,
        "quote_sha256": g.QUOTE,
        "episodes": g.EPISODES,
    }
    con.execute("INSERT INTO paid_metadata VALUES(?,?)", (g.EVENT, pt._json(grant)))
    pt._audit(con, None, g.EVENT, grant)
    yield con
    con.close()


def payload(api="chat/completions"):
    """Build a canonical request through the real serializer."""
    body = (
        {"input": "example"}
        if api == "responses"
        else {"messages": [{"role": "user", "content": "example"}]}
    )
    return pt._prepared(body, g.ACTOR, g.original(), api, 1536)[0]


@pytest.mark.parametrize("api", ["chat/completions", "responses"])
def test_only_provider_and_price_change(db, api):
    raw = payload(api)
    new, route, basis = tariff.prepare(db, g.ACTOR, raw, episode=g.EPISODES[0])
    before, after = json.loads(raw), json.loads(new)
    provider = after.pop("provider")
    assert provider == {
        "only": [g.TARGET],
        "allow_fallbacks": False,
        "require_parameters": True,
        "max_price": {"prompt": 0.1, "completion": 0.4, "request": 0},
    }
    before.pop("provider")
    assert before == after and route == g.target()
    assert basis == g.basis(g.epoch(db), g.digest(raw), g.digest(new))
    with pytest.raises(pt.PaidError):
        tariff.prepare(db, g.ACTOR, new, episode=g.EPISODES[0])
    with pytest.raises(pt.PaidError):
        tariff.prepare(db, g.ACTOR, raw, episode="outside")
    db.execute("DELETE FROM paid_audits")
    with pytest.raises(pt.PaidError):
        tariff.prepare(db, g.ACTOR, raw, episode=g.EPISODES[0])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", -1),
        ("name", "wrong revision"),
        ("provider_name", "Near AI"),
        ("quantization", "fp4"),
        ("pricing", {"prompt": "0.0000002"}),
        ("service_tier", "flex"),
    ],
)
def test_quote_requires_exact_identity_and_rates(field, value):
    data = quote()
    g.verify_quote(data, time.time())
    with pytest.raises(pt.PaidError):
        g.verify_quote(data, time.time() + 61)
    data["entry"][field] = value
    with pytest.raises(pt.PaidError):
        g.verify_quote(data, time.time())


def prior_refusal(db):
    """Create the exact shape of a fully provisioned and twice verified refusal."""
    raw = payload()
    db.execute(
        """INSERT INTO paid_requests
        (id,episode_id,turn,harness_id,condition,actor_id,phase,ordinal,endpoint,route_tag,
        payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,status,created_utc,generation_id,error_code)
        VALUES(?, ?,1,'claude-agent-sdk','harrier-0.6b',?,'ordinary',1,'chat/completions',?,
            ?,?,1000,1536,?,'quarantined_429',?,'gen-prior','unexpected_http_429')""",
        (
            g.CUT,
            g.EPISODES[0],
            g.ACTOR,
            g.ORIGINAL,
            g.digest(raw),
            len(raw),
            pt._route_ceiling(g.original(), 1536),
            time.time() - 500,
        ),
    )
    pt._audit(
        db,
        g.CUT,
        "unknown",
        {
            "wire": {
                "limit_source": "upstream_provider_shared_pool",
                "provider_name": "Near AI",
                "http_status": 429,
                "error_code": 429,
                "generation_id": "gen-prior",
                "response_type": "json_error",
                "has_output": False,
            }
        },
    )
    for age in (300, 200):
        for name, data in [
            ("429_generation_get", {"generation_id": "gen-prior", "http_status": 404}),
            (
                "429_account_snapshot",
                {"exact_generation_http_status": 404, "dispatch_sha256": "same"},
            ),
        ]:
            db.execute(
                "INSERT INTO paid_audits(request_id,event,details_json,created_utc) VALUES(?,?,?,?)",
                (g.CUT, name, pt._json(data), time.time() - age),
            )
    pt._audit(
        db,
        g.CUT,
        "quarantined_429",
        {
            "dispatch_sha256": "same",
            "reconciliation_rule": "two_exact_404s_unchanged_dispatch_set_and_full_reserve",
        },
    )
    return db.execute("SELECT * FROM paid_requests").fetchone()


def test_transfer_verifies_quote_replay_charge_and_prior_chain(db, monkeypatch):
    old = prior_refusal(db)
    assert g.crossing(db, [old])
    raw = payload()
    wire, route, info = g.prepare(db, raw, g.EPISODES[0])
    monkeypatch.setattr(
        pt.undelivered,
        "_exact_pair",
        lambda *args: {"generation_http": 404, "content_http": 404},
    )
    proof = g.recheck(db, "dummy", [old], route, info)
    q = quote()
    rid = g.CUT + 1
    db.execute(
        """INSERT INTO paid_requests
        (id,episode_id,turn,harness_id,condition,actor_id,phase,ordinal,endpoint,route_tag,
        payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,status,created_utc,generation_id)
        VALUES(?, ?,1,'claude-agent-sdk','harrier-0.6b',?,'ordinary',-1,'chat/completions',?,
            ?,?,1000,1536,?,'settled',?,'gen-new')""",
        (
            rid,
            g.EPISODES[0],
            g.ACTOR,
            g.TARGET,
            g.digest(raw),
            len(wire),
            pt._route_ceiling(route, 1536),
            time.time(),
        ),
    )
    tariff.record(db, rid, info)
    pt._audit(db, rid, "glm_route_quote", q)
    pt._audit(db, rid, "reserve", {"tariff": info})
    pt._audit(db, rid, "provider_transfer", proof)
    pt._audit(
        db,
        rid,
        "retry_429",
        {"source_request_id": g.CUT, "logical_ordinal": 1, "attempt": 2},
    )
    new = db.execute("SELECT * FROM paid_requests WHERE id=?", (rid,)).fetchone()
    g.verify_link(db, [old], new)
    assert (
        pt._decision_rows(db, tuple(new[k] for k in pt.SCOPE_FIELDS), 1)[-1]["id"]
        == rid
    )
    assert tariff.verify_replay_payload(db, rid, raw)
    assert tariff.verify_charge(db, rid, 50, 12, 9800000)
    assert not tariff.verify_charge(db, rid, 50, 12, 9800001)
    with pytest.raises(pt.PaidError):
        tariff.verify_replay_payload(db, rid, wire)
    db.execute("UPDATE paid_request_tariffs SET wire_sha256=canonical_sha256")
    with pytest.raises(pt.PaidError):
        g.verify_link(db, [old], new)


def test_late_generation_blocks_transfer_durably(db, monkeypatch):
    old = prior_refusal(db)
    _, route, info = g.prepare(db, payload(), g.EPISODES[0])
    monkeypatch.setattr(
        pt.undelivered,
        "_exact_pair",
        lambda *args: {"generation_http": 200, "content_http": 404},
    )
    with pytest.raises(pt.PaidError):
        g.recheck(db, "dummy", [old], route, info)
    assert not g.crossing(db, [old])
    assert db.execute(
        "SELECT 1 FROM paid_metadata WHERE key='provider_transfer_hold'"
    ).fetchone()
