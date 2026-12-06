"""Exercise mixed extension non-delivery, including actual pre-send transport gates."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import test_paid_responses as resp
import test_paid_transport as t
from test_variant_a_extension_rate_limits import Clock

from scripts import variant_a_extension_undelivered as repair

x = repair.x
p = repair.paid
u = repair.chat
r = repair.responses
IDS = [22931, 22932, 22933]


def _payload(index):
    return t.OTHER if index == 1 else t.BODY


@pytest.fixture
def group(tmp_path, monkeypatch, request):
    """Synthesize private wire failures inside real admission and transport tables."""
    study = tmp_path / "study"
    (study / "extension").mkdir(parents=True)
    ledger = study / x.history.LEDGER
    clock = Clock()
    gets = []
    sends = []

    def lookup(key, gen):
        assert key == t.KEY
        gets.append((gen, clock.time()))
        return {"generation_http": 404, "content_http": 404}

    def post(key, api, raw):
        assert key == t.KEY
        sends.append((api, raw))
        if api == "responses":
            return 200, resp.success(), None
        return t.reply(f"gen-retry-{len(sends)}", model=actor, provider=route.provider)

    monkeypatch.setattr(repair, "time", clock)
    monkeypatch.setattr(p, "time", clock)
    monkeypatch.setattr(
        p.httpx, "Client", lambda *a, **kw: pytest.fail("Unexpected HTTP")
    )
    monkeypatch.setattr(p, "_http_post", post)
    monkeypatch.setattr(p, "study_offsets", lambda db: (0, 0))
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setattr(x, "register", lambda *args, **kw: None)
    monkeypatch.setattr(x, "diagnostic_scopes", lambda *args: ())
    monkeypatch.setattr(
        p, "read_key_status", lambda _: {"usage": 0, "limit": 50, "limit_remaining": 50}
    )
    monkeypatch.setattr(
        p, "read_credit_status", lambda _: {"available": True, "remaining": 70}
    )
    monkeypatch.setattr(u, "_exact_pair", lookup)
    actor = getattr(request, "param", t.ACTOR)
    upstream = actor != t.ACTOR
    if upstream:
        monkeypatch.setitem(t.BODY, "model", actor)
        monkeypatch.setitem(
            p.ROUTES,
            actor,
            p.Route(
                *(
                    ("siliconflow/fp8", "SiliconFlow")
                    if actor.startswith("z-ai/")
                    else ("mistral/zdr", "Mistral")
                ),
                actor,
                ".2",
                ".2",
                ".2",
                ".2",
                260000,
            ),
        )
    route = p.ROUTES[actor]
    scopes = [
        (
            f"variant-a-v1/ordinary/{actor}/{h}/qwen3-4b/extend-service-amend-05",
            actor,
            h,
            "qwen3-4b",
            "ordinary",
            route.tag,
        )
        for h in ("native", "codex-cli", "claude-agent-sdk")
    ]
    if upstream:
        scopes = scopes[:1]
    monkeypatch.setattr(x, "scopes", lambda _: scopes)
    with p._conn(ledger) as db:
        db.executescript(p._SCHEMA)
        db.execute(
            "INSERT INTO paid_metadata VALUES('baseline',?)",
            (
                json.dumps(
                    {
                        "binding": p._binding(t.KEY),
                        "key_remaining": 50 * p.SCALE,
                        "credit_remaining": 70 * p.SCALE,
                        "key_usage": 0,
                    }
                ),
            ),
        )
        sql = """INSERT INTO paid_requests
          (id,episode_id,turn,harness_id,condition,actor_id,phase,ordinal,endpoint,
           route_tag,payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,
           status,created_utc,error_code,generation_id)
          VALUES(?,?,1,?,'qwen3-4b',?,'ordinary',1,?,?,?,?,?,600,1,?,900,?,?)"""
        db.execute(
            sql,
            (
                22930,
                "original",
                "native",
                actor,
                "chat/completions",
                route.tag,
                "digest",
                1,
                1,
                "settled",
                None,
                None,
            ),
        )
        db.execute("UPDATE paid_requests SET cost_pico=0")
        cut = x.history.prefix(db)
        design = {"amendment": {"financial_prefix": cut}}
        for i, (rid, scope) in enumerate(zip(IDS[: len(scopes)], scopes, strict=True)):
            gen = f"gen-original-{rid}"
            api = "responses" if i == 1 else "chat/completions"
            payload, bound, *_ = p._prepared(_payload(i), actor, route, api, 600)
            status = (
                (503 if actor.startswith("z-ai/") else 520)
                if upstream and i == 0
                else 200
            )
            reason = f"unexpected_http_{status}"
            db.execute(
                sql,
                (
                    rid,
                    scope[0],
                    scope[2],
                    actor,
                    api,
                    route.tag,
                    hashlib.sha256(payload).hexdigest(),
                    len(payload),
                    bound,
                    "unknown",
                    reason,
                    gen,
                ),
            )
            body = (
                resp.failure(gen)
                if i == 1
                else {"id": gen, "error": {"code": 504, "message": "timeout"}}
            )
            if status in (503, 520):
                body["error"] = {
                    "code": status,
                    "message": "Provider returned error",
                    "metadata": {"provider_name": route.provider},
                }
            raw = json.dumps(body).encode()
            headers = {"content-type": "application/json"}
            wire = p._wire_evidence(headers, raw, body, status)
            if i == 1:
                r.persist(db, rid, r.capture(t.KEY, headers, raw, body, wire))
            p._audit(db, rid, "unknown", {"reason": reason, "wire": wire})
        db.execute(x.history.GUARD)
        x.set_guard(db, design)
    monkeypatch.setattr(x, "design", lambda: design)
    x.journal.save(study / "extension/design.json", design)
    return SimpleNamespace(
        study=study, ledger=ledger, gets=gets, sends=sends, clock=clock, scopes=scopes
    )


def send(group, index, *, mutate=False):
    episode, actor, harness, arm, phase, _ = group.scopes[index]
    with p._conn(group.ledger) as db:
        db.execute("UPDATE extension_scopes SET opened=1 WHERE episode=?", (episode,))
    client = p.PaidClient(
        group.ledger,
        actor_id=actor,
        episode_id=episode,
        phase=phase,
        condition=arm,
        harness_id=harness,
        turn=1,
        max_output_tokens=600,
        api_key=t.KEY,
        retry_undelivered_504=index != 1,
        retry_undelivered_responses=index == 1,
    )
    body = dict(_payload(index))
    if mutate:
        body["input"] = "different"
    return client.post_responses(body) if index == 1 else client.post_chat(body)


def outcomes(group):
    with p._conn(group.ledger) as db:
        return [
            tuple(row)
            for row in db.execute(
                "SELECT status,cost_pico,reserved_pico FROM paid_requests WHERE id>22930 ORDER BY id"
            )
        ]


def test_mixed_cohort_and_real_revalidation(group):
    assert len(repair.inspect(group.study, ids=IDS)["requests"]) == 3
    assert not group.gets
    result = repair.reconcile(group.study, ids=IDS, api_key=t.KEY)
    full = p._route_ceiling(p.ROUTES[t.ACTOR], 600)
    assert result["held_pico"] == 3 * full
    assert set(result["retry_not_before_utc"].values()) == {1900}
    assert outcomes(group) == [
        (u.STATUS, None, full),
        (r.STATUS, None, full),
        (u.STATUS, None, full),
    ]
    assert len(group.gets) == 6 and group.gets[3][1] - group.gets[2][1] >= 60
    assert not group.sends
    with pytest.raises(p.PaidError, match="Mutation"):
        send(group, 1, mutate=True)
    for i in range(3):
        assert send(group, i) == send(group, i)
    assert len(group.sends) == 3 and len(group.gets) == 9 and group.gets[-3][1] >= 1900
    assert not p.retryable_undelivered_responses(group.ledger, IDS[1])
    assert not p.retryable_undelivered_504(group.ledger, IDS[0])
    with p._conn(group.ledger) as db:
        old, new = [
            db.execute("SELECT * FROM paid_requests WHERE id=?", (rid,)).fetchone()
            for rid in (22932, 22935)
        ]
        assert r.verified_recheck(db, old, new)


@pytest.mark.parametrize("index", [0, 1])
def test_late_receipt_stops_send(group, monkeypatch, index):
    repair.reconcile(group.study, api_key=t.KEY)
    monkeypatch.setattr(
        u,
        "_exact_pair",
        lambda *_: {
            "generation_http": 200,
            "content_http": 404,
            "metadata": {
                "model": t.ACTOR,
                "provider_name": "DeepInfra",
                "total_cost": 0.00001,
            },
        },
    )
    with pytest.raises(p.PaidError, match="became available"):
        send(group, index)
    status, cost, reserve = outcomes(group)[index]
    assert status == "audit_hold" and cost == 10_000_000 and reserve > cost
    assert not group.sends


@pytest.mark.parametrize("http", [200, 503])
def test_unavailable_or_positive_record_prevents_release(group, monkeypatch, http):
    original = u._exact_pair

    def pair(key, gen):
        result = original(key, gen)
        if len(group.gets) == 5:
            result["content_http"] = http
        return result

    monkeypatch.setattr(u, "_exact_pair", pair)
    with pytest.raises(ValueError, match="requires review"):
        repair.reconcile(group.study, api_key=t.KEY)
    assert [r[0] for r in outcomes(group)] == [
        "unknown",
        "audit_hold" if http == 200 else "unknown",
        "unknown",
    ]
    assert not group.sends


def test_positive_metadata_is_durable(group, monkeypatch):
    monkeypatch.setattr(
        u,
        "_exact_pair",
        lambda *_: {
            "generation_http": 200,
            "content_http": 404,
            "metadata": {
                "model": t.ACTOR,
                "provider_name": "DeepInfra",
                "total_cost": 0.00001,
            },
        },
    )
    with pytest.raises(ValueError, match="requires review"):
        repair.reconcile(group.study, api_key=t.KEY)
    assert all(
        status == "audit_hold" and cost == 10_000_000 and reserve > cost
        for status, cost, reserve in outcomes(group)
    )


def test_private_body_and_wrong_group_block_before_get(group):
    with pytest.raises(ValueError, match="every outstanding"):
        repair.reconcile(group.study, ids=IDS[:1], api_key=t.KEY)
    with p._conn(group.ledger) as db:
        db.execute("UPDATE paid_response_errors SET body=x'00'")
    with pytest.raises(ValueError, match="Unverified"):
        repair.reconcile(group.study, api_key=t.KEY)
    assert not group.gets


def test_insufficient_wallet_and_no_partial_quarantine(group, monkeypatch):
    monkeypatch.setattr(
        p, "read_credit_status", lambda _: {"available": True, "remaining": 0}
    )
    with pytest.raises(ValueError, match="headroom"):
        repair.reconcile(group.study, api_key=t.KEY)
    assert all(
        status == "unknown" and cost is None and reserve > 1
        for status, cost, reserve in outcomes(group)
    )


def test_interrupted_read_requires_review(group, monkeypatch):
    def fail(*args):
        raise ConnectionError

    monkeypatch.setattr(u, "_exact_pair", fail)
    with pytest.raises(ConnectionError):
        repair.reconcile(group.study, api_key=t.KEY)
    with pytest.raises(ValueError, match="Earlier generation evidence"):
        repair.reconcile(group.study, api_key=t.KEY)
    assert not group.sends


@pytest.mark.parametrize(
    ("group", "code", "provider"),
    [
        ("mistralai/ministral-14b-2512", 520, "mistral"),
        ("z-ai/glm-5.3-flash", 503, "siliconflow"),
    ],
    indirect=["group"],
)
def test_typed_upstream_preserves_hold_and_checks_again(group, code, provider):
    assert (
        repair.inspect(group.study)["requests"][0]["incident"]
        == f"unexpected_http_{code}"
    )
    repair.reconcile(group.study, ids=IDS[:1], api_key=t.KEY)
    assert send(group, 0) == send(group, 0)
    assert len(group.sends) == 1
    assert [g for g, _ in group.gets].count("gen-original-22931") == 3
    with p._conn(group.ledger) as db:
        old = db.execute("SELECT * FROM paid_requests WHERE id=22931").fetchone()
        assert old["cost_pico"] is None
        assert old["reserved_pico"] == p._record_ceiling(db, old)
        assert u.isolated(db, old)
        assert u.incident(db, old)["incident"] == f"{provider}_upstream_http_{code}"
        assert not u.can_retry(db, old)


@pytest.mark.parametrize("group", ["mistralai/ministral-14b-2512"], indirect=True)
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("has_output", None),
        ("usable_actor_output", True),
        ("usage_present", True),
        ("conflicting_generation_ids", True),
        ("explicit_wait_header_present", True),
        ("provider_name", "other"),
    ],
)
def test_unverified_mistral_error_never_enters_recovery(group, name, value):
    with p._conn(group.ledger) as db:
        detail = json.loads(
            db.execute(
                "SELECT details_json FROM paid_audits WHERE request_id=22931"
            ).fetchone()[0]
        )
        detail["wire"][name] = value
        db.execute(
            "UPDATE paid_audits SET details_json=? WHERE request_id=22931",
            (json.dumps(detail),),
        )
    with pytest.raises(ValueError, match="Unverified"):
        repair.reconcile(group.study, ids=IDS[:1], api_key=t.KEY)
    assert not group.gets and not group.sends
