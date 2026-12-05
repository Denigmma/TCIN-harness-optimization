"""Exercise simultaneous refusals with fake GETs and a temporary, sealed ledger."""

import json
from types import SimpleNamespace

import pytest

from scripts import variant_a_extension_rate_limits as repair

x = repair.x
paid = repair.paid
KEY = "sk-or-test-placeholder"
ACTOR = "qwen/qwen3-32b"
IDS = [22931, 22932]


class Clock:
    """Drive both audit timestamps and waiting without sleeping."""

    now = 1_000.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Keep actual prefix, scope, retry-chain and financial checks."""
    study = tmp_path / "study"
    (study / "extension").mkdir(parents=True)
    ledger = study / x.history.LEDGER
    clock = Clock()
    gets = []
    monkeypatch.setattr(repair, "time", clock)
    monkeypatch.setattr(paid, "time", clock)
    monkeypatch.setattr(paid.httpx, "Client", lambda *a, **kw: pytest.fail("HTTP"))
    monkeypatch.setattr(paid, "study_offsets", lambda db: (0, 0))
    monkeypatch.setattr(x, "register", lambda *args: None)
    monkeypatch.setattr(x, "diagnostic_scopes", lambda *args: ())
    monkeypatch.setattr(
        paid,
        "read_key_status",
        lambda _: {"usage": 0, "limit": 50, "limit_remaining": 50},
    )
    monkeypatch.setattr(
        paid, "read_credit_status", lambda _: {"available": True, "remaining": 70}
    )

    def lookup(key, gen):
        assert key == KEY
        gets.append((gen, clock.time()))
        return {"http_status": 404}

    monkeypatch.setattr(paid, "_exact_generation_status", lookup)
    route = paid.ROUTES[ACTOR]
    scopes = [
        (f"episode-{rid}", ACTOR, "native", "silence", "ordinary", route.tag)
        for rid in IDS
    ]
    monkeypatch.setattr(x, "scopes", lambda design: scopes)
    with paid._conn(ledger) as db:
        db.executescript(paid._SCHEMA)
        base = {
            "binding": paid._binding(KEY),
            "key_remaining": 50 * paid.SCALE,
            "credit_remaining": 70 * paid.SCALE,
            "key_usage": 0,
        }
        db.execute(
            "INSERT INTO paid_metadata VALUES('baseline',?)", (json.dumps(base),)
        )
        db.execute("INSERT INTO paid_metadata VALUES('429_not_before','1120')")
        sql = """INSERT INTO paid_requests
          (id,episode_id,turn,harness_id,condition,actor_id,phase,ordinal,endpoint,
           route_tag,payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,
           status,created_utc,error_code,generation_id)
          VALUES(?,?,1,'native','silence',?,'ordinary',1,'chat/completions',?,'digest',
           512,1000,128,1,?,900,?,?)"""
        db.execute(sql, (22930, "original", ACTOR, route.tag, "settled", None, None))
        db.execute("UPDATE paid_requests SET cost_pico=0")
        cut = x.history.prefix(db)
        design = {"amendment": {"financial_prefix": cut}}
        for rid, scope in zip(IDS, scopes, strict=True):
            gen = f"gen-test-{rid}"
            db.execute(
                sql,
                (
                    rid,
                    scope[0],
                    ACTOR,
                    route.tag,
                    "unknown",
                    "unexpected_http_429",
                    gen,
                ),
            )
            wire = {
                "generation_id": gen,
                "limit_source": "upstream_provider_shared_pool",
                "http_status": 429,
                "error_code": 429,
                "response_type": "json_error",
                "provider_name": route.provider,
                "has_output": False,
                "retry_after_seconds": 75,
            }
            paid._audit(
                db, rid, "unknown", {"reason": "unexpected_http_429", "wire": wire}
            )
        db.execute(x.history.GUARD)
        x.set_guard(db, design)
    monkeypatch.setattr(x, "design", lambda: design)
    x.journal.save(study / "extension/design.json", design)
    return SimpleNamespace(
        study=study, ledger=ledger, clock=clock, gets=gets, design=design
    )


def assert_held(env):
    """An aborted reconciliation must never release a single member."""
    with paid._conn(env.ledger) as db:
        assert [
            tuple(r)
            for r in db.execute(
                "SELECT status,cost_pico FROM paid_requests WHERE id>22930"
            )
        ] == [("unknown", None)] * 2
        assert not db.execute(
            "SELECT 1 FROM paid_audits WHERE event='quarantined_429'"
        ).fetchone()


def test_group(env):
    result = repair.reconcile(env.study, api_key=KEY)
    assert result["ids"] == IDS
    assert [gen for gen, _ in env.gets] == [f"gen-test-{i}" for i in IDS] * 2
    assert env.gets[0][1] >= 1120 and env.gets[2][1] - env.gets[1][1] >= 60
    assert all(paid.retryable_429(env.ledger, rid) for rid in IDS)
    assert not x.verify_ledger(env.ledger, env.design)["unresolved"]
    with paid._conn(env.ledger) as db:
        for row in db.execute("SELECT * FROM paid_requests WHERE id>22930"):
            assert row["status"] == "quarantined_429" and row["cost_pico"] is None
            assert row["reserved_pico"] == paid._record_ceiling(db, row) > 1
            assert paid._strong_negative(db, row)
    with pytest.raises(ValueError, match="multiple"):
        repair.reconcile(env.study, api_key=KEY)
    assert len(env.gets) == 4


@pytest.mark.parametrize(
    "mutation",
    [
        "UPDATE paid_requests SET cost_pico=0 WHERE id=22932",
        "UPDATE paid_requests SET response_json='{}' WHERE id=22932",
        "UPDATE paid_requests SET generation_id=NULL WHERE id=22932",
        "UPDATE paid_requests SET status='in_flight' WHERE id=22932",
        "UPDATE paid_requests SET cost_pico=1 WHERE id=22930",
        "UPDATE extension_scopes SET opened=1",
        "UPDATE paid_audits SET details_json=json_set(details_json,'$.wire.provider_name','other')",
        "UPDATE paid_audits SET details_json=json_set(details_json,'$.wire.has_output',1)",
    ],
)
def test_reject_before_lookup(env, mutation):
    with paid._conn(env.ledger) as db:
        db.execute(mutation)
    with pytest.raises(ValueError):
        repair.reconcile(env.study, api_key=KEY)
    assert not env.gets


@pytest.mark.parametrize(
    "result", [{"http_status": 200, "total_cost": 0}, {"http_status": 503}]
)
def test_nonnegative_lookup_blocks_entire_group_and_is_durable(
    env, monkeypatch, result
):
    lookup = paid._exact_generation_status
    monkeypatch.setattr(
        paid,
        "_exact_generation_status",
        lambda key, gen: lookup(key, gen) if len(env.gets) < 3 else result,
    )
    with pytest.raises(ValueError, match="requires review"):
        repair.reconcile(env.study, api_key=KEY)
    assert_held(env)
    with pytest.raises(ValueError, match="Previous lookup"):
        repair.reconcile(env.study, api_key=KEY)


def test_reject_whole_group_if_one_chain_is_exhausted(env, monkeypatch):
    original = paid._retryable
    monkeypatch.setattr(
        paid, "_retryable", lambda db, row: row["id"] != IDS[-1] and original(db, row)
    )
    with pytest.raises(ValueError, match="blocks retry"):
        repair.reconcile(env.study, api_key=KEY)
    assert_held(env)


def test_wallet_insufficient_preserves_full_reserve(env, monkeypatch):
    monkeypatch.setattr(
        paid, "read_credit_status", lambda _: {"available": True, "remaining": 0}
    )
    with pytest.raises(ValueError, match="headroom"):
        repair.reconcile(env.study, api_key=KEY)
    assert_held(env)
    with paid._conn(env.ledger) as db:
        for row in db.execute("SELECT * FROM paid_requests WHERE id>22930"):
            assert row["reserved_pico"] == paid._record_ceiling(db, row)


def test_interrupted_dispatch_change(env, monkeypatch):
    sleep = env.clock.sleep

    def alter(seconds):
        sleep(seconds)
        if env.gets:
            with paid._conn(env.ledger) as db:
                db.execute(
                    "UPDATE paid_requests SET payload_sha256='changed' WHERE id=22932"
                )

    monkeypatch.setattr(env.clock, "sleep", alter)
    with pytest.raises(ValueError, match="changed"):
        repair.reconcile(env.study, api_key=KEY)
    assert_held(env)


def test_dispatcher_busy(env):
    with (
        x.journal.run_lock(env.study / "dispatcher"),
        pytest.raises(ValueError, match="Another process"),
    ):
        repair.reconcile(env.study, api_key=KEY)
    assert not env.gets


def test_interrupted_get_requires_review(env, monkeypatch):
    def interrupted(*args):
        raise ConnectionError("No reliable generation result")

    monkeypatch.setattr(paid, "_exact_generation_status", interrupted)
    with pytest.raises(ConnectionError):
        repair.reconcile(env.study, api_key=KEY)
    with pytest.raises(ValueError, match="Interrupted generation lookup"):
        repair.reconcile(env.study, api_key=KEY)
    assert_held(env)


@pytest.mark.parametrize("field,value", [("usage", 35), ("limit_remaining", 0)])
def test_key_usage_and_ceiling(env, monkeypatch, field, value):
    account = {"usage": 0, "limit": 50, "limit_remaining": 50}
    account[field] = value
    monkeypatch.setattr(paid, "read_key_status", lambda _: account)
    with pytest.raises(ValueError, match="headroom"):
        repair.reconcile(env.study, api_key=KEY)
    assert_held(env)


def test_busy_or_wrong_key_before_any_lookup(env):
    with pytest.raises(ValueError, match="Wrong key"):
        repair.reconcile(env.study, api_key="sk-or-different-placeholder")
    assert not env.gets
    assert_held(env)


def test_server_reset_and_early_clock(env, monkeypatch):
    with paid._conn(env.ledger) as db:
        db.execute(
            "UPDATE paid_audits SET details_json=json_set(details_json,'$.wire.rate_limit_reset_utc',1800)"
        )
    monkeypatch.setattr(env.clock, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="wait not over"):
        repair.reconcile(env.study, api_key=KEY)
    assert not env.gets
    assert_held(env)
