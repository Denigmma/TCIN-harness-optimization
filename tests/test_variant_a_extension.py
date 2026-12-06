"""Protect the sealed panel, financial admissions and offline-only preparation."""

import json
import sqlite3
from collections import Counter
from contextlib import closing

import pytest

from scripts import variant_a_extend as run
from scripts.variant_a_extension_budget import estimate
from testing.bench import variant_a_extension as x


@pytest.fixture
def design(monkeypatch):
    """Use only checked-in case identifiers in the public tests."""
    base = x.journal.read_json(x.FROZEN)
    cases = {k: {} for block in base["blocks"] for k in block}
    monkeypatch.setattr(
        x, "corpus", lambda _: ({"sha256": base["cases_sha256"]}, cases, {})
    )
    return x.design()


def test_disjoint_expansion_and_balanced_cases(design):
    jobs = list(x.jobs(design))
    assert Counter(g for _, g, _ in jobs) == {
        "original": 3600,
        "old_4b": 1200,
        "old_claude": 1600,
        "new_legacy": 2880,
        "new_4b": 960,
        "new_claude": 1280,
    }
    assert len({j for _, _, j in jobs}) == 11520
    assert set(Counter(j[:3] for _, _, j in jobs).values()) == {80}
    assert set(Counter(j[-1] for _, _, j in jobs).values()) == {144}
    assert len(x.probes(design)) == 21
    assert len(set(x.scopes(design))) == 7941
    assert not {x.billing_id(j, True) for _, g, j in jobs if g == "original"} & {
        r[0] for r in x.scopes(design)
    }
    assert design["config"]["harnesses"][-1]["requires_budgeted_chat"]


@pytest.mark.parametrize(
    "api,field", [("responses", "input"), ("chat/completions", "messages")]
)
def test_only_scout_pins_flex(design, api, field):
    for actor in design["config"]["actors"]:
        model = actor["id"]
        body = {
            field: [{"role": "user", "content": "test"}],
            "service_tier": "priority",
        }
        raw, *_ = x.paid._prepared(body, model, x.route(actor), api, 1536)
        payload = json.loads(raw)
        assert payload.get("service_tier") == actor["service_tier"]
        assert payload["provider"]["only"] == [actor["route"]]
        assert payload["provider"]["allow_fallbacks"] is False


def test_closed_scope_wrong_actor_wrong_protocol_and_reopen(tmp_path, design):
    path = tmp_path / x.history.LEDGER
    scope, actor, harness, arm, phase, tag = next(x.scopes(design))
    good = (scope, actor, harness, arm, phase, tag, 1, "chat/completions")

    def insert(row):
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("INSERT INTO paid_requests VALUES(?,?,?,?,?,?,?,?)", row)

    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE paid_requests(episode_id,actor_id,harness_id,condition,phase,route_tag,turn,endpoint)"
        )
        db.execute(x.history.GUARD)
        x.set_guard(db, design)
    with pytest.raises(sqlite3.IntegrityError):
        insert(good)
    with run.admit(tmp_path, scope):
        insert(good)
        for i, bad in enumerate(
            ["legacy", "other", "other", "other", "ordinary", "wrong", 3, "responses"]
        ):
            with pytest.raises(sqlite3.IntegrityError):
                insert((*good[:i], bad, *good[i + 1 :]))
        with pytest.raises(ValueError, match="duplicate"), run.admit(tmp_path, scope):
            pytest.fail("Duplicate admission")
    with pytest.raises(sqlite3.IntegrityError):
        insert(good)


def test_merge_keeps_old_rows_and_missing_values(tmp_path, design):
    job = next(j for _, g, j in x.jobs(design) if g == "original")
    with x.store._database(tmp_path) as db:
        db.execute(
            """INSERT INTO episodes(episode_id,actor,harness,condition,case_id,family,status,
          scored_success,receipt_sha256,receipt_path,receipt_bytes,turn_count,recovery_count)
          VALUES('old',?,?,?,?,'family','completed',1,'sha','file',12,2,0)""",
            job,
        )
    for _ in range(2):
        x.install_panel(tmp_path, design, {})
    with x.store._database(tmp_path) as db:
        assert tuple(
            db.execute(
                "SELECT count(*),count(scored_success),sum(scored_success) FROM combined_panel"
            ).fetchone()
        ) == (11520, 1, 1)
        for sql in ("DELETE FROM episodes", "UPDATE episodes SET scored_success=0"):
            with pytest.raises(sqlite3.IntegrityError, match="Sealed"):
                db.execute(sql)


def test_projection_uses_advised_mean_and_full_price():
    table = {
        ("a", "native", "silence"): (100, 200, 100),
        ("a", "native", "harrier-0.6b"): (200, 300, 200),
        ("a", "native", "qwen3-8b"): (400, 700, 400),
    }
    actors = {"b": {"input_usd_per_million": 1, "output_usd_per_million": 2}}
    result = estimate(table, {}, actors, "b", "native", x.FOUR)
    assert result == {
        "episodes": 80,
        "requests": 300,
        "input_tokens": 500,
        "output_tokens": 300,
        "usd": 0.0011,
    }


def test_recovery_rejects_unknown_and_requires_verified_429(tmp_path, monkeypatch):
    with closing(sqlite3.connect(tmp_path / x.history.LEDGER)) as db, db:
        db.execute("CREATE TABLE paid_requests(id,episode_id,turn,ordinal,status)")
        db.execute("INSERT INTO paid_requests VALUES(1,'scope',1,1,'unknown')")
    monkeypatch.setattr(run.paid, "_retryable", lambda *_: False)
    with pytest.raises(ValueError, match="Ambiguous"):
        run.recovery_event(tmp_path, "scope", 1)
    with closing(sqlite3.connect(tmp_path / x.history.LEDGER)) as db, db:
        db.execute("UPDATE paid_requests SET status='quarantined_429'")
    monkeypatch.setattr(
        run.paid, "_retryable", lambda db, row: db.in_transaction and row["id"] == 1
    )
    assert (
        run.recovery_event(tmp_path, "scope", 1)["retry_policy"] == "retry_rejected_429"
    )


def test_bad_terminal_never_enters_projection(tmp_path, monkeypatch):
    job = ("a", "native", "silence", "test-01")
    path = tmp_path / x.store._path(job)
    path.parent.mkdir(parents=True)
    x.journal.save(path, {"status": "completed"})

    def reject(*args):
        raise ValueError("unmatched charge")

    monkeypatch.setattr(run, "verify_calls", reject)
    monkeypatch.setattr(
        x.store, "index_episode", lambda *_: pytest.fail("Unverified publication")
    )
    with pytest.raises(ValueError, match="unmatched charge"):
        run.one(tmp_path, job, {}, {}, None)


def test_stop_prevents_new_admissions(tmp_path):
    (tmp_path / "extension").mkdir()
    (tmp_path / "extension" / "STOP").touch()
    assert run.batch(tmp_path, [1], lambda _: pytest.fail("Unexpected send"), 2) == 0


def test_separate_budget_requires_extension_guard():
    """Only the guarded continuation gets the new allowance, across all restarts."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute(
            "CREATE TABLE paid_requests(id,phase,status,cost_pico,reserved_pico)"
        )
        db.execute("CREATE TABLE paid_metadata(key,value)")
        db.execute(
            "INSERT INTO paid_requests VALUES(1,'ordinary','settled',8414727019504,0)"
        )
        db.execute(
            "INSERT INTO paid_requests VALUES(2,'ordinary','quarantined_429',0,4123661984000)"
        )
        db.execute(
            "INSERT INTO paid_requests VALUES(3,'qualification','settled',11279041560,0)"
        )
        db.execute(
            "INSERT INTO paid_requests VALUES(4,'qualification','quarantined_429',0,5283840000)"
        )
        assert x.paid.study_offsets(db) == (0, 0)
        assert x.history.finance(db)["remaining_pico"] == 23445048114936
        db.execute(
            "CREATE TRIGGER extension_scope_guard BEFORE INSERT ON paid_requests BEGIN SELECT 1; END"
        )
        assert x.history.finance(db)["remaining_pico"] == 36 * 10**12
        db.execute(
            "INSERT INTO paid_requests VALUES(22931,'ordinary','settled',35000000000000,0)"
        )
        assert x.history.finance(db, 22930)["remaining_pico"] == 10**12
        db.execute(
            "INSERT INTO paid_requests VALUES(22932,'ordinary','in_flight',0,1000000000001)"
        )
        with pytest.raises(x.history.Stop, match="spending ceiling"):
            x.history.finance(db, 22930)


def test_claude_replays_advertised_namespace_without_mutation():
    """A second turn must see the same function names as the SDK catalogue."""
    from tcin_harness.claude import sdk_prompt

    call = {"function": {"name": "desk_stock", "arguments": "{}"}, "id": "a"}
    history = [
        {"role": "system", "content": "test"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "user", "content": "refresh"},
    ]
    prior = json.loads(sdk_prompt(history)[0]["text"].split("\n", 1)[1])
    assert prior["tool_calls"][0]["function"]["name"] == "mcp__tcin__desk_stock"
    assert call["function"]["name"] == "desk_stock"


def test_amended_probes_require_fresh_receipts(design):
    """Earlier receipts remain billable but cannot certify a changed adapter."""
    assert len(list(x.diagnostic_scopes(design, 94))) == 12
    assert x.first_probe(design, "meta-llama/llama-4-scout", "native") == 94
    assert x.first_probe(design, "other", x.CLAUDE) == 94
    assert x.first_probe(design, "other", "native") == 91
    with pytest.raises(ValueError):
        list(x.diagnostic_scopes(design, 97))


def test_scout_format_is_common_and_keeps_auto(design):
    actor = next(a for a in design["config"]["actors"] if a["id"].startswith("meta-"))
    original = [
        {"role": "system", "content": "same"},
        {"role": "user", "content": "task"},
    ]
    tool = {"type": "function", "name": "desk_stock"}
    texts = []
    for api, body in (
        ("responses", {"instructions": "same", "input": original[1:]}),
        ("chat/completions", {"messages": original}),
    ):
        raw, *_ = x.paid._prepared(
            dict(body, tools=[tool]), actor["id"], x.route(actor), api, 1536
        )
        parsed = json.loads(raw)
        assert parsed["tool_choice"] == "auto"
        texts.append(
            parsed["instructions"]
            if api == "responses"
            else parsed["messages"][0]["content"]
        )
    assert texts[0] == texts[1] and "[function_name()]" in texts[0]
    assert original[0]["content"] == "same"


def test_cli_capacity_does_not_block_ready_native_jobs():
    """Return each job once and retain the order within the waiting CLI queue."""
    jobs = [("a", "codex-cli"), ("b", x.CLAUDE), ("c", "native")]
    active = [("d", x.CLAUDE)]
    assert run.next_available(jobs, active, 1) == ("c", "native")
    assert run.next_available(jobs, active, 1) is None
    assert run.next_available(jobs, [], 1) == ("a", "codex-cli")
    assert run.next_available(jobs, [], 1) == ("b", x.CLAUDE)
    assert not jobs


@pytest.mark.parametrize("eligible", [False, True])
def test_checkpoint_before_bounded_recovery(tmp_path, monkeypatch, eligible):
    """Never replay completed jobs or send during a financial review."""
    from types import SimpleNamespace

    from scripts import variant_a_extension_budget as budget

    events = []
    jobs = [("a", "native", "silence", "one"), ("a", "native", "silence", "two")]

    def fail_once(study, todo, *args, **kwargs):
        events.append(tuple(j[-1] for j in todo))
        if len(todo) == 2:
            raise RuntimeError("drained")

    def review(ledger):
        events.append("review")
        return {"request_id": 123}

    monkeypatch.setattr(run, "batch", fail_once)
    monkeypatch.setattr(run, "capacity", lambda *a, **kw: None)
    monkeypatch.setattr(run, "announce", lambda *a, **k: None)
    monkeypatch.setattr(run, "checkpoint", lambda *a: events.append("checkpoint"))
    monkeypatch.setattr(
        run, "isolated_rate_limit", lambda *a: 123 if eligible else None
    )
    monkeypatch.setattr(run.paid, "reconcile_pending_429", review)
    monkeypatch.setattr(run.paid, "retryable_429", lambda *a: True)
    monkeypatch.setattr(x, "verify_ledger", lambda *a: {"unresolved": []})
    monkeypatch.setattr(run, "pending", lambda *a: [(1, jobs[1])])
    monkeypatch.setattr(budget, "next_block", lambda *a: {"admit": True})
    args = SimpleNamespace(workers=2, cli_workers=1, recover=True, near_only=False)
    if eligible:
        run.run_block(tmp_path, {}, "one", jobs, None, args)
        assert events == [
            ("one", "two"),
            "checkpoint",
            "review",
            ("two",),
            "checkpoint",
        ]
    else:
        with pytest.raises(RuntimeError, match="drained"):
            run.run_block(tmp_path, {}, "one", jobs, None, args)
        assert events == [("one", "two"), "checkpoint"]


def test_shared_route_backfill_does_not_flood_one_actor():
    queued = [("qwen/qwen3-14b", "native"), ("other", "native")]
    busy = [queued[0]] * 6
    assert run.next_available(queued, busy, 16) == ("other", "native")
    assert run.next_available(queued, busy, 16) is None
    assert run.next_available(queued, busy[:-1], 16)[0] == "qwen/qwen3-14b"


def test_waiting_cli_does_not_block_other_work(monkeypatch):
    """Open a waiting CLI only when its provider deadline has passed."""
    delayed = ("a", "codex-cli")
    ready = ("b", "native")
    queue = [delayed, ready]
    monkeypatch.setattr(run.time, "time", lambda: 10)
    assert run.next_available(queue, [], 2, {delayed: 11}) == ready
    assert run.next_available(queue, [], 2, {delayed: 11}) is None
    assert run.next_available(queue, [], 2, {delayed: 10}) == delayed


def test_near_spacing_uses_elapsed_time(monkeypatch):
    """Only the remaining interval should delay the next physical send."""
    paid = x.paid
    clock = [100.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(paid, "_NEAR_NEXT", 0.0)
    monkeypatch.setattr(paid.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(paid.time, "sleep", sleep)
    paid._pace_near()
    clock[0] += 10
    paid._pace_near()
    clock[0] += 36
    paid._pace_near()
    assert sleeps == [25.0]


def test_delivery_review_is_bound_to_actor_route_and_error():
    """Unknown combinations must still stop for manual inspection."""
    glm = run.glm
    check = run.known_delivery_error
    mistral = "mistralai/ministral-14b-2512"
    assert check(glm.ACTOR, glm.TARGET, "unexpected_http_503")
    assert check(mistral, "mistral/zdr", "unexpected_http_520")
    assert not check(glm.ACTOR, "near-ai/fp8", "unexpected_http_503")
    assert not check(glm.ACTOR, glm.TARGET, "unexpected_http_520")
    assert not check(mistral, "mistral/zdr", "unexpected_http_200")
