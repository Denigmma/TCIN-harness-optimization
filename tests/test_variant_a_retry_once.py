"""Test the separate one-shot continuation without a key, model, server or live lock."""

import copy
import json
import shutil
import sqlite3
from contextlib import closing, contextmanager
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import test_paid_provider_trial as provider

from scripts import variant_a_retry_once as retry
from tcin_harness.remote_advisor import AdvisorQueue
from testing.bench import run_v2

ACTOR = "qwen/qwen3-14b"
ROUTE = "deepinfra/fp8"
P = retry.PICO


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    retry.journal.save(path, value)


def sql(path, statement, values=()):
    with closing(sqlite3.connect(path)) as c, c:
        c.execute(statement, values)


def insert(path, job, *, status="settled", cost=100, held=100, tag=ROUTE):
    actor, harness, condition, _ = job
    sql(
        path,
        """INSERT INTO paid_requests(episode_id,turn,harness_id,condition,actor_id,phase,
        ordinal,endpoint,route_tag,payload_sha256,request_bytes,input_bound,output_bound,
        reserved_pico,status,cost_pico,created_utc,ended_utc)
        VALUES(?,1,?,?,?,'ordinary',1,'chat/completions',?,'hash',10,20,30,?,?,?,10,11)""",
        (retry.scope(job), harness, condition, actor, tag, held, status, cost),
    )


@pytest.fixture
def panel(tmp_path, monkeypatch):
    primary = tmp_path / "primary"
    primary.mkdir()
    path = primary / retry.LEDGER
    with closing(sqlite3.connect(path)) as c:
        c.executescript(retry.paid._SCHEMA)
    sql(path, "INSERT INTO paid_metadata VALUES('baseline','{}')")
    insert(
        path,
        (ACTOR, "native", "silence", "old-01"),
        status="quarantined_incomplete",
        held=2 * P,
        cost=None,
    )
    sql(
        path,
        "INSERT INTO paid_audits(request_id,event,details_json,created_utc) VALUES(1,'primary','{}',1)",
    )
    AdvisorQueue(primary / "advisor")
    save(primary / "advisor/local/activation.json", {"fixture": True})
    save(primary / "protocol/main.json", {"design": "fixture"})
    cases = {
        f"demo-{n:02}": {
            "id": f"demo-{n:02}",
            "family": "demo",
            "messages": ["question", "follow-up"],
            "world": {"catalogue": "fixture"},
        }
        for n in range(1, 5)
    }
    gold = {k: {"turns": [{}, {}]} for k in cases}
    failures = {(ACTOR, "native", "silence", k): "a" * 64 for k in cases}
    with retry.db(path) as con:
        spec = {
            "jobs": retry.assignments(failures, 15),
            "routes": {ACTOR: ROUTE},
            "history": retry.prefix(con),
            "initial_ledger": retry.prefix(con, include_mutable=True),
            "copy_files": {
                "protocol/main.json": retry.sha(primary / "protocol/main.json")
            },
            "activation_sha256": "fixture",
        }
    p = SimpleNamespace(
        primary=primary,
        child=retry.child_of(primary),
        spec=spec,
        runtime={"mock": 1},
        design={"config": {"seed": 15}},
        cases=cases,
        gold=gold,
        calls=[],
    )
    monkeypatch.setattr(retry.evidence, "activation", lambda *_: "fixture")
    monkeypatch.setattr(
        retry.evidence, "verify_live", lambda *_: {"transport": "local-metal-v1"}
    )
    monkeypatch.setattr(retry.main_study, "verify_provider_record", lambda *_: None)
    monkeypatch.setattr(retry.main_study, "wait_for_provider", lambda *_: None)
    monkeypatch.setattr(retry.paid, "initialize_ledger", lambda *_: None)
    monkeypatch.setattr(retry, "corpus", lambda _: ({}, p.cases, p.gold))
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "0")
    monkeypatch.setenv("OPENAI_AGENTS_DISABLE_TRACING", "1")

    def forbidden(*args, **kwargs):
        pytest.fail("No private credentials or network transport may be used")

    monkeypatch.setattr(retry.paid, "_key", forbidden)
    monkeypatch.setattr(retry.paid, "_http_post", forbidden)

    @contextmanager
    def options(study, model, harness, condition, case_id, phase, **kwargs):
        assert phase == "ordinary" and study == p.child
        assert kwargs["prompts"] == ["question", "follow-up"] and kwargs["seed"] == 15
        assert kwargs["initial_state"] == {"catalogue": "fixture"}
        assert kwargs["wave"] is not None
        yield lambda turn: {"task": (model, harness, condition, case_id)}

    monkeypatch.setattr(retry.runner, "options_factory", options)

    def turn(*, task, **kwargs):
        assert kwargs["message"] == "question" and not kwargs["history"]
        p.calls.append(task)
        insert(p.child / retry.LEDGER, task)
        return {
            "status": "actor_output_limited",
            "error_class": "fixture",
            "state": {},
            "trace": [],
            "answer": "",
            "metrics": {"model_calls": 1},
        }

    monkeypatch.setattr(run_v2, "run_turn", turn)
    monkeypatch.setattr(run_v2, "grade", lambda *_: {"success": False})
    return p


def start(p, limit=None, *, recover=False):
    return retry.execute(
        p.primary,
        p.design,
        p.spec,
        p.runtime,
        workers=2,
        in_flight=2,
        limit=limit,
        recover=recover,
    )


def bootstrap(p):
    retry.bootstrap(p.primary, p.spec, p.runtime)
    return retry.read(retry.marker(p.primary))


def inspect(p, recover=False):
    return retry.inspect(p.primary, p.spec, p.runtime, p.design, recover=recover)


def test_real_wave_runner_and_snapshots_are_idempotent(panel):
    p = panel
    primary_sha = retry.sha(p.primary / retry.LEDGER)
    first = start(p, 2)
    assert first["terminal"] == 2 and first["not_started"] == 2
    assert first["additional_physical"] == 2 and first["held_usd"] == 2
    assert first["additional_confirmed_usd"] == 200 / P
    assert first["status_counts"] == {"actor_failure": 2}
    assert not (p.primary / "arms").exists()
    second = start(p)
    assert second["terminal"] == 4 and second["additional_physical"] == 4
    assert start(p) == second
    assert len(set(p.calls)) == len(p.calls) == 4
    assert all(k[3].startswith(retry.PREFIX) for k in p.calls)
    assert retry.sha(p.primary / retry.LEDGER) == primary_sha
    assert (p.child / "advisor").resolve() == (p.primary / "advisor").resolve()
    backups = sorted((p.child / "backups").glob("*.zip"))
    assert len(backups) == 2
    with ZipFile(backups[-1]) as z:
        assert json.loads(z.read("status.json")) == second
        assert "advisor/local/activation.json" in z.namelist()
        assert "billing.sqlite3" in z.namelist()


def test_stratified_order_and_unmodified_case(panel):
    p = panel
    failures = {
        (ACTOR, h, a, k): "hash"
        for h in ("native", "langgraph")
        for a in ("silence", "qwen3-8b")
        for k in p.cases
    }
    entries = retry.assignments(failures, 9)
    assert entries == retry.assignments(dict(reversed(list(failures.items()))), 9)
    assert len({tuple(x["job"][:3]) for x in entries[:4]}) == 4
    entry = entries[0]
    original = copy.deepcopy(p.cases)
    old, new = entry["source"][3], entry["job"][3]
    cases, gold = retry.public_inputs(entry, p.cases, p.gold)
    assert {**cases[new], "id": old} == original[old] and gold[new] == p.gold[old]
    cases[new]["world"]["mutated"] = True
    assert p.cases == original


@pytest.mark.parametrize(
    "damage",
    [
        "ledger",
        "history",
        "receipt",
        "manifest",
        "alias",
        "marker",
        "protocol",
        "ledger_clone",
    ],
)
def test_reject_fork_rollback_and_changed_receipts(panel, damage):
    p = panel
    start(p, 1)
    ledger = p.child / retry.LEDGER
    if damage == "ledger":
        sql(ledger, "DELETE FROM paid_requests WHERE id>1")
    elif damage == "history":
        sql(ledger, "UPDATE paid_audits SET details_json='changed' WHERE id=1")
    elif damage == "receipt":
        retry.receipt_path(p.child, p.calls[0]).unlink()
    elif damage == "manifest":
        save(p.child / "manifest.json", {})
    elif damage == "alias":
        (p.child / "advisor").unlink()
        (p.child / "advisor").symlink_to(p.primary)
    elif damage == "marker":
        retry.marker(p.primary).unlink()
    elif damage == "protocol":
        save(p.child / "protocol/main.json", {})
    else:
        clone = ledger.with_suffix(".copy")
        shutil.copyfile(ledger, clone)
        clone.replace(ledger)
    with pytest.raises((retry.Stop, KeyError)):
        start(p)
    assert len(p.calls) == 1


def test_unexpected_paid_scope_without_receipt_is_never_restarted(panel):
    p = panel
    bootstrap(p)
    retry.admission(p.child, retry.registered(p.spec)[0], True)
    insert(p.child / retry.LEDGER, retry.registered(p.spec)[0])
    with pytest.raises(retry.Stop, match="missing receipt"):
        start(p)
    assert not p.calls


def test_interrupted_requires_original_ledger_and_admissions(panel):
    p = panel
    mark = bootstrap(p)
    save(retry.marker(p.primary), {**mark, "active": True})
    with pytest.raises(retry.Stop, match="Unclean"):
        inspect(p)
    assert inspect(p, recover=True)[1] == {}
    job = retry.registered(p.spec)[0]
    retry.publication(p.primary, job, mark["id"], admit=True)
    with pytest.raises(retry.Stop, match="No blank retry"):
        start(p, recover=True)
    save(
        retry.receipt_path(p.child, job),
        {"id": job[-1], "family": "demo", "status": "in_flight"},
    )
    with pytest.raises(retry.Stop, match="Interrupted turn"):
        start(p, recover=True)
    assert not p.calls


def test_budget_uses_all_historical_holds_and_partial_charges(panel):
    path = panel.primary / retry.LEDGER
    insert(
        path,
        (ACTOR, "native", "silence", "other-01"),
        status="quarantined_429",
        cost=P,
        held=34 * P,
    )
    with retry.db(path) as con:
        result = retry.finance(con, 1)
    assert result["remaining_pico"] == 0 and result["additional_held_pico"] == 33 * P
    assert not result["unresolved"]
    insert(path, (ACTOR, "native", "silence", "other-02"), cost=1)
    with retry.db(path) as con, pytest.raises(retry.Stop, match="ceiling"):
        retry.finance(con)


def test_preview_never_dispatches_and_live_rejects_partial_archive(
    panel, monkeypatch, capsys
):
    monkeypatch.setattr(retry, "preview", lambda index: {"index": index})
    monkeypatch.setattr(
        retry, "live", lambda _: pytest.fail("unexpected live dispatch")
    )
    retry.main([])
    assert json.loads(capsys.readouterr().out) == {"index": None}
    with pytest.raises(SystemExit):
        retry.main(["--live", "--preview-block", "1"])
    with pytest.raises(retry.Stop, match="eighth"):
        retry.frozen(panel.primary, {"blocks": [[]] * 8}, 1)
    with pytest.raises(SystemExit):
        retry.main(["--live", "--workers", "2", "--max-in-flight", "3"])


def test_sql_admission_blocks_outside_jobs_routes_and_late_requests(panel):
    p = panel
    bootstrap(p)
    job = retry.registered(p.spec)[0]
    ledger = p.child / retry.LEDGER
    with pytest.raises(sqlite3.IntegrityError):
        insert(ledger, job)
    retry.admission(p.child, job, True)
    with pytest.raises(sqlite3.IntegrityError):
        insert(ledger, job, tag="other")
    with pytest.raises(sqlite3.IntegrityError):
        insert(ledger, (*job[:3], "wrong-case"))
    retry.admission(p.child, job, False)
    with pytest.raises(sqlite3.IntegrityError):
        insert(ledger, job)


def test_completed_prefix_without_payment_halts_interrupted_resume(panel):
    p = panel
    mark = bootstrap(p)
    save(retry.marker(p.primary), {**mark, "active": True})
    job = retry.registered(p.spec)[0]
    retry.publication(p.primary, job, mark["id"], admit=True)
    save(
        retry.receipt_path(p.child, job),
        {
            "id": job[-1],
            "family": "demo",
            "status": "ready",
            "turns": [{"status": "completed", "metrics": {"model_calls": 1}}],
        },
    )
    with pytest.raises(retry.Stop, match="logical decisions"):
        start(p, recover=True)
    assert not p.calls


def test_live_holds_both_primary_leases_through_continuation(panel, monkeypatch):
    import fcntl

    p = panel
    limits = {"ordinary_usd": 36, "absolute_usd": 40}
    monkeypatch.setattr(retry, "STUDY", p.primary)
    monkeypatch.setattr(retry, "plan", lambda: {"config": {"limits": limits}})
    monkeypatch.setattr(retry, "frozen", lambda *_: p.spec)
    monkeypatch.setattr(retry, "software", lambda *_: p.runtime)

    def check(*_, **kwargs):
        for path in (
            p.primary / "dispatcher/.run.lock",
            p.primary / "billing.sqlite3.lock",
        ):
            with path.open("rb") as stream, pytest.raises(BlockingIOError):
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return "locked"

    monkeypatch.setattr(retry, "execute", check)
    result = retry.live(
        SimpleNamespace(
            workers=1, max_in_flight=1, limit=None, resume_interrupted=False
        )
    )
    assert result == "locked"


# Reuse the registered transport suite's simulated historical tariff, exact
# qualification signatures and mocked Responses endpoint. It denies real HTTP.
ledger = provider.ledger
timed_ledger = provider.timed_ledger
isolated = provider.isolated
env = provider.env


def test_inherited_coreweave_epoch_and_real_paid_gate_with_mock_wire(env, monkeypatch):
    e = env
    old = provider.old
    payer = provider.base
    study = retry.main_study
    transport = retry.paid
    send = transport._http_post
    old.success(monkeypatch, "Baidu")
    payer.client(e.db, old.CASE, rate=True).post_responses(payer.BODY)
    jobs = [(provider.ACTOR, "codex-cli", "qwen3-8b", k) for k in e.design["blocks"][0]]
    monkeypatch.setattr(study, "ordered_jobs", lambda *_: jobs)
    monkeypatch.setattr(retry.store, "check", lambda *_: {"ok": True})
    for job in jobs:
        save(
            retry.receipt_path(e.root, job), {"id": job[-1], "status": "actor_failure"}
        )
    study.snapshot(e.root, "block-01")
    monkeypatch.setattr(transport, "_http_post", send)
    e.run()
    approval = e.root / "allow.json"
    save(approval, provider.change.document(provider.TAG, e.rid, after_block=1))
    study.authorize_provider(e.root, e.design, approval)
    monkeypatch.setattr(retry.evidence, "activation", lambda *_: "mock")
    (e.root / "advisor").mkdir(exist_ok=True)
    files = {
        str(p.relative_to(e.root)): retry.sha(p)
        for mask in (
            "protocol/*.json",
            "qualification/**/*.json",
            "arms/*/*/*/receipts/*.json",
        )
        for p in e.root.glob(mask)
    }
    with retry.db(e.db) as c:
        spec = {
            "history": retry.prefix(c),
            "initial_ledger": retry.prefix(c, include_mutable=True),
            "copy_files": files,
            "activation_sha256": "mock",
            "jobs": retry.assignments({jobs[0]: "hash"}, 7),
            "routes": {
                provider.ACTOR: retry.paid_tariff.active_route(c, provider.ACTOR).tag
            },
        }
        original = retry.finance(c)
    child = retry.bootstrap(e.root, spec, {})
    mark, _, _ = retry.inspect(e.root, spec, {}, e.design)
    job = retry.registered(spec)[0]
    retry.publication(e.root, job, mark["id"], admit=True)
    retry.admission(child, job, True)
    path = child / retry.LEDGER
    before = len(e.sent)
    with transport.parallel_dispatch(path, 2):
        first = payer.client(path, job[-1]).post_responses(payer.BODY)
        assert payer.client(path, job[-1]).post_responses(payer.BODY) == first
    assert len(e.sent) == before + 1 and json.loads(e.sent[-1])["provider"]["only"] == [
        provider.TAG
    ]
    retry.admission(child, job, False)
    save(
        retry.receipt_path(child, job),
        {
            "id": job[-1],
            "family": jobs[0][-1].rsplit("-", 1)[0],
            "status": "actor_failure",
            "success": False,
            "turns": [
                {"status": "actor_output_limited", "metrics": {"model_calls": 1}}
            ],
        },
    )
    result = retry.checkpoint(e.root, spec, mark, active=False)
    assert result["additional_physical"] == 1
    assert result["held_usd"] == original["held_pico"] / P
    retry.inspect(e.root, spec, {}, e.design)
    with retry.db(e.db) as c:
        assert retry.prefix(c, include_mutable=True) == spec["initial_ledger"]
    target = provider.trial.receipt_path(child, provider.TAG, "native")
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(retry.Stop, match="inherited"):
        retry.inspect(e.root, spec, {}, e.design)


def test_dirty_extension_reuses_closed_scope_and_rejects_disappearing_payment(panel):
    p = panel
    start(p, 1)
    mark = retry.read(retry.marker(p.primary))
    save(retry.marker(p.primary), {**mark, "active": True})
    with pytest.raises(retry.Stop, match="Unclean"):
        start(p, 1)
    assert start(p, 1, recover=True)["terminal"] == 2
    assert len(set(p.calls)) == 2
    mark = retry.read(retry.marker(p.primary))
    save(retry.marker(p.primary), {**mark, "active": True})
    sql(
        p.child / retry.LEDGER,
        "DELETE FROM paid_requests WHERE id=(SELECT max(id) FROM paid_requests)",
    )
    with pytest.raises(retry.Stop, match="observed payment"):
        start(p, recover=True)
    assert len(p.calls) == 2


def test_missing_admitted_receipt_stops_and_archives_for_audit(panel, monkeypatch):
    p = panel

    def crash(*args, **kwargs):
        raise RuntimeError("simulated interruption before first receipt")

    monkeypatch.setattr(retry.runner, "run_job", crash)
    with pytest.raises(retry.Stop, match="No blank retry"):
        start(p, 1)
    assert retry.read(retry.marker(p.primary))["active"]
    assert retry.read(p.child / "status.json") == {"requires_manual_audit": True}
    assert len(list((p.child / "backups").glob("retry-once-*.zip"))) == 1
    with pytest.raises(retry.Stop, match="No blank retry"):
        start(p, recover=True)
    assert not p.calls


def test_copied_reserves_enforced_by_actual_transport_before_sending(
    panel, monkeypatch
):
    """A synthetic account has headroom, but primary holds leave one picodollar."""
    p = panel
    path = p.primary / retry.LEDGER
    transport = retry.paid
    fake = "offline-fixture"
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setattr(transport, "_key", lambda *_: fake)
    baseline = {
        "binding": transport._binding(fake),
        "key_remaining": 90 * P,
        "credit_remaining": 90 * P,
    }
    sql(
        path,
        "UPDATE paid_metadata SET value=? WHERE key='baseline'",
        (json.dumps(baseline),),
    )
    sql(path, "UPDATE paid_requests SET reserved_pico=?", (36 * P - 1,))
    with retry.db(path) as con:
        p.spec.update(
            history=retry.prefix(con),
            initial_ledger=retry.prefix(con, include_mutable=True),
        )
    bootstrap(p)
    job = retry.registered(p.spec)[0]
    retry.admission(p.child, job, True)
    ledger = p.child / retry.LEDGER
    with (
        transport.parallel_dispatch(ledger, 2),
        pytest.raises(transport.PaidError, match="allowance"),
    ):
        client = transport.PaidClient(
            ledger,
            actor_id=job[0],
            phase="ordinary",
            episode_id=retry.scope(job),
            harness_id=job[1],
            condition=job[2],
            turn=1,
            max_output_tokens=1536,
        )
        client.post_chat(
            {"model": job[0], "messages": [{"role": "user", "content": "fixture"}]}
        )
    with retry.db(ledger) as con:
        assert con.execute("SELECT count(*) FROM paid_requests").fetchone()[0] == 1
