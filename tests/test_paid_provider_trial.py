"""Exercise the qualification protocol with a mocked wire and three harness adapters."""

import json
import sqlite3
from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import test_paid_price_recovery as base
import test_paid_route_change as old
import test_variant_a_report as analysis

from tcin_harness import codex, runtime
from tcin_harness import paid_provider_trial as trial
from tcin_harness import paid_route_change as change
from tcin_harness import paid_transport as p
from testing.bench import variant_a_report as report
from testing.bench import variant_a_store as store
from testing.bench import variant_a_study as study

ledger = base.ledger
timed_ledger = base.timed_ledger
isolated = base.isolated
TAG = old.NEW
ACTOR = change.ACTOR


@pytest.fixture
def env(isolated, monkeypatch):
    db, clock, _ = isolated
    monkeypatch.setattr(p, "_key", lambda *_: old.KEY)
    monkeypatch.setattr(
        p.httpx, "Client", lambda *_args, **_kwargs: pytest.fail("No network")
    )
    monkeypatch.setattr(p.time, "sleep", lambda x: clock.__setitem__(0, clock[0] + x))
    monkeypatch.setattr(change, "catalogue", lambda tag: old.quote(tag, clock))
    monkeypatch.setattr(p, "_exact_generation_status", lambda *_: {"http_status": 404})
    base.approve(db, p.price_approval_document())
    monkeypatch.setattr(p, "_http_post", lambda *_: base.ok("gen-price"))
    base.client(db, retry=True).post_responses(base.BODY)
    root = db.parent
    db = db.rename(root / "billing.sqlite3")
    rid = old.refused(monkeypatch, (db, clock), "gen-witness")
    design = analysis.design()
    cfg = design["config"]
    cfg["actors"] = [
        {"id": ACTOR, "input_usd_per_million": 0.0507, "output_usd_per_million": 0.2028}
    ]
    cfg["primary"]["actor"] = ACTOR
    cfg["conditions"] = ["silence", "small", "qwen3-8b"]
    cfg["harnesses"] = [{"id": h} for h in trial.HARNESSES]
    cfg["limits"] = {"ordinary_usd": 36, "absolute_usd": 40}
    design["blocks"] = [
        ["calendar-book-07", "service-amend-05", old.CASE],
        ["calendar-book-03"],
    ]
    (root / "protocol").mkdir()
    old.set_software(root, design, monkeypatch)
    path = root / "trial.json"
    study.journal.save(path, trial.document(TAG))
    env = SimpleNamespace(
        root=root,
        db=db,
        rid=rid,
        clock=clock,
        design=design,
        path=path,
        bad=None,
        history=[],
        sent=old.success(monkeypatch),
    )
    env.run = lambda: study.qualify_provider(root, design, path)
    monkeypatch.setattr(
        codex, "codex_episode", lambda **kwargs: nullcontext(SimpleNamespace(**kwargs))
    )

    def simulate(*, harness_id, message, history, state, advisor, **opts):
        assert state["stock"] == [{"label": "CEDAR-7049", "quantity": 37}]
        env.history.append((harness_id, message))
        engine = opts.get("codex_engine")
        for i in range(2):
            line = message + str(i)
            if engine:
                date = getattr(
                    env,
                    "cli_date",
                    datetime.fromtimestamp(env.clock[0], UTC).date().isoformat(),
                )
                meta = f"<environment_context>\n<cwd>/workbench</cwd>\n<current_date>{date}</current_date>\n<timezone>GMT</timezone>\n</environment_context>"
                engine.post_responses(
                    {
                        "model": ACTOR,
                        "input": [
                            {
                                "type": "message",
                                "role": "user",
                                "content": [
                                    {"type": "input_text", "text": meta},
                                    {"type": "input_text", "text": line},
                                ],
                            }
                        ],
                    }
                )
            else:
                opts["actor_override"].client.post_chat(
                    {"model": ACTOR, "messages": [{"role": "user", "content": line}]}
                )
        return {
            "answer": "incorrect" if harness_id == env.bad else "CEDAR-7049 37",
            "status": "completed",
            "state": state,
            "history": history + [{"role": "user", "content": message}],
            "trace": [
                {
                    "event": "tool",
                    "tool": "desk_stock",
                    "advisor": advisor({}),
                    "observation": {"stock": state["stock"]},
                }
            ],
            "metrics": {"model_calls": 2},
        }

    monkeypatch.setattr(runtime, "run_turn", simulate)
    return env


def test_candidate_three_wires_at_clean_boundary_end_to_end(env, monkeypatch):
    e = env
    # Seal the first block on the original route before the technical trial.
    trial_send = p._http_post
    old.success(monkeypatch, "Baidu")
    historic = base.client(e.db, old.CASE, rate=True).post_responses(base.BODY)
    jobs = [(ACTOR, "codex-cli", "qwen3-8b", case) for case in e.design["blocks"][0]]
    monkeypatch.setattr(study, "ordered_jobs", lambda *_: jobs)
    monkeypatch.setattr(store, "check", lambda *_: {"ok": True})
    for job in jobs:
        path = study.arm_dir(e.root, *job[:3]) / "receipts" / (job[3] + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        study.journal.save(
            path,
            {
                "id": job[3],
                "family": job[3].rsplit("-", 1)[0],
                "status": "completed",
                "success": True,
                "turns": [
                    {
                        "status": "completed",
                        "grade": {"success": True},
                        "trace": [],
                        "metrics": {},
                    }
                ]
                * 2,
            },
        )
    study.snapshot(e.root, "block-01")
    frozen = study.file_hash(e.root / "backups/block-01.zip")
    monkeypatch.setattr(p, "_http_post", trial_send)
    before = p.totals(e.db)
    costs = study.block_costs(e.root, e.design, 1, project=True)
    proof = e.run()
    assert proof == e.run()
    assert study.block_costs(e.root, e.design, 1, project=True) == costs
    assert len(e.history) == 6 and len(e.sent) == 12
    assert all(json.loads(body)["provider"]["only"] == [TAG] for body in e.sent)
    after = p.totals(e.db)
    assert not after["provider_amendment"]
    assert after["qualification_usd"] == pytest.approx(12e-6)
    assert after["incurred_usd"] == pytest.approx(before["incurred_usd"] + 12e-6)
    assert after["reserved_usd"] == before["reserved_usd"]
    with p._conn(e.db) as con:
        assert p.tariff.active_route(con, ACTOR).tag == change.ORIGINAL
        assert trial.require(e.root, con, TAG) == proof
        assert {
            tuple(r)
            for r in con.execute(
                "SELECT harness_id,endpoint FROM paid_requests WHERE phase='qualification'"
            )
        } == {
            ("codex-cli", "responses"),
            ("native", "chat/completions"),
            ("langgraph", "chat/completions"),
        }
    study.snapshot(e.root, "candidate")
    with ZipFile(e.root / "backups/candidate.zip") as archive:
        assert all(
            trial.receipt_path(e.root, TAG, h).relative_to(e.root).as_posix()
            in archive.namelist()
            for h in trial.HARNESSES
        )
    approval = e.root / "amend.json"
    study.journal.save(approval, change.document(TAG, e.rid, after_block=1))
    target = trial.receipt_path(e.root, TAG, "native")
    original = target.read_bytes()
    target.write_bytes(original + b" ")
    with pytest.raises(p.PaidError, match="three candidate"):
        study.authorize_provider(e.root, e.design, approval)
    target.write_bytes(original)
    study.authorize_provider(e.root, e.design, approval)
    study.verify_provider_record(e.root, e.design)
    pending = report.build(e.root, e.design)["provider_transition"]
    assert (
        pending["first_new_ordinary_billing_id"] is None
        and pending["first_new_ordinary_utc"] is None
    )
    assert study.file_hash(e.root / "backups/block-01.zip") == frozen
    assert base.client(e.db, old.CASE).post_responses(base.BODY) == historic
    assert len(e.sent) == 12
    base.client(e.db, "calendar-book-03").post_responses(base.BODY)
    assert len(e.sent) == 13 and json.loads(e.sent[-1])["provider"]["only"] == [TAG]
    outcome = report.build(e.root, e.design)
    transition = outcome["provider_transition"]
    assert (
        transition["after_block"] == 1 and transition["mode"] == "sealed_block_boundary"
    )
    assert (
        transition["first_new_ordinary_billing_id"]
        == transition["through_request_id"] + 1
    )
    periods = {(r["phase"], r["route_tag"]): r for r in outcome["study_tariff_periods"]}
    assert periods["qualification", TAG]["physical_requests"] == 12
    assert periods["ordinary", TAG]["physical_requests"] == 1
    assert sum(
        r["incurred_usd"] for r in outcome["study_tariff_periods"]
    ) == pytest.approx(outcome["study_billing"]["incurred_usd"])
    assert sum(
        r["reserved_unsettled_usd"] for r in outcome["study_tariff_periods"]
    ) == pytest.approx(outcome["study_billing"]["reserved_unsettled_usd"])
    assert "after sealed block 1" in report.render(outcome)
    assert len(outcome["candidate_qualification"]) == 3
    assert all(row["task_passed"] for row in outcome["candidate_qualification"])
    assert all(row["attempts"] == 0 for row in outcome["qualification"])
    assert outcome["qualification_billing"]["incurred_usd"] == pytest.approx(12e-6)
    assert outcome["study_billing"]["incurred_usd"] == pytest.approx(
        p.totals(e.db)["incurred_usd"]
    )
    report.render(outcome)
    # A portable restore can omit archival zip files. The signed-off receipt
    # digest and the physical billing boundary remain authoritative.
    (e.root / "backups/block-01.zip").unlink()
    (e.root / "backups/block-01.sha256").unlink()
    updated = changed_software(
        e, monkeypatch, sources={"variant_a_study": "later repair"}
    )
    study.register_runtime(e.root, updated, "reviewed after the provider change")
    study.verify_provider_record(e.root, e.design)
    report.build(e.root, e.design)
    with monkeypatch.context() as local:
        local.setattr(study, "latest_qualification", lambda *_: {"passed": True})
        local.setattr(store, "rebuild", lambda *_: None)
        study.run_blocks(e.root, e.design, 1, stop_after_block=1)
        assert not (e.root / "backups/block-01.zip").exists()
    frozen_receipt = (
        study.arm_dir(e.root, *jobs[0][:3]) / "receipts" / (jobs[0][3] + ".json")
    )
    saved = frozen_receipt.read_bytes()
    frozen_receipt.write_bytes(saved + b" ")
    for check in (study.verify_provider_record, report.build):
        with pytest.raises(ValueError, match="Sealed provider prefix"):
            check(e.root, e.design)
    frozen_receipt.write_bytes(saved)
    # Existing ordinals replay normally. No new ordinal can debit a closed case.
    client = base.client(e.db, old.CASE)
    assert client.post_responses(base.BODY) == historic
    with pytest.raises(p.PaidError, match="sealed provider prefix"):
        client.post_responses(base.BODY)
    assert len(e.sent) == 13
    with sqlite3.connect(e.db) as con:
        rid, original_id = con.execute(
            "SELECT id,episode_id FROM paid_requests ORDER BY id DESC LIMIT 1"
        ).fetchone()
        con.execute(
            "UPDATE paid_requests SET episode_id=? WHERE id=?",
            ("different/scope/" + old.CASE, rid),
        )
    for check in (study.verify_provider_record, report.build):
        with pytest.raises(ValueError, match="Later ordinary billing"):
            check(e.root, e.design)
    with sqlite3.connect(e.db) as con:
        con.execute(
            "UPDATE paid_requests SET episode_id=? WHERE id=?", (original_id, rid)
        )
    revision = e.root / "protocol/revision-001.json"
    original_revision = revision.read_bytes()
    study.journal.save(
        revision, {**study.journal.read_json(revision), "previous_sha256": "wrong"}
    )
    for check in (study.verify_provider_record, report.build):
        with pytest.raises(ValueError, match="runtime chain"):
            check(e.root, e.design)
    revision.write_bytes(original_revision)
    target.unlink()
    with pytest.raises(p.PaidError, match="Incomplete provider"):
        study.verify_provider_record(e.root, e.design)


def test_partial_or_failed_trial_cannot_switch_or_repeat_but_old_route_continues(
    env, monkeypatch
):
    e = env
    e.bad = "native"
    for _ in range(2):
        with pytest.raises(RuntimeError, match="stopped without activation"):
            e.run()
    assert len(e.sent) == 8
    assert not trial.receipt_path(e.root, TAG, "langgraph").exists()
    with pytest.raises(p.PaidError, match="three candidate"):
        change.authorize(e.db, approval=change.document(TAG, e.rid))
    assert not p.totals(e.db)["provider_amendment"]
    sent = old.success(monkeypatch, "Baidu")
    base.client(e.db, "calendar-book-03").post_responses(base.BODY)
    assert json.loads(sent[0])["provider"]["only"] == [change.ORIGINAL]


@pytest.mark.parametrize("cap", ["QUAL", "ORDINARY", "HARD"])
def test_candidate_uses_each_existing_limit_before_first_send(env, monkeypatch, cap):
    # Existing technical or ordinary charges leave less than one full reservation.
    with sqlite3.connect(env.db) as con:
        con.execute(
            "UPDATE paid_requests SET phase=?,cost_pico=? WHERE id=957",
            ("qualification" if cap == "QUAL" else "ordinary", getattr(p, cap) - 1),
        )
        assert con.total_changes == 1
    before = p.totals(env.db)
    with pytest.raises(p.PaidError, match="Insufficient unreserved"):
        env.run()
    assert not env.sent and p.totals(env.db) == before


def test_unknown_trial_cost_blocks_old_and_new_routes(env, monkeypatch):
    def broken(*_):
        raise TimeoutError()

    monkeypatch.setattr(p, "_http_post", broken)
    before = p.totals(env.db)
    with pytest.raises(p.PaidError):
        env.run()
    after = p.totals(env.db)
    assert after["blocking_uncertain"] == 1
    assert after["reserved_usd"] > before["reserved_usd"]
    sent = old.success(monkeypatch, "Baidu")
    with pytest.raises(p.PaidError):
        base.client(env.db, "calendar-book-03").post_responses(base.BODY)
    assert not sent


def test_alternate_qualification_scope_is_closed_by_default_and_cannot_buy_ordinary_data(
    env,
):
    e = env
    scope = (
        trial.episode(TAG, "native"),
        1,
        "native",
        "qualification",
        ACTOR,
        "qualification",
    )
    with p._conn(e.db) as con, pytest.raises(p.PaidError):
        trial.selection(con, scope, ordinal=1, api="chat/completions")
    trial.start(
        e.db, trial.document(TAG), runtime=study.provider_runtimes(e.root, e.design)[0]
    )
    with p._conn(e.db) as con, pytest.raises(p.PaidError, match="No active"):
        trial.selection(con, scope, ordinal=1, api="chat/completions")
    with p._conn(e.db) as con, trial.permit(e.db, TAG, "native"):
        for changed, ordinal, api in [
            (scope, -1, "chat/completions"),
            (scope, 1, "responses"),
            (scope, 3, "chat/completions"),
            ((*scope[:-1], "ordinary"), 1, "chat/completions"),
            ((scope[0], 2, *scope[2:]), 1, "chat/completions"),
        ]:
            with pytest.raises(p.PaidError):
                trial.selection(con, changed, ordinal=ordinal, api=api)


def test_identified_trial_refusal_keeps_reserve_and_allows_only_existing_route(
    env, monkeypatch
):
    def reject(_, api, wire):
        assert json.loads(wire)["provider"]["only"] == [TAG]
        data = {
            "id": "gen-probe-429",
            "error": {
                "code": 429,
                "metadata": {
                    "provider_name": "CoreWeave",
                    "limit_source": "upstream_provider_shared_pool",
                },
            },
        }
        return (
            429,
            data,
            p._wire_evidence(
                {"content-type": "application/json"},
                json.dumps(data).encode(),
                data,
                429,
            ),
        )

    monkeypatch.setattr(p, "_http_post", reject)
    before = p.totals(env.db)
    with pytest.raises(p.PaidError):
        env.run()
    assert p.totals(env.db)["blocking_uncertain"] == 1
    assert (
        p.reconcile_pending_429(env.db, api_key=old.KEY)["status"] == "quarantined_429"
    )
    after = p.totals(env.db)
    assert after["blocking_uncertain"] == 0
    assert after["reserved_usd"] == pytest.approx(before["reserved_usd"] + 0.13722112)
    with p._conn(env.db) as con:
        row = con.execute(
            "SELECT * FROM paid_requests ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert p._strong_negative(con, row)
        assert row["cost_pico"] is None
        assert not p.retryable_429(env.db, row["id"])
    env.clock[0] += 120
    sent = old.success(monkeypatch, "Baidu")
    with pytest.raises(RuntimeError, match="stopped without activation"):
        env.run()
    base.client(env.db, "calendar-book-03").post_responses(base.BODY)
    assert len(sent) == 1 and json.loads(sent[0])["provider"]["only"] == [
        change.ORIGINAL
    ]


@pytest.mark.parametrize("mode", ["same_day", "midnight", "changed_cli_context"])
def test_resume_ready_codex_turn_validates_wire_and_does_not_buy_it_again(
    env, monkeypatch, mode
):
    original = study.journal.save
    path = trial.receipt_path(env.root, TAG, "codex-cli")

    def stopped(target, record):
        original(target, record)
        if target == path and record.get("status") == "ready":
            raise InterruptedError("after first persisted turn")

    monkeypatch.setattr(study.journal, "save", stopped)
    with pytest.raises(InterruptedError):
        env.run()
    assert len(env.sent) == 2
    monkeypatch.setattr(study.journal, "save", original)
    if mode == "midnight":
        env.clock[0] += 86400
        with pytest.raises(p.PaidError, match="crossed the UTC date"):
            env.run()
        assert len(env.history) == 1 and len(env.sent) == 2
        assert not p.totals(env.db)["provider_amendment"]
        return
    if mode == "changed_cli_context":
        # The same-day wall-clock guard alone cannot authenticate CLI output.
        # Exercise the real sealed response reader with a changed injected date.
        env.cli_date = "1999-01-01"
        with pytest.raises(ValueError, match="differs from its settled ordinal"):
            env.run()
        assert len(env.sent) == 2
        return
    proof = env.run()
    assert proof["receipts"]["codex-cli"]["settled"] == 4
    assert len(env.history) == 7 and len(env.sent) == 12


def test_unavailable_responses_adapter_does_not_promote_or_retry_candidate(
    env, monkeypatch
):
    seen = []

    def unsupported(_, api, wire):
        seen.append((api, json.loads(wire)["provider"]["only"]))
        return (
            404,
            {
                "error": {
                    "code": 404,
                    "message": "No endpoints found that support tool use",
                }
            },
            None,
        )

    monkeypatch.setattr(p, "_http_post", unsupported)
    with pytest.raises(p.PaidError, match="HTTP 404"):
        env.run()
    assert seen == [("responses", [TAG])]
    assert p.totals(env.db)["blocking_uncertain"] == 0
    with pytest.raises(RuntimeError, match="stopped without activation"):
        env.run()
    assert len(seen) == 1
    sent = old.success(monkeypatch, "Baidu")
    base.client(env.db, "calendar-book-03").post_responses(base.BODY)
    assert json.loads(sent[0])["provider"]["only"] == [change.ORIGINAL]


def changed_software(env, monkeypatch, **updates):
    before = study.journal.read_json(env.root / "protocol/main.json")
    current = {**before, **updates}
    old.install_software(env.root, env.design, monkeypatch, current)
    return current


@pytest.mark.parametrize("change_field", ["cli", "design", "source", "unapproved"])
def test_reject_nonregistered_software_before_first_payment(
    env, monkeypatch, change_field
):
    update = {
        "cli": {"cli": "unapproved-cli"},
        "design": {"design": "different-study"},
        "source": {"sources": {"another_actor": "unsafe"}},
        "unapproved": {"sources": {"variant_a_study": "pending-review"}},
    }[change_field]
    changed_software(env, monkeypatch, **update)
    repair = None if change_field == "unapproved" else "reviewed transport only"
    with pytest.raises(ValueError, match="Unregistered runtime"):
        study.qualify_provider(env.root, env.design, env.path, repair=repair)
    assert not env.sent
    with p._conn(env.db) as con:
        assert not trial._read(con, trial.GRANT + TAG)


def test_qualified_runtime_cannot_change_before_activation(env, monkeypatch):
    software = changed_software(
        env, monkeypatch, sources={"variant_a_study": "reviewed"}
    )
    proof = study.qualify_provider(
        env.root, env.design, env.path, repair="approved change"
    )
    assert proof["runtime"] == {
        "revision": 1,
        "software_sha256": study.journal.digest(software),
    }
    path = env.root / "authorize.json"
    study.journal.save(path, change.document(TAG, env.rid))
    changed_software(env, monkeypatch, cli="unapproved-cli")
    with pytest.raises(ValueError, match="Unregistered runtime"):
        study.authorize_provider(
            env.root, env.design, path, repair="reviewed transport only"
        )
    changed_software(env, monkeypatch, sources={"variant_a_study": "later"})
    with pytest.raises(p.PaidError, match="runtime changed"):
        study.authorize_provider(
            env.root, env.design, path, repair="second approved change"
        )
    assert p.totals(env.db)["provider_amendment"] is None
    assert len(env.sent) == 12


def test_ready_checkpoint_refuses_even_an_approved_later_build(env, monkeypatch):
    write = study.journal.save
    path = trial.receipt_path(env.root, TAG, "codex-cli")

    def stop(target, record):
        write(target, record)
        if target == path and record.get("status") == "ready":
            raise InterruptedError("pause after one complete turn")

    monkeypatch.setattr(study.journal, "save", stop)
    with pytest.raises(InterruptedError):
        env.run()
    monkeypatch.setattr(study.journal, "save", write)
    changed_software(env, monkeypatch, sources={"variant_a_study": "reviewed"})
    with pytest.raises(p.PaidError, match="runtime changed"):
        study.qualify_provider(env.root, env.design, env.path, repair="reviewed")
    assert len(env.sent) == 2 and len(env.history) == 1


def test_boundary_and_urgent_approval_are_explicit_and_disjoint():
    normal = change.document(TAG, 2284, after_block=1)
    urgent = change.document(TAG, 2284)
    assert normal["only_after_boundary"] and not normal["one_final_transfer_after_four"]
    assert normal["mode"] == "sealed_block_boundary"
    assert not urgent["only_after_boundary"] and urgent["one_final_transfer_after_four"]
    assert urgent["mode"] == "urgent_rate_incident"
