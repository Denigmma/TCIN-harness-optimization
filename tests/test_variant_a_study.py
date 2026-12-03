"""Check balanced scheduling, durable snapshots and disjoint qualification accounting."""

import sqlite3
from zipfile import ZipFile

import pytest

from testing.bench import journal
from testing.bench.variant_a_design import FROZEN, ordered_jobs, short_report
from testing.bench.variant_a_runner import arm_dir, run_job
from testing.bench.variant_a_study import (
    block_costs,
    consented_cells,
    forecast,
    gpu_evidence,
    old_cuda_evidence,
    snapshot,
    validate_registry,
    was_admitted,
)


def test_frozen_balanced_prefix_and_paired_case_order():
    design = journal.read_json(FROZEN)
    validate_registry(design)
    assert old_cuda_evidence(design)["cuda"]
    assert short_report(design)["episodes"] == 3600
    assert len(consented_cells(design)) == 15
    seen = set()
    for block, samples in enumerate(design["blocks"], 1):
        jobs = ordered_jobs(design, block)
        assert len(jobs) == len(set(jobs)) == 450
        for model, harness in consented_cells(design):
            groups = [
                {i for m, h, c, i in jobs if (m, h, c) == (model, harness, alias)}
                for alias in design["config"]["conditions"]
            ]
            assert all(group == set(samples) for group in groups)
        assert seen.isdisjoint(samples)
        seen.update(samples)
    assert len(seen) == 80


def test_forecast_uses_larger_latest_or_historical_mean_per_cell():
    hist = [{"a": 2, "b": 1}, {"a": 1, "b": 2}]
    assert forecast(hist) == 1.25 * (1.5 + 2)
    with pytest.raises(ValueError):
        forecast([])


def test_only_same_durably_admitted_block_survives_restart(tmp_path):
    design = {"blocks": [["a"], ["b"], ["c"]]}
    (tmp_path / "protocol").mkdir()
    journal.save(tmp_path / "protocol/main.json", {"design": journal.digest(design)})
    events = tmp_path / "events.jsonl"
    assert not was_admitted(tmp_path, design, 2)
    events.write_bytes(b'{"event":"block_start","block":2,"cases":["b"]}\n{"event":')
    assert was_admitted(tmp_path, design, 2)
    assert not was_admitted(tmp_path, design, 3)
    with pytest.raises(ValueError, match="another study design"):
        was_admitted(tmp_path, {"blocks": [["b"], ["a"], ["c"]]}, 2)
    events.write_bytes(b'{"event":"block_start","block":2,"cases":["c"]}\n')
    with pytest.raises(ValueError, match="different cases"):
        was_admitted(tmp_path, design, 2)


@pytest.mark.parametrize("resumed", [False, True])
def test_cost_boundary_after_partial_spend(tmp_path, monkeypatch, resumed):
    from testing.bench import variant_a_store as store
    from testing.bench import variant_a_study as study

    design = journal.read_json(FROZEN)
    (tmp_path / "protocol").mkdir()
    journal.save(tmp_path / "protocol/main.json", {"design": journal.digest(design)})
    if resumed:
        study.announce(tmp_path, "block_start", block=2, cases=design["blocks"][1])
    model, harness, condition = "qwen/qwen3-14b", "native", "silence"
    first, second = [x[0] for x in design["blocks"][:2]]
    base = arm_dir(tmp_path, model, harness, condition) / "receipts"
    base.mkdir(parents=True)
    journal.save(base / (first + ".json"), {"status": "completed"})
    monkeypatch.setattr(study, "latest_qualification", lambda *args: {"passed": True})
    monkeypatch.setattr(study, "fingerprint", lambda *args: {})
    monkeypatch.setattr(study, "register_runtime", lambda *args: None)
    monkeypatch.setattr(store, "rebuild", lambda *args: None)
    monkeypatch.setattr(study, "snapshot", lambda *args: None)
    monkeypatch.setattr(study, "ready_worker", lambda *args: True)
    monkeypatch.setattr(
        study,
        "ordered_jobs",
        lambda _, b: [(model, harness, condition, first if b == 1 else second)],
    )

    def projected_history(*args, project):
        assert project
        return [{"cell": 15.72312915}]

    monkeypatch.setattr(study, "block_costs", projected_history)
    monkeypatch.setattr(
        study,
        "wait_for_provider",
        lambda *args: {
            "incurred_usd": 27.0,
            "reserved_usd": 0.05,
        },
    )

    class ReachedDispatch(Exception):
        pass

    def dispatch(*args):
        raise ReachedDispatch

    monkeypatch.setattr(study, "managed_block", dispatch)
    if resumed:
        with pytest.raises(ReachedDispatch):
            study.run_blocks(tmp_path, design, workers=1)
    else:
        study.run_blocks(tmp_path, design, workers=1)
        assert '"event": "cost_stop"' in (tmp_path / "events.jsonl").read_text()


def test_ready_receipt_survives_restart_without_network(tmp_path):
    job = ("qwen/qwen3-14b", "native", "silence", "case-01")
    folder = arm_dir(tmp_path, *job[:3]) / "receipts"
    journal.durable_directory(folder)
    rec = {"id": job[-1], "status": "completed", "turns": [], "success": False}
    journal.save(folder / (job[-1] + ".json"), rec)
    assert run_job(tmp_path, job, {}, {}, 1) == rec


def test_approval_scope_and_durable_amendment(tmp_path, monkeypatch):
    """Refuse a different cap before activation and archive the approved decision."""
    from tcin_harness import paid_transport as billing
    from testing.bench.variant_a_study import authorize_price

    design = journal.read_json(FROZEN)
    plan_hash = journal.digest(design)
    journal.durable_directory(tmp_path / "protocol")
    journal.save(tmp_path / "protocol/main.json", {"design": plan_hash})
    approval = billing.price_approval_document()
    calls = []

    def activate(db, *, request_id, approval):
        calls.append((request_id, approval))
        return {
            "status": "price_recovery_authorized",
            "request_id": request_id,
            "rate_sha256": "a" * 64,
            "input_rate": "0.30",
            "output_rate": "1.20",
            "approval_sha256": journal.digest(approval),
        }

    monkeypatch.setattr(billing, "authorize_price_recovery", activate)
    path = tmp_path / "approval.json"
    journal.save(path, {**approval, "ordinary_usd": 37})
    with pytest.raises(ValueError, match="scope or budget"):
        authorize_price(tmp_path, design, path)
    assert not calls
    journal.save(path, approval)
    authorize_price(tmp_path, design, path)
    assert calls == [(956, approval)]
    record = journal.read_json(tmp_path / "protocol/baidu-price-amendment.json")
    assert record["design_sha256"] == plan_hash
    assert record["approval"] == approval
    assert record["decision"]["approval_sha256"] == journal.digest(approval)
    with ZipFile(next((tmp_path / "backups").glob("*.zip"))) as archive:
        assert "protocol/baidu-price-amendment.json" in archive.namelist()


def test_forward_costs_leave_billed_totals_intact(tmp_path, monkeypatch):
    """Reprice only the planning view, including a mix of old and current receipts."""
    from tcin_harness import paid_transport as billing
    from tcin_harness.paid_price_refusal import ACTOR

    design = journal.read_json(FROZEN)
    cell = (ACTOR, "native", "silence")
    case = design["blocks"][0][0]
    with sqlite3.connect(tmp_path / "billing.sqlite3") as db:
        db.execute(
            "CREATE TABLE paid_requests(actor_id,harness_id,condition,episode_id,"
            "cost_pico,phase,id,input_tokens,output_tokens,status)"
        )
        db.executemany(
            "INSERT INTO paid_requests VALUES (?,?,?,?,?,'ordinary',?,1000000,0,'settled')",
            [(*cell, case, 50_700_000_000, 1), (*cell, case, 300_000_000_000, 2)],
        )
    route = object()
    monkeypatch.setattr(billing, "active_route", lambda db, actor: route)

    def projected(db, row, **kwargs):
        assert kwargs["route"] is route
        return max(row["cost_pico"], row["input_tokens"] * 300_000)

    monkeypatch.setattr(billing, "projected_cost_pico", projected)
    assert block_costs(tmp_path, design, 1, project=True)[0][cell] == pytest.approx(
        0.60
    )
    assert block_costs(tmp_path, design, 1)[0][cell] == pytest.approx(0.3507)


def test_snapshot_restores_committed_sql_and_receipt_without_touching_original(
    tmp_path,
):
    design = journal.read_json(FROZEN)
    case = design["blocks"][0][0]
    db = tmp_path / "billing.sqlite3"
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE paid_requests(actor_id,harness_id,condition,episode_id,cost_pico,phase)"
        )
        con.executemany(
            "INSERT INTO paid_requests VALUES(?,?,?,?,?,?)",
            [
                (
                    "qwen/qwen3-14b",
                    "native",
                    "silence",
                    "prefix/" + case,
                    170000000000,
                    "ordinary",
                ),
                (
                    "qwen/qwen3-14b",
                    "native",
                    "silence",
                    "other/" + case,
                    900000000000,
                    "qualification",
                ),
            ],
        )
    folder = arm_dir(tmp_path, "qwen/qwen3-14b", "native", "silence") / "receipts"
    journal.durable_directory(folder)
    journal.save(folder / (case + ".json"), {"id": case, "status": "completed"})
    snapshot(tmp_path, "first")
    snapshot(tmp_path, "first")
    assert (
        block_costs(tmp_path, design, 1)[0]["qwen/qwen3-14b", "native", "silence"]
        == 0.17
    )
    with ZipFile(tmp_path / "backups/first.zip") as archive:
        fresh = tmp_path / "restored"
        archive.extractall(fresh)
    assert (
        journal.read_json(fresh / folder.relative_to(tmp_path) / (case + ".json"))["id"]
        == case
    )
    assert block_costs(fresh, design, 1) == block_costs(tmp_path, design, 1)
    (tmp_path / "backups/first.sha256").write_text("different")
    with pytest.raises(ValueError, match="digest"):
        snapshot(tmp_path, "first")


def test_no_live_permission_from_an_unfinished_gpu_smoke(tmp_path):
    journal.save(tmp_path / "current.json", {"phase": "submitted"})
    with pytest.raises(RuntimeError, match="pending"):
        gpu_evidence({}, tmp_path)


def test_dispatch_requires_recent_contact_and_both_warm_tiers(tmp_path):
    import time

    from testing.bench.variant_a_study import ready_worker

    design = journal.read_json(FROZEN)
    home = tmp_path / "advisor"
    journal.durable_directory(home)
    record = {
        "phase": "connected",
        "last_seen": time.time(),
        "warmed_tiers": ["harrier-0.6b"],
    }
    journal.save(home / "current.json", record)
    assert not ready_worker(tmp_path, design)
    record["warmed_tiers"].append("qwen3-8b")
    journal.save(home / "current.json", record)
    assert ready_worker(tmp_path, design)
    record["last_seen"] -= 180
    journal.save(home / "current.json", record)
    assert not ready_worker(tmp_path, design)


def test_combined_gpu_gate_checks_version_weights_and_both_predictors(tmp_path):
    from scripts.remote_advisor_kaggle import PREDICTION_HASH
    from testing.bench.variant_a_study import combined_gpu_evidence, file_hash

    design = journal.read_json(FROZEN)
    identities = {
        "version": 2,
        "session": "synthetic-session",
        "worker_public": "test-public",
    }
    tiers = list(design["checkpoints"])
    rec = {
        **identities,
        "predictor_source": PREDICTION_HASH,
        "wave_sizes": [2, 2],
        "distinct_states": 2,
        "checkpoint_files_sha256": {
            t: journal.digest(design["checkpoints"][t]["sha256"]) for t in tiers
        },
        "predictions": [
            {
                "id": str(i),
                "tier": tiers[i % 2],
                "predictor_seconds": 0.1,
                "gpu": "fixture",
            }
            for i in range(4)
        ],
    }
    smoke = tmp_path / "smoke"
    local = tmp_path / "advisor/sessions" / identities["session"]
    for folder in (smoke, local):
        journal.durable_directory(folder)
        journal.save(folder / "verified-smoke.json", rec)
    current = {
        **identities,
        "prewarm_receipt_sha256": file_hash(local / "verified-smoke.json"),
    }
    assert combined_gpu_evidence(tmp_path, design, smoke, current)[
        "verified_states"
    ] == dict.fromkeys(tiers, 2)
    with pytest.raises(ValueError, match="identify"):
        combined_gpu_evidence(tmp_path, design, smoke, {**current, "version": 3})
    journal.save(local / "verified-smoke.json", {**rec, "predictions": []})
    with pytest.raises(ValueError, match="share"):
        combined_gpu_evidence(tmp_path, design, smoke, current)


def test_operational_repair_preserves_first_registration_and_rejects_science_changes(
    tmp_path,
):
    from testing.bench.variant_a_study import register_runtime

    before = {
        "sources": {"variant_a_runner": "old", "variant_a_design": "frozen"},
        "design": "panel",
        "cli": "stable",
    }
    register_runtime(tmp_path, before)
    with sqlite3.connect(tmp_path / "billing.sqlite3") as db:
        db.execute("create table paid_requests(id integer,phase text)")
        db.execute("insert into paid_requests values(65,'ordinary')")
    after = {
        **before,
        "sources": {**before["sources"], "variant_a_runner": "recovered"},
    }
    with pytest.raises(ValueError, match="Unregistered"):
        register_runtime(tmp_path, after)
    register_runtime(tmp_path, after, "Tested safe response replay after a rate limit")
    assert journal.read_json(tmp_path / "protocol/main.json") == before
    revision = journal.read_json(tmp_path / "protocol/revision-001.json")
    assert revision["runtime"] == after and revision["through_billing_id"] == 65
    register_runtime(tmp_path, after)
    with pytest.raises(ValueError, match="Unregistered"):
        register_runtime(tmp_path, {**after, "design": "different cases"}, "retry")


def test_operator_snapshot_keeps_old_and_file_results_without_live_authority(tmp_path):
    """Keep the pinned Kaggle version and receipts but leave the next lease independent."""
    queue = tmp_path / "advisor"
    old = queue / "sessions" / ("a" * 32)
    current = queue / "sessions" / ("b" * 32)
    historical = {"version": 2, "worker_public": "old-key"}
    manifest = {"version": 12, "transport": "kaggle-private-files-v1"}
    for directory in (old, current):
        directory.mkdir(parents=True)
    journal.save(old / "verified-smoke.json", historical)
    journal.save(current / "packet-manifest.json", manifest)
    journal.save(current / "controller.json", manifest)
    journal.save(current / "remote-advisor.json", {"terminal": True})
    journal.save(queue / "current.json", manifest)
    for name in ("wave-identity.json", "wave-supervisor.json", "wave-frontier.json"):
        journal.save(queue / name, {})
    snapshot(tmp_path, "migration")
    restored = tmp_path / "copy"
    with ZipFile(tmp_path / "backups/migration.zip") as archive:
        archive.extractall(restored)
    assert (
        journal.read_json(restored / old.relative_to(tmp_path) / "verified-smoke.json")
        == historical
    )
    assert (
        journal.read_json(
            restored / current.relative_to(tmp_path) / "packet-manifest.json"
        )
        == manifest
    )
    assert journal.read_json(restored / "advisor/current.json") == manifest
    assert not list((restored / "advisor").glob("wave-*.json"))


def test_file_revision_pins_dispatcher_and_worker_preserving_earlier_design(
    tmp_path, monkeypatch
):
    """Cover the exact transport migration in registration and both software gates."""
    from testing.bench import variant_a_study as study

    monkeypatch.setattr(
        study.subprocess, "check_output", lambda *args, **kwargs: "same-cli"
    )
    design = journal.read_json(FROZEN)
    current = study.fingerprint(design)
    changed = {
        "variant_a_study",
        "testing/bench/variant_a_waves.py",
        "src/tcin_harness/remote_advisor_crypto.py",
        "src/tcin_harness/remote_advisor_worker.py",
        "scripts/remote_advisor_kaggle.py",
        "scripts/remote_advisor_verify.py",
        "scripts/remote_advisor.py",
        "scripts/remote_advisor_supervisor.py",
    }
    added = {"notebooks/remote-advisor.ipynb", "scripts/remote_advisor_batch.py"}
    assert changed | added <= set(current["sources"])
    before = {
        **current,
        "sources": {
            k: "previous" if k in changed else v
            for k, v in current["sources"].items()
            if k not in added
        },
    }
    study.register_runtime(tmp_path, before)
    with sqlite3.connect(tmp_path / "billing.sqlite3") as db:
        db.execute("create table paid_requests(id integer,phase text)")
        db.execute("insert into paid_requests values(2153,'ordinary')")
    with pytest.raises(ValueError, match="Unregistered"):
        study.register_runtime(tmp_path, current)
    study.register_runtime(tmp_path, current, "Switch to private Kaggle file versions")
    revision = journal.read_json(tmp_path / "protocol/revision-001.json")
    assert revision["changed"] == sorted(changed | added)
    assert revision["through_billing_id"] == 2153
    assert journal.read_json(tmp_path / "protocol/main.json") == before
    altered = {
        **current,
        "sources": {**current["sources"], "variant_a_design": "changed"},
    }
    with pytest.raises(ValueError, match="Unregistered"):
        study.register_runtime(tmp_path, altered, "Change panel")


def test_ordinary_cli_refuses_legacy_gpu_mode_before_accessing_study(
    monkeypatch, tmp_path
):
    """Reject the former synchronous path before opening any ledger."""
    import sys

    from testing.bench import variant_a_study as study

    path = tmp_path / "uncreated"
    monkeypatch.setattr(
        sys, "argv", ["variant_a_study", "run", "--live", "--study", str(path)]
    )
    with pytest.raises(SystemExit) as failure:
        study.main()
    assert failure.value.code == 2 and not path.exists()
