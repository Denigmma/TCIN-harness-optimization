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


def test_ready_receipt_survives_restart_without_network(tmp_path):
    job = ("qwen/qwen3-14b", "native", "silence", "case-01")
    folder = arm_dir(tmp_path, *job[:3]) / "receipts"
    journal.durable_directory(folder)
    rec = {"id": job[-1], "status": "completed", "turns": [], "success": False}
    journal.save(folder / (job[-1] + ".json"), rec)
    assert run_job(tmp_path, job, {}, {}, 1) == rec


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
