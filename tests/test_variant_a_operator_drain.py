"""Stop only a matching local dispatcher, index both active futures, and resume the same arms."""

import json
import sqlite3
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import pytest
import test_variant_a_waves as gpu

from tcin_harness.remote_advisor import AdvisorQueue
from testing.bench import journal
from testing.bench import variant_a_store as store
from testing.bench import variant_a_study as study
from testing.bench import variant_a_waves as waves
from testing.bench.variant_a_design import FROZEN
from testing.bench.variant_a_drain import (
    DispatcherControl,
    OperatorDrain,
    request_drain,
)

local_supervisor = gpu.local_supervisor


@pytest.mark.parametrize("fail", [False, True])
def test_cli_drain_indexes_active_futures_and_restores_exact_cost(
    tmp_path, local_supervisor, fail
):
    design = journal.read_json(FROZEN)
    actor = design["config"]["actors"][0]["id"]
    jobs = [(actor, "native", "silence", c) for c in design["blocks"][0][:4]]
    paid = tmp_path / "billing.sqlite3"
    with sqlite3.connect(paid) as db:
        db.execute(
            "CREATE TABLE fixture_payments(case_id TEXT PRIMARY KEY, cost_units INTEGER)"
        )
    accept = threading.Barrier(3)
    release = threading.Event()
    entered = threading.Event()
    first = [True]
    calls = Counter()
    published = []
    q = AdvisorQueue(tmp_path / "advisor")

    def execute(job):
        case = job[-1]
        with sqlite3.connect(paid) as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute(
                "SELECT 1 FROM fixture_payments WHERE case_id=?", (case,)
            ).fetchone():
                calls[case] += 1
                db.execute("INSERT INTO fixture_payments VALUES (?,11)", (case,))
        if first[0]:
            assert job in jobs[:2]
            accept.wait(timeout=10)
            assert release.wait(timeout=15)
        status = "completed"
        grade = {
            "status": "completed",
            "grade": {"success": True, "checks": {"workspace_state": True}},
        }
        turns = [grade, grade]
        extra = {}
        if first[0] and job == jobs[1]:
            if fail:
                status = "infrastructure_error"
                extra = {"problem": "PaidError"}
                turns = [{"status": "infrastructure_error", "error_class": "PaidError"}]
            else:
                status = "awaiting_gpu"
                q.submit([{"id": "local-state", "tier": "qwen3-8b"}])
                extra = {"wave_checkpoint": {"request_id": "local-state"}}
                turns = [
                    {"status": "infrastructure_error", "error_class": "AdvisorDeferred"}
                ]
        r = {
            "id": case,
            "family": case.rsplit("-", 1)[0],
            "turns": turns,
            "status": status,
            "success": status == "completed",
            **extra,
        }
        path = tmp_path / store._path(job)
        journal.durable_directory(path.parent)
        journal.save(path, r)
        return r

    def index(path, job, r):
        store.index_episode(path, job, r)
        published.append((job[-1], r["status"]))

    def dispatch():
        with (
            journal.run_lock(tmp_path / "dispatcher"),
            DispatcherControl(tmp_path, design) as ctl,
        ):
            entered.set()
            try:
                return waves.schedule(
                    tmp_path,
                    design,
                    1,
                    2,
                    jobs,
                    execute,
                    index,
                    study.announce,
                    control=ctl,
                    poll=0.01,
                )
            except OperatorDrain as stop:
                study.finish_operator_drain(tmp_path, design, ctl, stop)
                return "operator_drain"

    def command(target):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "testing.bench.variant_a_study",
                "drain",
                "--study",
                str(tmp_path),
                "--pid",
                str(target["pid"]),
                "--run-id",
                target["run_id"],
                "--design-sha256",
                target["design_sha256"],
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )

    with ThreadPoolExecutor(max_workers=1) as processes:
        task = processes.submit(dispatch)
        assert entered.wait(timeout=2)
        accept.wait(timeout=10)
        identity = journal.read_json(tmp_path / "dispatcher/active.json")
        with (
            pytest.raises(ValueError, match="Another process"),
            journal.run_lock(tmp_path / "dispatcher"),
        ):
            pytest.fail("A concurrent dispatcher acquired the original lease")
        try:
            assert command({**identity, "pid": identity["pid"] + 1}).returncode
            assert command({**identity, "run_id": "0" * 32}).returncode
            assert command({**identity, "design_sha256": "0" * 64}).returncode
            one = command(identity)
            assert one.returncode == 0, one.stderr
            assert json.loads(command(identity).stdout) == json.loads(one.stdout)
            assert json.loads(one.stdout)["target"] == identity
            assert not published and not task.done()
        finally:
            release.set()
        if fail:
            with pytest.raises(RuntimeError, match="infrastructure holds"):
                task.result(timeout=15)
        else:
            assert task.result(timeout=15) == "operator_drain"
    assert command(identity).returncode
    assert (
        len(published) == 2 and len(calls) == 2 and store.check(tmp_path, design)["ok"]
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    receipt = next(e for e in events if e["event"] == "operator_drain")
    assert receipt["known_this_scan"] == 1 and receipt["index_ok"]
    assert bool(receipt["holds"]) == fail
    assert receipt["target"] == identity and not any(
        e["event"] == "block_end" for e in events
    )
    tag = receipt["snapshot"]
    backup = tmp_path / "backups" / (tag + ".zip")
    assert study.file_hash(backup) == receipt["snapshot_sha256"]
    with ZipFile(backup) as z:
        assert (
            z.testzip() is None
            and json.loads(z.read(tag + ".json"))["holds"] == receipt["holds"]
        )
        assert str(store._path(jobs[0])) in z.namelist()
        assert str(store._path(jobs[1])) in z.namelist()
        assert all(str(store._path(j)) not in z.namelist() for j in jobs[2:])
        assert {"outcomes.sqlite3", "billing.sqlite3", "advisor/remote.sqlite3"} <= set(
            z.namelist()
        )
    first[0] = False
    if not fail:
        assert q.read(["local-state"]) == {"local-state": (None, None)}
        gpu.populate(q)
    with (
        journal.run_lock(tmp_path / "dispatcher"),
        DispatcherControl(tmp_path, design) as new,
    ):
        assert new.identity["run_id"] != identity["run_id"] and not new.requested()
        with pytest.raises(ValueError):
            request_drain(
                tmp_path, design, pid=identity["pid"], run_id=identity["run_id"]
            )
        assert waves.schedule(
            tmp_path,
            design,
            1,
            2,
            jobs,
            execute,
            index,
            study.announce,
            control=new,
            poll=0.01,
        ) == (4, [])
    assert calls == {j[-1]: 1 for j in jobs}
    with sqlite3.connect(paid) as db:
        assert (
            db.execute("SELECT sum(cost_units) FROM fixture_payments").fetchone()[0]
            == 44
        )


def test_drain_before_first_job_can_checkpoint_without_an_outcome_db(tmp_path):
    design = journal.read_json(FROZEN)
    with (
        journal.run_lock(tmp_path / "dispatcher"),
        DispatcherControl(tmp_path, design) as control,
    ):
        request_drain(
            tmp_path,
            design,
            pid=control.identity["pid"],
            run_id=control.identity["run_id"],
        )
        with pytest.raises(OperatorDrain) as stop, control.block_boundary(1, 0, []):
            pytest.fail("A block seal cannot start after an accepted request")
        study.finish_operator_drain(tmp_path, design, control, stop.value)
    assert store.check(tmp_path, design)["ok"]
    assert not list((tmp_path / "backups").glob("block-*.zip"))


def test_infrastructure_hold_during_drain_does_not_restart_managed_block(
    tmp_path, monkeypatch
):
    design = journal.read_json(FROZEN)
    holds = [
        ["actor", "native", "silence", "case", "infrastructure_error", "PaidError"]
    ]
    with (
        journal.run_lock(tmp_path / "dispatcher"),
        DispatcherControl(tmp_path, design) as control,
    ):

        def finish(*args, **kw):
            request_drain(
                tmp_path,
                design,
                pid=control.identity["pid"],
                run_id=control.identity["run_id"],
            )
            return 2, holds

        monkeypatch.setattr(study, "run_block", finish)
        monkeypatch.setattr(
            study, "wait_for_provider", lambda *a, **kw: pytest.fail("Unexpected retry")
        )
        with pytest.raises(OperatorDrain) as stop:
            study.managed_block(
                tmp_path, design, 1, 2, True, control=control, gpu_waves=True
            )
    assert stop.value.holds == holds
