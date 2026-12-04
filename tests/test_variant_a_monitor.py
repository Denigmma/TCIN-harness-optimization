"""Exercise the offline monitor on isolated SQLite snapshots and real file locks."""

import fcntl
import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from types import SimpleNamespace

import pytest

from scripts import variant_a_monitor as watch

NOW = 20000
P = watch.PICO


def sql(path, statement, rows=()):
    with closing(sqlite3.connect(path)) as db, db:
        if rows:
            db.executemany(statement, rows)
        else:
            db.executescript(statement)


def event(study, name, **fields):
    with (study / "events.jsonl").open("a") as f:
        f.write(json.dumps({"event": name, "utc": NOW, **fields}) + "\n")


@contextmanager
def lease(path):
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


@contextmanager
def running(study):
    with (
        lease(study / "dispatcher/.run.lock"),
        lease(study / "dispatcher/wave-owner.lock"),
    ):
        yield


@pytest.fixture
def study(tmp_path, monkeypatch):
    for sub in ("dispatcher", "backups", "advisor"):
        (tmp_path / sub).mkdir()
    design = {"blocks": [["case"]], "jobs_per_block": 2}
    identity = {
        "pid": 44,
        "run_id": "private-identity",
        "design_sha256": watch.evidence.digest(design),
    }
    (tmp_path / "dispatcher/active.json").write_text(json.dumps(identity))
    event(tmp_path, "block_end", block=1, completed=0, holds=[["past-failure"]])
    event(tmp_path, "ordinary_dispatcher", identity=identity)
    sql(
        tmp_path / "billing.sqlite3",
        """
        CREATE TABLE paid_metadata(key TEXT,value TEXT);
        CREATE TABLE paid_requests(id INTEGER PRIMARY KEY,phase TEXT,status TEXT,
            created_utc REAL,cost_pico INTEGER,reserved_pico INTEGER,error_code TEXT,generation_id TEXT);
        CREATE TABLE paid_audits(id INTEGER PRIMARY KEY,request_id INTEGER,event TEXT,
            details_json TEXT,created_utc REAL);
        INSERT INTO paid_audits VALUES (1,1,'bounded_429_hold','{}',10);
    """,
    )
    sql(
        tmp_path / "outcomes.sqlite3",
        """
        CREATE TABLE episodes(case_id TEXT,status TEXT);
        INSERT INTO episodes VALUES('case','actor_failure');
    """,
    )
    sql(
        tmp_path / "advisor/remote.sqlite3",
        """
        CREATE TABLE jobs(result TEXT,error TEXT);
        INSERT INTO jobs VALUES(NULL,'abandoned synthetic prewarm'),(NULL,NULL);
    """,
    )
    monkeypatch.setattr(watch, "metal", lambda *_: 3)
    return watch.Watch(tmp_path, design)


def requests(study, rows):
    sql(
        study / "billing.sqlite3",
        "INSERT INTO paid_requests VALUES(?,?,?,?,?,?,?,'fixture-id')",
        rows,
    )


def test_parallel_holds_and_history(study):
    root = study.study
    rows = [
        (i, "ordinary", "in_flight", NOW - i, None, P // 100, None)
        for i in range(1, 31)
    ]
    rows.extend(
        [
            (31, "qualification", "settled", 10, P // 2, P, None),
            (32, "ordinary", "quarantined_429", 10, None, P, "unexpected_http_429"),
            (
                33,
                "ordinary",
                "quarantined_undelivered_responses",
                10,
                P // 4,
                2 * P,
                "unexpected_http_200",
            ),
            (34, "ordinary", "quarantined_price_refusal", 10, None, P, None),
            (35, "ordinary", "rejected", 10, 0, 100 * P, None),
        ]
    )
    requests(root, rows)
    with running(root):
        first = study.poll(NOW)
        assert (
            not first["alerts"] and first["active"] == 30 and first["oldest_id"] == 30
        )
        assert first["isolated"] == 3 and first["retired"] == 1 and first["known"] == 1
        assert first["usd"] == 0.75 and first["held"] == 4.05
        assert first["remaining"] == 31.2
        assert "private" not in json.dumps(first)
        sql(
            root / "billing.sqlite3",
            "UPDATE paid_requests SET status='settled',cost_pico=1 WHERE id<30",
        )
        assert study.poll(NOW + 689)["active"] == 1
        row = study.poll(NOW + 690)
        assert row["alerts"] == ["stale_request"] and row["suspect_ids"] == [30]


def test_ledger_changes_budget_and_new_hold(study):
    root = study.study
    requests(root, [(1, "ordinary", "settled", NOW, P, 2 * P, None)])
    with running(root):
        assert not study.poll(NOW)["alerts"]
        requests(root, [(2, "ordinary", "quarantined_429", NOW, None, 35 * P, None)])
        assert study.poll(NOW + 1)["remaining"] == 0
        sql(
            root / "billing.sqlite3",
            f"""
            UPDATE paid_requests SET reserved_pico=reserved_pico+1 WHERE id=2;
            INSERT INTO paid_audits VALUES(2,2,'bounded_429_hold','{{}}',{NOW + 2});
        """,
        )
        result = study.poll(NOW + 2)
        assert set(result["alerts"]) == {"budget_exceeded", "bounded_retry_hold"}
        assert result["suspect_ids"] == [2]


def test_known_429_grace_uses_observation_not_dispatch(study):
    root = study.study
    requests(
        root, [(1, "ordinary", "unknown", NOW - 800, None, P, "unexpected_http_429")]
    )
    details = {
        "wire": {
            "limit_source": "upstream_provider_shared_pool",
            "generation_id": "fixture-id",
            "http_status": 429,
            "error_code": 429,
            "has_output": False,
            "response_type": "json_error",
        }
    }
    sql(
        root / "billing.sqlite3",
        "INSERT INTO paid_audits VALUES(2,1,'unknown',?,?)",
        [(json.dumps(details), NOW)],
    )
    with running(root):
        row = study.poll(NOW + 244)
        assert not row["alerts"] and row["rate_pending"] == 1
        assert study.poll(NOW + 245)["alerts"] == ["stale_429"]
        sql(
            root / "billing.sqlite3",
            "UPDATE paid_requests SET status='quarantined_429'",
        )
        assert not study.poll(NOW + 246)["alerts"]
        requests(
            root,
            [(2, "ordinary", "unknown", NOW + 247, None, P, "unexpected_http_429")],
        )
        assert study.poll(NOW + 247)["alerts"] == ["billing_unknown"]


def test_stale_metal_queue_error_and_truncated_event(study, monkeypatch):
    root = study.study
    with running(root):
        first = study.poll(NOW)
        assert first["advisor_pending"] == 1 and first["metal_age_s"] == 3
        sql(
            root / "advisor/remote.sqlite3",
            "UPDATE jobs SET error='private failure' WHERE error IS NULL",
        )
        with (root / "events.jsonl").open("a") as f:
            f.write('{"event":"route_price_parking",')
        assert study.poll(NOW + 1)["alerts"] == ["advisor_error"]
        with (root / "events.jsonl").open("a") as f:
            f.write('"phase":"waiting_for_route"}\n')

        def stale(*_):
            raise ValueError("private failure")

        monkeypatch.setattr(watch, "metal", stale)
        row = study.poll(NOW + 2)
        assert set(row["alerts"]) == {
            "advisor_error",
            "metal_unavailable",
            "waiting_for_route",
        }
        assert "private" not in json.dumps(row)


def test_known_deadline_and_stall(study):
    with running(study.study):
        event(study.study, "rate_limit_deferred", not_before_utc=NOW + 3600)
        assert not study.poll(NOW)["alerts"]
        assert not study.poll(NOW + 3599)["alerts"]
        assert study.poll(NOW + 3600 + watch.IDLE)["alerts"] == ["dispatcher_stalled"]


def test_complete_requires_release_and_matching_backup(study):
    root = study.study
    assert study.poll(NOW)["alerts"] == ["dispatcher_released"]
    sql(root / "outcomes.sqlite3", "INSERT INTO episodes VALUES('case','completed')")
    sql(
        root / "advisor/remote.sqlite3",
        "UPDATE jobs SET result='ok' WHERE error IS NULL",
    )
    event(root, "block_end", block=1, completed=2, holds=[])
    with running(root):
        assert not study.poll(NOW + 5)["alerts"]
        assert study.poll(NOW + 181)["alerts"] == ["missing_or_changed_backup"]
        path = root / "backups/block-01.zip"
        path.write_bytes(b"snapshot")
        path.with_suffix(".sha256").write_text(
            hashlib.sha256(path.read_bytes()).hexdigest()
        )
        row = study.poll(NOW + 182)
        assert row["state"] == "running" and row["sealed"] == 1 and not row["alerts"]
    assert watch.monitor(study, once=True) == 0
    path.write_bytes(b"changed")
    assert watch.monitor(study, once=True) == 2


@pytest.mark.parametrize(
    "name", ["cost_stop", "operator_drain", "planned_boundary_stop"]
)
def test_planned_incomplete_exit(study, name):
    event(study.study, name, index_ok=True)
    assert watch.monitor(study, once=True) == 3


def test_quiet_debounce_milestones_and_optional_private_log(
    tmp_path, monkeypatch, capsys
):
    base = {
        "alerts": [],
        "state": "running",
        "known": 1,
        "sealed": 0,
        "other_isolated": 0,
        "remaining": 20,
    }
    rows = iter(
        [
            base,
            dict(base, known=2),
            dict(base, alerts=["race"]),
            base,
            dict(base, known=50),
            dict(base, known=51, lower=1),
            dict(base, state="complete", sealed=1),
        ]
    )
    clock = iter(range(NOW, NOW + 100))
    monkeypatch.setattr(watch.time, "time", lambda: next(clock))
    monkeypatch.setattr(watch.time, "sleep", lambda _: None)
    log = tmp_path / "monitor.jsonl"
    assert watch.monitor(SimpleNamespace(poll=lambda _: next(rows)), log=log) == 0
    assert log.stat().st_mode & 0o777 == 0o600
    assert capsys.readouterr().out == log.read_text()
    records = [json.loads(s) for s in log.read_text().splitlines()]
    assert (
        len(records) == 3
        and records[1]["known"] == 50
        and records[-1]["state"] == "complete"
    )


def test_persistent_unreadable_is_sanitized(monkeypatch, capsys):
    def broken(_):
        raise OSError("private raw content")

    clock = iter([NOW, NOW + 3, NOW + 6])
    monkeypatch.setattr(watch.time, "time", lambda: next(clock))
    monkeypatch.setattr(watch.time, "sleep", lambda _: None)
    assert watch.monitor(SimpleNamespace(poll=broken)) == 2
    text = capsys.readouterr().out
    assert "snapshot_unavailable" in text and "private" not in text
