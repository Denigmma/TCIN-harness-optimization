"""Check route-level scheduling without modifying billing decisions or GPU state."""

import sqlite3
import threading
from types import SimpleNamespace

import pytest
import test_variant_a_waves as fixtures

from tcin_harness.remote_advisor import AdvisorQueue
from testing.bench import journal
from testing.bench import variant_a_waves as waves
from testing.bench.variant_a_runner import arm_dir

local_supervisor = fixtures.local_supervisor
A = "affected"
B = "unaffected"


def decision(root, actor, now, status="quarantined_429"):
    with sqlite3.connect(root / "billing.sqlite3") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS paid_requests(id INTEGER PRIMARY KEY,actor_id,phase,status,error_code,ended_utc)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS paid_audits(request_id,event,created_utc)"
        )
        rid = db.execute(
            "INSERT INTO paid_requests(actor_id,phase,status,error_code,ended_utc) VALUES (?,'ordinary',?,?,?)",
            (
                actor,
                status,
                "unexpected_http_429" if status != "settled" else None,
                now + 60,
            ),
        ).lastrowid
        db.execute("INSERT INTO paid_audits VALUES (?,'unknown',?)", (rid, now))
    return rid


def test_backoff_is_durable_per_actor_bounded_and_reset_only_on_success(tmp_path):
    decision(tmp_path, A, 1)
    assert not waves.route_backoff(tmp_path)
    for count, seconds in [(2, 180), (3, 360), (4, 720), (5, 900), (6, 900)]:
        source = decision(tmp_path, A, count)
        decision(tmp_path, B, count, "settled")
        assert waves.route_backoff(tmp_path) == {A: (source, count + seconds, count)}
    decision(tmp_path, A, 10, "settled")
    assert not waves.route_backoff(tmp_path)


def test_pause_runs_other_actor_counts_known_publishes_gpu_and_probes_once(
    tmp_path, local_supervisor, monkeypatch
):
    clock = [100.0]
    decision(tmp_path, A, 50)
    decision(tmp_path, A, 100)
    jobs = [
        (actor, "native", "silence", case)
        for actor, case in [
            (A, "probe"),
            (A, "next"),
            (A, "park"),
            (A, "known"),
            (B, "free"),
        ]
    ]
    queue = AdvisorQueue(tmp_path / "advisor")
    queue.submit([{"id": "waiting", "tier": fixtures.CHECK}])
    for i, record in [
        (
            2,
            {
                "status": "awaiting_gpu",
                "wave_checkpoint": {"job": list(jobs[2]), "request_id": "waiting"},
            },
        ),
        (3, {"status": "actor_failure"}),
    ]:
        path = arm_dir(tmp_path, *jobs[i][:3]) / "receipts" / (jobs[i][-1] + ".json")
        journal.durable_directory(path.parent)
        journal.save(path, record)
    frontier = []

    def notify(path, block, ids):
        assert path == queue.home and block == 1 and ids == ["waiting"]
        frontier.append(clock[0])
        fixtures.populate(queue)

    local_supervisor.publish_frontier = notify
    claims = []
    original = waves.ThreadPoolExecutor
    submitted = []

    class Inspect(original):
        def submit(self, fn, job):
            submitted.append(job[-1])
            return super().submit(fn, job)

    monkeypatch.setattr(waves, "ThreadPoolExecutor", Inspect)

    def advance(delay):
        clock[0] += delay

    monkeypatch.setattr(
        waves, "time", SimpleNamespace(time=lambda: clock[0], sleep=advance)
    )
    lock = threading.Lock()

    def run(job):
        case = job[-1]
        with lock:
            claims.append((case, clock[0]))
            if case in {"known", "free"}:
                assert clock[0] < 280
            elif case == "probe":
                assert (
                    clock[0] >= 280
                    and "next" not in submitted
                    and "park" not in submitted
                )
                assert queue.read(["waiting"])["waiting"][0]
                decision(tmp_path, A, clock[0], "settled")
            else:
                assert "probe" in submitted and not waves.route_backoff(tmp_path)
        return {"status": "actor_failure" if case == "known" else "completed"}

    events = []
    assert waves.schedule(
        tmp_path,
        {},
        1,
        4,
        jobs,
        run,
        lambda *_: None,
        lambda _, event, **kw: events.append(event),
        poll=10,
        route_breaks=True,
    ) == (5, [])
    assert frontier == [100] and sorted(i for i, _ in claims) == sorted(
        j[-1] for j in jobs
    )
    assert events.count("route_backoff") == 1


def test_drain_while_all_routes_wait_never_opens_a_new_worker(
    tmp_path, local_supervisor, monkeypatch
):
    decision(tmp_path, A, 10)
    decision(tmp_path, A, 20)
    stop = []
    monkeypatch.setattr(
        waves,
        "time",
        SimpleNamespace(time=lambda: 30, sleep=lambda _: stop.append(True)),
    )
    control = SimpleNamespace(
        requested=lambda: bool(stop),
        submit=lambda *_: pytest.fail("No admission during route wait"),
    )

    def done(*args):
        assert stop
        raise RuntimeError("drain acknowledged")

    control.checkpoint = done
    with pytest.raises(RuntimeError, match="drain acknowledged"):
        waves.schedule(
            tmp_path,
            {},
            1,
            1,
            [(A, "native", "silence", "x")],
            lambda *_: None,
            lambda *_: None,
            lambda *a, **kw: None,
            route_breaks=True,
            control=control,
        )
