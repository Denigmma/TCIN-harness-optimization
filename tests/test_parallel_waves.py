"""Exercise admission ordering and concurrent queue updates without external providers."""

import threading
import time
from collections import Counter

from tcin_harness.remote_advisor import AdvisorQueue
from testing.bench import journal
from testing.bench import variant_a_waves as waves
from testing.bench.variant_a_runner import arm_dir


def job(case):
    return ("actor", "native", "harrier-0.6b", case)


def finish(queue):
    """Complete every submitted fixture state in one durable transaction."""
    items = queue.claim("fixture", 100)
    queue.finish(
        "fixture",
        [
            {
                "id": item["id"],
                "gpu_seconds": 0.1,
                "gpu": "fixture",
                "value": {"intervene": False, "feedback": ""},
            }
            for item in items
        ],
    )


def test_thirty_workers_refill_before_slow_siblings_and_index_each_episode_once(
    tmp_path,
):
    """The only free slot must process the remainder while 29 peers stay occupied."""
    jobs = [job(str(i)) for i in range(48)]
    start = threading.Barrier(30, timeout=10)
    release = threading.Event()
    published = []
    queue = AdvisorQueue(tmp_path / "advisor")
    main = threading.get_ident()

    def run(item):
        number = int(item[-1])
        AdvisorQueue(tmp_path / "advisor").submit([{"id": str(number)}])
        if number < 30:
            start.wait()
            if number:
                assert release.wait(10)
        if number == 47:
            release.set()
        return {"status": "completed"}

    def index(_study, item, _record):
        assert threading.get_ident() == main
        published.append(item)

    result = waves.schedule(
        tmp_path,
        {},
        1,
        30,
        [*jobs, *reversed(jobs)],
        run,
        index,
        lambda *a, **kw: None,
        monitor_gpu=False,
        poll=0.01,
    )
    assert result == (48, [])
    assert Counter(published) == Counter(jobs)
    assert queue.status() == {"pending": 48}


def test_restored_and_newly_ready_continuations_preempt_fresh_work(
    tmp_path, monkeypatch
):
    queue = AdvisorQueue(tmp_path / "advisor")
    calls = []
    monkeypatch.setattr(waves, "check_supervisor", lambda *a, **kw: None)
    resumed = job("restored")
    path = arm_dir(tmp_path, *resumed[:3]) / "receipts/restored.json"
    journal.durable_directory(path.parent)
    queue.submit([{"id": "restored"}])
    finish(queue)
    journal.save(
        path,
        {
            "status": "awaiting_gpu",
            "wave_checkpoint": {"job": list(resumed), "request_id": "restored"},
        },
    )

    def run(item):
        case = item[-1]
        calls.append(case)
        if case == "park" and calls.count(case) == 1:
            queue.submit([{"id": "new"}])
            return {"status": "awaiting_gpu", "wave_checkpoint": {"request_id": "new"}}
        if case == "release":
            finish(queue)
        return {"status": "completed"}

    jobs = [job(name) for name in ("park", "release", "fresh", "restored")]
    assert waves.schedule(
        tmp_path, {}, 1, 1, jobs, run, lambda *_: None, lambda *a, **kw: None, poll=0.01
    ) == (4, [])
    assert calls == ["restored", "park", "release", "park", "fresh"]


def test_retry_deadline_wakes_free_slot_while_another_episode_is_running(tmp_path):
    """A two-second polling interval must not defer an eligible retry behind a slow peer."""
    attempts = Counter()
    release = threading.Event()

    def run(item):
        case = item[-1]
        attempts[case] += 1
        if case == "retry" and attempts[case] == 1:
            return {"status": "infrastructure_error", "problem": "temporary"}
        if case == "slow":
            assert release.wait(1.5)
        else:
            release.set()
        return {"status": "completed"}

    result = waves.schedule(
        tmp_path,
        {},
        1,
        2,
        [job("retry"), job("slow")],
        run,
        lambda *_: None,
        lambda *a, **kw: None,
        monitor_gpu=False,
        poll=4,
        billing_delay=lambda *_: (1, time.time() + 0.05),
    )
    assert result == (2, [])
    assert attempts == {"retry": 2, "slow": 1}


def test_backoff_uses_response_order_including_ties_and_delayed_settlement(tmp_path):
    """A lower request ID may return last, even after a higher ID already succeeded."""
    import sqlite3

    with sqlite3.connect(tmp_path / "billing.sqlite3") as db:
        db.executescript("""
            CREATE TABLE paid_requests(id INTEGER PRIMARY KEY,actor_id,phase,status,error_code,ended_utc);
            CREATE TABLE paid_audits(id INTEGER PRIMARY KEY,request_id,event,created_utc);
            INSERT INTO paid_requests VALUES
              (1,'actor','ordinary','rejected','http_429',50),
              (2,'actor','ordinary','quarantined_429','unexpected_http_429',500),
              (3,'actor','ordinary','settled',NULL,600),
              (4,'other','ordinary','settled',NULL,50),
              (5,'other','ordinary','rejected','http_429',40),
              (6,'other','ordinary','rejected','http_429',45);
            INSERT INTO paid_audits(request_id,event,created_utc) VALUES
              (3,'received',40), (2,'unknown',50), (1,'rejected',50),
              (3,'settled',600), (5,'rejected',40), (6,'rejected',45), (4,'received',50);
        """)
    assert waves.route_backoff(tmp_path) == {"actor": (1, 230, 2)}
