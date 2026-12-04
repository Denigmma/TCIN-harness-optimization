"""Exercise real queue transactions and signatures with tiny deterministic predictors."""

import json
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from local_inference import evidence as ev
from local_inference import worker as w
from tcin_harness.remote_advisor import (
    MODEL_HASH,
    PROTOCOL,
    TIERS,
    AdvisorQueue,
    canonical,
)
from tcin_harness.remote_advisor_crypto import digest
from tcin_model.data import ASPECTS, STRATEGIES
from tcin_model.decision import decision


def job(index):
    """Make a tiny private fixture with the real request identity scheme."""
    tier = TIERS[index % 2]
    record = {
        "context": str(index),
        "tools": [{"name": "desk_demo", "parameters": {}, "description": "demo"}],
    }
    ident = digest(
        {
            "tier": tier,
            "model": MODEL_HASH[tier],
            "protocol": PROTOCOL,
            "record": record,
        }
    )
    return {"id": ident, "tier": tier, "record": record}


def value(swapped=False):
    """Make an internally valid but optionally wrong decision."""
    probs = {"desk_demo": 0.1 if swapped else 0.9, "NO_TOOL": 0.9 if swapped else 0.1}
    return decision(
        dict.fromkeys(ASPECTS, 0.5),
        dict.fromkeys(STRATEGIES, 0.25),
        dict.fromkeys(STRATEGIES, probs),
        None,
    )


@pytest.fixture
def panel(tmp_path, monkeypatch):
    home = tmp_path / "advisor"
    queue = AdvisorQueue(home)
    design = w.read(w.DESIGN)
    mark = {
        "transport": ev.TRANSPORT,
        "design_sha256": digest(design),
        "through_billing_id": 123,
        "previous_session": "old-cuda",
    }
    w.save(home / "local/activation.json", mark)
    with closing(queue.connect()) as db, db:
        db.execute(
            "CREATE TABLE local_transition(id INTEGER PRIMARY KEY, document TEXT)"
        )
        db.execute("INSERT INTO local_transition VALUES(1,?)", (canonical(mark),))
    jobs = [job(i) for i in range(34)]
    queue.submit(jobs[4:])
    ref = {
        "sources": ev.sources(),
        "items": [
            {"id": j["id"], "tier": j["tier"], "action_sha256": ev.action(value())}
            for j in jobs
        ],
    }
    fixture = SimpleNamespace(
        home=home,
        queue=queue,
        design=design,
        mark=mark,
        jobs=jobs,
        ref=ref,
        stop=threading.Event(),
        calls=[],
        primed=[],
        wrong=None,
        inspect=None,
    )

    class Tiny:
        def __init__(self, ref):
            self.runtime = {"fixture": True}

        def predict(self, item):
            i = int(item["record"]["context"])
            fixture.calls.append(i)
            if fixture.inspect:
                fixture.inspect(i)
            return value(i == fixture.wrong), 0.25

        def prime(self, item):
            fixture.primed.append(int(item["record"]["context"]))

    monkeypatch.setattr(w, "Metal", Tiny)
    monkeypatch.setattr(w, "references", lambda: (jobs, ref))
    monkeypatch.setattr(ev, "REFERENCE_SHA256", digest(ref))
    monkeypatch.setattr(w, "request", lambda tier, record: job(int(record["context"])))
    return fixture


def finish(p, monkeypatch, check=None):
    """Stop on admission, allowing the same queue to restart in a new session."""
    original = w.Session.beat
    p.stop.clear()

    def beat(instance, **kwargs):
        original(instance, **kwargs)
        if kwargs.get("status") == "ready" and not p.stop.is_set():
            if check:
                check(instance)
            p.stop.set()

    with monkeypatch.context() as patch:
        patch.setattr(w.Session, "beat", beat)
        w.run(p.home, p.design, p.stop)


def proof(p, index=4, home=None):
    item = job(index)
    return ev.verify_local(home or p.home, item["id"], item["tier"])


def test_signed_archive_restart_report_and_live_fence(panel, monkeypatch):
    from testing.bench.variant_a_wave_report import origins

    p = panel

    def ready(session):
        active = ev.verify_live(p.home, p.design)
        assert (
            active["session"] == session.owner and active["transport"] == ev.TRANSPORT
        )
        with pytest.raises(BlockingIOError):
            w.run(p.home, p.design, threading.Event())
        with pytest.raises(ValueError):
            ev.verify_live(p.home, {**p.design, "other": 1})
        session.write(
            p.home / "local/heartbeat.json",
            updated_at=time.time() - 120,
            **session.state,
        )
        with pytest.raises(ValueError):
            ev.verify_live(p.home, p.design)

    finish(p, monkeypatch, ready)
    assert p.calls == list(range(34))
    first = proof(p)
    assert first["value_sha256"] == digest(value())
    with pytest.raises(ValueError):
        ev.verify_live(p.home, p.design)
    finish(p, monkeypatch)
    assert p.calls[34:] == list(range(4)) and p.primed == list(range(4, 34))
    assert proof(p) == first
    archive = p.home.parent / "copy/advisor"
    for src in (p.home / "local").rglob("*.json"):
        path = archive / src.relative_to(p.home)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, path)
    with (
        closing(p.queue.connect()) as db,
        closing(sqlite3.connect(archive / "remote.sqlite3")) as out,
    ):
        db.backup(out)
    assert proof(p, home=archive) == first
    ident = first["state_id"]
    remote = {"id": ident, "tier": first["tier"], "wave_provenance": first}
    receipt = {
        "wave": {"state_ids": [ident]},
        "turns": [{"trace": [{"advisor": {**value(), "remote_advisor": remote}}]}],
    }
    states = origins(archive.parent, {("actor", "h", first["tier"], "case"): receipt})
    assert states[ident]["platform"] == "mps" and states[ident]["gpu"] == 0.25


@pytest.mark.parametrize("index", [0, 7])
def test_reference_mismatch_never_publishes(panel, monkeypatch, index):
    p = panel
    p.wrong = index
    with pytest.raises(ValueError, match="reference mismatch"):
        finish(p, monkeypatch)
    assert proof(p, max(4, index)) is None
    assert w.read(p.home / "local/heartbeat.json")["status"] == "error"
    p.wrong = None
    p.calls.clear()
    finish(p, monkeypatch)
    assert p.calls == list(range(4)) + list(range(max(4, index), 34))


def test_crash_before_commit_then_resume_and_drain(panel, monkeypatch):
    p = panel
    original = w.save
    interrupted = []

    def fail(path, data):
        original(path, data)
        if path.parent.name == "results":
            assert proof(p) is None
            interrupted.append(True)
            raise OSError("mock disk interruption")

    with monkeypatch.context() as patch:
        patch.setattr(w, "save", fail)
        with pytest.raises(OSError):
            finish(p, monkeypatch)
    assert interrupted and proof(p) is None
    p.queue.submit([job(34), job(35)])

    def drain(i):
        if i == 34:
            assert ev.verify_live(p.home, p.design)["status"] == "busy"
            p.stop.set()

    p.inspect = drain
    w.run(p.home, p.design, p.stop)
    assert proof(p) and proof(p, 34) and proof(p, 35) is None
    assert w.read(p.home / "local/heartbeat.json")["status"] == "stopped"


def test_historical_cuda_shadow_is_separate_and_reused(panel, monkeypatch):
    p = panel
    with closing(p.queue.connect()) as db, db:
        db.execute("UPDATE jobs SET owner='old-cuda',result='{}'")
    finish(p, monkeypatch)
    assert p.calls == list(range(34))
    assert len(list((p.home / "local/shadow").glob("*.json"))) == 30
    finish(p, monkeypatch)
    assert p.calls[34:] == list(range(4))
    with closing(p.queue.connect()) as db:
        assert db.execute("SELECT DISTINCT owner,result FROM jobs").fetchall() == [
            ("old-cuda", "{}")
        ]
    with pytest.raises(ValueError):
        proof(p)


def test_never_steal_kaggle_lease(panel, monkeypatch):
    with closing(panel.queue.connect()) as db, db:
        db.execute("UPDATE jobs SET owner='other',until=0")
    with pytest.raises(ValueError, match="Foreign lease"):
        finish(panel, monkeypatch)


@pytest.mark.parametrize(
    "tamper", ["job", "result", "time", "anchor", "activation", "session", "receipt"]
)
def test_tampered_evidence_fails_closed(panel, monkeypatch, tamper):
    p = panel
    finish(p, monkeypatch)
    original = proof(p)
    ident = original["state_id"]
    folder = ev.folder(p.home, original["session"])
    changes = {
        "job": "UPDATE jobs SET payload=json_set(payload,'$.record.context','different') WHERE id=?",
        "result": "UPDATE jobs SET result=json_set(result,'$.gpu_seconds',123) WHERE id=?",
        "time": "UPDATE wave_completion_clock SET finished_at=finished_at+1 WHERE id=?",
        "anchor": "DELETE FROM local_result_evidence WHERE id=?",
    }
    if tamper in changes:
        with closing(p.queue.connect()) as db, db:
            db.execute(changes[tamper], (ident,))
    else:
        path = {
            "activation": p.home / "local/activation.json",
            "session": folder / "session.json",
            "receipt": folder / "results" / f"{ident}.json",
        }[tamper]
        w.save(path, {**json.loads(path.read_bytes()), "extra": 1})
    with pytest.raises(ValueError):
        proof(p)
