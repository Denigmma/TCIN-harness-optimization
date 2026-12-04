"""Test the single forward switch without live accelerators or provider traffic."""

import hashlib
import json
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from local_inference import activate
from scripts import remote_advisor_supervisor as supervisor
from testing.bench import journal
from testing.bench import variant_a_waves as waves


def leases(monkeypatch):
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE jobs(id TEXT PRIMARY KEY,payload TEXT,owner TEXT,result TEXT,error TEXT,claimed_at REAL,until REAL)"
    )
    db.execute("CREATE TABLE wave_completion_clock(id TEXT PRIMARY KEY)")
    items = [{"id": str(i), "tier": "test", "record": str(i)} for i in range(6)]
    monkeypatch.setattr(activate, "request", lambda _, key: items[int(key)])
    for i, item in enumerate(items):
        db.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,NULL,2,3)",
            (str(i), json.dumps(item), "old", "ready" if i == 5 else None),
        )
    db.commit()
    return db, items


def test_transfer_keeps_paid_history_and_excludes_probes(monkeypatch):
    db, items = leases(monkeypatch)
    with db:
        moved = activate.release_pending(db, "old", items)
    assert len(moved) == 5 and moved[-1]["prior_claimed_at"] == 2
    assert db.execute(
        "SELECT count(*) FROM jobs WHERE error IS NOT NULL"
    ).fetchone() == (4,)
    assert db.execute(
        "SELECT owner,claimed_at,until,result FROM jobs WHERE id='4'"
    ).fetchone() == (None, None, None, None)
    assert db.execute(
        "SELECT owner,claimed_at,until,result FROM jobs WHERE id='5'"
    ).fetchone() == ("old", 2, 3, "ready")
    db.close()


def test_local_wait_and_replay_distinguish_cache_hits(tmp_path, monkeypatch):
    """The queue read after a fresh local prediction must not count as a cache hit."""
    from tcin_harness import remote_advisor as remote

    home = tmp_path / "advisor"
    (home / "local").mkdir(parents=True)
    journal.save(home / "local/activation.json", {})
    item = {"id": "x", "tier": "harrier-0.6b", "record": {}}
    monkeypatch.setattr(waves, "request", lambda *args: item)
    monkeypatch.setattr(remote, "request", lambda *args: item)
    episode = waves.WaveEpisode(
        tmp_path, ("a", "b", item["tier"], "c"), None, lambda: None, tmp_path
    )
    queue = episode.remote.queue
    calls = []

    def verify(key):
        calls.append(key)
        if len(calls) == 1:
            return None
        if len(calls) == 2:
            queue.claim("metal-example", 1)
            queue.finish(
                "metal-example",
                [
                    {
                        "id": key,
                        "gpu": "Apple Metal (MPS)",
                        "gpu_seconds": 0.02,
                        "value": {"feedback": "", "intervene": False},
                    }
                ],
            )
        raw = queue.read([key])[key][0]
        return {
            "gpu_seconds": 0.02,
            "queue_seconds": 0.003,
            "result_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        }

    monkeypatch.setattr(episode, "verified", verify)
    first = episode({})["remote_advisor"]
    second = episode({})["remote_advisor"]
    assert first["wait_seconds"] >= 0.05
    assert not first["cache_hit"] and first["gpu_seconds"] == 0.02
    assert second["cache_hit"] and second["gpu_seconds"] == 0.0
    assert first["wave_provenance"] == second["wave_provenance"]


def test_foreign_lease_rolls_back(monkeypatch):
    db, items = leases(monkeypatch)
    with db:
        db.execute("UPDATE jobs SET owner='other' WHERE id='4'")
    with pytest.raises(ValueError, match="Another worker"), db:
        activate.release_pending(db, "old", items)
    assert db.execute(
        "SELECT count(*) FROM jobs WHERE error IS NOT NULL"
    ).fetchone() == (0,)
    db.close()


def test_local_activation_cannot_fall_back_to_a_remote_session(tmp_path, monkeypatch):
    (tmp_path / "local").mkdir()
    journal.save(tmp_path / "local/activation.json", {})

    def fail(*_):
        raise AssertionError("Unexpected remote dispatch")

    monkeypatch.setattr(supervisor, "verify_supervisor", fail)
    monkeypatch.setitem(
        sys.modules,
        "local_inference.evidence",
        SimpleNamespace(
            TRANSPORT=activate.TRANSPORT,
            verify_live=lambda *_: {
                "transport": activate.TRANSPORT,
                "session": "metal-example",
            },
        ),
    )
    assert waves.check_supervisor(tmp_path, {})["session"] == "metal-example"
    with pytest.raises(supervisor.WaveUnavailable, match="local inference"):
        supervisor.supervise(SimpleNamespace(queue_dir=tmp_path))


def test_local_marked_queue_rejects_false_transport(tmp_path, monkeypatch):
    (tmp_path / "local").mkdir()
    journal.save(tmp_path / "local/activation.json", {})
    monkeypatch.setitem(
        sys.modules,
        "local_inference.evidence",
        SimpleNamespace(
            TRANSPORT=activate.TRANSPORT,
            verify_live=lambda *_: {"transport": waves.FILE_TRANSPORT},
        ),
    )
    with pytest.raises(ValueError, match="Unexpected local"):
        waves.check_supervisor(tmp_path, {}, wait=True)
