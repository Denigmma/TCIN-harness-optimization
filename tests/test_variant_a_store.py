"""Verify private ordinary outcomes can be recovered solely from authoritative receipt bytes."""

import hashlib
import json
import sqlite3

import pytest

from testing.bench import journal
from testing.bench import variant_a_store as store

ACTOR = "openai/gpt-6-luna"
JOB = (ACTOR, "native", "silence", "desk-case-01")
DESIGN = {
    "config": {
        "actors": [{"id": ACTOR}],
        "harnesses": [{"id": "native"}],
        "conditions": ["silence", "small"],
    },
    "blocks": [["desk-case-01", "desk-case-02"]],
}
SECRET = "sk-or-unit-example-sensitive"


def save(study, job, receipt):
    path = study / store._path(job)
    journal.durable_directory(path.parent)
    journal.save(path, receipt)
    return path


def turn(passed=True):
    return {
        "status": "completed",
        "history": [{"reasoning_content": SECRET}],
        "answer": SECRET,
        "state": {"private": SECRET},
        "trace": [
            {
                "event": "tool",
                "tool": "desk_stock",
                "arguments": {"text": SECRET},
                "advisor": {
                    "feedback": SECRET,
                    "remote_advisor": {
                        "id": "a",
                        "gpu_seconds": 0.2,
                        "queue_seconds": 1.1,
                        "cache_hit": False,
                    },
                },
            },
            {"event": "tool", "tool": "desk_" + SECRET, "observation": SECRET},
        ],
        "metrics": {
            "input_tokens": 10,
            "output_tokens": 4,
            "billed_cost_calls": 1,
            "cost_usd": 0.001,
            "tool_calls": 2,
            "advisor_calls": 1,
            "feedback_messages": 1,
            "elapsed_seconds": 2.5,
        },
        "grade": {
            "success": passed,
            "response_format": "json",
            "receipt": {"unexpected": SECRET},
            "checks": {"draft_DF-NEW": passed, "required_evidence": True},
        },
    }


def completed():
    return {
        "id": JOB[3],
        "family": "desk-case",
        "turns": [turn(), turn(False)],
        "success": False,
        "status": "completed",
        "metrics": {"input_tokens": 20, "output_tokens": 8, "cost_usd": 0.002},
    }


def test_hash_uses_original_bytes_and_never_copies_model_content(tmp_path):
    record = completed()
    path = save(tmp_path, JOB, record)
    info = store.index_episode(tmp_path, JOB, record)
    raw = path.read_bytes()
    assert info["receipt_sha256"] == hashlib.sha256(raw).hexdigest()
    assert store.index_episode(tmp_path, JOB, record) == info and info["turn_rows"] == 2
    with sqlite3.connect(tmp_path / store.DATABASE) as db:
        assert db.execute(
            "SELECT actor,condition,status,scored_success,cost_usd FROM episodes"
        ).fetchall() == [(ACTOR, "silence", "completed", 0, 0.002)]
        rows = db.execute(
            "SELECT turn_number,scored_success,checks_json,tool_names_json,remote_gpu_seconds FROM turns ORDER BY turn_number"
        ).fetchall()
        assert rows[0][0:2] == (1, 1) and rows[1][0:2] == (2, 0)
        assert json.loads(rows[0][2])["draft_DF-NEW"] is True
        assert (
            json.loads(rows[0][3]) == {"desk_stock": 1, "other": 1}
            and rows[0][4] == 0.2
        )
        assert SECRET not in "\n".join(db.iterdump())
    assert store.check(tmp_path, DESIGN)["ok"]
    path.write_bytes(raw + b"\n")
    assert not store.check(tmp_path, DESIGN)["ok"]
    result = store.index_episode(tmp_path, JOB, record)
    assert result["receipt_sha256"] != info["receipt_sha256"]
    assert store.check(tmp_path, DESIGN)["ok"]


def test_recovery_replaces_turns_and_separates_holds_from_actor_failures(tmp_path):
    record = completed()
    save(tmp_path, JOB, record)
    first = store.index_episode(tmp_path, JOB, record)["episode_id"]
    newer = {
        **record,
        "status": "infrastructure_error",
        "success": False,
        "turns": [turn()],
        "active_turn_metrics": {"input_tokens": 5, "cost_usd": 0.0007},
    }
    save(tmp_path, JOB, newer)
    result = store.index_episode(tmp_path, JOB, record)
    assert not result["caller_receipt_was_current"] and result["episode_id"] == first
    with sqlite3.connect(tmp_path / store.DATABASE) as db:
        assert db.execute(
            "SELECT scored_success,input_tokens,turn_count FROM episodes"
        ).fetchone() == (None, 15, 1)
        assert db.execute(
            "SELECT status,is_partial,scored_success,trace_ref FROM turns WHERE turn_number=2"
        ).fetchone() == ("infrastructure_error", 1, None, None)
    failure = {
        **record,
        "status": "actor_failure",
        "turns": [{**turn(), "status": "budget_exhausted"}],
    }
    save(tmp_path, JOB, failure)
    store.index_episode(tmp_path, JOB, failure)
    with sqlite3.connect(tmp_path / store.DATABASE) as db:
        assert db.execute("SELECT scored_success FROM episodes").fetchone()[0] == 0
        assert db.execute("SELECT count(*),scored_success FROM turns").fetchone() == (
            1,
            0,
        )


def test_rebuild_uses_one_connection_detects_mutation_and_rolls_back(
    tmp_path, monkeypatch
):
    save(tmp_path, JOB, completed())
    other = (*JOB[:2], "small", "desk-case-02")
    path = save(tmp_path, other, {**completed(), "id": other[3]})
    connect = sqlite3.connect
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return connect(*args, **kwargs)

    monkeypatch.setattr(store.sqlite3, "connect", counted)
    assert (
        store.rebuild(tmp_path, DESIGN) == {"episodes": 2, "turns": 4}
        and len(calls) == 1
    )
    assert store.check(tmp_path, DESIGN)["ok"] and len(calls) == 2
    with connect(tmp_path / store.DATABASE) as db:
        db.execute("UPDATE turns SET input_tokens=999")
    assert len(store.check(tmp_path, DESIGN)["mismatched_receipts"]) == 2
    store.rebuild(tmp_path, DESIGN)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        store.rebuild(tmp_path, DESIGN)
    with connect(tmp_path / store.DATABASE) as db:
        assert db.execute("SELECT count(*) FROM episodes").fetchone()[0] == 2
    path.unlink()
    assert len(store.check(tmp_path, DESIGN)["stale_episode_ids"]) == 1
    assert store.rebuild(tmp_path, DESIGN) == {"episodes": 1, "turns": 2}
    assert store.check(tmp_path, DESIGN)["ok"]
