"""Check disk-backed restart semantics without model weights or an external actor."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tcin_harness.world import make_case
from testing.bench import journal, run_pairs


def test_acknowledged_and_uncertain_arms_are_not_replayed(tmp_path, monkeypatch):
    """Keep the first arm's costs and classify an interrupted second call as missing."""
    case = make_case("library", 77, "quote")
    original = run_pairs.run_turn
    calls = []

    def interrupt(**kwargs):
        calls.append(kwargs["advisor"])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(**kwargs)

    monkeypatch.setattr(run_pairs, "run_turn", interrupt)
    path = tmp_path / "receipt.json"
    args = (case, "native", "offline-scripted", 77, None)
    with pytest.raises(KeyboardInterrupt):
        run_pairs.execute_pair(*args, receipt=path)
    row = journal.read_json(path)
    assert len(row["arms"]) == 1 and row["active_arm"] not in row["arms"]
    resumed = run_pairs.execute_pair(*args, receipt=path)
    assert len(calls) == 2
    assert resumed["error"]["class"] == "InterruptedOutcomeUnknown"
    assert run_pairs.summarize([resumed])["interrupted_pairs_unknown_billing"] == 1
    assert run_pairs.execute_pair(*args, receipt=path) == resumed


def test_resume_finishes_only_a_known_unstarted_arm(tmp_path, monkeypatch):
    """A loss of the process between durable arm writes leaves one outstanding call."""
    case = make_case("library", 78, "quote")
    args = (case, "native", "offline-scripted", 78, None)
    path = tmp_path / "receipt.json"
    complete = run_pairs.execute_pair(*args, receipt=path)
    saved = journal.read_json(path)
    untouched = next(iter(saved["arms"]))
    missing = next(k for k in saved["arms"] if k != untouched)
    del saved["arms"][missing]
    journal.save(path, saved)
    original = run_pairs.run_turn
    calls = []

    def track(**kwargs):
        calls.append(kwargs["message"])
        return original(**kwargs)

    monkeypatch.setattr(run_pairs, "run_turn", track)
    restored = run_pairs.execute_pair(*args, receipt=path)
    assert (
        len(calls) == 1 and restored["arms"][untouched] == complete["arms"][untouched]
    )
    assert set(restored["arms"]) == {"control", "advised"}


def test_live_matrix_resume_uses_receipts_with_mock_transport(tmp_path, monkeypatch):
    """Exercise the real matrix and paired CLI, substituting the offline transport."""
    from testing.bench import run_matrix

    job = {
        "actor": "external-probe",
        "harness": "native",
        "suite": "documents",
        "checkpoint": None,
        "seeds": 1,
        "intervention": "schema-retrieval",
        "context_mode": "goal-window-memo",
        "packet_root": None,
        "critic_actor": None,
        "directory": "cell-1",
        "pairs": 6,
    }
    plan = {"jobs": [job]}
    commands = []
    launch = subprocess.run

    def offline(command, *, check):
        command[command.index("--actor") + 1] = "offline-scripted"
        commands.append(command.copy())
        return launch(command, check=check, capture_output=True)

    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-local-test")
    monkeypatch.setattr(run_matrix.subprocess, "run", offline)
    run_matrix.execute(plan, tmp_path)
    run_matrix.execute(plan, tmp_path, resume=True)
    assert len(commands) == 1
    assert journal.read_json(tmp_path / "matrix-summary.json")["completed_pairs"] == 6
    job["seeds"] = 2
    with pytest.raises(ValueError, match="different inputs"):
        run_matrix.execute(plan, tmp_path, resume=True)


def test_lock_and_manifest_reject_competing_or_different_trials(tmp_path):
    """Reject a concurrent consumer and a mismatched actor, retaining the first study."""
    with journal.run_lock(tmp_path):
        journal.verify_run(tmp_path, "cell.json", {"actor": "alpha"}, False)
        with (
            pytest.raises(ValueError, match="Another process"),
            journal.run_lock(tmp_path),
        ):
            pytest.fail("A second writer entered the same study")
    with pytest.raises(ValueError, match="different inputs"):
        journal.verify_run(tmp_path, "cell.json", {"actor": "beta"}, True)
    with pytest.raises(FileExistsError):
        journal.verify_run(tmp_path, "cell.json", {"actor": "alpha"}, False)
    journal.verify_run(tmp_path, "cell.json", {"actor": "alpha"}, True)


def test_direct_entrypoint_resumes_completed_cell(tmp_path):
    """Reconstruct the complete offline deliverable byte-for-byte from saved arms."""
    script = Path(__file__).resolve().parents[1] / "testing/bench/run_pairs.py"
    cmd = [
        sys.executable,
        str(script),
        "--suite",
        "documents",
        "--output",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    first = (tmp_path / "pairs.jsonl").read_bytes()
    initial_receipts = {
        p: p.stat().st_mtime_ns for p in (tmp_path / "progress").glob("*.json")
    }
    subprocess.run([*cmd, "--resume"], check=True, capture_output=True)
    assert first == (tmp_path / "pairs.jsonl").read_bytes()
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in initial_receipts.items())
    assert (
        len(initial_receipts)
        == json.loads((tmp_path / "summary.json").read_text())["completed_pairs"]
    )
