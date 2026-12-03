"""Public examples must follow the common-prefix rule and expose only registered labels."""

import json
from collections import Counter
from pathlib import Path

import pytest

from testing.bench import journal
from testing.bench import variant_a_case_examples as examples
from testing.bench import variant_a_report as report
from testing.bench import variant_a_store as store

SENSITIVE = "do_not_publish"
CASES = [f"invoice-audit-{i:02}" for i in range(1, 9)]


def design():
    return {
        "config": {
            "name": "local",
            "actors": [{"id": "actor"}],
            "harnesses": [{"id": "native"}],
            "conditions": ["silence", "small"],
            "primary": {},
        },
        "blocks": [CASES, ["draft-revise-07"]],
    }


def save(study, arm, case, verdict):
    private = {
        "feedback": SENSITIVE,
        "strategy": "GATHER",
        "tool": "desk_read_file",
        "unused": SENSITIVE,
        "remote_advisor": {"id": SENSITIVE},
    }
    trace = [
        {
            "event": "tool",
            "tool": "desk_find_files",
            "arguments": {"q": SENSITIVE},
            "observation": {"source": SENSITIVE},
        },
        {"event": "tool", "tool": SENSITIVE, "arguments": {}, "observation": {}},
    ]
    if arm != "silence":
        trace[0]["advisor"] = private
        trace[1]["advisor"] = {
            "feedback": "  ",
            "strategy": "RETRY",
            "tool": "desk_cancel",
        }
    metrics = {"feedback_messages": int(arm != "silence"), "tool_calls": 2}
    turn = {
        "status": "completed",
        "grade": {
            "success": verdict,
            "checks": {
                "required_evidence": verdict,
                "draft_AB-123": True,
                "fact_do_not_publish": True,
            },
        },
        "answer": SENSITIVE,
        "history": [{"role": "user", "content": SENSITIVE}],
        "trace": trace,
        "metrics": metrics,
    }
    receipt = {
        "status": "completed",
        "id": case,
        "family": case.rsplit("-", 1)[0],
        "success": verdict,
        "metrics": metrics,
        "turns": [turn, turn],
    }
    job = "actor", "native", arm, case
    path = study / store._path(job)
    journal.durable_directory(path.parent)
    journal.save(path, receipt)
    store.index_episode(study, job, receipt)


@pytest.fixture
def ready(tmp_path):
    d = design()
    for i, case in enumerate(CASES):
        control, treated = [(False, True), (True, False), (False, False), (True, True)][
            i % 4
        ]
        save(tmp_path, "silence", case, control)
        save(tmp_path, "small", case, treated)
    save(tmp_path, "small", "draft-revise-07", True)
    return tmp_path, report.build(tmp_path, d), d


def test_zero_prefix_opens_neither_index_nor_receipts(tmp_path, monkeypatch):
    d = design()
    empty = report.build(tmp_path, d)

    def forbidden(*args, **kwargs):
        pytest.fail("A zero-prefix report attempted to read private data")

    monkeypatch.setattr(store, "_database", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    assert examples.build(tmp_path, empty, d)["examples"] == []
    empty["design_sha256"] = "wrong"
    with pytest.raises(ValueError, match="different design"):
        examples.build(tmp_path, empty, d)


def test_examples_redacted_balanced_and_reproducible(ready, monkeypatch):
    study, snapshot, d = ready
    read = []
    original = Path.read_bytes

    def track(path):
        read.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", track)
    result = examples.build(study, snapshot, d)
    assert result["complete_prefix_blocks"] == 1
    selected = result["examples"]
    assert Counter(row["outcome"] for row in selected) == examples.LIMITS
    assert len({row["case_id"] for row in selected}) == 6
    assert len(read) == 12 and all(
        p.parent.name == "receipts" and p.stem in CASES for p in read
    )
    assert examples.build(study, snapshot, d) == result
    for row in selected:
        control = row["control"]["turns"][0]
        treated = row["treatment"]["turns"][0]
        assert control["tool_events"] == [
            {"tool": "desk_find_files"},
            {"tool": "other"},
        ]
        assert treated["tool_events"] == [
            {
                "tool": "desk_find_files",
                "hint": {"strategy": "GATHER", "suggested_tool": "desk_read_file"},
            },
            {"tool": "other"},
        ]
        assert (
            treated["passed_checks"]["draft_contents"] == 1
            and treated["passed_checks"]["other"] == 1
        )
        assert ("required_evidence" in treated["passed_checks"]) == row["treatment"][
            "success"
        ]
    assert all(
        v not in json.dumps(result)
        for v in (SENSITIVE, "AB-123", "draft-revise-07", "history", "arguments")
    )
    ties = [r for r in selected if r["outcome"] == "both_failed"]
    candidates = [c for i, c in enumerate(CASES) if i % 4 == 2]
    ranked = sorted(
        candidates,
        key=lambda c: journal.digest(
            [examples.PROTOCOL, "actor", "native", "small", c]
        ),
    )
    assert [r["case_id"] for r in ties] == ranked[:1]


def test_index_report_and_receipt_changes_are_detected(ready):
    study, snapshot, d = ready
    selected = examples.build(study, snapshot, d)["examples"][0]
    path = study / store._path(
        (selected["actor"], selected["harness"], "silence", selected["case_id"])
    )
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        examples.build(study, snapshot, d)
    snapshot["contrasts"][0]["by_family"]["invoice-audit"]["harmed"] += 1
    with pytest.raises(ValueError, match="independent report"):
        examples.build(study, snapshot, d)


def test_invalid_feedback_labels_never_propagate():
    turn = {
        "status": "actor_output_limited",
        "trace": [
            {
                "event": "tool",
                "tool": SENSITIVE,
                "advisor": {
                    "feedback": SENSITIVE,
                    "strategy": SENSITIVE,
                    "tool": SENSITIVE,
                },
            }
        ],
    }
    item = examples._turn_view(turn)
    assert item["tool_events"][0] == {
        "tool": "other",
        "hint": {"strategy": "other", "suggested_tool": "other"},
    }
    turn["metrics"] = {"feedback_messages": 0}
    with pytest.raises(ValueError, match="count"):
        examples._turn_view(turn)
