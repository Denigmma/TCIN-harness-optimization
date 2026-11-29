"""Exercise transfer extraction leakage safeguards and tie-aware ranking."""

import importlib.util
from pathlib import Path

import pytest

from testing.bench.external_transfer import rank_metrics, ranking, registered_inputs

ROOT = Path(__file__).resolve().parents[1]
loader = importlib.util.spec_from_file_location(
    "api_bank_prepare", ROOT / "data/api-bank/prepare.py"
)
prepare = importlib.util.module_from_spec(loader)
loader.loader.exec_module(prepare)


def call(name, output):
    """Return one recorded upstream-schema tool observation for the fixture."""
    return {
        "role": "API",
        "api_name": name,
        "param_dict": {},
        "result": {"output": output},
    }


def test_target_crosses_prose_and_stops_at_new_user():
    """Keep the evaluator's future reference completely outside the visible prefix."""
    events = [
        {"role": "User", "text": "Find my appointment"},
        call("Lookup", "123"),
        {"role": "AI", "text": "FUTURE SECRET"},
        call("Retrieve", "future answer"),
        {"role": "User", "text": "Start a different job"},
        call("OtherTask", "done"),
    ]
    prefix = prepare.context(events[:2])
    assert prepare.next_tool(events, 1) == "Retrieve"
    assert prepare.next_tool(events, 3) == "NO_TOOL"
    assert prepare.next_tool(events, 5) == "NO_TOOL"
    assert "FUTURE" not in prefix and "Retrieve" not in prefix
    events[2] = {"role": "User", "text": "Changed future boundary"}
    assert prepare.context(events[:2]) == prefix
    assert prepare.next_tool(events, 1) == "NO_TOOL"


def test_fractional_ties_and_operational_top1():
    """Uniform random order inside a tie has analytically defined expected scores."""
    scores = {"Z": 0.0, "A": 0.0, "B": 0.0, "NO_TOOL": 1.0}
    summary = ranking(scores, "Z")
    assert summary == {"gold_rank": [2, 4], "top5": ["NO_TOOL", "A", "B", "Z"]}
    assert rank_metrics(summary["gold_rank"]) == pytest.approx(
        {
            "mrr": (1 / 2 + 1 / 3 + 1 / 4) / 3,
            "recall_at_1": 0,
            "recall_at_3": 2 / 3,
            "recall_at_5": 1,
        }
    )


def test_frozen_panel_when_available():
    """Validate derived inputs after restoring the optional external corpus."""
    directory = ROOT / "data/api-bank/annotated"
    if not (directory / "manifest.json").exists():
        pytest.skip("Optional API-Bank transfer corpus not restored")
    rows, schemas, freq, manifest = registered_inputs(directory)
    assert len(schemas) == 53
    assert len(rows) == 196
    assert sum(freq.values()) == 66
    assert len({r["dialogue_id"] for r in rows}) == 80
    assert sum(r["observed_next_tool"] == "NO_TOOL" for r in rows) == 172
    assert manifest["normalized_name_overlaps"] == {}
