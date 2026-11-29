"""Validate science-facing cohort selection and agreement conventions without source data."""

from pathlib import Path

import pytest

AUDIT = Path(__file__).resolve().parents[1] / "data" / "tau-retail"


def test_frozen_selection_excludes_siblings_and_ignores_targets(monkeypatch):
    """The sample depends only on fixed identifiers, scenario and observable goal."""
    monkeypatch.syspath_prepend(str(AUDIT))
    from audit import KINDS, goal_id, select

    rows = [
        {
            "id": f"{i}-{kind}",
            "split": "test",
            "scenario": kind,
            "context": f"User goal {i}\nObserved state {kind}",
            "strategy": "CONTINUE",
        }
        for i in range(50)
        for kind in KINDS
    ]
    past = [rows[0]]
    chosen = select(rows, past)
    assert len(chosen) == len({r["goal_sha256"] for r in chosen}) == 32
    assert all(r["goal_sha256"] != goal_id(rows[0]) for r in chosen)
    changed = [
        {**r, "strategy": "REPLAN", "positive_tools": ["different"]}
        for r in reversed(rows)
    ]
    assert select(changed, past) == chosen


def test_kappa_empty_tools_and_aspect_support(monkeypatch):
    """Chance-level agreement, empty unions and missing aspect scores stay interpretable."""
    monkeypatch.syspath_prepend(str(AUDIT))
    from audit_report import compare, predicted

    def label(strategy, tools, score):
        return {"strategy": strategy, "positive_tools": tools, "aspects": [score] * 4}

    a = [label("RETRY", [], 0.0), label("GATHER", ["x", "y"], 0.5)]
    b = [label("RETRY", [], 0.5), label("RETRY", ["x"], 0.5)]
    result = compare(a, b)
    assert result["cohen_kappa"] == 0
    assert result["tool_set_exact"] == 0.5 and result["tool_set_jaccard"] == 0.75
    assert result["macro_aspect_mae"] == 0.25 and result["aspect_support"] == 2
    empty = predicted({"id": "q", "strategy": "GATHER", "tool": "NO_TOOL"})
    degenerate = compare([empty], [empty])
    assert degenerate["cohen_kappa"] is None and degenerate["aspect_support"] == 0
    assert degenerate["tool_set_jaccard"] == 1


def test_prediction_coverage(monkeypatch):
    """Join exact unique public IDs before computing a checkpoint comparison."""
    monkeypatch.syspath_prepend(str(AUDIT))
    from audit_report import index

    with pytest.raises(ValueError, match="duplicate"):
        index([{"id": "a"}, {"id": "a"}], {"a"})
    with pytest.raises(ValueError, match="missing"):
        index([{"id": "a"}], {"a", "b"})
