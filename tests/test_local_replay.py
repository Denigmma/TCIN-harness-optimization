"""Protect offline replay identities and distinguish emitted from silent agreement."""

import pytest

from local_inference.compare import agreement, coordinates, times
from local_inference.prepare import copy, read, save


def value(text):
    return {
        "intervene": bool(text),
        "feedback": text,
        "strategy": "GATHER",
        "tool": "lookup",
        "aspects": {"progress": 0.2},
        "strategies": {"GATHER": 1.0},
        "tools": {"GATHER": {"lookup": 0.9, "NO_TOOL": 0.1}},
        "conditional_effects": {"GATHER": {"lookup": 0.4, "NO_TOOL": 0.0}},
    }


def test_visible_agreement_does_not_credit_silence():
    report = agreement(
        [(value(""), value("")), (value("a"), value("b")), (value("c"), value(""))]
    )
    assert report["matches"]["feedback"] == 1
    assert report["matches"]["intervene"] == 2
    assert report["same_visible_text"] == 0
    assert report["same_visible_action"] == 1
    assert report["either_active"] == 2
    assert report["both_silent"] == 1


def test_dynamic_scores_are_matched_by_name():
    a, b = value("a"), value("a")
    b["tools"]["GATHER"] = {"NO_TOOL": 0.1, "lookup": 0.9}
    assert agreement([(a, b)])["numeric"]["tools"]["max_abs"] == 0
    b["tools"]["GATHER"] = {"wrong": 1}
    with pytest.raises(ValueError, match="dimensions"):
        agreement([(a, b)])
    with pytest.raises(ValueError, match="Invalid"):
        coordinates({"bad": float("nan")})


def test_copy_is_independent_and_rejects_changed_source(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    save(a, {"v": 1})
    copy(a, b)
    copy(a, b)
    a.write_text("{}")
    assert read(b) == {"v": 1}
    with pytest.raises(ValueError, match="differs"):
        copy(a, b)


def test_nearest_rank_and_median():
    assert times([3, 1, 2, 4]) == {"median": 2.5, "sum": 10, "p95": 4}
