"""Regression checks for calibration independence, candidate support and retrieval scores."""

import pytest

from testing.bench.dense_baseline import fit_threshold, retrieval, threshold_diagnostics


def test_validation_threshold_and_tie_break():
    """Prefer the lower threshold when predicted categories have the same balanced accuracy."""
    validation = [
        {"gold": [], "max_cosine": 0.1},
        {"gold": ["a"], "max_cosine": 0.2},
        {"gold": [], "max_cosine": 0.3},
        {"gold": ["b"], "max_cosine": 0.4},
    ]
    fit = fit_threshold(validation)
    assert fit["threshold"] == pytest.approx(0.15)
    assert fit["diagnostics"]["balanced_accuracy"] == 0.75
    assert threshold_diagnostics(validation, fit["threshold"]) == fit["diagnostics"]
    assert fit_threshold(validation[1:2])["threshold"] is None


def test_equal_candidate_support():
    """Removing the sentinel from both rankings preserves the tool-only estimand."""
    ranked = retrieval(
        {"NO_TOOL": 0.99, "a": 0.3, "b": 0.4, "c": 0.1, "d": 0.2}, ["a", "c"]
    )
    assert ranked["first"] == "b" and "NO_TOOL" not in ranked["top3"]
    assert ranked["hit1"] == 0 and ranked["mrr"] == 0.5 and ranked["recall3"] == 0.5
    assert "mrr" not in retrieval({"a": 0.1, "NO_TOOL": 0.9}, [])
