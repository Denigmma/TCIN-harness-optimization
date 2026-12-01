"""Protect external-score denominators and the position manipulation without model inference."""

from testing.bench.qwen_capacity import constraints, held_indices, metrics


def test_identical_middle_with_opposite_targets():
    """Only placement and the paired user directive vary inside one synthetic case."""
    rows = [r for r in constraints() if r["group"] == "library-0"]
    for view in ("short", "head", "middle", "tail", "middle_1024"):
        a, b = [r for r in rows if r["view"] == view]
        assert a["gold"] != b["gold"] and a["tools"] == b["tools"]
        assert a["context"] != b["context"]
    sample = range(550)
    visible = held_indices(list(sample), 384)
    assert visible[:128] == list(range(128))
    assert visible[128:] == list(range(294, 550))
    assert held_indices(list(sample), 1024) == list(sample)


def test_no_tool_and_ties_in_external_ranking():
    """Rank observed calls exclusively among real APIs while preserving native no-call decisions."""
    scores = {"z": 0.2, "a": 0.2, "NO_TOOL": 0.6}
    result = metrics(scores, ["z"])
    assert result["decision"] == "NO_TOOL"
    assert result["top3"] == ["a", "z"]
    assert result["mrr"] == 0.5
    assert result["recall3"] == 1.0
    assert metrics(scores, [])["mrr"] is None
