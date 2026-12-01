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


def test_pair_assignment_distinguishes_direction_and_handles_equal_inputs():
    """Verify exact 0.5 tie credit on an indistinguishable opposite-intent pair."""
    import numpy as np

    from testing.bench.qwen_representation import scores

    items = [
        {
            "id": name,
            "source": "Constraint",
            "group": "x",
            "gold": [name],
            "view": "short",
            "visible_sha256": name,
            "schema_indices": [0, 1],
            "names": ["a", "b"],
        }
        for name in ("a", "b")
    ]
    vectors = {
        "schemas": np.eye(2),
        "original": np.eye(2),
        "adapted": np.array([[1.0, 0.0], [1.0, 0.0]]),
    }
    _, [r] = scores(vectors, items)
    assert r["original"]["correct_pair_assignment"] == 1
    assert r["original"]["cosine_distance"] == 1
    assert r["adapted"]["correct_pair_assignment"] == 0.5
    assert r["adapted"]["cosine_distance"] == 0
