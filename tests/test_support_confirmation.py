"""Audit ranking denominators, matched clusters and held-out selection independently of weights."""

import pytest

from scripts.collect_support_confirmation import checked, describe, interval, retrieval
from testing.bench.support_confirmation import digest, select_stress


def sample(size):
    """Build a transparent scored state whose learned and cosine orders oppose each other."""
    names = [f"api{i:02}" for i in range(size)]
    row = {
        "id": "test",
        "panel": "natural",
        "source": "fixture",
        "dialogue_id": "d",
        "context": "A visible earlier request",
        "tools": [{"name": n} for n in names],
        "positive_tools": names[-1:],
    }
    semantic = size > 14
    learned = list(reversed(names))
    chosen = names[0] if semantic else learned[0]
    message = "Suggested tool: {}. Use your own judgment."
    raw = {
        **{
            k: row[k]
            for k in ("id", "panel", "source", "dialogue_id", "positive_tools")
        },
        "pair": None,
        "visible_sha256": digest({k: row[k] for k in ("context", "tools")}),
        "marginal": {v: (i + 1) / 100 for i, v in enumerate(names)},
        "cosine": {v: 1 - i / 100 for i, v in enumerate(names)},
        "native_ranking": learned,
        "ranked_candidates": names if semantic else learned,
        "catalogue_route": "semantic" if semantic else "learned",
        "native_intervene": True,
        "native_tool": learned[0],
        "native_feedback": message.format(learned[0]),
        "native_effects": dict.fromkeys(names, 0.3),
        "estimated_effect": 0.3,
        "intervene": True,
        "tool": chosen,
        "feedback": message.format(chosen),
    }
    return row, raw


def test_retrieval_and_abstention_denominators():
    assert retrieval(["a", "b", "c", "d"], ["b", "d"]) == {
        "recall1": 0,
        "recall3": 0.5,
        "mrr": 0.5,
    }
    assert retrieval(["a"], []) is None
    r, x = sample(14)
    call = checked(r, x)
    r["positive_tools"] = x["positive_tools"] = []
    no = checked(r, x)
    result = describe([call, no])
    assert (result["calls"], result["no_calls"]) == (1, 1)
    assert result["retrieval"]["native"]["mrr"] == 1
    assert result["operational"]["no_call"]["rule"]["emitted_gold_real_tool"] == 0
    assert result["operational"]["no_call"]["rule"]["real_tool_suggestions"] == 1


def test_boundary_and_recorded_feedback():
    for width in (14, 15):
        r, x = sample(width)
        assert bool(checked(r, x)["native_feedback"] == x["feedback"]) == (width == 14)
        old = x["feedback"]
        x["feedback"] += "tamper"
        with pytest.raises(ValueError, match="Feedback"):
            checked(r, x)
        x["feedback"] = old
        x["ranked_candidates"] = list(reversed(x["ranked_candidates"]))
        with pytest.raises(ValueError, match="ranked"):
            checked(r, x)


def test_underpowered_cluster_and_selection():
    rows = [
        {
            "source": s,
            "dialogue_id": str(i),
            "id": f"{s}-{i}-{j}",
            "positive_tools": ["a"],
        }
        for s in ("a", "b")
        for i in range(10)
        for j in range(2)
    ]
    selected = select_stress(rows)
    assert [r["id"] for r in selected] == [
        r["id"] for r in select_stress(list(reversed(rows)))
    ]
    assert len({(r["source"], r["dialogue_id"]) for r in selected}) == 12
    a = interval(rows, [0.25] * len(rows))
    assert a["ci95"] == [0.25, 0.25] and a["dialogues"] == 20
