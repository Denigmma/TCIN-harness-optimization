"""Check the growth experiment without loading a trained encoder."""

import pytest

from testing.bench.catalogue_transfer import (
    SEEDS,
    SIZES,
    catalogue,
    grouped,
    item,
    pool,
)


def state():
    """Construct a two-positive held-out state for ranking and catalogue checks."""
    return {
        "id": "demo-s0",
        "context": "one request\none observation",
        "family": "domain",
        "source": "service-world/proxy-v2",
        "strategy": "GATHER",
        "positive_tools": ["a", "b"],
        "tools": [{"name": n, "description": n, "parameters": {}} for n in ("a", "b")],
    }


def test_nested_catalogues_and_identity():
    """Previously available tools retain their order and the true catalogue remains intact."""
    row = state()
    candidate = pool()
    for seed in SEEDS:
        prior = []
        for size in SIZES:
            tools = catalogue(row, size, seed, candidate)
            names = [tool["name"] for tool in tools]
            assert names == [t["name"] for t in catalogue(row, size, seed, candidate)]
            assert {r["name"] for r in row["tools"]} <= set(names)
            assert [n for n in names if n in prior] == prior
            assert len(names) == len(set(names))
            prior = names
    candidate["far"][0] = row["tools"][0]
    with pytest.raises(ValueError, match="collision"):
        catalogue(row, 16, 41, candidate)


def test_gold_conditioning_and_no_tool():
    """Use the labelled strategy for retrieval and the actual selected strategy for distraction."""
    row = state()
    tools = catalogue(row, 16, 41, pool())
    decoy = next(t["name"] for t in tools if t["name"] not in ("a", "b"))
    prediction = {
        "tools": {"GATHER": {decoy: 1.0, "a": 0.8, "NO_TOOL": 0.6, "b": 0.4}},
        "tool": "a",
        "intervene": True,
    }
    entry = item(row, 16, 41, tools, prediction, 20)
    assert entry["r3"] == 0.5 and entry["mrr"] == 0.5
    assert entry["rank1_distractor"] and not entry["selected_distractor"]
    row["positive_tools"] = []
    muted = item(row, 16, 41, tools, prediction, 21)
    assert muted["mrr"] == pytest.approx(1 / 3) and muted["gold_type"] == "NO_TOOL"
    repeats = grouped([entry, dict(entry, seed=127)])
    assert repeats[0]["n_states"] == 1 and repeats[0]["passes"] == 2
