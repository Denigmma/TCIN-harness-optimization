"""Exercise the support-aware ranker at its exact routing and intervention boundaries."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")

from tcin_model import support_ranker
from tcin_model.data import NO_TOOL, describe_tools, load_records
from tcin_model.decision import decision
from testing.bench.run_v2 import ROOT, arm_identity


def scenario(n, *, silent=False, no_tool=False, alternative_delta=0.25):
    """Provide one verifiable baseline whose unadapted semantic order is different."""
    record = {
        "context": "Investigate the updated terms.",
        "tools": [
            {"name": f"tool_{i:02}", "description": "Retrieve a documented resource."}
            for i in range(n)
        ],
    }
    names, _ = describe_tools(record)
    probs = dict.fromkeys(names, 0.0)
    probs[names[-1] if no_tool else names[0]] = 1.0
    effects = dict.fromkeys(names, alternative_delta)
    effects[max(probs, key=probs.get)] = -0.5 if silent else 0.5
    output = decision(
        {"progress": 0.25}, {"GATHER": 1.0}, {"GATHER": probs}, {"GATHER": effects}
    )
    predictor = SimpleNamespace(predict=lambda _: deepcopy(output))
    return record, output, support_ranker.SupportRanker(predictor)


@pytest.mark.parametrize("size", [0, 3, 6, 14])
def test_in_support_keeps_every_operational_field_without_second_pass(
    monkeypatch, size
):
    def unexpected(*args):
        pytest.fail("Small catalogue triggered the original-context forward")

    monkeypatch.setattr(support_ranker, "frozen_cosines", unexpected)
    record, native, ranker = scenario(size)
    result = ranker.predict(record)
    assert {k: result[k] for k in native} == native
    assert result["catalogue_route"] == "learned"
    assert result["ranked_candidates"] == result["native_ranking"]
    assert NO_TOOL not in result["ranked_candidates"]


@pytest.mark.parametrize(
    "silent,no_tool,delta,expected_sent,expected_tool",
    [
        (False, False, 0.25, True, "tool_14"),
        (False, False, -0.3, False, "tool_14"),
        (True, False, 0.8, False, "tool_00"),
        (False, True, 0.8, True, NO_TOOL),
    ],
)
def test_outside_support_rechecks_effect_and_preserves_no_tool(
    monkeypatch, silent, no_tool, delta, expected_sent, expected_tool
):
    """A real-tool recommendation requires both original permission and a positive new arm."""
    record, native, ranker = scenario(
        15, silent=silent, no_tool=no_tool, alternative_delta=delta
    )

    def score(predictor, context, names, texts):
        return {name: float(i) for i, name in enumerate(names)}

    monkeypatch.setattr(support_ranker, "frozen_cosines", score)
    output, cosines = ranker.inspect(record, include_cosine=False)
    assert output["catalogue_route"] == "semantic"
    assert output["ranked_candidates"][0] == "tool_14"
    assert output["native_feedback"] == native["feedback"]
    assert output["tool"] == expected_tool and output["intervene"] == expected_sent
    assert bool(output["feedback"]) == expected_sent and set(cosines) == set(
        output["ranked_candidates"]
    )
    if not (silent or no_tool):
        assert output["estimated_effect"] == delta
        if expected_sent:
            assert "Suggested tool: tool_14." in output["feedback"]
    else:
        assert output["feedback"] == native["feedback"]


def test_training_envelope_and_calibrated_artifact():
    """The routing boundary comes from the actual training split and the registered checkpoint."""
    import json
    from collections import Counter

    train, _ = load_records(ROOT / "data")
    sizes = Counter(len(describe_tools(r)[1]) for r in train["train"])
    assert sizes == {6: 192, 14: 1512} and max(sizes) == support_ranker.TRAIN_MAX_TOOLS
    registry = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_text()
    )
    weight = next(row["checkpoint"] for row in registry if row["encoder"] == "qwen3-8b")
    assert all(
        weight["files"][k]["sha256"] == h
        for k, h in support_ranker.WEIGHT_HASHES.items()
    )
    manifest = {"benchmark": "test", "sha256": {}}
    ids = [
        arm_identity(
            "actor",
            "native",
            c,
            0,
            "window",
            manifest,
            registered_hashes=support_ranker.WEIGHT_HASHES,
        )
        for c in ("checkpoint", "support-ranker")
    ]
    assert (
        ids[0] != ids[1] and ids[0]["checkpoint_sha256"] == ids[1]["checkpoint_sha256"]
    )


def test_wrong_weights_fail_before_model_load(tmp_path):
    with pytest.raises(ValueError, match="released full Qwen"):
        support_ranker.SupportRanker.from_checkpoint(tmp_path)
