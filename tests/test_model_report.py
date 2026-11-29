"""Regression checks for support accounting in intervention comparisons."""

import pytest

from tcin_model.baselines import fixed, lexical, silence
from tcin_model.report import observation, summary


def state():
    """A single replay state with the GATHER arm intentionally unmeasured."""
    return {
        "id": "q1",
        "family": "library",
        "source": "simulator",
        "context": "inspect the offer",
        "strategy": "GATHER",
        "positive_tools": ["inspect"],
        "tools": [
            {"name": "inspect", "description": "inspect one offer", "parameters": {}}
        ],
        "intervention_effects": [
            {"strategy": "CONTINUE", "tool": "NO_TOOL", "delta": -1 / 3}
        ],
    }


def test_identification_and_support_bounds():
    """Silence is identified throughout, while an unmeasured hint has unknown benefit."""
    row = state()
    muted, active, unknown = [
        observation(row, f(row)) for f in [silence, fixed, lexical]
    ]
    report = summary([muted, active, unknown])
    assert report["active"] == 2
    assert report["identified_policy_states"] == 2
    assert report["unmeasured_active_states"] == 1
    assert report["mean_identified_proxy_delta"] == pytest.approx(-1 / 6)
    assert report["proxy_delta_lower_bound"] == pytest.approx(-4 / 9)
    assert report["proxy_delta_upper_bound"] == pytest.approx(2 / 9)
    assert unknown["tool_mrr"] == 1
    assert muted["strategy_correct"] is None


def test_no_tool_on_empty_catalogue():
    """Both simple advisors operate when there are no external tools to rank."""
    row = state()
    row.update(tools=[], positive_tools=[], intervention_effects=[])
    for advisor in (lexical, fixed):
        result = observation(row, advisor(row))
        assert result["gold_no_tool"] and result["tool"] == "NO_TOOL"
        assert result["observed_policy_effect"] is None


def test_ensemble_mixes_joint_probabilities_before_conditioning():
    """A member with little mass on a strategy contributes little to its tool ranking."""
    from tcin_model.data import ASPECTS, STRATEGIES
    from tcin_model.decision import decision
    from tcin_model.ensemble import combine

    first_prior = dict(zip(STRATEGIES, (0.7, 0.1, 0.1, 0.1)))
    second_prior = dict(zip(STRATEGIES, (0.1, 0.7, 0.1, 0.1)))
    first_tools = {c: {"inspect": 1.0, "NO_TOOL": 0.0} for c in STRATEGIES}
    second_tools = {c: {"inspect": 0.0, "NO_TOOL": 1.0} for c in STRATEGIES}
    effects = {c: {"inspect": -0.5, "NO_TOOL": 0.5} for c in STRATEGIES}
    first = decision(dict.fromkeys(ASPECTS, 0.3), first_prior, first_tools, effects)
    second = decision(dict.fromkeys(ASPECTS, 0.7), second_prior, second_tools, effects)
    result = combine([first, second])
    assert result["tools"]["CONTINUE"]["inspect"] == pytest.approx(0.875)
    assert result["tools"]["GATHER"]["inspect"] == pytest.approx(0.125)
    assert result["strategy"] == "CONTINUE" and result["tool"] == "inspect"
    assert not result["intervene"]
    assert result["uncertainty"]["strategy_disagreement_nats"] > 0
    assert result["uncertainty"]["selected_effect_std"] == 0
    assert all(
        v == pytest.approx(0.2) for v in result["uncertainty"]["aspect_std"].values()
    )
