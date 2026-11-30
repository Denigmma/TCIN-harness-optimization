"""Verify fixed-weight policy isolation and paired outcome bookkeeping."""

from copy import deepcopy

import pytest

from testing.bench.gate_ablation import SharedDecisions, compare, paired


def test_policies_share_one_decision_on_each_context():
    """Both policies must consume one calibrated action even on exact zero effects."""
    n = 0

    def predict(row):
        nonlocal n
        n += 1
        effect = {"good": 0.5, "uncertain": 0.0, "harm": -0.6}[
            row["context"].splitlines()[0]
        ]
        return {
            "estimated_effect": effect,
            "intervene": effect > 0,
            "strategy": "GATHER",
            "tool": "read_policy",
        }

    shared = SharedDecisions(predict)
    for text in ("good", "uncertain", "harm"):
        for mode in ("once", "repeat"):
            hint = shared.policy("gated", mode)(text, [])
            assert hint == (("GATHER", "read_policy") if text == "good" else None)
            assert shared.policy("always", mode)(text, []) == ("GATHER", "read_policy")
    assert n == len(shared.audit()) == 3
    assert all(sum(r["counts"].values()) == 4 for r in shared.audit())


def sample(strategy):
    """Build a common-seed pair with the feedback outcome provided by the caller."""
    base = {"success": False, "feedback": [], "events": [], "answer": "", "effects": []}
    return {
        "state_id": "s",
        "request_id": "r",
        "family": "d",
        "seed": "run/s/0",
        "control": deepcopy(base),
        "advised": {**base, "success": strategy},
    }


def test_comparison_rejects_different_control_and_tracks_sign():
    """A positive direct contrast represents a success for the gated policy alone."""
    arms = {"gated": [sample(True)], "always": [sample(False)]}
    report = compare(paired(arms))
    assert report["gated_vs_always"]["paired_cluster_ci95"] == [1.0, 1.0]
    assert report["success_pattern_control_gated_always"] == {"010": 1}
    arms["always"][0]["control"]["answer"] = "different"
    with pytest.raises(ValueError, match="silent"):
        paired(arms)
