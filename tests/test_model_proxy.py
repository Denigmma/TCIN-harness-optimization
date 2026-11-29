"""Ensure paired proxy evaluation faithfully replays the frozen data-generating actor."""

import copy

from tcin_harness.world import make_case
from tcin_model.baselines import fixed, silence
from tcin_model.proxy_eval import CachedAdvice, continuation, experiment, quantify
from testing.bench.collect_branches import rollout, snapshot


def trace():
    """Restore a real post-tool checkpoint from a held-out domain."""
    case = make_case("library", 0, "book")
    world, events = snapshot(case, 1)
    return {
        "id": case["id"] + "-s1",
        "case": case,
        "prefix": events,
        "checkpoint": world,
        "split": "test",
        "family": case["family"],
    }


def test_once_matches_original_rollout_for_advice_and_silence():
    """Without changing budgets or the RNG, reproduce event logs and grades exactly."""
    state = trace()
    saved = copy.deepcopy(state)
    for seed in ("check-1", "check-2", "check-3"):
        for advisor, hint in [(fixed, ("CONTINUE", "NO_TOOL")), (silence, None)]:
            expected = rollout(
                state["case"], state["checkpoint"], state["prefix"], hint, seed
            )
            actual = continuation(state, seed, CachedAdvice(advisor))
            assert {k: actual[k] for k in expected} == expected
    assert state == saved


def test_repeat_uses_recent_observations_and_respects_silence():
    """The advisor sees the factual log only, including the most recent simulated action."""
    state = trace()
    seen = []

    def recorder(row):
        assert set(row) == {"context", "tools"}
        seen.append(row["context"])
        return silence(row)

    pairs = experiment([state], CachedAdvice(recorder), "repeat", 4, "test-paired")
    stats = quantify(pairs)
    assert len(set(seen)) > 1
    assert stats["ties"] == 4 and stats["paired_delta"] == 0
    assert stats["paired_cluster_ci95"] == [0.0, 0.0]
    assert all(p["advised"]["events"] == p["control"]["events"] for p in pairs)
