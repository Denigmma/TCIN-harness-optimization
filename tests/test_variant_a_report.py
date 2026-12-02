"""Common-prefix gating, scientific ties and separate billing/exposure regressions."""

import functools
import operator
from itertools import product

from testing.bench import journal
from testing.bench.variant_a_report import arm_path, build, costs, exposure, render


def design():
    return {
        "config": {
            "name": "fixture",
            "actors": [{"id": "actor"}],
            "harnesses": [{"id": "native"}],
            "conditions": ["silence", "small", "large"],
            "primary": {"actor": "actor", "harness": "native", "condition": "small"},
        },
        "blocks": [
            ["alpha-01", "beta-01"],
            ["alpha-02", "beta-02"],
            ["alpha-03", "beta-03"],
        ],
    }


def save(study, arm, case, success=True, status="completed"):
    t = {
        "status": "completed",
        "grade": {"success": success},
        "metrics": {},
        "trace": [],
    }
    r = {
        "id": case,
        "family": case.rsplit("-", 1)[0],
        "success": False if status == "actor_failure" else success,
        "status": status,
        "turns": [t, t] if status == "completed" else [],
    }
    target = arm_path(study, "actor", "native", arm) / (case + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    journal.save(target, r)


def test_one_missing_cell_prevents_quality_even_with_later_complete_block(tmp_path):
    d = design()
    for c, ident in product(
        d["config"]["conditions"], functools.reduce(operator.iadd, d["blocks"], [])
    ):
        if c == "large" and ident == "beta-01":
            continue
        save(tmp_path, c, ident, True)
    result = build(tmp_path, d)
    assert result["blocks"][1]["complete"] and result["complete_prefix_blocks"] == 0
    assert all(
        c["paired"] == 0 and c["delta"] is None and c["family_ci95"] is None
        for c in result["contrasts"]
    )
    assert "effects and confidence intervals are unavailable" in render(result)


def test_matched_rescue_harm_and_ties_ignore_partial_block(tmp_path):
    d = design()
    for c, ident in product(d["config"]["conditions"], d["blocks"][0]):
        passed = (
            ident == "alpha-01"
            if c == "silence"
            else ident == "beta-01"
            if c == "small"
            else True
        )
        save(tmp_path, c, ident, passed, "actor_failure" if not passed else "completed")
    for c in d["config"]["conditions"]:
        save(tmp_path, c, "alpha-02", True)
    result = build(tmp_path, d)
    small, large = result["contrasts"]
    assert (
        result["complete_prefix_blocks"] == 1
        and result["paired_cases_per_contrast"] == 2
    )
    assert (small["rescued"], small["harmed"], small["tied"], small["delta"]) == (
        1,
        1,
        0,
        0,
    )
    assert (
        small["family_ci95"] == [-1, 1] and small["by_family"]["alpha"]["harmed"] == 1
    )
    assert small["primary"] and not large["primary"] and large["delta"] == 0.5
    assert result["cells"][0]["unattempted_cases"] == 3


def test_separate_queue_gpu_and_unknown_charge():
    metrics = {
        "tool_calls": 1,
        "advisor_calls": 1,
        "feedback_messages": 1,
        "elapsed_seconds": 2,
    }

    def event(hit):
        return {
            "advisor": {
                "remote_advisor": {
                    "id": "same",
                    "wait_seconds": 2 if not hit else 0.1,
                    "queue_seconds": 1,
                    "gpu_seconds": 0.25,
                    "cache_hit": hit,
                }
            }
        }

    data = exposure(
        [
            {
                "turns": [
                    {"metrics": metrics, "trace": [event(False)]},
                    {"metrics": metrics, "trace": [event(True)]},
                ]
            }
        ]
    )
    assert data["queue_seconds_on_measured_misses"] == {"n": 1, "p50": 1, "p95": 1}
    assert (
        data["gpu_seconds_per_unique_remote_state"]["n"] == 1
        and data["cache_hits"] == 1
    )
    assert data["advisor_wait_seconds_including_transport_and_compute"]["n"] == 2
    cost = costs(
        [
            {
                "status": "unknown",
                "cost_pico": 3,
                "reserved_pico": 7,
                "input_tokens": None,
                "output_tokens": None,
                "usage_json": None,
            }
        ]
    )
    assert cost["reserved_unsettled_usd"] == 4e-12 and cost["incurred_usd"] == 3e-12
    assert (
        cost["requests_with_token_counts"] == 0
        and cost["known_reasoning_tokens"] is None
    )
