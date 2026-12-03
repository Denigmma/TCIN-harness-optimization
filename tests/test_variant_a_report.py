"""Common-prefix gating, scientific ties and separate billing/exposure regressions."""

import functools
import operator
from itertools import product

from testing.bench import journal
from testing.bench.variant_a_report import (
    PICO,
    arm_path,
    build,
    costs,
    exposure,
    intervention_counts,
    paired_actor_cost,
    render,
    tariff_periods,
)


def test_tariff_periods_use_actual_charges_and_keep_prior_reserves():
    actors = [
        {"id": "a", "input_usd_per_million": 0.0507, "output_usd_per_million": 0.2028}
    ]
    prior = {
        "actor_id": "a",
        "status": "quarantined_price_refusal",
        "cost_pico": None,
        "reserved_pico": PICO,
    }
    current = {
        **prior,
        "status": "settled",
        "cost_pico": PICO // 5,
        "amended_input_rate": "0.30",
        "amended_output_rate": "1.20",
    }
    old, new = tariff_periods([prior, current], actors)
    assert old["basis"] == "registration" and old["reserved_unsettled_usd"] == 1
    assert new["basis"] == "amendment" and new["reserved_unsettled_usd"] == 0
    assert new["input_cap_per_million"] == 0.3 and new["incurred_usd"] == 0.2


def test_paired_actor_cost_bounds_include_retries_and_ignore_other_cases():
    def row(case, status, cost, reserve):
        return {
            "episode_id": "scope/" + case,
            "status": status,
            "cost_pico": cost * PICO if cost is not None else None,
            "reserved_pico": reserve * PICO,
        }

    cases = {"a", "b"}
    control = [row("a", "settled", 1, 5), row("b", "settled", 2, 4)]
    treatment = [row("a", "settled", 3, 5), row("b", "settled", 1, 6)]
    control.append(row("a", "quarantined_429", None, 2))
    treatment.extend([row("b", "audit_hold", 1, 2), row("c", "unknown", None, 9)])
    result = paired_actor_cost(cases, control, treatment)
    assert result["control_usd_per_case_bounds"] == [1.5, 2.5]
    assert result["advised_usd_per_case_bounds"] == [2.5, 3.0]
    assert result["incremental_usd_per_case_bounds"] == [0, 1.5]
    assert paired_actor_cost({"a", "b", "c"}, control, treatment) is None
    assert paired_actor_cost(set(), control, treatment) is None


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
        "turns": [t, t]
        if status == "completed"
        else [{**t, "status": "budget_exhausted"}]
        if status == "actor_failure"
        else [],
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
    assert result["exploratory_pooled_contrasts"][0]["family_ci95"] == [-1, 1]
    assert (
        result["cells"][0]["prefix_interventions"][
            "first_failure_turn_1_budget_exhausted"
        ]
        == 1
    )


def test_parallel_hints_match_only_the_next_actor_in_the_same_turn():
    def hint(tool):
        return {
            "event": "tool",
            "advisor": {"tool": tool, "feedback": f"Suggested tool: {tool}."},
        }

    def decision(*tools):
        return {"event": "actor", "calls": list(tools)}

    turns = [
        {
            "status": "completed",
            "grade": {"success": False},
            "trace": [hint("a"), hint("b"), decision("b"), decision("a"), hint("c")],
        },
        {"status": "actor_output_limited", "trace": [decision("c")]},
    ]
    counts = intervention_counts(turns)
    assert counts["first_failure_turn_1_grader"] == 1
    assert counts["first_failure_turn_2_actor_output_limited"] == 0
    assert counts["attached_hints"] == 3
    assert counts["named_hints_without_next_decision"] == 1
    assert counts["named_hints_with_next_decision"] == 2
    assert counts["next_decision_included_tool"] == 1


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
                    "gpu_seconds": 0 if hit else 0.25,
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
        data["gpu_seconds_per_unique_remote_state"]
        == {"n": 1, "p50": 0.25, "p95": 0.25}
        and data["unique_states_gpu_seconds_sum"] == 0.25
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


def test_retry_time_tokens_and_recovery_denominators():
    import json

    scope = {
        "episode_id": "case-01",
        "turn": 1,
        "actor_id": "model",
        "harness_id": "native",
        "condition": "silent",
        "phase": "ordinary",
    }
    first = {
        **scope,
        "status": "quarantined_429",
        "cost_pico": None,
        "reserved_pico": 9,
        "ordinal": 1,
        "created_utc": 1,
        "first_observation_utc": 2,
        "usage_json": None,
        "input_tokens": None,
        "output_tokens": None,
    }
    retry = {
        **first,
        "status": "settled",
        "ordinal": -1,
        "created_utc": 67,
        "first_observation_utc": 72,
        "cost_pico": 4,
        "replay_events": 2,
        "usage_json": json.dumps(
            {
                "input_tokens": 10,
                "output_tokens": 2,
                "output_tokens_details": {"reasoning_tokens": 3},
            }
        ),
    }
    result = costs([first, retry])
    assert (
        result["dispatched_requests"],
        result["retry_send_reservations"],
        result["unique_billing_decisions"],
    ) == (2, 1, 1)
    assert (
        result["requests_with_confirmed_charge"],
        result["requests_without_confirmed_charge"],
    ) == (1, 1)
    assert result["known_input_tokens"] == 10 and result["known_output_tokens"] == 2
    assert (
        result["requests_with_token_counts"]
        == result["requests_using_saved_response_token_counts"]
        == 1
    )
    assert result["requests_with_reported_reasoning_above_output_count"] == 1
    assert result["cached_response_replays"] == 2
    assert result["send_to_first_recorded_outcome_seconds"] == {
        "n": 2,
        "p50": 3,
        "p95": 5,
    }
    assert result["observed_episode_first_send_to_last_outcome_seconds"]["p50"] == 71
    assert result["incurred_usd"] == 4e-12 and result["reserved_unsettled_usd"] == 9e-12


def test_archived_failed_turn_not_completed_prefix_or_quality(tmp_path):
    d = design()
    for c, ident in product(d["config"]["conditions"], d["blocks"][0]):
        save(tmp_path, c, ident, True)
    p = arm_path(tmp_path, "actor", "native", "small") / "alpha-01.json"
    rec = journal.read_json(p)
    failed = {
        **rec,
        "status": "infrastructure_error",
        "success": False,
        "turns": [
            {**rec["turns"][0], "metrics": {"tool_calls": 44, "elapsed_seconds": 55}},
            {
                **rec["turns"][1],
                "status": "infrastructure_error",
                "metrics": {"model_calls": 2, "tool_calls": 3, "elapsed_seconds": 4},
            },
        ],
    }
    digest = journal.digest(failed)
    path = p.parent.parent / "attempts" / rec["id"] / (digest + ".json")
    path.parent.mkdir(parents=True)
    journal.save(path, failed)
    rec["recovery"] = [{"turn": 2, "archive_sha256": digest}]
    journal.save(p, rec)
    result = build(tmp_path, d)
    assert (
        result["complete_prefix_blocks"] == 1 and result["contrasts"][0]["paired"] == 2
    )
    cell = next(r for r in result["cells"] if r["condition"] == "small")
    assert cell["prefix_recovery"]["failed_attempt_count"] == 1
    assert cell["prefix_recovery"]["failed_attempt_tool_calls"] == 3
    assert cell["prefix_recovery"]["observed_all_attempt_turn_seconds_sum"] == 4
    path.unlink()
    assert (
        next(r for r in build(tmp_path, d)["cells"] if r["condition"] == "small")[
            "prefix_recovery"
        ]["missing_archives"]
        == 1
    )


def test_partial_counter_and_infra_never_become_an_actor_failure(tmp_path):
    import pytest

    from testing.bench.variant_a_report import outcome

    r = {
        "id": "alpha-01",
        "family": "alpha",
        "status": "actor_failure",
        "success": False,
        "turns": [{"status": "infrastructure_error"}],
    }
    with pytest.raises(ValueError, match="actor-side"):
        outcome(r, r["id"])
    path = arm_path(tmp_path, "actor", "native", "small") / "alpha-01.json"
    path.parent.mkdir(parents=True)
    journal.save(
        path,
        {
            **r,
            "status": "in_flight",
            "turns": [],
            "active_turn_metrics": {"model_calls": 1, "tool_calls": 2},
        },
    )
    result = build(tmp_path, design())
    sample = next(c["observed"] for c in result["cells"] if c["condition"] == "small")
    assert (
        sample["partial_turn_metric_snapshots"] == 1
        and sample["turn_receipts"] == 0
        and sample["tool_calls"] == 2
    )
    assert sample["turn_wall_seconds"]["n"] == 0
    assert result["complete_prefix_blocks"] == 0
