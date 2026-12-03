"""First-attempt service and grade sensitivity in a fully paired panel."""

import pytest

from testing.bench import variant_a_timeout_report as report

BASE = ("actor", "native", "silence")
SMALL = ("actor", "native", "small")
LARGE = ("actor", "native", "large")
CASES = ["alpha-01", "beta-01"]


def row(cell, case, turn, **extra):
    return {
        "actor_id": cell[0],
        "harness_id": cell[1],
        "condition": cell[2],
        "phase": "ordinary",
        "episode_id": "scope/" + case,
        "turn": turn,
        "status": "quarantined_undelivered_504",
        **extra,
    }


def evaluate(cells, rows, *, first_grade=True, cases=CASES, ledger=True):
    receipts = {
        (*cell, c): {"completed_grades": [first_grade, True]}
        for cell in cells
        for c in cases
    }
    return report.sensitivity(
        cases,
        cells,
        dict.fromkeys(receipts, first_grade),
        receipts,
        report.affected_turns(rows),
        ledger_present=ledger,
    )


@pytest.mark.parametrize("advisor", [SMALL, LARGE])
def test_shared_control_propagates_to_each_contrast(advisor):
    rows = [row(BASE, CASES[0], 2), row(BASE, CASES[0], 1)]
    s = evaluate([BASE, advisor], rows)
    assert s["control"]["affected_episodes"] == 1
    assert s["affected_unique_cases"] == 1
    assert s["delta_counting_undelivered_as_failed"] == 0.5
    assert s["unknown_first_answer_delta_bounds"] == [0, 0.5]


def test_treatment_alone_and_both_arms_bound_missing_answers():
    rows = [
        row(
            SMALL,
            CASES[0],
            1,
            status="unknown",
            first_attempt_infrastructure_failure=True,
        )
    ]
    treatment = evaluate([BASE, SMALL], rows)
    assert treatment["unknown_first_answer_delta_bounds"] == [-0.5, 0]
    both = evaluate([BASE, SMALL], rows + [row(BASE, CASES[0], 2)])
    assert both["delta_counting_undelivered_as_failed"] == 0
    assert both["unknown_first_answer_delta_bounds"] == [-0.5, 0.5]
    assert both["affected_unique_cases"] == 1


def test_failed_prior_grade_identifies_both_turn_failure():
    s = evaluate([BASE, SMALL], [row(SMALL, CASES[0], 2)], first_grade=False)
    assert s["treatment"]["unknown_first_answer_outcomes"] == 0
    assert s["unknown_first_answer_delta_bounds"] == [0, 0]


def test_unknown_responses_error_after_rate_limit_stays_distinct_from_504():
    rows = [
        row(SMALL, CASES[0], 2, status="quarantined_429"),
        row(SMALL, CASES[0], 2, status="quarantined_undelivered_responses", ordinal=-2),
        row(BASE, CASES[1], 1),
    ]
    assert report.affected_turns(rows) == {(*BASE, CASES[1]): 1}
    assert report.affected_turns(rows, include_responses=True) == {
        (*BASE, CASES[1]): 1,
        (*SMALL, CASES[0]): 2,
    }


def test_missing_panels_ledger_and_irrelevant_attempts():
    rows = [
        row(BASE, CASES[0], 1, phase="qualification"),
        row(BASE, "other-01", 1),
        row(SMALL, CASES[1], 1, status="settled"),
    ]
    assert evaluate([BASE, SMALL], rows)["affected_unique_cases"] == 0
    assert (
        evaluate([BASE, SMALL], rows, cases=[])["unknown_first_answer_delta_bounds"]
        is None
    )
    assert evaluate([BASE, SMALL], rows, ledger=False)["affected_unique_cases"] is None
