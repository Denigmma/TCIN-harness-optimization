"""Ensure exploratory scores preserve the primary denominator and failures."""

import pytest

from scripts.variant_a_diagnostics import paired, score


def _episode():
    def turn():
        return {
            "status": "completed",
            "trace": [],
            "grade": {
                "checks": {
                    "fact_action": False,
                    "workspace_state": True,
                    "ordered_writes": True,
                    "required_evidence": True,
                },
                "receipt": {"action": "reserve"},
            },
        }

    return {"family": "service-book", "status": "completed", "turns": [turn(), turn()]}


CONTRACTS = [{"fields": {"action": "booked"}}] * 2


def test_verb_aliases_keep_other_failures():
    record = _episode()
    result, mismatches = score(record, CONTRACTS)
    assert not result["strict"] and result["four_verbs"] and result["without_action"]
    assert mismatches == [("booked", "reserve")] * 2
    record["turns"][1]["grade"]["checks"]["workspace_state"] = False
    result, _ = score(record, CONTRACTS)
    assert not any(
        result[k] for k in ("strict", "four_verbs", "without_action", "state")
    )


@pytest.mark.parametrize("value", [None, "cancel", ["reserve"]])
def test_action_omission_can_hide_bad_receipts(value):
    record = _episode()
    record["turns"][0]["grade"]["receipt"]["action"] = value
    result, _ = score(record, CONTRACTS)
    assert result["without_action"] and not result["four_verbs"]


def test_terminal_failure_kept_as_loss_even_if_first_turn_passed():
    record = _episode()
    record["turns"].pop()
    record["status"] = "actor_failure"
    record["turns"][0]["grade"]["checks"]["fact_action"] = True
    result, _ = score(record, CONTRACTS)
    assert not any(result.values())


def test_web_history_retains_first_turn_evidence():
    record = _episode()
    record["family"] = "source-search"
    first, second = record["turns"]
    first["trace"] = [{"event": "tool", "tool": "search", "observation": {}}]
    for t in record["turns"]:
        t["grade"]["checks"]["fact_action"] = True
    second["grade"]["checks"]["required_evidence"] = False
    contracts = [{"evidence": ["search"]}] * 2
    assert score(record, contracts)[0]["source_history"]
    first["grade"]["checks"]["required_evidence"] = False
    assert not score(record, contracts)[0]["source_history"]


def test_pairing_preserves_opposite_changes_and_ties():
    cells = [
        {"silence": {"strict": a}, "treated": {"strict": b}}
        for a, b in [(True, True), (True, False), (False, True), (False, False)]
    ]
    assert paired(cells, "treated", "strict") == {
        "gain": 1,
        "loss": 1,
        "both": 1,
        "neither": 1,
    }
