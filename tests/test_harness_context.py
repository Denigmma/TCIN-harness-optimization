"""Audit what the advisor retains from the past under a strict character budget."""

import copy

import pytest

from tcin_harness import run_turn
from tcin_harness.context import DEFAULT_MODE, observable_context


@pytest.mark.parametrize(
    "constraint",
    [
        "Only quote prices. Keep the existing booking.",
        "Нельзя отменять существующую бронь.",
        "Budget limit 47 credits.",
    ],
)
def test_distant_user_constraint_and_events_survive(constraint):
    """An older turn and its issued tool remain visible after twelve later messages."""
    history = [
        {"role": "system", "content": "SYSTEM_PRIVATE_SENTINEL"},
        {"role": "user", "content": "Compare the offices."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "A very long preamble. " * 150 + constraint},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,PRIVATE_IMAGE_SENTINEL"
                    },
                },
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "read_policy", "arguments": "{}"}}],
        },
        *[{"role": "assistant", "content": "Moving on. " * 180} for _ in range(14)],
        {"role": "user", "content": "Give me the final numbers."},
    ]
    event = {
        "tool": "inspect_offer",
        "arguments": {},
        "observation": {"middle": "x" * 9000, "total": 17},
        "grader": "PRIVATE_GRADER_SENTINEL",
    }
    original = copy.deepcopy((history, event))
    plain = observable_context(history, event, mode="window", char_limit=1200)
    memo = observable_context(history, event, char_limit=1200)
    fragment = constraint.split(".")[0]
    assert fragment not in plain and fragment in memo
    assert "read_policy x1" in memo and "read_policy" not in plain
    assert "Compare the offices." in memo and "Give me the final numbers." in memo
    assert all(
        len(context) <= 1200 and '"total": 17' in context and "SENTINEL" not in context
        for context in (plain, memo)
    )
    assert observable_context(history, event, char_limit=1200) == memo
    assert (history, event) == original


@pytest.mark.parametrize("harness", ["native", "langgraph", "openai-agents"])
def test_encoder_context_does_not_change_actor_history(harness):
    """Both context modes and the empty control must yield identical actor-visible bytes."""
    from json import dumps

    args = {
        "message": "Describe a service",
        "harness_id": harness,
        "actor_id": "offline-scripted",
    }
    expected = dumps(run_turn(**args)["history"])
    for mode in ("window", DEFAULT_MODE):
        observed = []

        def silent(record, observed=observed):
            observed.append(record["context"])
            return {"feedback": ""}

        answer = run_turn(**args, advisor=silent, context_mode=mode)
        assert dumps(answer["history"]) == expected
        assert observed and answer["metrics"]["feedback_messages"] == 0
