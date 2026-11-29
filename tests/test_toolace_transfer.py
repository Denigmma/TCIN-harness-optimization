"""Check temporal boundaries, exact schema-name parsing and paired action metrics."""

import importlib.util
from pathlib import Path

from testing.bench.toolace_transfer import rank_metrics, summaries

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "toolace_prepare", ROOT / "data/toolace-transfer/prepare.py"
)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_upstream_batch_parser_preserves_real_names_and_quoted_delimiters():
    names = ["Trip Route", "Hours", "Amenities"]
    assert prepare.called_names(
        '[Trip Route(location="A, B", values=[1, 3]), Hours(note=")")]', names
    ) == ["Trip Route", "Hours"]
    assert prepare.called_names("[Wrong(arg=4)]", names) is None
    assert prepare.called_names("[Hours(x=4),]", names) is None


def test_observed_prefix_stops_before_future_assistant_and_next_user():
    events = [
        {"from": "user", "value": "Plan a trip"},
        {"from": "assistant", "value": "[Hours()]"},
        {"from": "tool", "value": '[{"name":"Hours","results":{"open":true}}]'},
        {"from": "assistant", "value": "[Trip Route(future_value=4242)]"},
    ]
    tools = [{"name": s} for s in ("Hours", "Trip Route", "Amenities")]
    ((index, prefix, gold),) = prepare.state_candidates(events, tools)
    assert (
        index == 2
        and gold == ["Trip Route"]
        and "4242" not in prefix
        and "Trip Route" not in prefix
    )
    events.insert(3, {"from": "user", "value": "New job"})
    assert prepare.state_candidates(events, tools) == [(index, prefix, [])]
    events[2]["value"] = '[{"name":"Amenities","results":{}}]'
    assert not prepare.state_candidates(events, tools)


def test_stable_tie_and_abstention_counts():
    scores = {"B": 0.1, "A": 0.1, "C": 0.1, "D": 0}
    assert rank_metrics(scores, ["B"]) == {"mrr": 0.5, "recall_at_3": 1, "hit_at_1": 0}
    rows = [
        {"dialogue_id": "a", "positive_tools": ["B"]},
        {"dialogue_id": "b", "positive_tools": []},
    ]
    for row in rows:
        for k in ("cosine", "tcin_marginal", "tcin_policy", "bm25"):
            row[k] = {"scores": scores, "action": "NO_TOOL"}
    r = summaries(rows)
    assert r["methods"]["cosine"]["counts"] == {
        "correct_api": 0,
        "wrong_api": 0,
        "missed_call": 1,
        "unnecessary_call": 0,
        "correct_silence": 1,
    }
    assert r["paired_cosine_minus"]["tcin_marginal"]["mrr"]["ties"] == 1
