"""Check paired test inference and reject inconsistent gold labels and digests."""

import copy
import json

import pytest

from testing.bench.compare_decisions import (
    compare_source,
    normalize_hashes,
    read_predictions,
    task_id,
)


def test_grouping_multiline_goals_ties_and_repeated_tasks():
    row = {
        "source": "tau-retail-train",
        "context": "First line\nRest of goal\nObservation 1",
        "id": "test",
    }
    changed = {
        **row,
        "context": row["context"].replace("Observation 1", "Observation 2"),
    }
    distinct = {
        **row,
        "context": row["context"].replace("Rest of goal", "Another goal"),
    }
    assert task_id(row) == task_id(changed) != task_id(distinct)
    assert (
        task_id({"source": "service-world/proxy-v2", "id": "library-4-book-s12"})
        == "library-4-book"
    )
    ids = ["a", "b", "c", "d"]
    targets = {s: {"task": "first" if s in "abc" else "second"} for s in ids}
    ref = {k: (v, v, v) for k, v in zip(ids, [1, 1, 1, 0], strict=True)}
    alt = {k: (v, v, v) for k, v in zip(ids, [0, 0, 1, 1], strict=True)}
    result = compare_source(ids, targets, ref, alt, repetitions=500, seed=42)
    metric = result["metrics"]["joint_accuracy"]
    assert (metric["wins"], metric["ties"], metric["losses"]) == (2, 1, 1)
    assert metric["delta"] == 0.25 and metric["ci95"] == pytest.approx([-1, 2 / 3])
    assert result["states_per_task"] == {3: 1, 1: 1}
    all_tied = compare_source(ids, targets, ref, ref, repetitions=100, seed=42)[
        "metrics"
    ]["gold_strategy_tool_mrr"]
    assert all_tied["ties"] == 4 and all_tied["ci95"] == [0, 0]


def test_validate_prediction_files_before_comparison(tmp_path):
    targets = {
        "state": {
            "source": "tau-retail-train",
            "family": "retail-test",
            "task": "goal",
            "strategy": "GATHER",
            "tools": ["lookup"],
            "catalogue": {"lookup", "NO_TOOL"},
        }
    }
    row = {
        "id": "state",
        "source": "tau-retail-train",
        "family": "retail-test",
        "gold_strategy": "GATHER",
        "gold_tools": ["lookup"],
        "strategy": "GATHER",
        "tool": "lookup",
        "strategy_correct": True,
        "joint_correct": True,
        "tool_mrr": 1,
        "gold_strategy_ranking": ["lookup", "NO_TOOL"],
    }
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps(row) + "\n")
    hashes = {"tau-retail/annotated/records.jsonl": "0" * 64}
    report = {
        "metadata": {"method": "lexical", "split": "test", "data_sha256": hashes},
        "overall": {"n": 1, "joint_correct": 1, "tool_mrr": 1, "strategy_correct": 1},
    }
    meta = tmp_path / "report.json"
    meta.write_text(json.dumps(report))

    def read(**args):
        return read_predictions("lexical", predictions, targets, hashes, **args)

    assert read(smoke=True)[0] == {"state": (1, 1, 1)}
    with pytest.raises(ValueError, match="trained checkpoint"):
        read(smoke=False)
    with pytest.raises(ValueError, match="checksum mismatch"):
        read(smoke=True, expected_hash="1" * 64)
    for patch, message in [
        ({"gold_tools": ["NO_TOOL"]}, "target mismatch"),
        ({"id": "unexpected"}, "unexpected test ID"),
        ({"tool_mrr": 0.5}, "decision metrics"),
        ({"gold_strategy_ranking": ["lookup", "lookup"]}, "ranked tools"),
    ]:
        predictions.write_text(json.dumps({**row, **patch}) + "\n")
        with pytest.raises(ValueError, match=message):
            read(smoke=True)
    predictions.write_text("")
    with pytest.raises(ValueError, match="coverage"):
        read(smoke=True)
    predictions.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        read(smoke=True)
    predictions.write_text(json.dumps(row) + "\n")
    invalid = copy.deepcopy(report)
    invalid["metadata"]["data_sha256"]["tau-retail/annotated/records.jsonl"] = "f" * 64
    meta.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="recorded source checksums"):
        read(smoke=True)
    with pytest.raises(ValueError, match="Ambiguous"):
        normalize_hashes(
            {**hashes, "/mount/tau-retail/annotated/records.jsonl": "0" * 64}
        )
