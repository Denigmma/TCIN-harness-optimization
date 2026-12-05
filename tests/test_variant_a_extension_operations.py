"""Protect operational denominators, timing boundaries and aggregate privacy."""

import json
import sqlite3
from collections import defaultdict
from contextlib import closing

import pytest

from scripts import variant_a_extension_operations as ops


def bill(**kwargs):
    return {
        "episode_id": "private-scope",
        "turn": 1,
        "ordinal": 1,
        "status": "settled",
        "cost_pico": 20,
        "reserved_pico": 100,
        "input_tokens": 100,
        "output_tokens": 10,
        "created_utc": 3,
        "first_received": 5,
        "first_observation_utc": 5,
        "replay_events": 0,
        **kwargs,
    }


def lookup(**kwargs):
    return {
        "tier": "test",
        "gpu": "Apple Metal",
        "id": "private-id",
        "cache_hit": False,
        "origin_gpu_seconds": 2.0,
        "queue_seconds": 1.0,
        "wait_seconds": 3.2,
        **kwargs,
    }


def episode(events=(), advised=0, hints=0):
    return {
        "status": "completed",
        "success": False,
        "metrics": {
            "tool_calls": len(events),
            "advisor_calls": advised,
            "feedback_messages": hints,
        },
        "turns": [
            {"metrics": {"elapsed_seconds": 1.5}, "trace": list(events)},
            {"metrics": {"elapsed_seconds": 2.5}, "trace": []},
        ],
    }


def test_physical_retries_count_for_spend_and_replays_have_no_response_time():
    rows = [
        bill(
            status="quarantined_429",
            cost_pico=None,
            input_tokens=None,
            output_tokens=None,
            first_received=None,
        ),
        bill(
            ordinal=-1,
            replay_events=4,
            input_tokens=None,
            output_tokens=None,
            usage_json=json.dumps(
                {
                    "prompt_tokens": 20,
                    "completion_tokens": 5,
                    "completion_tokens_details": {"reasoning_tokens": 2},
                }
            ),
        ),
    ]
    result = ops.payment_stats(rows)
    assert result["physical"] == 2 and result["unique_billing_decisions"] == 1
    assert result["confirmed_usd"] == ops.dollars(20) and result[
        "held_usd"
    ] == ops.dollars(100)
    assert result["known_input_tokens"] == 20 and result["known_output_tokens"] == 5
    assert (
        result["known_reasoning_tokens"] == 2
        and result["requests_with_token_counts"] == 1
    )
    assert (
        result["cached_response_replays"] == 4
        and result["settled_first_send_seconds"]["n"] == 0
    )
    assert result["settled_resend_seconds"]["p50"] == 2
    assert "private-scope" not in json.dumps(result)


def test_late_reconciliation_excluded_from_direct_timing(tmp_path):
    with closing(sqlite3.connect(tmp_path / ops.x.history.LEDGER)) as db:
        db.execute("CREATE TABLE paid_audits(request_id,event,created_utc)")
        db.executemany(
            "INSERT INTO paid_audits VALUES(?,?,?)",
            [
                (1, "reserve", 0),
                (1, "received", 2),
                (1, "settled", 3),
                (1, "replay", 20),
                (2, "unknown", 5),
                (2, "received", 8),
                (2, "settled", 9),
                (3, "rejected", 10),
            ],
        )
        db.commit()
    assert ops.first_receipts(tmp_path) == {1: 2}


def test_inference_origin_counted_once_despite_cache_reuse():
    origin = ops.Inference()
    origin.add(lookup(), True)
    origin.add(lookup(cache_hit=True, queue_seconds=0, wait_seconds=0), False)
    result = origin.summary()
    assert result["lookups"] == 2 and result["visible_hints"] == 1
    assert result["origin_predictor_seconds"] == {"n": 1, "p50": 2, "p95": 2, "mean": 2}
    assert (
        result["hit_wait_seconds"]["p50"] == 0
        and result["miss_wait_seconds"]["p50"] == 3.2
    )
    assert result["miss_queue_seconds"]["n"] == 1
    assert "private-id" not in json.dumps(result)
    with pytest.raises(ValueError, match="Conflicting"):
        origin.add(lookup(origin_gpu_seconds=3), False)


def test_same_state_across_periods_separate_and_untrusted_names_suppressed():
    states = defaultdict(ops.Inference)
    for period, seconds in (("original", 1), ("extension", 2)):
        event = {
            "event": "tool",
            "tool": "private-prompt",
            "observation": {"error": "private-error"},
            "advisor": {
                "feedback": "private-hint",
                "remote_advisor": lookup(origin_gpu_seconds=seconds),
            },
        }
        record = episode([event], 1, 1)
        trace = ops.trace_counts(record, period, "test", states)
        panel = ops.Panel()
        panel.add(record, [bill()], trace)
        result = panel.summary()
        assert result["tools"] == {"other": 1} and result["hint_share_of_lookups"] == 1
        assert "private" not in json.dumps(result)
        with pytest.raises(ValueError, match="tier"):
            ops.trace_counts(record, period, "silence", states)
    assert len(states) == 2


def test_actor_stops_and_recovery_remain_in_primary_cost_denominator():
    normal = episode()
    recovered = {
        **episode(),
        "recovery": [{"archived_gpu_checkpoint": "private"}],
        "wave_parked_seconds": 50,
    }
    stop = {**episode(), "status": "actor_failure", "turns": normal["turns"][:1]}
    panel = ops.Panel()
    for record in (normal, recovered, stop):
        panel.add(record, [bill()], ops.trace_counts(record, "original", "silence", {}))
    result = panel.summary()
    assert result["episodes"] == 3 and result["actor_stops"] == 1
    assert result["payments"]["physical"] == 3 and result["advisor_calls"] == 0
    assert result["hint_share_of_lookups"] is None and result["episode_hint_share"] == 0
    assert result["retained_turn_sum_seconds"]["n"] == 3
    assert result["completed_no_recovery_replay_or_resend_seconds"]["n"] == 1
    assert result["recorded_park_seconds_per_parked_episode"]["p50"] == 50
    assert result["recovered_retained_turn_sum_seconds"]["p50"] == 4


def test_no_publication_before_closure_or_with_drift(tmp_path, monkeypatch):
    path = tmp_path / "extension/analysis/extension-report.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"closed":false}')
    with pytest.raises(ValueError, match="closure"):
        ops.build(tmp_path)
    path.write_text(
        json.dumps(
            {
                "closed": True,
                "observed": 11520,
                "audit": {"terminal_receipt_set_sha256": "old"},
            }
        )
    )
    monkeypatch.setattr(
        ops,
        "collect",
        lambda _: {
            "observed": 11520,
            "unmatched_primary_scopes": 0,
            "terminal_receipt_set_sha256": "changed",
        },
    )
    with pytest.raises(ValueError, match="snapshot"):
        ops.build(tmp_path)


def test_render_aggregates_silent_group_without_any_timing_or_lookup():
    panel = ops.Panel()
    record = episode()
    panel.add(record, [bill()], ops.trace_counts(record, "original", "silence", {}))
    row = panel.summary()
    result = {
        "extension_including_probes": ops.money([]),
        "disjoint_spending": {},
        "inference": {},
        "strata": {
            "all": {"panel": row},
            "condition": {"silence": row},
            "harness": {},
            "harness_condition": {},
        },
    }
    text = ops.render(result)
    assert "n/a" in text and "private" not in text
    assert ops.distribution([None, 0, 2]) == {"n": 2, "p50": 1, "p95": 2, "mean": 1}
    with pytest.raises(ValueError, match="timer"):
        ops.distribution([-1])
