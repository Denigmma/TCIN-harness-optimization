"""Accounting provenance, scheduler version boundaries and logical replay regressions."""

import hashlib
import json
import sqlite3

import pytest

from testing.bench import journal
from testing.bench import variant_a_wave_report as waves
from testing.bench.variant_a_report import arm_path, build, quantiles


def create_queue(study, state_id, completed=None):
    folder = study / "advisor"
    folder.mkdir()
    raw = json.dumps({"id": state_id, "gpu_seconds": 0.25})
    with sqlite3.connect(folder / "remote.sqlite3") as db:
        db.execute(
            "CREATE TABLE jobs (id, payload, result, owner, created, claimed_at)"
        )
        db.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?,?)",
            (state_id, '{"tier":"small"}', raw, "fixture-owner", 100, 110),
        )
        if completed:
            db.execute("CREATE TABLE wave_completion_clock (id, owner, finished_at)")
            db.execute(
                "INSERT INTO wave_completion_clock VALUES(?,?,?)",
                (state_id, "fixture-owner", completed),
            )
    return hashlib.sha256(raw.encode()).hexdigest()


def projected(ident, **fields):
    r = {"status": "completed", "id": ident, "turns": [], **fields}
    return {**r, "wave": waves.project(r)}


def test_cached_wave_uses_actual_origin_once_across_episodes(tmp_path):
    ident = "state-x"
    digest = create_queue(tmp_path, ident, completed=116)
    proof = {
        "session": "fixture-owner",
        "version": 3,
        "state_id": ident,
        "tier": "small",
        "result_sha256": digest,
        "gpu_seconds": 0.25,
        "queue_seconds": 10,
        "observed_to_completion_seconds": 16,
    }
    remote = {
        "id": ident,
        "tier": "small",
        "cache_hit": True,
        "gpu_seconds": 0,
        "origin_gpu_seconds": 0.25,
        "wave_provenance": proof,
    }
    turn = {"trace": [{"advisor": {"remote_advisor": remote}}]}
    rows = {
        ("qwen/actor", "native", "small", c): projected(c, turns=[turn, turn])
        for c in ["alpha-01", "beta-01"]
    }
    states = waves.origins(tmp_path, rows)
    stats = waves.summary(list(rows.values()), states, 120, quantiles)
    assert stats["unique_requested_states"] == stats["unique_states_with_origin"] == 1
    assert stats["unique_state_predictor_seconds_sum"] == 0.25
    assert stats["gpu_worker_versions_when_attested"] == {"3": 1}
    assert stats["queue_seconds_per_unique_state"]["p50"] == 10
    assert stats["enqueue_to_visible_result_seconds_per_unique_state"]["p50"] == 16
    remote["origin_gpu_seconds"] = 0.9
    with pytest.raises(ValueError, match="attestation"):
        waves.origins(tmp_path, rows)
    remote["origin_gpu_seconds"] = 0.25
    proof["result_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="queue result"):
        waves.origins(tmp_path, rows)


def test_current_park_is_censored_and_rehydration_is_one_logical_turn(tmp_path):
    design = {
        "config": {
            "name": "demo",
            "actors": [{"id": "qwen/demo"}],
            "harnesses": [{"id": "native"}],
            "conditions": ["silence", "small"],
            "primary": {
                "actor": "qwen/demo",
                "harness": "native",
                "condition": "small",
            },
        },
        "blocks": [["alpha-01"]],
    }
    state_id = "x"
    path = arm_path(tmp_path, "qwen/demo", "native", "small") / "alpha-01.json"
    path.parent.mkdir(parents=True)
    create_queue(tmp_path, state_id)  # Legacy queue has no completion clock.
    turn = {
        "status": "infrastructure_error",
        "error_class": "AdvisorDeferred",
        "metrics": {"model_calls": 1, "tool_calls": 1, "elapsed_seconds": 2},
        "trace": [],
    }
    parked = {
        "id": "alpha-01",
        "family": "alpha",
        "status": "awaiting_gpu",
        "success": False,
        "turns": [turn],
        "wave_admission": {"mode": "fresh", "utc": 88},
        "wave_checkpoint": {
            "job": ["qwen/demo", "native", "small", "alpha-01"],
            "turn": 1,
            "request_id": state_id,
            "parked_utc": 100,
        },
        "wave_active_seconds": 2,
        "wave_resumed_active_seconds": 1,
        "wave_parked_seconds": 3,
    }
    journal.save(path, parked)
    r = build(tmp_path, design, as_of=125)
    assert (r["known_episodes"], r["complete_prefix_blocks"]) == (0, 0)
    assert r["blocks"][0]["status_counts"] == {"missing": 1, "awaiting_gpu": 1}
    obs = r["ordinary_observed"]
    schedule = obs["scheduling"]
    assert (
        obs["turn_wall_seconds"]["n"] == 0
        and obs["partial_attempt_wall_seconds"]["p50"] == 2
    )
    assert schedule["currently_parked_elapsed_seconds_sum"] == 25
    assert schedule["wave_active_plus_park_episode_seconds"]["p50"] == 30
    assert schedule["predictor_seconds_per_unique_state"]["p50"] == 0.25
    assert schedule["enqueue_to_visible_result_seconds_per_unique_state"]["n"] == 0
    assert (
        r["native_qwen_latency"][1]["all_recorded"]["closed_park_episode_seconds"][
            "p50"
        ]
        == 3
    )

    digest = journal.digest(parked)
    archive = path.parent.parent / "attempts" / "alpha-01" / (digest + ".json")
    archive.parent.mkdir(parents=True)
    journal.save(archive, parked)
    t = {
        "status": "completed",
        "grade": {"success": True},
        "metrics": {"tool_calls": 1},
        "trace": [],
    }
    finished = {k: v for k, v in parked.items() if k != "wave_checkpoint"}
    finished.update(
        status="completed",
        success=True,
        turns=[t, t],
        wave_active_seconds=9,
        wave_resumed_active_seconds=8,
        wave_parked_seconds=28,
        recovery=[
            {
                "turn": 1,
                "archived_gpu_checkpoint": digest,
                "request_id": state_id,
                "parked_seconds": 25,
            }
        ],
    )
    journal.save(path, finished)
    report = build(tmp_path, design, as_of=150)
    assert (report["known_episodes"], report["complete_prefix_blocks"]) == (1, 0)
    assert report["ordinary_observed"]["tool_calls"] == 2
    assert report["cells"][1]["all_recovery"]["failed_attempt_count"] == 0
    s = report["ordinary_observed"]["scheduling"]
    assert s["park_events"] == 1 and s["currently_parked_elapsed_seconds"]["n"] == 0
    assert s["episode_admission_counts"] == {"fresh": 1}
    assert s["unique_state_predictor_seconds_sum"] == 0.25


def test_revisions_attribute_physical_ids_once_even_with_shared_boundary(tmp_path):
    folder = tmp_path / "protocol"
    folder.mkdir()
    previous = {"version": 1}
    journal.save(folder / "main.json", previous)
    for i, boundary in enumerate([8, 8, 11], 1):
        next_runtime = {"version": i + 1}
        journal.save(
            folder / f"revision-{i:03}.json",
            {
                "runtime": next_runtime,
                "through_billing_id": boundary,
                "previous_sha256": journal.digest(previous),
            },
        )
        previous = next_runtime
    rows = [
        {"phase": "ordinary", "billing_id": b, "episode_id": e}
        for b, e in [(8, "a"), (9, "a"), (11, "b"), (12, "b")]
    ]
    rows.append({"phase": "qualification", "billing_id": 7, "episode_id": "q"})
    v = waves.runtime_coverage(tmp_path, rows)
    assert [r["ordinary_physical_reservations"] for r in v["revisions"]] == [1, 0, 2, 1]
    assert v["ordinary_episodes_spanning_revisions"] == 2
