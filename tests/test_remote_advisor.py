"""Check private queue isolation, recovery, calibration payloads and transport authentication."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tcin_harness.remote_advisor import (
    AdvisorQueue,
    AdvisorTimeout,
    RemoteAdvisor,
    request,
)
from tcin_harness.workbench import schemas
from testing.bench.run_v2 import DATA


def visible():
    case = json.loads((DATA / "original/cases.jsonl").read_text().splitlines()[0])
    return {
        "context": "Goal: "
        + case["messages"][0]
        + '\nCurrent result: {"observation":{}}',
        "tools": schemas(case["world"]),
    }


def answered(item):
    return {
        "id": item["id"],
        "value": {"tool": "NO_TOOL", "feedback": "", "intervene": False},
        "gpu_seconds": 0.2,
        "gpu": "test-device",
    }


def test_only_registered_workbench_records_and_tiers():
    record = visible()
    a = request("harrier-0.6b", record)
    assert a != request("qwen3-8b", record)
    assert request("harrier-0.6b", {**record, "unrelated_secret": "never export"}) == a
    with pytest.raises(ValueError):
        request("harrier-0.6b", {**record, "context": "private document"})
    with pytest.raises(ValueError):
        request(
            "harrier-0.6b",
            {**record, "tools": [{**record["tools"][0], "description": "different"}]},
        )


def test_complete_frozen_panel_observable_prefixes_are_accepted_across_user_turns():
    from collections import Counter

    from tcin_harness import run_turn
    from tcin_harness.remote_advisor import TIERS

    counts = Counter()
    for line in (DATA / "original/cases.jsonl").read_text().splitlines():
        case = json.loads(line)
        history, state = [], case["world"]
        for turn, message in enumerate(case["messages"], 1):

            def validate(record, turn_number=turn):
                for tier in TIERS:
                    request(tier, record)
                counts[turn_number] += 1
                return {"feedback": "", "intervene": False}

            result = run_turn(
                message=message,
                history=history,
                state=state,
                actor_id="offline-scripted",
                harness_id="native",
                advisor=validate,
            )
            history, state = result["history"], result["state"]
    assert set(counts) == {1, 2} and min(counts.values()) >= 80


def test_durable_timeout_reuse_and_stale_lease(tmp_path):
    record = visible()
    a = RemoteAdvisor("harrier-0.6b", tmp_path, timeout=0)
    with pytest.raises(AdvisorTimeout):
        a(record)
    q = AdvisorQueue(tmp_path)
    items = q.claim("abandoned", 10, lease=-1)
    assert q.claim("new", 10) == items
    from tcin_harness.remote_advisor import AdvisorUnavailable

    with pytest.raises(AdvisorUnavailable):
        q.finish("abandoned", [answered(items[0])])
    q.finish("new", [answered(items[0])])
    q.finish("new", [answered(items[0])])
    both = a.predict_batch([record, record])
    assert len(both) == 2 and both[0] == both[1]
    timing = both[0]["remote_advisor"]
    assert (
        timing["cache_hit"]
        and timing["gpu_seconds"] == 0
        and timing["origin_gpu_seconds"] == 0.2
        and timing["queue_seconds"] == 0
        and timing["origin_queue_seconds"] >= 0
    )
    assert q.status() == {"done": 1}


def test_concurrent_distinct_episodes_and_restart(tmp_path):
    q = AdvisorQueue(tmp_path)
    a = RemoteAdvisor("harrier-0.6b", tmp_path, timeout=3, poll=0.01)
    first, second = visible(), visible()
    second["context"] += " more"
    for r in (first, second):
        q.submit([request("harrier-0.6b", r)])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(a, r) for r in (second, first)]
        jobs = q.claim("w", 32)
        assert len(jobs) == 2
        q.finish("w", [answered(r) for r in reversed(jobs)])
        for f, r in zip(futures, (second, first), strict=True):
            metrics = f.result()["remote_advisor"]
            assert metrics["id"] == request("harrier-0.6b", r)["id"]
            assert metrics["queue_seconds"] >= 0
    assert AdvisorQueue(tmp_path).status() == {"done": 2}


def test_submission_is_free_only_and_demands_explicit_admission(tmp_path, monkeypatch):
    from scripts import remote_advisor as controller
    from scripts.remote_advisor_kaggle import SubmissionRefused

    stage = tmp_path / "stage"
    stage.mkdir()
    paid = True
    monkeypatch.setattr(controller, "quota_snapshot", lambda: {"pay_to_scale": paid})
    reply = "Kernel push error: Maximum batch GPU session count"
    calls = []

    def cli(*args):
        calls.append(args)
        return SimpleNamespace(stdout=reply, stderr="", returncode=0)

    monkeypatch.setattr(controller, "kaggle", cli)
    with pytest.raises(SubmissionRefused, match="pay-to-scale"):
        controller.submit(stage, 300)
    assert not calls
    paid = False
    with pytest.raises(SubmissionRefused, match="Maximum batch"):
        controller.submit(stage, 300)
    reply = "Kernel version 7 successfully pushed. Please check progress."
    assert controller.submit(stage, 300) == 7


def test_complete_checkpoint_map_is_immutable():
    from scripts.remote_advisor_kaggle import ROOT
    from tcin_harness.remote_advisor import TIERS, verify_weights

    rows = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_bytes()
    )
    maps = {
        r["encoder"]: {k: v["sha256"] for k, v in r["checkpoint"]["files"].items()}
        for r in rows
        if r["encoder"] in TIERS and r["variant"] == "full"
    }
    verify_weights(maps)
    maps[TIERS[0]]["heads.safetensors"] = "0" * 64
    with pytest.raises(ValueError):
        verify_weights(maps)
