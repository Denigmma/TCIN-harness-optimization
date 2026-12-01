"""Check matched budget arithmetic, control reuse and resumable plan-to-runner dispatch."""

import hashlib
import json
import subprocess
from collections import Counter
from copy import deepcopy

import pytest

from scripts.pretest_budget import paired_power
from testing.bench import journal, plan_v2
from testing.bench.study_outcomes import arm_folder, summarize_study


def test_full_grid_and_shared_control():
    """Only registered provider combinations enter the paid design."""
    p = plan_v2.build("full-four")
    s = p["summary"]
    assert (
        s["actor_harness_pairs"] == 32 and len(p["excluded_actor_harness_pairs"]) == 8
    )
    assert s["cases_in_benchmark"] == 80 and s["turns_per_case"] == 2
    assert (s["silence_episodes"], s["advised_episodes"]) == (32 * 80, 32 * 80 * 4)
    assert s["scenarios"]["central"]["requests"] == 32 * 80 * 5 * 2 * 5
    assert (
        s["separate_control_per_checkpoint"]["central"]["requests"]
        == 32 * 80 * 8 * 2 * 5
    )
    counts = Counter(
        (j["actor"], j["harness"], j["condition"], c)
        for j in p["jobs"]
        for c in j["case_ids"]
    )
    assert set(counts.values()) == {1}
    recommended = plan_v2.build("recommended")
    assert recommended["summary"]["matched_comparisons"] == 1000
    assert plan_v2.build("all-nine")["summary"]["episodes"] == 32 * 80 * 10
    for j in recommended["jobs"]:
        assert len({c.rsplit("-", 1)[0] for c in j["case_ids"]}) == 10
        assert j["harness"] != "claude-agent-sdk" or j["actor"].startswith("anthropic/")


def test_partial_results_do_not_count_missing_as_failures(tmp_path):
    """Match the same silent case after an advised condition was executed first."""
    p = plan_v2.build("recommended")
    j = next(j for j in p["jobs"] if j["condition"] != "silence")
    data = deepcopy(p)
    case = j["case_ids"][0]
    jobs = [
        {**j, "case_ids": [case, "missing-01"]},
        {**j, "condition": "silence", "case_ids": [case, "missing-01"]},
    ]
    data["jobs"] = jobs
    for job in jobs:
        dest = arm_folder(data, tmp_path, job) / "receipts"
        dest.mkdir(parents=True)
        journal.save(
            dest / (case + ".json"),
            {
                "family": "sample",
                "id": case,
                "status": "completed",
                "success": job["condition"] != "silence",
                "turns": [],
            },
        )
    r = summarize_study(data, tmp_path)
    assert (r["scheduled_episodes"], r["recorded_episodes"]) == (4, 2)
    comparison = next(x for x in r["arms"] if x["condition"] != "silence")[
        "against_silence"
    ]
    assert (
        comparison["rescued"],
        comparison["matched"],
        comparison["unknown_or_missing_pairs"],
    ) == (1, 1, 1)


def test_checkpoint_dispatch_with_shared_runner_directory(tmp_path, monkeypatch):
    """Call the actual child CLI and grade its receipts with an in-process offline actor."""
    import sys
    from types import SimpleNamespace

    from tcin_harness import runtime
    from tcin_harness.actors import FixtureActor
    from testing.bench import run_v2

    plan = plan_v2.build("recommended")
    first = next(
        j
        for j in plan["jobs"]
        if j["condition"] != "silence" and j["harness"] == "native"
    )
    alias = first["condition"]
    fixture = tmp_path / "weights"
    fixture.mkdir()
    original = plan["checkpoints"][alias]
    files = {}
    for filename in original["files"]:
        dest = fixture / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps({"encoder": {"model_id": "fixture/base", "revision": "123"}})
            if filename == "model.json"
            else "{}"
        )
        files[filename] = {"sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}
    plan["checkpoints"] = {
        alias: {
            **original,
            "directory": str(fixture),
            "base_id": "fixture/base",
            "base_revision": "123",
            "files": files,
        }
    }
    output = tmp_path / "study"
    plan["jobs"] = [first, {**first, "condition": "silence"}]
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-an-api-key")
    monkeypatch.delenv("TCIN_BASE_MODEL_DIR", raising=False)
    calls = []

    class LocalProvider(FixtureActor):
        def __init__(self, *args):
            self.client = SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(runtime, "OpenRouterActor", LocalProvider)
    monkeypatch.setattr(
        run_v2,
        "build_policy",
        lambda *a, **kw: lambda record: {"feedback": "Check the original request."},
    )

    def local_dispatch(command, **kwargs):
        assert "--live" in command
        monkeypatch.setattr(sys, "argv", ["run_v2", *command[3:]])
        run_v2.main()
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", local_dispatch)
    stray = fixture / "unregistered"
    stray.write_text("changed checkpoint")
    with pytest.raises(ValueError, match="directory differs"):
        plan_v2.execute(plan, output, False)
    assert not calls
    stray.unlink()
    plan_v2.execute(plan, output, False, 1)
    plan_v2.execute(plan, output, True)
    assert len(calls) == 2
    report = journal.read_json(output / "outcomes.json")
    assert (
        report["recorded_episodes"] == 2 * len(first["case_ids"])
        and report["observed_actor_calls"] > 0
    )
    arm = arm_folder(plan, output, first)
    receipt = arm / "receipts" / (first["case_ids"][0] + ".json")
    receipt.unlink()
    with pytest.raises(ValueError, match="Missing durable child receipt"):
        plan_v2.execute(plan, output, True)
    assert len(calls) == 2


def test_power_accounts_for_discordant_pairs():
    """Zero effect controls the test size and a stronger effect raises power."""
    assert 0 < paired_power(80, 0.2, 0) <= 0.05
    assert (
        paired_power(80, 0.2, 0.05)
        < paired_power(80, 0.2, 0.1)
        < paired_power(80, 0.2, 0.15)
    )
    with pytest.raises(ValueError):
        paired_power(80, 0.2, 0.3)
