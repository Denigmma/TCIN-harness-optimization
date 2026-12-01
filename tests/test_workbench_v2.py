"""Regression cases for v2 outcome grading, model isolation, coverage and billing journals."""

from types import SimpleNamespace

import pytest

from tcin_harness.workbench_sources import run_suite
from testing.bench import audit_v2, journal, run_v2
from testing.bench.v2_grader import equivalent, receipt


def args(folder, condition="silence", choices=None):
    """Build the public single-arm CLI configuration without model/provider calls."""
    return SimpleNamespace(
        data=run_v2.DATA,
        actor="offline-scripted",
        harness="native",
        condition=condition,
        seed=12,
        context_mode="goal-window-memo",
        case_id=choices or ["source-search-01"],
        limit=None,
        checkpoint=None,
        live=False,
        output=folder,
        resume=True,
    )


def test_integrity_and_grade_mutations():
    """The frozen inputs and privately held outcome contracts disagree on all injected errors."""
    m, cases, keys = run_v2.corpus(run_v2.DATA)
    assert (
        m["cases"] == 80 and len(m["families"]) == 10 and len(cases) == len(keys) == 80
    )
    assert all(
        not {"hidden_tests", "outcomes", "fields", "target", "turns", "features"}
        & case.keys()
        for case in cases.values()
    )
    report = audit_v2.validate()
    assert len(report["fixture_tool_counts"]) == 19
    assert sum(c["tested"] for c in report["grader_challenges"].values()) == 726
    assert not equivalent("value", 10**401, 12)
    assert receipt('{"value":43,"value":12}') is None


def test_arithmetic_grammar_preserves_invalid_files_as_graded_failures():
    """Unsupported code, malformed syntax, excessive arithmetic and divide-by-zero fail safely."""
    correct = "def tariff(units):\n    return min(12, units * 3)"
    assert run_suite(correct, [[9, 12], [2, 6]])["passing"] == 2
    for value in (
        "'constant'",
        "missing(units)",
        "units // 0",
        "9999 * 9999 * units",
        "units +",
    ):
        assert "error" in run_suite("def tariff(units):\n    return " + value, [[2, 6]])


def test_resume_blocks_unknown_and_reuses_control_across_subsets(tmp_path, monkeypatch):
    """An interruption and an already journaled success may not be billed again."""
    selection = ["source-search-01", "code-repair-02"]
    cfg = args(tmp_path, choices=selection)
    summary = run_v2.run(cfg)
    assert (
        summary["successful_cases"] == 2
        and summary["observed_metrics"]["model_calls"] > 0
    )
    arm = tmp_path / summary["arm_id"]
    path = arm / "receipts" / (selection[1] + ".json")
    interrupted = journal.read_json(path)
    interrupted.update(status="in_flight", active_turn=2)
    interrupted["turns"] = interrupted["turns"][:1]
    journal.save(path, interrupted)

    def unexpected(**kwargs):
        pytest.fail("A previously issued case was sent again")

    monkeypatch.setattr(run_v2, "run_turn", unexpected)
    repeated = run_v2.run(cfg)
    assert repeated["status_counts"] == {"completed": 1, "unknown_outcome": 1}
    cfg.case_id = selection[:1]
    assert run_v2.run(cfg)["arm_id"] == summary["arm_id"]


def test_grader_failure_preserves_cost_and_is_terminal(tmp_path, monkeypatch):
    """Billing metadata survives a local grader exception after a successful actor return."""
    cfg = args(tmp_path)

    def fail(*args):
        raise ValueError("fixture grader failure")

    monkeypatch.setattr(run_v2, "grade", fail)
    first = run_v2.run(cfg)
    assert first["status_counts"] == {"infrastructure_error": 1}
    assert first["observed_metrics"]["model_calls"] > 0
    monkeypatch.setattr(
        run_v2, "run_turn", lambda **k: pytest.fail("unexpected replay")
    )
    assert run_v2.run(cfg)["observed_metrics"] == first["observed_metrics"]


def test_ordered_corpus_integrity(tmp_path):
    """A changed public byte, including one hidden target mistakenly appended, invalidates a run."""
    root = run_v2.DATA
    for name in ("manifest.json", "original/cases.jsonl", "annotated/outcomes.jsonl"):
        dst = tmp_path / name
        dst.parent.mkdir(exist_ok=True)
        dst.write_bytes((root / name).read_bytes())
    with (tmp_path / "original/cases.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="digest"):
        run_v2.corpus(tmp_path)


def test_real_process_exit_keeps_acknowledged_usage_and_never_redispatches(
    tmp_path, monkeypatch
):
    """Kill a synthetic provider worker before its second reply and reconstruct billed usage."""
    import multiprocessing
    import os

    from tcin_harness import runtime
    from tcin_harness.actors import FixtureActor

    cfg = args(tmp_path)
    cfg.actor = "qwen/qwen3.5-9b"
    cfg.live = True
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-an-api-key")

    class MeteredFixture(FixtureActor):
        def __init__(self, *args):
            self.count = 0

        def decide(self, messages, schemas):
            self.count += 1
            if self.count == 2:
                os._exit(23)
            completion = super().decide(messages, schemas)
            completion.cost = 0.012
            completion.billed = True
            completion.input_tokens = 123
            completion.output_tokens = 7
            return completion

    monkeypatch.setattr(runtime, "OpenRouterActor", MeteredFixture)
    process = multiprocessing.get_context("fork").Process(
        target=run_v2.run, args=(cfg,)
    )
    process.start()
    process.join(12)
    assert process.exitcode == 23
    raw = journal.read_json(next(tmp_path.glob("*/receipts/*.json")))
    assert (
        raw["status"] == "in_flight" and raw["active_turn_metrics"]["model_calls"] == 1
    )
    monkeypatch.setattr(
        run_v2, "run_turn", lambda **kw: pytest.fail("a possibly billed case resumed")
    )
    for _ in range(2):
        restored = run_v2.run(cfg)
        assert restored["status_counts"] == {"unknown_outcome": 1}
        assert restored["observed_metrics"]["cost_usd"] == 0.012
        assert restored["observed_metrics"]["provider_reported_cost_usd"] == 0.012
        assert restored["observed_metrics"]["input_tokens"] == 123
        assert restored["episodes_with_uncertain_final_billing"] == 1


def test_parent_child_identity_mismatch_fails_before_creating_an_arm(
    tmp_path, monkeypatch
):
    """A changed provider registry or checkpoint identity must stop before any billing boundary."""
    cfg = args(tmp_path)
    cfg.expected_arm_id = "checkpoint-mismatch"
    monkeypatch.setattr(
        run_v2, "run_turn", lambda **kw: pytest.fail("identity guard was late")
    )
    with pytest.raises(ValueError, match="parent study arm"):
        run_v2.run(cfg)
    cfg.expected_arm_id = None
    cfg.expected_protocol = "wrong-environment-hash"
    with pytest.raises(ValueError, match="parent study protocol"):
        run_v2.run(cfg)
    assert not list(tmp_path.iterdir())


def test_stop_on_new_uncertain_case_does_not_send_rest_of_block(tmp_path, monkeypatch):
    cfg = args(tmp_path, choices=["service-book-01", "code-repair-02"])
    cfg.stop_on_uncertain = True
    actual = run_v2.run_turn
    calls = []

    def transient(**kwargs):
        calls.append(kwargs["message"])
        if len(calls) == 1:
            raise OSError("fixture-only uncertain port")
        return actual(**kwargs)

    monkeypatch.setattr(run_v2, "run_turn", transient)
    first = run_v2.run(cfg)
    assert first["new_uncertain_cases"] == ["service-book-01"] and first["missing"] == [
        "code-repair-02"
    ]
    assert len(calls) == 1
    second = run_v2.run(cfg)
    assert (
        not second["new_uncertain_cases"]
        and not second["missing"]
        and second["successful_cases"] == 1
    )
    assert len(calls) == 3
