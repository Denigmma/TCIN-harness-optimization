"""Compare exact serialized OpenAI requests, including multiple tools and abstentions."""

import json

import httpx
import pytest
from openai import OpenAI

from tcin_harness import run_turn
from tcin_harness.actors import Completion, FixtureActor
from tcin_harness.world import make_case


def replace_transport(monkeypatch, respond):
    """Install a real SDK client backed only by a local in-process responder."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-placeholder")
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **options: OpenAI(
            **options, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        ),
    )


def response(message, finish="stop", usage=None):
    """Construct an OpenAI-compatible wire response with verifiable billing."""
    return httpx.Response(
        200,
        json={
            "id": "completion-test",
            "object": "chat.completion",
            "created": 2,
            "model": "fixture",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage
            or {
                "prompt_tokens": 17,
                "completion_tokens": 3,
                "total_tokens": 20,
                "cost": 0.002,
            },
        },
    )


def calls(names):
    """Return one parallel-call message with stable provider identifiers."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call{i}",
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
            for i, name in enumerate(names)
        ],
    }


@pytest.mark.parametrize("harness", ["native", "langgraph", "openai-agents"])
@pytest.mark.parametrize("context_mode", ["window", "goal-window-memo"])
def test_wire_parity_including_unknown_parallel_call(
    harness, context_mode, monkeypatch
):
    """Silence must produce identical bytes at every actor request, across tool dispatch."""
    captured = []
    names = ["search_offers", "nonexistent_tool", "read_policy"]

    def dispatch(request):
        captured.append(bytes(request.content))
        incoming = json.loads(request.content)
        assert "_unavailable" not in {t["function"]["name"] for t in incoming["tools"]}
        if len(incoming["messages"]) == 2:
            return response(calls(names), "tool_calls")
        tools = incoming["messages"][-3:]
        assert [m["tool_call_id"] for m in tools] == ["call0", "call1", "call2"]
        assert [json.loads(m["content"])["tool"] for m in tools] == names
        assert json.loads(tools[1]["content"])["observation"]["error"] == "unknown tool"
        return response({"role": "assistant", "content": "Done."})

    replace_transport(monkeypatch, dispatch)
    args = {
        "message": "Find the terms",
        "state": make_case()["world"],
        "actor_id": "openai/gpt-6-luna",
        "harness_id": harness,
    }
    args["context_mode"] = context_mode
    baseline = run_turn(**args)
    baseline_data = list(captured)
    assert len(baseline_data) == 2
    for feedback in (
        {"feedback": ""},
        {"feedback": "  "},
        {"aspects": {"progress": 0.2}},
    ):
        captured.clear()
        advised = run_turn(**args, advisor=lambda record, fixed=feedback: fixed)
        assert captured == baseline_data
        assert advised["history"] == baseline["history"]
        assert advised["metrics"]["feedback_messages"] == 0
        assert advised["metrics"]["tool_calls"] == 3
        assert advised["metrics"]["cost_usd"] == pytest.approx(0.004)


def test_truncated_billed_output_becomes_scored_failure(monkeypatch):
    """Retain billed usage even when an actor exhausts its response token limit."""
    from testing.bench.run_pairs import execute_pair, summarize

    replace_transport(
        monkeypatch, lambda request: response(calls(["reserve_offer"]), "length")
    )
    case = make_case("library", 77, "quote")
    pair = execute_pair(
        case, "native", "openai/gpt-6-luna", 77, lambda x: {"feedback": ""}
    )
    stats = summarize([pair])
    assert stats["completed_pairs"] == 1
    assert stats["observed_cost_all_arms_usd"] == pytest.approx(0.004)
    for side in ["advised", "control"]:
        assert (
            stats[side]["actor_output_stops"] == 1 and stats[side]["success_rate"] == 0
        )
        result = pair["arms"][side]
        assert "tool_calls" not in result["history"][-1]
        assert (
            result["metrics"]["input_tokens"] == 17
            and result["metrics"]["tool_calls"] == 0
        )


@pytest.mark.parametrize("harness", ["native", "langgraph", "openai-agents"])
def test_batch_budget_does_not_leave_dangling_calls(harness, monkeypatch):
    """Every provider call receives a Tool response, even if a whole batch exceeds budget."""
    monkeypatch.setattr(
        FixtureActor,
        "decide",
        lambda self, msgs, tools: Completion(calls(["read_policy"] * 25)),
    )
    result = run_turn(message="hello", actor_id="offline-scripted", harness_id=harness)
    assert result["status"] == "budget_exhausted"
    assert result["metrics"]["tool_calls"] == 0
    roles = [m["role"] for m in result["history"]]
    assert roles == ["system", "user", "assistant"] + ["tool"] * 25 + ["assistant"]
    assert [m["tool_call_id"] for m in result["history"] if m["role"] == "tool"] == [
        f"call{i}" for i in range(25)
    ]


def test_unreported_price_estimate_and_partial_failure(monkeypatch):
    """Retain a successful call's estimated cost when the subsequent transport fails."""
    from tcin_harness import catalog
    from testing.bench.run_pairs import execute_pair, summarize

    def dispatch(request):
        if len(json.loads(request.content)["messages"]) == 2:
            return response(
                calls(["read_policy"]),
                "tool_calls",
                {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            )
        raise httpx.ReadTimeout("Local mock timeout")

    replace_transport(monkeypatch, dispatch)
    row = execute_pair(
        make_case("library", 77), "native", "openai/gpt-6-luna", 77, None
    )
    arm = row["arms"][row["error"]["arm"]]
    prices = next(a for a in catalog()["actors"] if a["id"] == "openai/gpt-6-luna")
    estimated = (
        100 * prices["input_usd_per_million"] + 10 * prices["output_usd_per_million"]
    ) / 1e6
    assert arm["metrics"]["billed_cost_calls"] == 0
    assert arm["metrics"]["input_tokens"] == 100
    stats = summarize([row])
    assert stats["failed_pairs"] == 1 and stats["completed_pairs"] == 0
    assert stats["observed_cost_all_arms_usd"] == pytest.approx(estimated)


def test_matrix_dry_run_and_execution_gate(tmp_path, monkeypatch):
    """Size the planned study without loading a checkpoint or contacting a network."""
    from types import SimpleNamespace

    from tcin_harness import catalog
    from testing.bench.run_matrix import ROOT, build_plan, execute

    config = json.loads((ROOT / "configs/evaluation-matrix.json").read_text())
    args = SimpleNamespace(
        actors=None,
        harnesses=None,
        suites=None,
        checkpoints=None,
        critic_actor=None,
        intervention=None,
        packet_root=None,
        seeds=None,
    )
    plan = build_plan(args, config, catalog())
    assert (
        plan["pairs"] == 900
        and plan["cells"] == 120
        and plan["max_actor_calls"] == 21600
    )
    assert len({j["directory"] for j in plan["jobs"]}) == 120
    args.suites = ["documents"]
    args.actors = ["openai/gpt-6-luna"]
    args.harnesses = ["langgraph"]
    args.intervention = "llm-critic"
    args.critic_actor = "openai/gpt-6-luna"
    narrow = build_plan(args, config, catalog())
    assert (
        narrow["cells"] == 1
        and narrow["pairs"] == 6
        and narrow["max_critic_calls"] == 144
    )
    monkeypatch.delenv("TCIN_ENABLE_LIVE", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TCIN_ENABLE_LIVE"):
        execute(narrow, tmp_path)
    assert not list(tmp_path.iterdir())
