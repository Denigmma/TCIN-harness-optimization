"""Exercise the real Claude Code subprocess and restricted loopback Messages provider."""

import pytest

from tcin_harness import run_turn
from tcin_harness.actors import Completion, FixtureActor, supports_actor, tool_call
from tcin_harness.claude_wire import completion
from tcin_harness.world import grade, make_case

HAS_SDK = pytest.importorskip("claude_agent_sdk")


def run(case, advisor=None, **options):
    """Call the ordinary application entry point using the offline Anthropic transport."""
    return run_turn(
        message=case["message"],
        state=case["world"],
        actor_id="offline-scripted",
        harness_id="claude-agent-sdk",
        advisor=advisor,
        **options,
    )


def wire(outcome):
    """Look up metadata collected at the actual CLI HTTP boundary."""
    return next(e for e in outcome["trace"] if e["event"] == "claude_wire")


def test_actual_claude_silence_intervention_and_next_request(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    case = make_case("library", 77, "book")
    baseline = run(case)
    silent = run(case, lambda _: {"feedback": ""})
    advised = run(case, lambda _: {"feedback": "Check the total before reserving."})
    assert all(
        grade(case, r["state"], r["answer"])["success"]
        for r in (baseline, silent, advised)
    )
    controls, quiet, assisted = map(wire, (baseline, silent, advised))
    assert controls["offline"] and controls["routes"] == {
        "/v1/messages": 7,
        "/tcin/tool": 6,
    }
    assert [r["provider_body_sha256"] for r in controls["requests"]] == [
        r["provider_body_sha256"] for r in quiet["requests"]
    ]
    assert [r["visible_hints"] for r in assisted["requests"]] == list(range(7))
    assert baseline["metrics"]["advisor_calls"] == 0
    assert (
        silent["metrics"]["advisor_calls"]
        == advised["metrics"]["feedback_messages"]
        == 6
    )
    assert baseline["metrics"]["cost_usd"] == advised["metrics"]["cost_usd"] == 0


def test_sdk_decision_budget(monkeypatch):
    case = make_case("library", 77, "book")
    monkeypatch.setattr(
        FixtureActor, "_response", lambda self, h, s: tool_call("read_policy")
    )
    result = run(case)
    assert result["status"] == "budget_exhausted"
    assert result["metrics"]["model_calls"] == result["metrics"]["tool_calls"] == 12


def test_sdk_multiple_tools_and_tool_budget(monkeypatch):
    case = make_case("library", 77, "book")

    def batch(self, h, s):
        return Completion(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"{len(h)}_{i}",
                        "type": "function",
                        "function": {"name": "read_policy", "arguments": "{}"},
                    }
                    for i in range(5)
                ],
            }
        )

    monkeypatch.setattr(FixtureActor, "_response", batch)
    result = run(case, lambda _: {"feedback": "Observe the result"})
    assert result["status"] == "budget_exhausted"
    assert result["metrics"]["tool_calls"] == result["metrics"]["advisor_calls"] == 20
    assert result["metrics"]["model_calls"] == 5


def test_no_external_host_tool(monkeypatch):
    case = make_case("library", 77, "book")
    monkeypatch.setattr(
        FixtureActor, "_response", lambda self, h, s: tool_call("unavailable")
    )
    result = run(case, capture_errors=True)
    assert result["status"] == "actor_output_stopped"
    assert result["metrics"]["tool_calls"] == 0


def test_claude_usage_and_actor_eligibility():
    assert supports_actor("claude-agent-sdk", "offline-scripted")
    assert supports_actor("claude-agent-sdk", "anthropic/claude-sonnet-5.5")
    assert not supports_actor("claude-agent-sdk", "openai/gpt-6.1-terra")
    d = {
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 11,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 2,
            "output_tokens": 5,
            "cost": 0.0123,
        },
    }
    rates = {
        "input_usd_per_million": 1,
        "output_usd_per_million": 4,
        "cache_read_usd_per_million": 0.25,
        "cache_write_usd_per_million": 2,
    }
    m = completion(d, rates)
    assert (m.input_tokens, m.output_tokens, m.cost, m.billed) == (20, 5, 0.0123, True)
    del d["usage"]["cost"]
    assert completion(d, rates).cost == pytest.approx(
        (11 + 7 * 0.25 + 2 * 2 + 5 * 4) / 1e6
    )


def test_fixed_anthropic_provider_in_both_protocols(monkeypatch):
    """Use a mocked upstream response with real Claude and OpenAI clients."""
    import json
    from types import SimpleNamespace

    import httpx
    from openai import OpenAI

    from tcin_harness import claude_wire

    captured = []
    actor = "anthropic/claude-haiku-5.5"
    provider = {"only": ["anthropic"], "allow_fallbacks": False}

    def respond(request):
        body = json.loads(request.content)
        captured.append((request.url.path, body))
        assert request.url.host == "openrouter.ai"
        assert body["provider"] == provider and body["model"] == actor
        if request.url.path.endswith("/messages"):
            assert not ({"temperature", "thinking", "output_config"} & body.keys())
            return httpx.Response(
                200,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": actor,
                    "content": [{"type": "text", "text": "done"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 11, "output_tokens": 5, "cost": 0.0123},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "cmpl_test",
                "object": "chat.completion",
                "created": 2,
                "model": actor,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 5,
                    "total_tokens": 16,
                    "cost": 0.0123,
                },
            },
        )

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        claude_wire,
        "httpx",
        SimpleNamespace(
            Client=lambda **kwargs: httpx.Client(transport=transport, **kwargs)
        ),
    )
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kwargs: OpenAI(
            http_client=httpx.Client(transport=transport), **kwargs
        ),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only-does-not-leave-process")
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    for harness in ("native", "claude-agent-sdk"):
        out = run_turn(message="Confirm receipt.", actor_id=actor, harness_id=harness)
        assert out["answer"] == "done"
        assert (
            out["metrics"]["input_tokens"] == 11
            and out["metrics"]["cost_usd"] == 0.0123
        )
        assert out["metrics"]["billed_cost_calls"] == 1
    assert [p for p, _ in captured] == ["/api/v1/chat/completions", "/api/v1/messages"]
