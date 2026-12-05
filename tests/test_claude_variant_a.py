"""Test the actual restricted Claude CLI against offline Chat and ledger fixtures."""

import json
import sqlite3

import pytest

from tcin_harness import paid_transport, run_turn
from testing.bench import variant_a_runner as runner

pytest.importorskip("claude_agent_sdk")

ACTOR = "qwen/qwen3-32b"
HARNESS = "claude-agent-sdk"
TOOL = "mcp__tcin__desk_stock"


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """Isolate the expanded registry and exclude real provider credentials."""
    path = tmp_path / "actors.json"
    path.write_text(
        json.dumps(
            {
                "actors": [{"id": ACTOR, "input_modalities": ["text"]}],
                "harnesses": [{"id": HARNESS, "requires_budgeted_chat": True}],
            }
        )
    )
    monkeypatch.setenv("TCIN_ACTORS_CONFIG", str(path))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("TCIN_ENABLE_LIVE", raising=False)


def call(name=TOOL):
    return {
        "id": "opaque:call/1",
        "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }


def response(message, finish="stop", index=0):
    return {
        "id": f"gen-synthetic-{index}",
        "model": ACTOR,
        "provider": "DeepInfra",
        "choices": [
            {
                "message": {"role": "assistant", **message},
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 12, "cost": 0.00001},
    }


def invoke(actor=None, **kwargs):
    return run_turn(
        message="Read the current stock.",
        state=runner.qualification_world(),
        actor_id=ACTOR,
        harness_id=HARNESS,
        actor_override=actor,
        **kwargs,
    )


def test_requires_ledger(registry):
    with pytest.raises(ValueError, match="budgeted Chat"):
        invoke()


@pytest.mark.parametrize("assistant_text", ["Checking.", "\n\n"])
def test_real_cli_qualification_and_exact_ledger_replay(
    registry, tmp_path, monkeypatch, assistant_text
):
    """Execute two user turns and replay both from a closed synthetic billing prefix."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-synthetic-key")
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setattr(
        paid_transport,
        "read_key_status",
        lambda _: {"usage": 0, "limit": 50, "limit_remaining": 50},
    )
    monkeypatch.setattr(
        paid_transport,
        "read_credit_status",
        lambda _: {"available": True, "remaining": 50},
    )
    monkeypatch.setattr(
        paid_transport, "_generation", lambda *_: pytest.fail("Unexpected lookup")
    )
    calls = []

    def send(key, api, raw):
        body = json.loads(raw)
        assert api == "chat/completions" and body["model"] == ACTOR
        assert body["provider"]["only"] == ["deepinfra/fp8"]
        assert body["max_tokens"] == 1536
        assert [t["function"]["name"] for t in body["tools"]] == [TOOL]
        assert not any(
            s in raw
            for s in (
                b"claude-sonnet",
                b"Working directory",
                b"tcin-claude-",
                b"Darwin",
                b"sk-or-synthetic-key",
                b"x-anthropic-billing",
            )
        )
        calls.append(body)
        if body["messages"][-1]["role"] == "user":
            assert b"opaque-reasoning" not in raw
            message = {
                "content": assistant_text,
                "tool_calls": [call()],
                "reasoning_details": [{"data": "opaque-reasoning"}],
            }
            return 200, response(message, "tool_calls", len(calls)), None
        assert (
            body["messages"][-2]["reasoning_details"][0]["data"] == "opaque-reasoning"
        )
        assert body["messages"][-2]["content"] == assistant_text
        result = body["messages"][-1]
        assert result["tool_call_id"] == call()["id"]
        assert "returned stock" in json.loads(result["content"])["advisor"]
        return 200, response({"content": "CEDAR-7049 has 37."}, index=len(calls)), None

    monkeypatch.setattr(paid_transport, "_http_post", send)
    db = tmp_path / "billing.sqlite3"
    paid_transport.initialize_ledger(db)
    for i in range(2):
        record = runner._qualify_turns(
            tmp_path,
            ACTOR,
            HARNESS,
            "qualification-stock-01",
            tmp_path / f"receipt-{i}.json",
            None,
            None,
        )
        assert record["passed"] and record["answers_match"], record
        assert "opaque-reasoning" not in json.dumps(record)
        for turn in record["turns"]:
            assert turn["metrics"]["model_calls"] == 2
            assert turn["metrics"]["cost_usd"] == pytest.approx(0.00002)
            wire = turn["trace"][-1]
            assert wire["transport"] == "budgeted-chat"
            assert [r["visible_hints"] for r in wire["requests"]] == [0, 1]
    assert len(calls) == 4
    assert "Earlier conversation event" in calls[2]["messages"][1]["content"]
    with sqlite3.connect(db) as con:
        assert (
            con.execute("SELECT harness_id, status FROM paid_requests").fetchall()
            == [(HARNESS, "settled")] * 4
        )


@pytest.mark.parametrize(
    ("finish", "name", "status"),
    [
        ("tool_calls", "Bash", "actor_output_stopped"),
        ("length", TOOL, "actor_output_limited"),
    ],
)
def test_never_dispatch_invalid_batch(registry, finish, name, status):
    class Client:
        max_output_tokens = 1536

        def post_chat(self, body):
            return response(
                {"tool_calls": [call(), {**call(name), "id": "different"}]}, finish
            )

    result = invoke(runner.ChatActor(Client(), ACTOR))
    assert result["status"] == status
    assert result["metrics"]["tool_calls"] == 0
    assert result["metrics"]["billed_cost_calls"] == 1


def test_parked_prediction_propagates_before_another_send(registry):
    from testing.bench.variant_a_waves import AdvisorDeferred

    class Client:
        max_output_tokens = 1536
        count = 0

        def post_chat(self, body):
            self.count += 1
            return response({"tool_calls": [call()]}, "tool_calls")

    client = Client()

    def wait(record):
        raise AdvisorDeferred("synthetic delay")

    result = invoke(runner.ChatActor(client, ACTOR), advisor=wait, capture_errors=True)
    assert result["error_class"] == "AdvisorDeferred"
    assert client.count == result["metrics"]["model_calls"] == 1


@pytest.mark.parametrize("tamper", ["schema", "prompt", "result", "actor"])
def test_tampered_cli_cannot_purchase_a_followup(registry, monkeypatch, tamper):
    """Alter one actual CLI frame and fail closed before the second POST."""
    from tcin_harness.claude_chat import ClaudeChatWire

    class Client:
        max_output_tokens = 1536
        count = 0

        def post_chat(self, body):
            self.count += 1
            return response({"tool_calls": [call()]}, "tool_calls")

    real = ClaudeChatWire.decide

    def altered(self, data, size):
        if self.delivered:
            if tamper == "schema":
                data["tools"][0]["description"] = "different"
            elif tamper == "prompt":
                data["messages"][0]["content"][-1]["text"] = "different"
            elif tamper == "actor":
                data["messages"][1]["content"][-1]["id"] = "different"
            else:
                data["messages"][-1]["content"][0]["content"][0]["text"] = "{}"
        return real(self, data, size)

    monkeypatch.setattr(ClaudeChatWire, "decide", altered)
    client = Client()
    result = invoke(runner.ChatActor(client, ACTOR), capture_errors=True)
    assert result["error_class"] == "ValueError"
    assert client.count == 1
