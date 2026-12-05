"""Bound the Anthropic Messages wire and account for the provider's actual decisions."""

import hashlib
import json
import os
import time
from collections import Counter
from uuid import uuid4

import httpx

from .actors import Completion, FixtureActor, upstream_route, usage_estimate
from .runtime import TurnBudgetExceeded

PREFIX = "mcp__tcin__"
UPSTREAM = "https://openrouter.ai/api/v1/messages"


def compact(value):
    """Serialize a wire object as UTF-8 bytes."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def sse(reply):
    """Stream a completed Messages response with the native block and usage events."""

    def event(kind, **values):
        return (
            b"event: "
            + kind.encode()
            + b"\ndata: "
            + compact({"type": kind, **values})
            + b"\n\n"
        )

    meta = {**reply, "content": [], "stop_reason": None, "stop_sequence": None}
    meta["usage"] = {**reply["usage"], "output_tokens": 0}
    chunks = [event("message_start", message=meta)]
    for index, block in enumerate(reply["content"]):
        kind = block["type"]
        start, deltas = block, []
        if kind == "text":
            start = {**block, "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        elif kind == "tool_use":
            start = {**block, "input": {}}
            deltas = [
                {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            ]
        elif kind == "thinking":
            start = {**block, "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": block.get("thinking", "")},
                {"type": "signature_delta", "signature": block.get("signature", "")},
            ]
        chunks.append(event("content_block_start", index=index, content_block=start))
        chunks.extend(
            event("content_block_delta", index=index, delta=d) for d in deltas
        )
        chunks.append(event("content_block_stop", index=index))
    chunks.extend(
        [
            event(
                "message_delta",
                delta={
                    "stop_reason": reply["stop_reason"],
                    "stop_sequence": reply.get("stop_sequence"),
                },
                usage=reply["usage"],
            ),
            event("message_stop"),
        ]
    )
    return b"".join(chunks)


def recorded_results(messages):
    """Read tool result JSON actually delivered by the CLI in its next provider call."""
    results = {}
    for message in messages:
        contents = message.get("content")
        if not isinstance(contents, list):
            continue
        for block in contents:
            if block.get("type") == "tool_result":
                payload = block["content"]
                parts = (
                    [b.get("text", "") for b in payload]
                    if isinstance(payload, list)
                    else [payload]
                )
                for part in parts:
                    try:
                        decoded = json.loads(part)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(decoded, dict) and "observation" in decoded:
                        results[block["tool_use_id"]] = decoded
                        break
    return results


def fixture_reply(session, model):
    """Represent the existing fixture actor through the CLI's actual Messages channel."""
    completion = session.actor.decide(session.history, session.schemas)
    blocks = []
    message = completion.message
    if text := message.get("content"):
        blocks.append({"type": "text", "text": text})
    for call in message.get("tool_calls", []):
        f = call["function"]
        blocks.append(
            {
                "type": "tool_use",
                "id": call["id"],
                "name": PREFIX + f["name"],
                "input": json.loads(f["arguments"]),
            }
        )
    return {
        "id": "msg_" + uuid4().hex,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": "tool_use" if message.get("tool_calls") else "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def completion(reply, entry):
    """Normalize native Messages blocks and count uncached, written and read input tokens."""
    usage = reply["usage"]
    base, cached, written = (
        int(usage.get(k, 0) or 0)
        for k in (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    )
    output = int(usage["output_tokens"])
    published = usage.get("cost")
    estimate = (
        usage_estimate(
            entry,
            base + cached + written,
            output,
            cached,
            written,
            int(
                (usage.get("cache_creation") or {}).get("ephemeral_1h_input_tokens")
                or 0
            ),
        )
        if published is None
        else float(published)
    )
    blocks = reply["content"]
    message = {
        "role": "assistant",
        "content": "".join(b.get("text", "") for b in blocks if b["type"] == "text")
        or None,
    }
    calls = [
        {
            "id": b["id"],
            "type": "function",
            "function": {
                "name": b["name"].removeprefix(PREFIX),
                "arguments": json.dumps(b["input"]),
            },
        }
        for b in blocks
        if b["type"] == "tool_use"
    ]
    if calls:
        message["tool_calls"] = calls
    reason = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "tool_use": "tool_calls",
        "max_tokens": "length",
    }.get(reply["stop_reason"], reply["stop_reason"])
    return Completion(
        message,
        base + cached + written,
        output,
        float(published if published is not None else estimate),
        published is not None,
        reason,
    )


def provider_body(data, cwd):
    """Remove per-process identifiers while preserving the SDK's model-visible dialogue."""
    body = {k: v for k, v in data.items() if k != "metadata"}
    # Claude Code describes the ephemeral work directory in its own first-turn reminder.
    first = body["messages"][0]
    content = first["content"]
    if isinstance(content, list):
        blocks = []
        for block in content:
            text = block.get("text", "")
            if text.startswith("<system-reminder>\n# Environment\n") and cwd:
                text = text.replace(str(cwd), "/work")
                block = {**block, "text": text}
            blocks.append(block)
        body["messages"] = [{**first, "content": blocks}, *body["messages"][1:]]
    return {
        **body,
        "max_tokens": min(int(data.get("max_tokens", 1536)), 1536),
        "stream": False,
    }


class ClaudeSession:
    """Share the bounded MCP dispatch state between the two transports."""

    def __init__(self, session):
        from jsonschema import Draft202012Validator

        self.validators = {
            PREFIX + schema["name"]: Draft202012Validator(schema["parameters"])
            for schema in session.schemas
        }
        self.session = session
        self.cwd = None
        self.pending = {}
        self.delivered = {}
        self.error = None
        self.limit = 12
        self.reqs = []
        self.routes = Counter()
        self.offline = isinstance(session.actor, FixtureActor)

    def tool(self, data):
        """Resolve the SDK-dispatched MCP call against an observed pending model tool use."""
        if self.error:
            raise self.error
        for ident, f in tuple(self.pending.items()):
            if (f["name"], json.loads(f["arguments"])) == (
                data["name"],
                data["arguments"],
            ):
                del self.pending[ident]
                result = self.session.tool(ident, f["name"], f["arguments"])
                self.delivered[ident] = json.loads(result)
                return result.encode()
        raise ValueError(
            "MCP dispatch does not match an observed pending function call"
        )


class ClaudeWire(ClaudeSession):
    """Own the standalone Anthropic Messages or offline fixture transport."""

    def __init__(self, session):
        super().__init__(session)
        if not self.offline and (
            not session.actor_entry["id"].startswith("anthropic/")
            or os.getenv("TCIN_ENABLE_LIVE") != "1"
            or not os.getenv("OPENROUTER_API_KEY")
        ):
            raise RuntimeError(
                "Enable live Anthropic evaluation and configure an OpenRouter key first"
            )
        self.model = "claude-sonnet-4-6" if self.offline else session.actor_entry["id"]

    def decide(self, data, size):
        """Forward only explicit current-catalogue decisions with a fixed model and output cap."""
        if self.error:
            raise self.error
        if self.session.metrics["model_calls"] >= self.limit:
            raise TurnBudgetExceeded(
                "Actor exhausted its Claude Messages decision budget."
            )
        schemas = set(self.validators)
        advertised = {t["name"] for t in data.get("tools", [])}
        if not advertised or advertised != schemas or data.get("model") != self.model:
            raise ValueError("CLI requested a different model or tool catalogue")
        observations = recorded_results(data["messages"])
        if any(observations.get(k) != v for k, v in self.delivered.items()):
            raise ValueError(
                "Claude provider did not receive the original tool results"
            )
        if self.pending:
            raise ValueError(
                "Claude requested another decision before its tools completed"
            )
        received = sorted(observations)
        start = time.perf_counter()
        outbound = {
            **provider_body(data, self.cwd),
            **upstream_route(self.session.actor_entry["id"]),
        }
        if outbound.get("provider"):
            # Claude 5.5 uses first-party defaults on both protocol arms; Sonnet rejects disabled thinking.
            # The pinned OpenRouter entries also do not advertise temperature.
            outbound.pop("temperature", None)
            outbound.pop("thinking", None)
            outbound.pop("output_config", None)
        receipt = {
            "provider_routing": outbound.get("provider"),
            "provider_body_sha256": hashlib.sha256(compact(outbound)).hexdigest(),
            "provider_body_bytes": len(compact(outbound)),
            "request_bytes": size,
            "system_bytes": len(compact(data.get("system", []))),
            "tools_bytes": len(compact(data["tools"])),
            "message_bytes": len(compact(data["messages"])),
            "messages_sha256": hashlib.sha256(compact(data["messages"])).hexdigest(),
            "visible_results": received,
            "visible_hints": sum(bool(o.get("advisor")) for o in observations.values()),
            "tool_count": len(advertised),
            "model": data["model"],
            "stream": bool(data.get("stream")),
        }
        self.reqs.append(receipt)
        self.session.metrics["serialized_actor_input_bytes"] = (
            self.session.metrics.get("serialized_actor_input_bytes", 0)
            + receipt["provider_body_bytes"]
        )
        if self.offline:
            reply = fixture_reply(self.session, self.model)
        else:
            with httpx.Client(
                timeout=90, trust_env=False, follow_redirects=False
            ) as client:
                response = client.post(
                    UPSTREAM,
                    headers={
                        "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                    content=compact(outbound),
                )
                response.raise_for_status()
                reply = response.json()
        measured = completion(reply, self.session.actor_entry)
        rejected = [
            b["name"]
            for b in reply["content"]
            if b["type"] == "tool_use"
            and (
                b["name"] not in advertised
                or not self.validators[b["name"]].is_valid(b["input"])
            )
        ]
        if rejected:
            # Charge the observed decision and grade it as an actor error, before any dispatch.
            receipt["invalid_tool_requests"] = rejected
            measured.finish_reason = "invalid_tool"
        decision = self.session.record_decision(measured, time.perf_counter() - start)
        receipt["usage"] = reply["usage"]
        if self.session.status != "completed":
            reply = {
                **reply,
                "content": [{"type": "text", "text": self.session.answer}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
            }
        self.pending = {c["id"]: c["function"] for c in decision.get("tool_calls", [])}
        return sse(reply) if data.get("stream") else compact(reply)
