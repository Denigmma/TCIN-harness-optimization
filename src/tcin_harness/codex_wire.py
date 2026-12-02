"""Constrain the real Codex Responses transport to a measured Workbench tool catalogue."""

from __future__ import annotations

import hashlib
import json
import math
import time

from jsonschema import Draft202012Validator

from .actors import Completion
from .claude_wire import compact
from .runtime import TurnBudgetExceeded

# These built-ins occur in the pinned app server even with the shell and agents disabled.
# The actor never receives them. A provider emitting any other tool cannot dispatch it.
CLIENT_PROFILE = "tcin-workbench-external"
CLIENT_ONLY = {"request_user_input", "get_goal", "create_goal", "update_goal"}


def sha(value):
    """Fingerprint the exact JSON representation forwarded by the loopback adapter."""
    return hashlib.sha256(compact(value)).hexdigest()


def format_response(reply):
    """Encode complete Responses items as an SSE stream for the official Codex client."""
    encoded = []

    def emit(kind, **fields):
        data = {"type": kind, "sequence_number": len(encoded), **fields}
        encoded.append(
            b"event: " + kind.encode() + b"\ndata: " + compact(data) + b"\n\n"
        )

    emit("response.created", response={**reply, "output": [], "status": "in_progress"})
    for index, item in enumerate(reply["output"]):
        emit("response.output_item.added", output_index=index, item=item)
        emit("response.output_item.done", output_index=index, item=item)
    emit("response.completed", response=reply)
    return b"".join(encoded)


def scripted_response(session):
    """Route the deterministic control actor through the CLI's actual Responses connection."""
    result = session.actor.decide(session.history, session.schemas)
    turn = len(session.history)
    items = []
    message = result.message
    for i, call in enumerate(message.get("tool_calls", [])):
        items.append(
            {
                "type": "function_call",
                "status": "completed",
                "id": f"fc_{turn}_{i}",
                "call_id": call["id"],
                **call["function"],
            }
        )
    if message.get("content"):
        items.append(
            {
                "type": "message",
                "id": f"msg_answer_{turn}",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": message["content"],
                        "annotations": [],
                    }
                ],
            }
        )
    return {
        "id": f"resp_fixture_{turn}",
        "object": "response",
        "model": session.actor_entry["id"],
        "status": "completed",
        "output": items,
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost": 0},
    }


def normalized_items(items, cwd):
    """Strip volatile message IDs and normalize only Codex's own ephemeral directory reminder."""
    clean = []
    for item in items:
        item = dict(item)
        if item.get("type") in {"message", "function_call_output"}:
            item.pop("id", None)
        if item.get("type") == "message":
            parts = []
            for part in item["content"]:
                part = dict(part)
                value = part.get("text", "")
                if (
                    value.startswith("<environment_context>")
                    and f"<cwd>{cwd}</cwd>" in value
                ):
                    part["text"] = value.replace(cwd, "/workbench")
                parts.append(part)
            item["content"] = parts
        clean.append(item)
    return clean


def output_text(payload):
    """Extract the unchanged text content of a dynamic-tool result from Responses input."""
    if isinstance(payload, list):
        return "".join(
            p["text"] for p in payload if p.get("type") in ("text", "input_text")
        )
    return payload


def check_history(history, items):
    """Require every participant input, final answer, tool name and argument object on the wire."""
    messages = []
    calls = {}
    for item in items:
        if item.get("type") == "function_call":
            ident = item["call_id"]
            if ident in calls:
                raise ValueError("Duplicate Codex tool call in the observable history")
            calls[ident] = (item["name"], json.loads(item["arguments"]))
        elif item.get("type") == "message":
            blocks = tuple(p.get("text", p.get("image_url")) for p in item["content"])
            messages.append((item["role"], blocks))
    cursor = 0
    for msg in history:
        for call in msg.get("tool_calls", []):
            f = call["function"]
            if calls.get(call["id"]) != (f["name"], json.loads(f["arguments"])):
                raise ValueError("Codex did not preserve an earlier function call")
        if msg["role"] not in ("assistant", "user") or not msg.get("content"):
            continue
        # A provider may produce several commentary items surrounding the same batch.
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            continue
        data = msg["content"]
        parts = (
            (data,)
            if isinstance(data, str)
            else tuple(
                p["text"] if p["type"] == "text" else p["image_url"]["url"]
                for p in data
            )
        )
        try:
            cursor = messages.index((msg["role"], parts), cursor) + 1
        except ValueError as exc:
            raise ValueError(
                "Codex omitted a participant input or final assistant answer"
            ) from exc


class CodexWire:
    """Bind one app-server thread to the currently active turn and its bounded billing client."""

    def __init__(self, cwd):
        self.cwd = str(cwd)
        self.session = None
        self.post_responses = None
        self.delivered = {}
        self.pending = {}
        self.error = None
        self.receipts = []
        self.validators = {}

    def begin(self, session, post_responses):
        """Install the next isolated turn and remember observations needed on its first request."""
        if self.pending or self.error:
            raise RuntimeError("Cannot reuse a failed or incomplete Codex thread")
        if session.actor_entry["id"] != "offline-scripted" and post_responses is None:
            raise ValueError(
                "Codex live turns require an explicit budgeted Responses client"
            )
        self.session = session
        self.post_responses = post_responses
        self.receipts = []
        self.validators = {
            s["name"]: Draft202012Validator(s["parameters"]) for s in session.schemas
        }
        self.delivered = {
            m["tool_call_id"]: m["content"]
            for m in session.history
            if m["role"] == "tool"
        }

    def dispatch(self, params):
        """Execute only the pending call with the original ID, public name and arguments."""
        ident, name = params["callId"], params["tool"]
        call = self.pending.get(ident)
        if (
            not call
            or ident != next(iter(self.pending))
            or call["name"] != name
            or json.loads(call["arguments"]) != params["arguments"]
        ):
            raise ValueError("Unmatched Codex dynamic tool call")
        result = self.session.tool(ident, name, call["arguments"])
        self.delivered[ident] = result
        del self.pending[ident]
        return {
            "success": True,
            "contentItems": [{"type": "inputText", "text": result}],
        }

    def prepare(self, data):
        """Retain the CLI conversation while forwarding only the explicitly registered tools."""
        if self.pending or self.session is None:
            raise ValueError("Codex tried to decide before its tool batch completed")
        if self.session.answer is not None:
            raise ValueError("Codex requested an extra decision after the final answer")
        if self.session.metrics["model_calls"] >= 12:
            raise TurnBudgetExceeded("Codex exhausted the twelve-decision budget.")
        actor = self.session.actor_entry
        if (
            data.get("model") != CLIENT_PROFILE
            or data.get("previous_response_id")
            or data.get("store")
        ):
            raise ValueError("Unexpected Codex model or stateful Responses request")
        expected = {s["name"]: s for s in self.session.schemas}
        visible, hidden = [], []
        for tool in data["tools"]:
            name = tool.get("name")
            if tool["type"] != "function":
                raise ValueError("Unexpected built-in type in Codex tool catalogue")
            if name in CLIENT_ONLY:
                hidden.append(name)
                continue
            schema = expected.get(name)
            if (
                not schema
                or schema["parameters"] != tool["parameters"]
                or schema["description"] != tool["description"]
            ):
                raise ValueError("Codex changed the public tool catalogue")
            visible.append(tool)
        if len(visible) != len(expected) or {s["name"] for s in visible} != set(
            expected
        ):
            raise ValueError("Missing or repeated registered Codex tools")
        inputs = normalized_items(data["input"], self.cwd)
        if any(
            item.get("type")
            not in {"message", "reasoning", "function_call", "function_call_output"}
            for item in inputs
        ):
            raise ValueError(
                "Unexpected CLI-specific or server-hosted Responses input item"
            )
        check_history(self.session.history, inputs)
        seen = {
            i["call_id"]: output_text(i["output"])
            for i in inputs
            if i.get("type") == "function_call_output"
        }
        if any(seen.get(k) != v for k, v in self.delivered.items()):
            raise ValueError(
                "Codex did not present every previous tool result and hint"
            )
        body = {
            "model": actor["id"],
            "input": inputs,
            "tools": visible,
            "tool_choice": "auto",
            "stream": False,
            "store": False,
            "max_output_tokens": min(
                1536,
                getattr(
                    getattr(self.post_responses, "__self__", None),
                    "max_output_tokens",
                    1536,
                ),
            ),
        }
        if data.get("instructions"):
            body["instructions"] = data["instructions"]
        if actor.get("supports_temperature"):
            body["temperature"] = 0
        # The API is stateless. Carry the original reasoning items across requests.
        if "reasoning.encrypted_content" in data.get("include", []):
            body["include"] = ["reasoning.encrypted_content"]
        receipt = {
            "client_profile": CLIENT_PROFILE,
            "actor_model": actor["id"],
            "provider_body_sha256": sha(body),
            "provider_body_bytes": len(compact(body)),
            "cli_request_bytes": len(compact(data)),
            "provider_tool_names": [t["name"] for t in visible],
            "omitted_builtin_names": hidden,
            "visible_tool_ids": list(seen),
            "visible_hints": sum(
                bool(json.loads(text).get("advisor")) for text in seen.values()
            ),
        }
        return body, receipt

    def decide(self, data):
        """Measure one decision and validate all returned items before the CLI can execute them."""
        if self.error:
            raise self.error
        body, receipt = self.prepare(data)
        session = self.session
        offline = session.actor_entry["id"] == "offline-scripted"
        if any(
            prior["provider_body_sha256"] == receipt["provider_body_sha256"]
            for prior in self.receipts
        ):
            raise ValueError(
                "Duplicate Codex Responses request within the current turn"
            )
        self.receipts.append(receipt)
        start = time.perf_counter()
        reply = scripted_response(session) if offline else self.post_responses(body)
        usage = reply["usage"]
        inputs, outputs = usage["input_tokens"], usage["output_tokens"]
        cost = usage.get("cost")
        if (
            not all(type(v) is int and v >= 0 for v in (inputs, outputs))
            or not isinstance(cost, (int, float))
            or not math.isfinite(cost)
            or cost < 0
        ):
            raise ValueError("Missing or invalid confirmed Responses usage")
        receipt.update(
            response_id=reply["id"],
            generation_id=reply.get("generation_id"),
            resolved_model=reply.get("model"),
            provider=reply.get("provider"),
            usage=usage,
        )
        session.metrics["serialized_actor_input_bytes"] = (
            session.metrics.get("serialized_actor_input_bytes", 0)
            + receipt["provider_body_bytes"]
        )
        msg, calls, words = {"role": "assistant"}, [], []
        finish = "stop" if reply["status"] == "completed" else "length"
        for item in reply["output"]:
            kind = item.get("type")
            if kind == "function_call":
                key = item.get("name")
                ident = item.get("call_id")
                try:
                    valid = (
                        isinstance(ident, str)
                        and 0 < len(ident) <= 256
                        and ident not in self.delivered
                        and key in self.validators
                        and not item.get("namespace")
                        and self.validators[key].is_valid(json.loads(item["arguments"]))
                    )
                except (ValueError, KeyError, TypeError):
                    valid = False
                if not valid:
                    finish = "invalid_tool"
                calls.append(
                    {
                        "id": item.get("call_id"),
                        "type": "function",
                        "function": {"name": key, "arguments": item.get("arguments")},
                    }
                )
            elif kind == "message" and item.get("role") == "assistant":
                words.extend(
                    p.get("text", p.get("refusal", "")) for p in item["content"]
                )
            elif kind != "reasoning":
                finish = "invalid_tool"
        msg["content"] = "".join(words) or None
        if calls:
            msg["tool_calls"] = calls
            if finish == "stop":
                finish = "tool_calls"
        decided = session.record_decision(
            Completion(msg, inputs, outputs, float(cost), not offline, finish),
            time.perf_counter() - start,
        )
        if session.status != "completed":
            # Never stream an unapproved tool (even one built into the host) to Codex.
            reply = {
                **reply,
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_tcin_stopped",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": session.answer,
                                "annotations": [],
                            }
                        ],
                    }
                ],
            }
        self.pending = {c["id"]: c["function"] for c in decided.get("tool_calls", [])}
        # Codex requires total_tokens, including when a missing OpenRouter usage
        # object was recovered from the authoritative generation metadata.
        return format_response(
            {**reply, "usage": {**usage, "total_tokens": inputs + outputs}}
        )
