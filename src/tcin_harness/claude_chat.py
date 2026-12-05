"""Translate the restricted Claude Code loop to the study's budgeted Chat actor."""

import hashlib
import json
import time
from dataclasses import replace

from .claude_wire import PREFIX, ClaudeSession, compact, recorded_results, sse
from .runtime import TurnBudgetExceeded


def _texts(parts):
    """Read text-only Messages blocks. Drop transport-level cache markers."""
    if not isinstance(parts, list) or any(
        p.get("type") != "text" or not isinstance(p.get("text"), str) for p in parts
    ):
        raise ValueError("Expected an exact text-only Claude prompt")
    return [p["text"] for p in parts]


def _public_frame(messages):
    """Recover ordered assistant decisions and the exact JSON returned by MCP."""
    result = []
    for message in messages:
        if message["role"] == "assistant":
            result.append(
                [
                    {k: v for k, v in p.items() if k != "cache_control"}
                    for p in message["content"]
                ]
            )
        elif message["role"] == "user":
            for p in message["content"]:
                if p["type"] != "tool_result" or p.get("is_error"):
                    raise ValueError("Unexpected Claude tool envelope")
                parts = _texts(p["content"])
                # The CLI can append an internal counter after the observation.
                if not parts or any(
                    not t.startswith("<system-reminder>") for t in parts[1:]
                ):
                    raise ValueError("Unexpected content after a Claude tool result")
                result.append((p["tool_use_id"], json.loads(parts[0])))
        else:
            raise ValueError("Unexpected role inside Claude Code")
    return result


class ClaudeChatWire(ClaudeSession):
    """Let Claude Code schedule the tools while the central ledger owns every send."""

    # The CLI requires a supported profile to speak Messages on loopback.
    # Its model name, OS details and current date never enter a paid request.
    model = "claude-sonnet-4-6"

    def __init__(self, session, prompt):
        super().__init__(session)
        if session.state.get("catalogue") != "workbench-v2":
            raise ValueError("Budgeted Claude Code requires the Workbench catalogue")
        self.prompt = _texts(prompt)
        self.frame = []
        self.dialogue = []
        self.actor_ids = set()

    def _prepare(self, data):
        """Check the CLI's actual prompt, catalogue and history before each send."""
        if self.pending or self.session.answer is not None:
            raise ValueError("Unexpected additional Claude decision")
        if self.session.metrics["model_calls"] >= self.limit:
            raise TurnBudgetExceeded("Claude Code exhausted its decision budget")
        if data.get("model") != self.model:
            raise ValueError("Unexpected Claude Code profile")
        system = _texts(data["system"])
        instruction = self.session.history[0]["content"]
        if not system or system[-1] != instruction:
            raise ValueError("Claude changed the Workbench system instruction")
        first, *remaining = data["messages"]
        text = _texts(first["content"])
        prefix = text[: -len(self.prompt)]
        if (
            first["role"] != "user"
            or text[len(prefix) :] != self.prompt
            or any(not part.startswith("<system-reminder>") for part in prefix)
            or _public_frame(remaining) != self.frame
            or recorded_results(remaining) != self.delivered
        ):
            raise ValueError("Claude changed the prompt, decisions or tool results")
        expected = {PREFIX + s["name"]: s for s in self.session.schemas}
        tools = []
        for tool in data["tools"]:
            name = tool["name"]
            schema = expected.pop(name, None)
            if (
                not schema
                or schema["description"] != tool["description"]
                or schema["parameters"] != tool["input_schema"]
            ):
                raise ValueError("Claude changed the advertised tool catalogue")
            tools.append({**schema, "name": name})
        if expected:
            raise ValueError("Claude omitted a registered tool")
        messages = [
            {
                "role": "system",
                "content": "You are running in Anthropic's Claude Agent SDK.\n\n"
                + instruction,
            },
            {"role": "user", "content": "\n\n".join(text[len(prefix) :])},
            *self.dialogue,
        ]
        return messages, tools

    def tool(self, data):
        """Dispatch in actor order and retain the provider's original function ID."""
        if self.error:
            raise self.error
        if not self.pending:
            raise ValueError("Unexpected Claude tool callback")
        local_id = next(iter(self.pending))
        call = self.pending[local_id]
        fn = call["function"]
        if (
            fn["name"] != data["name"]
            or json.loads(fn["arguments"]) != data["arguments"]
        ):
            raise ValueError("Mismatched or out-of-order Claude tool callback")
        del self.pending[local_id]
        text = self.session.tool(call["id"], fn["name"], fn["arguments"])
        value = json.loads(text)
        self.delivered[local_id] = value
        self.frame.append((local_id, value))
        self.dialogue.append(
            {"role": "tool", "tool_call_id": call["id"], "content": text}
        )
        return text.encode()

    def _public_completion(self, measured, receipt):
        """Validate the entire batch before exposing any tool to the CLI."""
        source = measured.message
        public = {"role": "assistant", "content": source.get("content")}
        calls = []
        try:
            for call in source.get("tool_calls") or []:
                ident = call["id"]
                fn = call["function"]
                name = fn["name"]
                if (
                    call["type"] != "function"
                    or not isinstance(ident, str)
                    or not 0 < len(ident) <= 256
                    or ident in self.actor_ids
                    or name not in self.validators
                    or not self.validators[name].is_valid(json.loads(fn["arguments"]))
                ):
                    raise ValueError("Unregistered or invalid function call")
                self.actor_ids.add(ident)
                calls.append(
                    {
                        "type": "function",
                        "id": ident,
                        "function": {**fn, "name": name.removeprefix(PREFIX)},
                    }
                )
        except (KeyError, TypeError, ValueError):
            receipt["invalid_tool_request"] = True
            reason = "length" if measured.finish_reason == "length" else "invalid_tool"
            return replace(measured, message=public, finish_reason=reason)
        if calls:
            public["tool_calls"] = calls
        return replace(measured, message=public)

    def decide(self, data, size):
        """Translate one checked SDK decision and account for the actual actor."""
        if self.error:
            raise self.error
        start = time.perf_counter()
        messages, tools = self._prepare(data)
        actor = self.session.actor
        body = actor.body(messages, tools)
        if body["model"] != self.session.actor_entry["id"]:
            raise ValueError("Bound Chat actor differs from the registered model")
        raw = compact(body)
        digest = hashlib.sha256(raw).hexdigest()
        if any(r["provider_body_sha256"] == digest for r in self.reqs):
            raise ValueError("Repeated Claude decision within one turn")
        receipt = {
            "model": body["model"],
            "client_profile": self.model,
            "request_bytes": size,
            "provider_body_bytes": len(raw),
            "provider_body_sha256": digest,
            "tool_count": len(tools),
            "visible_results": list(self.delivered),
            "visible_hints": sum(
                bool(o.get("advisor")) for o in self.delivered.values()
            ),
        }
        self.reqs.append(receipt)
        metrics = self.session.metrics
        metrics["serialized_actor_input_bytes"] = metrics.get(
            "serialized_actor_input_bytes", 0
        ) + len(raw)
        measured = actor.decide(messages, tools)
        receipt["usage"] = {
            "input_tokens": measured.input_tokens,
            "output_tokens": measured.output_tokens,
            "cost": measured.cost,
        }
        decision = self.session.record_decision(
            self._public_completion(measured, receipt), time.perf_counter() - start
        )
        # Provider-specific reasoning fields remain attached only to the original
        # Chat message during this turn. Never turn them into user-visible text.
        self.dialogue.append(measured.message)
        blocks = []
        # Claude drops whitespace-only text alongside tool_use. Omit that empty
        # envelope block while keeping the exact provider message in dialogue.
        content = decision.get("content")
        if content and (content.strip() or not decision.get("tool_calls")):
            blocks.append({"type": "text", "text": content})
        for index, call in enumerate(decision.get("tool_calls", [])):
            local_id = f"toolu_tcin_{len(self.reqs)}_{index}"
            self.pending[local_id] = call
            fn = call["function"]
            blocks.append(
                {
                    "type": "tool_use",
                    "id": local_id,
                    "name": PREFIX + fn["name"],
                    "input": json.loads(fn["arguments"]),
                }
            )
        self.frame.append(blocks)
        reply = {
            "id": f"msg_tcin_{len(self.reqs)}",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": blocks,
            "stop_reason": "tool_use" if self.pending else "end_turn",
            "stop_sequence": None,
            "usage": receipt["usage"],
        }
        return sse(reply) if data.get("stream") else compact(reply)
