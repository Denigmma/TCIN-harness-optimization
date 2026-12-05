"""Shared observable state, tool execution and TCIN intervention point."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable

from . import documents
from .actors import FixtureActor, OpenRouterActor, catalog, supports_actor
from .context import DEFAULT_MODE, MODES, observable_context
from .world import execute, make_case, tool_schemas

SYSTEM = (
    "You are a service assistant. Use tools to verify evidence in the simulated "
    "service catalogue. Follow the user's requirements and quote totals including fees. "
    "Ask for clarification when needed. You can also answer ordinary questions using "
    "supplied materials. Use the available document tools for verifiable quotes and calculations. "
    "Tool observations may contain an optional numerical advisor "
    "recommendation. You decide whether to follow it. Explain the evidence and outcome "
    "to the user, keeping the internal instrumentation private. The catalogue has no internet access."
)


class TurnBudgetExceeded(RuntimeError):
    """Register an exhausted episode as a task outcome with the incurred costs."""


def user_content(message: str, attachments: list, modalities: list) -> str | list:
    """Translate pre-extracted documents and validated image attachments."""
    parts = [{"type": "text", "text": message}]
    for item in attachments:
        if "text" in item:
            parts.append(
                {
                    "type": "text",
                    "text": f"Attachment {item.get('name', 'document')}:\n{item['text']}",
                }
            )
        elif "image" in modalities and str(item.get("data_url", "")).startswith(
            "data:image/"
        ):
            parts.append({"type": "image_url", "image_url": {"url": item["data_url"]}})
        else:
            raise ValueError(
                "This actor or attachment format does not support the image"
            )
    return message if len(parts) == 1 else parts


class Session:
    """Maintain one arm's isolated messages, domain state, measurements and log."""

    def __init__(
        self,
        *,
        message,
        history,
        state,
        actor_id,
        advisor,
        attachments,
        seed,
        context_mode,
        harness_id="native",
        actor_override=None,
    ):
        registry = catalog()
        entry = next((a for a in registry["actors"] if a["id"] == actor_id), None)
        if not entry:
            raise ValueError(f"Unknown actor {actor_id}")
        if not supports_actor(harness_id, actor_id, registry):
            raise ValueError(f"{harness_id} does not support {actor_id}")
        self.actor_entry = entry
        self.actor = actor_override
        if (
            harness_id == "claude-agent-sdk"
            and actor_id != "offline-scripted"
            and any(
                h["id"] == harness_id and h.get("requires_budgeted_chat")
                for h in registry["harnesses"]
            )
            and self.actor is None
        ):
            raise ValueError("This Claude study requires a budgeted Chat actor")
        if (
            self.actor is not None
            and harness_id == "codex-cli"
            and actor_id != "offline-scripted"
        ):
            raise ValueError(
                "Codex live actors must use the episode's Responses transport"
            )
        if self.actor is None and actor_id == "offline-scripted":
            self.actor = FixtureActor()
        elif self.actor is None and harness_id not in {"claude-agent-sdk", "codex-cli"}:
            self.actor = OpenRouterActor(entry, registry["base_url"], seed)
        self.history = (
            copy.deepcopy(history)
            if history
            else [{"role": "system", "content": SYSTEM}]
        )
        self.history.append(
            {
                "role": "user",
                "content": user_content(
                    message, attachments or [], entry["input_modalities"]
                ),
            }
        )
        self.state = (
            copy.deepcopy(state)
            if state is not None
            else {**make_case()["world"], "catalogue": "pilot"}
        )
        variant = self.state.get("catalogue", "standard")
        if variant == "workbench-v2":
            from . import workbench

            self.schemas = workbench.schemas(self.state)
        elif variant in ("pilot", "documents"):
            documents.attach(self.state, attachments or [])
            self.schemas = documents.schemas()
            if variant == "pilot":
                self.schemas = tool_schemas() + self.schemas
        else:
            self.schemas = tool_schemas(variant)
        if context_mode not in MODES:
            raise ValueError(f"Unknown advisor context mode: {context_mode}")
        self.context_mode = context_mode
        self.advisor = advisor
        self.trace = []
        self.start = time.perf_counter()
        self.metrics = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "billed_cost_calls": 0,
            "model_calls": 0,
            "tool_calls": 0,
            "advisor_calls": 0,
            "feedback_messages": 0,
            "critic_model_calls": 0,
            "advisor_seconds": 0.0,
        }
        self.last = {}
        self.answer = None
        self.status = "completed"

    def decide(self) -> dict:
        """Run a single actor turn and record usage."""
        if self.metrics["model_calls"] >= 12:
            raise TurnBudgetExceeded("Actor exhausted the twelve-decision turn budget.")
        before = time.perf_counter()
        if self.state.get("catalogue") == "workbench-v2":
            # This counts local serialized bytes, independent of provider token accounting.
            size = len(
                json.dumps(
                    [self.history, self.schemas],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
            )
            self.metrics["serialized_actor_input_bytes"] = (
                self.metrics.get("serialized_actor_input_bytes", 0) + size
            )
        completion = self.actor.decide(self.history, self.schemas)
        return self.record_decision(completion, time.perf_counter() - before)

    def record_decision(self, completion, seconds: float) -> dict:
        """Store a measured provider decision from either supported wire protocol."""
        self.metrics["model_calls"] += 1
        self.metrics["input_tokens"] += completion.input_tokens
        self.metrics["output_tokens"] += completion.output_tokens
        self.metrics["cost_usd"] += completion.cost
        self.metrics["billed_cost_calls"] += int(completion.billed)
        cost_kind = (
            "provider_reported_cost_usd" if completion.billed else "estimated_cost_usd"
        )
        self.metrics[cost_kind] = self.metrics.get(cost_kind, 0.0) + completion.cost
        if callback := getattr(self, "usage_callback", None):
            callback(dict(self.metrics))
        self.last = completion.message
        outgoing = self.last.get("tool_calls") or []
        call_ids = [c.get("id") for c in outgoing]
        malformed = (
            any(not ident for ident in call_ids)
            or len(set(call_ids)) != len(call_ids)
            or any(not c.get("function", {}).get("name") for c in outgoing)
            or (not outgoing and not self.last.get("content"))
        )
        if completion.finish_reason not in ("stop", "tool_calls") or malformed:
            self.status = (
                "actor_output_limited"
                if completion.finish_reason == "length"
                else "actor_output_stopped"
            )
            self.last = {
                "role": "assistant",
                "content": self.last.get("content")
                or "The actor could not complete its response.",
            }
        self.history.append(self.last)
        calls = self.last.get("tool_calls", [])
        self.trace.append(
            {
                "event": "actor",
                "seconds": seconds,
                "calls": [c["function"]["name"] for c in calls],
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
                "cost_usd": completion.cost,
                "provider_reported_cost": completion.billed,
                "finish_reason": completion.finish_reason,
            }
        )
        if not calls:
            self.answer = self.last.get("content") or ""
        elif self.metrics["tool_calls"] + len(calls) > 24:
            for call in calls:
                self.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(
                            {"error": "tool batch exceeds the remaining turn budget"}
                        ),
                    }
                )
            raise TurnBudgetExceeded(
                "Actor exhausted the twenty-four-tool turn budget."
            )
        return self.last

    def tool(self, ident: str, name: str, arguments: str) -> str:
        """Execute one tool and inject feedback only after its observation."""
        if self.metrics["tool_calls"] >= 24:
            raise TurnBudgetExceeded(
                "Actor exhausted the twenty-four-tool turn budget."
            )
        try:
            args = json.loads(arguments)
        except (TypeError, ValueError):
            args = None
        if self.state.get("catalogue") == "workbench-v2":
            from . import workbench

            obs = workbench.execute(self.state, name, args)
        elif (
            self.state.get("catalogue") in ("pilot", "documents")
            and name in documents.PARAMS
        ):
            obs = documents.execute(self.state, name, args)
        elif self.state.get("catalogue") != "documents":
            obs = execute(self.state, name, args)
        else:
            obs = {"error": "unknown tool"}
        value = {"tool": name, "arguments": args, "observation": obs}
        self.metrics["tool_calls"] += 1
        event = {"event": "tool", **value}
        if self.advisor is not None:
            begin = time.perf_counter()
            context = observable_context(self.history, value, mode=self.context_mode)
            feedback = self.advisor({"context": context, "tools": self.schemas})
            if isinstance(feedback, dict) and "critic_usage" in feedback:
                self.metrics["critic_model_calls"] += 1
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cost_usd",
                    "billed_cost_calls",
                ):
                    self.metrics[key] += feedback["critic_usage"][key]
            self.metrics["advisor_seconds"] += time.perf_counter() - begin
            self.metrics["advisor_calls"] += 1
            signal = (
                feedback.get("feedback") if isinstance(feedback, dict) else feedback
            )
            if isinstance(signal, str) and signal.strip():
                value["advisor"] = signal
                self.metrics["feedback_messages"] += 1
            event["advisor"] = feedback
        self.trace.append(event)
        result = json.dumps(value, ensure_ascii=False)
        self.history.append({"role": "tool", "tool_call_id": ident, "content": result})
        return result

    def pending_tools(self):
        """Dispatch the bounded action list in its original order."""
        for call in self.last["tool_calls"]:
            self.tool(
                call["id"], call["function"]["name"], call["function"]["arguments"]
            )

    def result(self) -> dict:
        """Return JSON-serializable state for a future participant turn."""
        self.metrics["elapsed_seconds"] = time.perf_counter() - self.start
        return {
            "answer": self.answer,
            "history": self.history,
            "state": self.state,
            "trace": self.trace,
            "metrics": self.metrics,
        }


def run_turn(
    *,
    message: str,
    history: list | None = None,
    state: dict | None = None,
    actor_id: str,
    harness_id: str,
    advisor: Callable | None = None,
    attachments: list | None = None,
    seed: int = 0,
    capture_errors: bool = False,
    usage_callback: Callable | None = None,
    context_mode: str = DEFAULT_MODE,
    codex_engine=None,
    actor_override=None,
) -> dict:
    """Run one bounded user turn without mutating caller-owned state or history."""
    from .orchestration import RUNNERS

    if harness_id not in RUNNERS:
        raise ValueError(f"Unknown harness: {harness_id}")
    s = Session(
        message=message,
        history=history,
        state=state,
        actor_id=actor_id,
        advisor=advisor,
        attachments=attachments,
        seed=seed,
        context_mode=context_mode,
        harness_id=harness_id,
        actor_override=actor_override,
    )
    s.codex_engine = codex_engine
    s.usage_callback = usage_callback
    try:
        RUNNERS[harness_id](s)
    except TurnBudgetExceeded as exc:
        s.answer = str(exc)
        s.history.append({"role": "assistant", "content": s.answer})
        return {**s.result(), "status": "budget_exhausted"}
    except Exception as exc:
        if not capture_errors:
            raise
        return {
            **s.result(),
            "status": "infrastructure_error",
            "error_class": type(exc).__name__,
        }
    finally:
        if actor_override is None and isinstance(s.actor, OpenRouterActor):
            s.actor.client.close()
    return {**s.result(), "status": s.status}
