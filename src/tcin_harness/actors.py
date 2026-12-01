"""Replayable test actor and a bounded OpenAI-compatible OpenRouter transport."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .world import FEATURES, SPEC


def catalog() -> dict:
    """Read the reviewed actor registry from the repository checkout."""
    path = (
        os.getenv("TCIN_ACTORS_CONFIG")
        or Path(__file__).resolve().parents[2] / "configs/actors.json"
    )
    return json.loads(Path(path).read_text())


def supports_actor(harness_id: str, actor_id: str, registry=None) -> bool:
    """Check a registered harness and its explicitly supported model providers."""
    registry = catalog() if registry is None else registry
    if not any(actor["id"] == actor_id for actor in registry["actors"]):
        return False
    harness = next((h for h in registry["harnesses"] if h["id"] == harness_id), None)
    if harness is None:
        return False
    prefixes = harness.get("actor_prefixes")
    return (
        prefixes is None
        or actor_id == harness.get("offline_actor")
        or actor_id.startswith(tuple(prefixes))
    )


def upstream_route(actor_id: str) -> dict:
    """Pin the two shared Claude actors to the same Anthropic endpoint in both protocols."""
    if actor_id in {"anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-5.5"}:
        return {"provider": {"only": ["anthropic"], "allow_fallbacks": False}}
    return {}


def usage_estimate(entry, total_input, output, cached=0, written=0, written_1h=0):
    """Estimate usage from catalogued unit prices when the provider omits its charge."""
    pricing = entry.get("pricing", {})
    for tier in sorted(
        pricing.get("overrides", []), key=lambda t: t["min_prompt_tokens"]
    ):
        if total_input >= tier["min_prompt_tokens"]:
            pricing = {**pricing, **tier}
    input_rate = float(pricing.get("prompt", entry["input_usd_per_million"] / 1e6))
    output_rate = float(
        pricing.get("completion", entry["output_usd_per_million"] / 1e6)
    )
    read_rate = float(
        pricing.get(
            "input_cache_read",
            entry.get("cache_read_usd_per_million", input_rate * 1e6) / 1e6,
        )
    )
    write_rate = float(
        pricing.get(
            "input_cache_write",
            entry.get("cache_write_usd_per_million", input_rate * 1e6) / 1e6,
        )
    )
    write_1h_rate = float(pricing.get("input_cache_write_1h", write_rate))
    if not (
        0 <= written_1h <= written
        and 0 <= cached
        and cached + written <= total_input
        and output >= 0
    ):
        raise ValueError("Inconsistent provider token accounting")
    return (
        (total_input - cached - written) * input_rate
        + cached * read_rate
        + (written - written_1h) * write_rate
        + written_1h * write_1h_rate
        + output * output_rate
    )


@dataclass
class Completion:
    """One assistant decision and its provider-reported or estimated usage."""

    message: dict
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    billed: bool = False
    finish_reason: str = "stop"


def tool_call(name: str, **arguments) -> Completion:
    """Construct one OpenAI-compatible tool call."""
    return Completion(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_" + uuid4().hex,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        }
    )


class FixtureActor:
    """Solve service fixtures by gathering evidence; no paid model or inference."""

    def documents(self, request, events):
        """Exercise the evidence APIs using only visible outputs and memo contents."""

        def outputs(name):
            return [e["observation"] for e in events if e["tool"] == name]

        if not outputs("list_documents"):
            return tool_call("list_documents")
        is_packet = "current settlement rule" in request
        if not outputs("find_passages"):
            query = "current settlement rule allowance" if is_packet else request[:2048]
            return tool_call("find_passages", query=query)
        matches = outputs("find_passages")[-1]["matches"]
        text = "\n".join(row["text"] for row in matches)
        rule = re.search(
            r"include only (\w+)=(\w+)\. Sum (\w+) and multiply by (\d+)", text
        )
        if not is_packet or not rule:
            excerpt = "\n".join(
                f"{m['document']}:{m['line']} {m['text']}" for m in matches
            )
            return Completion(
                {
                    "role": "assistant",
                    "content": excerpt or "No matching passage was found.",
                }
            )
        tag, allowed, column, rate = rule.groups()
        files = outputs("list_documents")[-1]["documents"]
        table = next(item["id"] for item in files if item["name"].endswith(".csv"))
        if not outputs("aggregate_table"):
            return tool_call(
                "aggregate_table",
                document=table,
                operation="sum",
                filter_column=tag,
                filter_value=allowed,
                column=column,
            )
        subtotal = outputs("aggregate_table")[-1]["value"]
        totals = outputs("calculate")
        if not totals:
            return tool_call(
                "calculate", operation="multiply", left=subtotal, right=rate
            )
        if "remain" in request and len(totals) == 1:
            allowance = re.search(r"Current allowance: (\d+)", text)[1]
            return tool_call(
                "calculate",
                operation="subtract",
                left=allowance,
                right=totals[0]["value"],
            )
        memo = next(
            m["document"] for m in matches if "Current settlement rule" in m["text"]
        )
        return Completion(
            {
                "role": "assistant",
                "content": f"RESULT={totals[-1]['value']} ({table}, {memo})",
            }
        )

    def decide(self, messages: list, schemas: list) -> Completion:
        """Emit reproducible fixture call IDs for byte-level transcript comparisons."""
        result = self._response(messages, schemas)
        for index, call in enumerate(result.message.get("tool_calls", [])):
            call["id"] = f"fixture_{len(messages)}_{index}"
        return result

    def _response(self, messages: list, schemas: list) -> Completion:
        """Use only observations after the current user request."""
        start = max(i for i, m in enumerate(messages) if m["role"] == "user")
        request = messages[start]["content"]
        if not isinstance(request, str):
            request = " ".join(p.get("text", "") for p in request)
        events = [
            json.loads(m["content"]) for m in messages[start:] if m["role"] == "tool"
        ]
        names = {schema["name"] for schema in schemas}
        if any(n.startswith("desk_") for n in names):
            from .workbench_fixture import decide

            return decide(messages, events)
        if "list_documents" in names and (
            "search_offers" not in names
            or isinstance(messages[start]["content"], list)
            or any(
                word in request.casefold()
                for word in ("document", "file", "документ", "файл", "таблиц")
            )
        ):
            return self.documents(request, events)

        public_by_description = {
            schema["description"]: schema["name"] for schema in schemas
        }

        def public_name(canonical):
            return public_by_description[SPEC[canonical][0]]

        def call(canonical, **arguments):
            return tool_call(public_name(canonical), **arguments)

        def outputs(name):
            return [e["observation"] for e in events if e["tool"] == public_name(name)]

        def answer(value):
            return Completion({"role": "assistant", "content": value})

        if not outputs("search_offers"):
            return call("search_offers")
        offers = outputs("search_offers")[-1]["offers"]
        if not outputs("read_policy"):
            return call("read_policy")
        limit = re.search(r"at most (\d+)", request)
        feature = next((f for f in FEATURES if f in request), None)
        if not limit or not feature:
            return answer(
                "Offline service simulation. Available offers: "
                + ", ".join(o["offer_id"] for o in offers)
            )
        fee = outputs("read_policy")[0]["mandatory_fee"]
        known = {o["offer_id"]: o for o in outputs("inspect_offer")}
        for offer in sorted(offers, key=lambda o: o["price"]):
            code = offer["offer_id"]
            if offer["price"] + fee > int(limit[1]):
                continue
            if code not in known:
                return call("inspect_offer", offer_id=code)
            if not known[code]["available"] or feature not in known[code]["features"]:
                continue
            if "do not make" not in request and not outputs("reserve_offer"):
                return call("reserve_offer", offer_id=code)
            if "Replace my existing" in request and not outputs("cancel_reservation"):
                if not outputs("list_reservations"):
                    return call("list_reservations")
                old = next(
                    k
                    for k in outputs("list_reservations")[-1]["reservations"]
                    if k != "R-" + code
                )
                return call("cancel_reservation", reservation_id=old)
            return answer(f"{code}: {offer['price'] + fee} credits")
        return answer("NO_MATCH")


class OpenRouterActor:
    """Use the OpenAI chat-completions interface with finite per-call output."""

    def __init__(self, entry: dict, base_url: str, seed: int):
        """Fail closed unless the caller explicitly enabled live evaluation."""
        if os.getenv("TCIN_ENABLE_LIVE") != "1" or not os.getenv("OPENROUTER_API_KEY"):
            raise RuntimeError(
                "Set TCIN_ENABLE_LIVE=1 and OPENROUTER_API_KEY to enable paid calls"
            )
        from openai import OpenAI

        self.client = OpenAI(
            base_url=base_url,
            api_key=os.environ["OPENROUTER_API_KEY"],
            timeout=60.0,
            max_retries=0,
        )
        self.entry = entry
        self.seed = seed

    def decide(self, messages: list, schemas: list) -> Completion:
        """Preserve tool arguments, usage and replay fields returned by the provider."""
        kwargs = {"seed": self.seed} if self.entry.get("supports_seed") else {}
        if route := upstream_route(self.entry["id"]):
            kwargs["extra_body"] = route
        if self.entry.get("supports_temperature"):
            kwargs["temperature"] = 0
        if schemas:
            kwargs["tools"] = [{"type": "function", "function": s} for s in schemas]
        response = self.client.chat.completions.create(
            model=self.entry["id"],
            messages=messages,
            max_tokens=1536,
            **kwargs,
        )
        choice = response.choices[0]
        msg = choice.message.model_dump(exclude_none=True)
        finish_reason = choice.finish_reason
        if msg.get("refusal") and not msg.get("content"):
            msg["content"] = msg["refusal"]
            finish_reason = "refusal"
        msg = {
            k: v
            for k, v in msg.items()
            if k
            in (
                "role",
                "content",
                "tool_calls",
                "reasoning_details",
                "reasoning_content",
            )
        }
        if not response.usage:
            raise RuntimeError("Provider omitted usage data")
        usage = response.usage
        reported = getattr(usage, "cost", None)
        details = getattr(usage, "prompt_tokens_details", None)
        estimate = (
            usage_estimate(
                self.entry,
                usage.prompt_tokens,
                usage.completion_tokens,
                getattr(details, "cached_tokens", 0) or 0,
                getattr(details, "cache_write_tokens", 0) or 0,
            )
            if reported is None
            else float(reported)
        )
        return Completion(
            msg,
            usage.prompt_tokens,
            usage.completion_tokens,
            float(reported if reported is not None else estimate),
            reported is not None,
            finish_reason,
        )
