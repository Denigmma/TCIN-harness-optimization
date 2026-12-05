"""Verify the reviewed OpenRouter extension routes using public GETs only."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import httpx

CONFIG = Path(__file__).resolve().parents[1] / "configs/variant_a_extension_routes.json"
BASE = "https://openrouter.ai/api/v1/models"


def _million(value):
    """Convert one nonnegative per-token price without rounding it down."""
    try:
        rate = Decimal(str(value))
        if rate.is_finite() and rate >= 0:
            return rate * 1_000_000
    except InvalidOperation:
        pass
    raise ValueError("Invalid endpoint price")


def _rates(pricing):
    """Account for cache writes and higher context bands in reservations."""
    known = {
        "prompt",
        "completion",
        "input_cache_read",
        "input_cache_write",
        "input_cache_write_1h",
        "web_search",
        "discount",
        "overrides",
        "min_prompt_tokens",
    }
    inputs, outputs = [], []
    for tier in [pricing, *pricing.get("overrides", [])]:
        if set(tier) - known:
            raise ValueError("Unreviewed pricing component")
        inputs.append(_million(tier["prompt"]))
        inputs.extend(
            _million(value)
            for key, value in tier.items()
            if key.startswith("input_cache_")
        )
        outputs.append(_million(tier["completion"]))
    return {
        "input_usd_per_million": inputs[0],
        "output_usd_per_million": outputs[0],
        "input_cache_read_usd_per_million": (
            _million(pricing["input_cache_read"])
            if "input_cache_read" in pricing
            else None
        ),
        "max_input_usd_per_million": max(inputs),
        "max_output_usd_per_million": max(outputs),
    }


def verify_route(actor, model, data, *, defer_unavailable=False):
    """Require exact identity, selected capabilities, available capacity and quote."""
    key = actor["id"]
    matching = [e for e in data["endpoints"] if e["tag"] == actor["route"]]
    if len(matching) != 1:
        raise ValueError(f"Missing or ambiguous endpoint for {key}")
    entry = matching[0]
    identity = ("provider_name", "quantization", "service_tier", "context_length")
    if not (
        model["id"] == key == data["id"] == entry["model_id"]
        and model["canonical_slug"] == actor["canonical_slug"]
        and entry["name"] == f"{actor['provider_name']} | {actor['canonical_slug']}"
        and all(entry.get(k) == actor[k] for k in identity)
        and entry.get("max_prompt_tokens") == actor["max_prompt_tokens"]
        and "text" in model["architecture"]["input_modalities"]
    ):
        raise ValueError(f"Endpoint identity or context changed for {key}")
    if not (
        type(entry["status"]) is int
        and (entry["status"] == 0 or defer_unavailable and entry["status"] < 0)
        and {"max_tokens", "tools", "tool_choice"} <= set(entry["supported_parameters"])
        and entry["supports_tool_choice"].get("auto") is True
        and (entry.get("max_completion_tokens") or 0) >= 1536
    ):
        raise ValueError(f"Unavailable route or missing tool support for {key}")
    if entry["pricing"] != actor["pricing"]:
        raise ValueError(f"Review changed price, discount or charge type for {key}")
    for field, amount in _rates(entry["pricing"]).items():
        expected = actor[field]
        if amount != (None if expected is None else Decimal(str(expected))):
            raise ValueError(f"Inconsistent {field} for {key}")
    return {
        "id": key,
        "route": actor["route"],
        "status": entry["status"],
        "uptime_last_30m": entry.get("uptime_last_30m"),
        "uptime_last_1d": entry.get("uptime_last_1d"),
    }


def _fetch(client, url):
    """Read one fixed-host public object and retain a digest for audit."""
    response = client.get(url)
    response.raise_for_status()
    return response.json()["data"], hashlib.sha256(response.content).hexdigest()


def check_live(*, defer_unavailable=False, replacement=None):
    """Recheck public quotes without authorizing spending or changing any pin."""
    raw = CONFIG.read_bytes()
    actors = json.loads(raw)["actors"]
    if len(actors) != 9 or len({a["id"] for a in actors}) != len(actors):
        raise ValueError("Expected nine distinct extension actors")
    if replacement:
        actors = [replacement if a["id"] == replacement["id"] else a for a in actors]
    observations = []
    with httpx.Client(timeout=20, trust_env=False, follow_redirects=False) as client:
        models, catalogue_digest = _fetch(client, BASE)
        by_id = {m["id"]: m for m in models}
        for actor in actors:
            key = actor["id"]
            url = f"{BASE}/{key}/endpoints"
            if actor["source_url"] != url or key not in by_id:
                raise ValueError(f"Unexpected model or endpoint URL for {key}")
            data, digest = _fetch(client, url)
            row = verify_route(
                actor, by_id[key], data, defer_unavailable=defer_unavailable
            )
            observations.append(dict(row, sha256=digest))
    return {
        "checked_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "pins_sha256": hashlib.sha256(raw).hexdigest(),
        "catalogue_sha256": catalogue_digest,
        "public_metadata_match": True,
        "live_qualified": False,
        "actors": observations,
    }


if __name__ == "__main__":
    print(json.dumps(check_live(), indent=2))
