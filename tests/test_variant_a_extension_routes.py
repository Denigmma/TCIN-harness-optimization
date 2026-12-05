"""Offline checks for exact provider pins and cost envelopes."""

import json

import pytest

from scripts.check_variant_a_extension_routes import CONFIG, verify_route


def _source(actor):
    """Reconstruct only the public fields required to validate a quote."""
    endpoint = dict(
        actor,
        tag=actor["route"],
        model_id=actor["id"],
        name=f"{actor['provider_name']} | {actor['canonical_slug']}",
    )
    return dict(actor, architecture={"input_modalities": ["text"]}), {
        "id": actor["id"],
        "endpoints": [endpoint],
    }


ACTORS = json.loads(CONFIG.read_bytes())["actors"]


@pytest.mark.parametrize("actor", ACTORS, ids=lambda row: row["id"])
def test_reviewed_routes(actor):
    model, data = _source(actor)
    assert verify_route(actor, model, data)["route"] == actor["route"]


@pytest.mark.parametrize(
    "change",
    [
        {"status": -2},
        {"service_tier": None},
        {"supported_parameters": ["max_tokens"]},
        {"supports_tool_choice": {"auto": False}},
        {"max_completion_tokens": 1000},
        {"pricing": {"prompt": "0.001", "completion": "0"}},
    ],
)
def test_scout_requires_exact_flex_route(change):
    scout = next(a for a in ACTORS if a["id"] == "meta-llama/llama-4-scout")
    model, data = _source(scout)
    data["endpoints"][0].update(change)
    with pytest.raises(ValueError):
        verify_route(scout, model, data)


def test_haiku_reservation_includes_long_context_cache_writes():
    actor = next(a for a in ACTORS if a["provider_name"] == "Anthropic")
    model, data = _source(actor)
    with pytest.raises(ValueError, match="max_input"):
        verify_route(dict(actor, max_input_usd_per_million=0.5), model, data)
