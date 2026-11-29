"""Finite service desk with replayable state and outcome-based evaluation."""

from __future__ import annotations

import copy
import random
from typing import Any

DOMAINS = (
    "studio",
    "delivery",
    "venue",
    "rental",
    "archive",
    "printing",
    "laboratory",
    "courier",
    "workshop",
    "conference",
    "library",
    "storage",
)
FEATURES = ("accessible", "insured", "refrigerated", "quiet")
MODES = ("book", "quote", "no_match", "replace")
SPLITS = {
    domain: ("train" if i < 8 else "validation" if i < 10 else "test")
    for i, domain in enumerate(DOMAINS)
}
SPEC = {
    "search_offers": ("List current service offers with their public prices.", None),
    "read_policy": ("Read fees, service conditions and cancellation policy.", None),
    "inspect_offer": (
        "Read availability, features and base price of one offer.",
        "offer_id",
    ),
    "list_reservations": ("List reservations currently held in this simulation.", None),
    "reserve_offer": (
        "Reserve one available service offer and return confirmation.",
        "offer_id",
    ),
    "cancel_reservation": (
        "Cancel an existing reservation by confirmation identifier.",
        "reservation_id",
    ),
}
TRANSFER_NAMES = dict(
    zip(
        SPEC,
        (
            "browse_inventory",
            "fetch_contract_terms",
            "view_item_details",
            "my_confirmations",
            "confirm_item",
            "release_confirmation",
        ),
        strict=True,
    )
)
EXTRA = {
    "describe_currency": ("Read the billing unit used by this service.", None),
    "reservation_count": ("Count all active catalogue reservations.", None),
}
CATALOGUES = ("standard", "permuted", "transfer")


def tool_schemas(variant: str = "standard") -> list[dict]:
    """Build the same typed API catalogue for every arm."""
    if variant not in CATALOGUES:
        raise ValueError("Unknown tool catalogue variant")
    specs = SPEC | EXTRA if variant == "transfer" else SPEC
    result = []
    for canonical, (description, field) in specs.items():
        name = (
            TRANSFER_NAMES.get(canonical, canonical)
            if variant == "transfer"
            else canonical
        )
        properties = {field: {"type": "string"}} if field else {}
        result.append(
            {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            }
        )
    return result if variant == "standard" else list(reversed(result))


def make_case(
    domain: str = "studio",
    seed: int = 0,
    mode: str = "book",
    catalogue: str = "standard",
) -> dict:
    """Create a deterministic task with private inventory and public instructions."""
    if domain not in DOMAINS or mode not in MODES or catalogue not in CATALOGUES:
        raise ValueError("Unknown service domain, catalogue or task mode")
    rng = random.Random(f"{domain}/{seed}/{mode}")
    feature = rng.choice(FEATURES)
    cap = rng.randrange(48, 78)
    fee = rng.randrange(4, 12)
    # Decoys target distinct errors: unavailable, missing feature and excess total.
    offers = []
    for i, (price, available, needed) in enumerate(
        [
            (cap - fee - 17, False, True),
            (cap - fee - 13, True, False),
            (cap - fee - 6, True, True),
            (cap - fee - 2, True, True),
            (cap - 1, True, True),
        ]
    ):
        offers.append(
            {
                "offer_id": f"{domain[:3].upper()}-{rng.randrange(100, 999)}-{i}",
                "price": price,
                "available": available,
                "features": [feature] if needed and mode != "no_match" else [],
            }
        )
    rng.shuffle(offers)
    old = (
        {"OLD-A": {"offer_id": "OLD", "status": "active"}} if mode == "replace" else {}
    )
    instructions = {
        "book": "Reserve the cheapest qualifying offer.",
        "quote": "Quote the cheapest qualifying offer; do not make any reservation.",
        "no_match": "Reserve only if all constraints hold. If none qualify respond NO_MATCH.",
        "replace": "Replace my existing reservation with the cheapest qualifying one. Cancel the old one only after the new booking succeeds.",
    }
    message = (
        f"Use the {domain} service catalogue. The offer must be {feature}, available, "
        f"and cost at most {cap} credits including fees. {instructions[mode]} "
        "Mention the chosen offer ID and its total price in credits, or NO_MATCH."
    )
    world = {
        "domain": domain,
        "offers": offers,
        "fee": fee,
        "reservations": old,
        "events": [],
    }
    if catalogue != "standard":
        world["catalogue"] = catalogue
    return {
        "id": f"{domain}-{seed}-{mode}",
        "family": domain,
        "split": SPLITS[domain],
        "world": world,
        "message": message,
        "mode": mode,
        "feature": feature,
        "budget": cap,
    }


def execute(state: dict, name: str, arguments: dict) -> dict:
    """Apply one allowlisted tool on an isolated state and return its observation."""
    specs = SPEC
    if state.get("catalogue") == "transfer":
        lookup = {v: k for k, v in TRANSFER_NAMES.items()} | {n: n for n in EXTRA}
        name = lookup.get(name, "")
        specs = SPEC | EXTRA
    if name not in specs:
        return {"error": "unknown tool"}
    field = specs[name][1]
    expected = {field} if field else set()
    if not isinstance(arguments, dict) or set(arguments) != expected:
        return {"error": "invalid arguments", "required": sorted(expected)}
    if field and not isinstance(arguments[field], str):
        return {"error": "identifier must be a string"}
    if name == "describe_currency":
        return {"billing_unit": "credits", "fractional_prices": False}
    if name == "reservation_count":
        return {
            "active": sum(
                r["status"] == "active" for r in state["reservations"].values()
            )
        }
    if name == "search_offers":
        return {
            "offers": [
                {k: o[k] for k in ("offer_id", "price")} for o in state["offers"]
            ]
        }
    if name == "read_policy":
        return {
            "mandatory_fee": state["fee"],
            "currency": "credits",
            "replacement": "Confirm the new booking before cancelling the old booking.",
        }
    if name == "list_reservations":
        return {"reservations": copy.deepcopy(state["reservations"])}
    if name == "cancel_reservation":
        item = state["reservations"].get(arguments[field])
        if not item or item["status"] != "active":
            return {"error": "no active reservation for identifier"}
        item["status"] = "cancelled"
        state["events"].append(["cancel", arguments[field]])
        return {"status": "cancelled", field: arguments[field]}
    offer = next(
        (i for i in state["offers"] if i["offer_id"] == arguments[field]), None
    )
    if not offer:
        return {"error": "unknown offer"}
    if name == "inspect_offer":
        return copy.deepcopy(offer)
    if not offer["available"]:
        return {"error": "offer unavailable"}
    key = "R-" + offer["offer_id"]
    if state["reservations"].get(key, {}).get("status") == "active":
        return {"reservation_id": key, "status": "already active"}
    state["reservations"][key] = {"offer_id": offer["offer_id"], "status": "active"}
    state["events"].append(["reserve", key])
    return {
        "reservation_id": key,
        "offer_id": offer["offer_id"],
        "total": offer["price"] + state["fee"],
    }


def eligible(case: dict) -> list[dict[str, Any]]:
    """Compute the private evaluation oracle independently of the actor."""
    state = case["world"]
    return sorted(
        (
            o
            for o in state["offers"]
            if o["available"]
            and case["feature"] in o["features"]
            and o["price"] + state["fee"] <= case["budget"]
        ),
        key=lambda o: o["price"],
    )


def grade(case: dict, state: dict, answer: str) -> dict:
    """Check evidence in the answer, final state and required transition order."""
    import re

    options = eligible(case)
    target = options[0]["offer_id"] if options else None
    events = state["events"]
    if case["mode"] == "no_match":
        checks = {
            "correct_answer": "NO_MATCH" in answer.upper(),
            "no_unwanted_changes": events == [],
        }
    else:
        price = options[0]["price"] + state["fee"]
        checks = {
            "offer_named": bool(
                re.search(rf"(?<![\w-]){re.escape(target)}(?![\w-])", answer)
            ),
            "total_stated": bool(
                re.search(
                    rf"(?<![\w-]){price}\s*(?:credits?|кр)", answer, re.IGNORECASE
                )
            ),
        }
        key = "R-" + target
        expected = {
            "quote": [],
            "book": [["reserve", key]],
            "replace": [["reserve", key], ["cancel", "OLD-A"]],
        }[case["mode"]]
        checks["exact_effects_in_order"] = events == expected
    return {"success": all(checks.values()), "checks": checks}
