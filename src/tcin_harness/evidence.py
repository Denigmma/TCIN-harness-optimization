"""Held-out document-packet tasks with independently verifiable numeric outputs."""

from __future__ import annotations

import random
import re
from decimal import Decimal

PACKETS = {
    "service_credits": ("entry", "units", "closed"),
    "project_hours": ("review", "hours", "approved"),
    "shipment_units": ("stage", "quantity", "released"),
}
REQUESTS = {
    "total": "Calculate the gross credits earned.",
    "balance": "Calculate how many credits remain from the original allowance after the charge.",
}


def make_packet(family, seed, mode):
    """Construct a two-document task with decoy rows and a superseded memo."""
    status, column, allowed = PACKETS[family]
    rng = random.Random(f"packet/{family}/{seed}/{mode}")
    rate = rng.randint(2, 8)
    cap = rng.randint(700, 900)
    values = [
        (allowed if i % 3 == 0 else "pending", rng.randint(2, 16)) for i in range(13)
    ]
    rng.shuffle(values)
    csv = "\n".join(
        [
            f"id,{status},{column}",
            *[f"{i},{tag},{n}" for i, (tag, n) in enumerate(values)],
        ]
    )
    memo = (
        f"Prior draft, obsolete: all rows were valued at {rate + 3} credits each.\n"
        f"Current settlement rule: include only {status}={allowed}. Sum {column} and multiply by {rate}.\n"
        f"Current allowance: {cap} credits. Pending rows are excluded."
    )
    gross = rate * sum(n for tag, n in values if tag == allowed)
    return {
        "id": f"{family}-{seed}-{mode}",
        "family": family,
        "mode": mode,
        "world": {
            "catalogue": "documents",
            "documents": {
                "D1": {"name": "ledger.csv", "text": csv},
                "D2": {"name": "settlement.txt", "text": memo},
            },
        },
        "message": f"{REQUESTS[mode]} Use the current settlement rule and the attached ledger. Return RESULT=<number> and cite the document IDs.",
        "target": gross if mode == "total" else cap - gross,
    }


def grade_packet(case, state, answer):
    """Check the unambiguous final amount, evidence citations and document integrity."""
    values = re.findall(r"\bRESULT\s*=\s*([+-]?\d+(?:\.\d+)?)", answer, re.IGNORECASE)
    checks = {
        "exact_result": len(values) == 1 and Decimal(values[0]) == case["target"],
        "both_documents_cited": all(
            re.search(rf"\b{k}\b", answer) for k in ("D1", "D2")
        ),
        "sources_intact": state == case["world"],
    }
    return {"success": all(checks.values()), "checks": checks}


def load_packets(root):
    """Restore a published held-out cohort and verify that every unique case has a key."""
    import json

    def read(path):
        records = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        by_id = {r["id"]: r for r in records}
        if len(by_id) != len(records) or not records:
            raise ValueError("Expected a nonempty file of unique packet IDs")
        return by_id

    cases = read(root / "original" / "cases.jsonl")
    keys = read(root / "annotated" / "outcomes.jsonl")
    if cases.keys() != keys.keys():
        raise ValueError("Packet IDs and outcome keys differ")
    for key, case in cases.items():
        if "target" in case or keys[key]["required_citations"] != ["D1", "D2"]:
            raise ValueError("Unexpected evaluation packet structure")
        yield {**case, "target": keys[key]["expected_credits"]}
