"""Verify that two trained predictors handled both frozen synthetic smoke states."""

import json
import re
from collections import Counter

from tcin_harness.remote_advisor import TIERS, canonical, request, verify_weights


def smoke_report(queue, registration, logs):
    """Verify local predictions against a complete, pinned private Kaggle session."""
    meta = registration["receipt"]
    verify_weights(meta["sha256"])
    owner = registration["session"]
    if (
        registration["phase"] != "complete"
        or meta.get("session") != owner
        or meta.get("mode") != "warm"
        or meta.get("completed") != 4
    ):
        raise ValueError(
            "Expected four completions in the finished private smoke session"
        )
    waves = list(map(int, re.findall(r"Scored (\d+) private requests", logs)))
    if waves != [2, 2]:
        raise ValueError(
            "The pinned Kaggle log did not attest two consecutive two-state waves"
        )
    rows = []
    counts = Counter()
    probe_states = {}
    with queue.connect() as db:
        jobs = db.execute("SELECT payload,result FROM jobs WHERE owner=?", (owner,))
        for encoded, completed in jobs:
            job = json.loads(encoded)
            if request(job["tier"], job["record"]) != job or not completed:
                raise ValueError("Missing or invalid durable smoke record")
            answer = json.loads(completed)
            value = answer["value"]
            names = {s["name"] for s in job["record"]["tools"]} | {"NO_TOOL"}
            if (
                answer["id"] != job["id"]
                or value["tool"] not in names
                or set(value["tools"][value["strategy"]]) != names
                or len(value["aspects"]) != 4
                or len(value["strategies"]) != 4
                or value["intervene"] != bool(value["feedback"])
                or not answer["gpu_seconds"] > 0
                or not answer["gpu"]
            ):
                raise ValueError("Incomplete checkpoint prediction")
            counts[job["tier"]] += 1
            probe_states.setdefault(canonical(job["record"]), set()).add(job["tier"])
            rows.append(
                {
                    "id": job["id"],
                    "tier": job["tier"],
                    "gpu": answer["gpu"],
                    "predictor_seconds": answer["gpu_seconds"],
                    "strategy": value["strategy"],
                    "tool": value["tool"],
                    "intervene": value["intervene"],
                }
            )
    if (
        counts != {t: 2 for t in TIERS}
        or len(probe_states) != 2
        or any(tiers != set(TIERS) for tiers in probe_states.values())
    ):
        raise ValueError(
            "Each predictor must answer the exact same pair of probe states"
        )
    return {
        "version": registration["version"],
        "mode": "private warm notebook",
        "wave_sizes": waves,
        "distinct_states": len(probe_states),
        "predictions": sorted(rows, key=lambda x: x["id"]),
        "worker_wall_seconds": meta["wall_seconds"],
        "scope": "Native-predictor transport and reuse across waves on synthetic states.",
    }
