"""Estimate Kaggle capacity from recorded ordinary forwards and terminal episode receipts."""

import argparse
import json
import math
import sqlite3
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.remote_advisor import atomic
from scripts.remote_advisor_kaggle import ROOT
from scripts.remote_advisor_verify import runtime_metrics
from tcin_harness.remote_advisor import TIERS, AdvisorQueue


def estimate(study, batch_size):
    queue = AdvisorQueue(study / "advisor")
    cfg = json.loads((ROOT / "configs/variant-a.json").read_bytes())
    episodes_per_tier = (
        len(cfg["actors"]) * len(cfg["harnesses"]) * 10 * len(cfg["block_order"])
    )
    observed = {
        r["tier"]: r
        for r in runtime_metrics(queue)["distinct_gpu_calls"]
        if r["scope"] == "ordinary"
    }
    by_tier = {}
    with sqlite3.connect(
        (study / "outcomes.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        for tier in TIERS:
            episodes, calls = db.execute(
                """SELECT count(*),sum(advisor_calls) FROM episodes
                WHERE condition=? AND status IN ('completed','actor_failure')""",
                (tier,),
            ).fetchone()
            timing = observed[tier]["predictor_seconds"]
            if not episodes or not timing["n"]:
                raise ValueError(f"No recorded throughput sample for {tier}")
            demand = episodes_per_tier * calls / episodes
            average = timing["sum"] / timing["n"]
            by_tier[tier] = {
                "terminal_episodes": episodes,
                "observed_calls_in_terminal_episodes": calls,
                "unique_timed_states": timing["n"],
                "mean_predictor_seconds": average,
                "planned_episodes": episodes_per_tier,
                "projected_calls": demand,
                "projected_predictor_hours": demand * average / 3600,
            }
    startup = []
    for path in (queue.home / "sessions").glob("*/verified-smoke.json"):
        proof = json.loads(path.read_bytes())
        meta = json.loads((path.parent / "controller.json").read_bytes())
        if proof.get("verified_at") and meta.get("first_running_at"):
            startup.append(
                {
                    "version": proof["version"],
                    "running_to_proof_seconds": proof["verified_at"]
                    - meta["first_running_at"],
                }
            )
    if not startup:
        raise ValueError("No measured cold prewarm")
    setup = sum(r["running_to_proof_seconds"] for r in startup) / len(startup)
    demand = sum(r["projected_calls"] for r in by_tier.values())
    gpu = sum(r["projected_predictor_hours"] for r in by_tier.values())
    n = math.ceil(demand / batch_size)
    opening = n * setup / 3600
    return {
        "observed_at": time.time(),
        "batch_size": batch_size,
        "cold_measurements": startup,
        "per_tier": by_tier,
        "estimated_unique_calls_assuming_no_cache": demand,
        "idealized_equal_size_sessions": n,
        "predictor_hours": gpu,
        "startup_hours": opening,
        "combined_hours_before_network_tails_and_provider_variation": gpu + opening,
        "limits": "Early selected terminal cases, including actor failures. Cold setup sample is small. Tails, partial waves, networking, variance and this week's elapsed warm hours are separate.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/variant-a-v1"))
    parser.add_argument("--batch-size", type=int, default=160)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Provide a positive number of states")
    report = estimate(args.study, args.batch_size)
    atomic(args.study / "advisor" / "wave-capacity-estimate.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
