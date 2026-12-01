"""Paired service-benchmark runs with matched actor, tool budget and initial state."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from statistics import mean, median

from tcin_harness import catalog, run_turn
from tcin_harness.actors import supports_actor
from tcin_harness.context import DEFAULT_MODE
from tcin_harness.context import MODES as CONTEXT_MODES
from tcin_harness.evidence import (
    PACKETS,
    REQUESTS,
    grade_packet,
    load_packets,
    make_packet,
)
from tcin_harness.policies import INTERVENTIONS, LEARNED, build_policy
from tcin_harness.world import CATALOGUES, DOMAINS, MODES, SPLITS, grade, make_case

if __package__:
    from . import journal
else:
    import journal


def quantile(samples, fraction):
    """Select a nearest-rank sample percentile."""
    return sorted(samples)[max(0, math.ceil(fraction * len(samples)) - 1)]


def summarize(rows):
    """Aggregate matched pairs and bootstrap entire held-out domain clusters."""
    completed = [p for p in rows if "error" not in p]
    summary = {
        "attempted_pairs": len(rows),
        "completed_pairs": len(completed),
        "failed_pairs": len(rows) - len(completed),
        "interrupted_pairs_unknown_billing": sum(
            p.get("error", {}).get("class") == "InterruptedOutcomeUnknown" for p in rows
        ),
        "observed_cost_all_arms_usd": sum(
            arm["metrics"]["cost_usd"] for p in rows for arm in p["arms"].values()
        ),
        "failures_by_arm": {
            arm: sum(p.get("error", {}).get("arm") == arm for p in rows)
            for arm in ("control", "advised")
        },
    }
    if not completed:
        return summary
    differences = {}
    controls = [p["arms"]["control"] for p in completed]
    advised = [p["arms"]["advised"] for p in completed]
    for p, a, b in zip(completed, controls, advised):
        differences.setdefault(p["family"], []).append(
            int(b["grade"]["success"]) - int(a["grade"]["success"])
        )
    delta = mean(v for values in differences.values() for v in values)
    families = list(differences)
    ci = None
    if len(families) > 1:
        rng = random.Random(1209)
        boots = []
        for _ in range(1000):
            draw = rng.choices(families, k=len(families))
            boots.append(mean(v for k in draw for v in differences[k]))
        ci = [quantile(boots, 0.025), quantile(boots, 0.975)]
    n_failed = sum(not a["grade"]["success"] for a in controls)
    n_solved = len(controls) - n_failed
    wins = sum(
        not a["grade"]["success"] and b["grade"]["success"]
        for a, b in zip(controls, advised)
    )
    losses = sum(
        a["grade"]["success"] and not b["grade"]["success"]
        for a, b in zip(controls, advised)
    )
    summary.update(
        {
            "mean_paired_delta": delta,
            "domain_bootstrap_ci95": ci,
            "domain_clusters": len(families),
            "rescued": wins,
            "harmed": losses,
            "rescue_rate_among_baseline_failures": wins / n_failed
            if n_failed
            else None,
            "harm_rate_among_baseline_successes": losses / n_solved
            if n_solved
            else None,
        }
    )
    for label, arms in (("control", controls), ("advised", advised)):
        latency = [a["metrics"]["elapsed_seconds"] for a in arms]
        solved = sum(a["grade"]["success"] for a in arms)
        usd = sum(a["metrics"]["cost_usd"] for a in arms)
        opportunities = sum(a["metrics"]["advisor_calls"] for a in arms)
        messages = sum(a["metrics"]["feedback_messages"] for a in arms)
        summary[label] = {
            "success_rate": solved / len(arms),
            "cost_usd": usd,
            "cost_per_success_usd": usd / solved if solved else None,
            "episode_latency_p50_s": median(latency),
            "episode_latency_p95_s": quantile(latency, 0.95),
            "mean_tool_calls": mean(a["metrics"]["tool_calls"] for a in arms),
            "mean_input_tokens": mean(a["metrics"]["input_tokens"] for a in arms),
            "mean_output_tokens": mean(a["metrics"]["output_tokens"] for a in arms),
            "mean_advisor_calls": mean(a["metrics"]["advisor_calls"] for a in arms),
            "feedback_messages": messages,
            "fraction_of_advisor_calls_sent": messages / opportunities
            if opportunities
            else None,
            "mean_advisor_seconds": mean(a["metrics"]["advisor_seconds"] for a in arms),
            "budget_exhaustions": sum(a["status"] == "budget_exhausted" for a in arms),
            "actor_output_stops": sum(
                a["status"].startswith("actor_output_") for a in arms
            ),
            "reported_billing_calls": sum(
                a["metrics"]["billed_cost_calls"] for a in arms
            ),
            "actor_calls": sum(a["metrics"]["model_calls"] for a in arms),
            "external_critic_calls": sum(
                a["metrics"]["critic_model_calls"] for a in arms
            ),
        }
    return summary


def execute_pair(
    case, harness, actor, seed, advisor, context_mode=DEFAULT_MODE, receipt=None
):
    """Collect both independent trajectories with counterbalanced execution order."""
    pair = {
        "case": case["id"],
        "family": case["family"],
        "mode": case["mode"],
        "catalogue": case["world"].get("catalogue", "standard"),
        "seed": seed,
        "context_mode": context_mode,
        "arms": {},
    }
    arms = [("control", None), ("advised", advisor)]
    if int(hashlib.sha256(case["id"].encode()).hexdigest(), 16) % 2:
        arms.reverse()
    if receipt and receipt.exists():
        restored = journal.read_json(receipt)
        if any(restored.get(k) != v for k, v in pair.items() if k != "arms"):
            raise ValueError("A pair receipt belongs to a different case")
        pair = restored
        if active := pair.pop("active_arm", None):
            pair["error"] = {"arm": active, "class": "InterruptedOutcomeUnknown"}
            journal.save(receipt, pair)
        if "error" in pair:
            return pair
    for label, policy in arms:
        if label in pair["arms"]:
            continue
        if receipt:
            pair["active_arm"] = label
            journal.save(receipt, pair)
        try:
            result = run_turn(
                message=case["message"],
                history=[],
                state=case["world"],
                actor_id=actor,
                harness_id=harness,
                advisor=policy,
                seed=seed,
                capture_errors=True,
                context_mode=context_mode,
            )
            if result["status"] == "infrastructure_error":
                pair["arms"][label] = result
                pair["error"] = {"arm": label, "class": result["error_class"]}
            else:
                grader = (
                    grade_packet
                    if case["world"].get("catalogue") == "documents"
                    else grade
                )
                result["grade"] = grader(case, result["state"], result["answer"])
                if result["status"] != "completed":
                    result["grade"]["success"] = False
                pair["arms"][label] = result
        except Exception as exc:  # noqa: BLE001 -- isolate provider and framework failures per pair
            # Provider error details may echo private request bodies.
            pair["error"] = {"arm": label, "class": type(exc).__name__}
        if receipt:
            pair.pop("active_arm")
            journal.save(receipt, pair)
        if "error" in pair:
            break
    return pair


def cohort(args):
    """Enumerate matched starting states from disk or the seeded task generators."""
    seeds = range(10000, 10000 + args.seeds)
    if args.packet_root:
        cases = [c for c in load_packets(args.packet_root) if c["seed"] in seeds]
        expected = {
            (family, mode, seed)
            for family in PACKETS
            for mode in REQUESTS
            for seed in seeds
        }
        if {(c["family"], c["mode"], c["seed"]) for c in cases} != expected:
            raise ValueError(
                "Frozen cohort does not cover the requested families, modes and seeds"
            )
        yield from ((c["seed"], c) for c in cases)
        return
    if args.suite == "documents":
        for domain in PACKETS:
            for seed in seeds:
                for mode in REQUESTS:
                    yield seed, make_packet(domain, seed, mode)
        return
    for domain in DOMAINS:
        if SPLITS[domain] == args.split:
            for seed in seeds:
                for mode in MODES:
                    yield seed, make_case(domain, seed, mode, args.catalogue)


def main():
    """Run fixture-only offline checks by default, and require opt-in for the paid study."""
    from tcin_harness.settings import configure

    configure(("OPENROUTER_API_KEY", "TCIN_ENABLE_LIVE"))
    registry = catalog()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--actor",
        default="offline-scripted",
        choices=[a["id"] for a in registry["actors"]],
    )
    parser.add_argument(
        "--harness", default="native", choices=[h["id"] for h in registry["harnesses"]]
    )
    parser.add_argument("--context-mode", choices=CONTEXT_MODES, default=DEFAULT_MODE)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--catalogue", choices=CATALOGUES, default="standard")
    parser.add_argument("--suite", choices=["service", "documents"], default="service")
    parser.add_argument("--packet-root", type=Path)
    parser.add_argument("--intervention", choices=INTERVENTIONS)
    parser.add_argument(
        "--critic-actor",
        choices=[a["id"] for a in registry["actors"] if a["id"] != "offline-scripted"],
    )
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="Continue this exact saved cohort"
    )
    args = parser.parse_args()
    if not supports_actor(args.harness, args.actor, registry):
        parser.error("The selected harness does not support this actor in the study")
    if args.actor != "offline-scripted" and os.getenv("TCIN_ENABLE_LIVE") != "1":
        parser.error("Live runs require TCIN_ENABLE_LIVE=1")
    intervention = args.intervention or ("checkpoint" if args.checkpoint else "fixture")
    if args.actor != "offline-scripted" and intervention == "fixture":
        parser.error("Select a real study intervention or trained checkpoint")
    if intervention == "llm-critic" and (
        args.actor == "offline-scripted" or not args.critic_actor
    ):
        parser.error(
            "The billed critic comparison requires live actor and --critic-actor"
        )
    if intervention != "llm-critic" and args.critic_actor:
        parser.error("--critic-actor is used only with --intervention llm-critic")
    if intervention in LEARNED and not args.checkpoint:
        parser.error(f"{intervention} requires --checkpoint")
    if intervention not in LEARNED and args.checkpoint:
        parser.error("This intervention does not use --checkpoint")
    if args.seeds < 1:
        parser.error("At least one seed is required")
    if args.suite == "documents" and (
        args.catalogue != "standard" or args.split != "test"
    ):
        parser.error("The document suite has its own catalogue and is test-only")
    if args.packet_root and args.suite != "documents":
        parser.error("--packet-root requires --suite documents")
    cases = list(cohort(args))
    identity = {
        **{
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in {"output", "resume", "intervention"}
        },
        "intervention": intervention,
        "cohort_sha256": journal.digest(cases),
        "checkpoint_sha256": journal.checkpoint_hashes(args.checkpoint),
        "actor_registry_sha256": journal.digest(registry),
        "protocol_sha256": journal.digest(journal.protocol_hashes()),
    }
    if intervention == "catalogue-retrieval":
        policy_path = (
            Path(__file__).resolve().parents[2] / "configs/catalogue-retrieval.json"
        )
        identity["retrieval_config_sha256"] = hashlib.sha256(
            policy_path.read_bytes()
        ).hexdigest()
    with journal.run_lock(args.output):
        journal.verify_run(args.output, "cell.json", identity, args.resume)
        (args.output / "progress").mkdir(exist_ok=True)
        advisor = build_policy(intervention, args.checkpoint, args.critic_actor)
        rows = []
        for seed, case in cases:
            row = execute_pair(
                case,
                args.harness,
                args.actor,
                seed,
                advisor,
                args.context_mode,
                receipt=journal.pair_receipt(args.output, case, seed),
            )
            rows.append(row)
        journal.atomic_write(
            args.output / "pairs.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        )
        summary = {
            **identity,
            "catalogue": args.catalogue if args.suite == "service" else "documents",
            "measurement": "fixture transport only"
            if args.actor == "offline-scripted"
            else "paired live task evaluation",
            **summarize(rows),
        }
        journal.save(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if summary["failed_pairs"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
