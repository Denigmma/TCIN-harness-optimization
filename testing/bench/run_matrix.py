"""Plan a reproducible live actor matrix and execute it only by explicit opt-in."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from tcin_harness import catalog
from tcin_harness.actors import supports_actor
from tcin_harness.context import DEFAULT_MODE
from tcin_harness.context import MODES as CONTEXT_MODES
from tcin_harness.evidence import PACKETS, REQUESTS
from tcin_harness.policies import INTERVENTIONS, LEARNED
from tcin_harness.world import CATALOGUES, MODES, SPLITS

if __package__:
    from . import journal
else:
    import journal

ROOT = Path(__file__).resolve().parents[2]


def select(values, pool, label):
    """Check explicit plan axes before any subprocess or provider request."""
    if not values or len(set(values)) != len(values) or set(values) - set(pool):
        raise ValueError(f"Invalid or duplicate {label}: {values}")
    return values


def estimate(entry, assumptions, calls):
    """Calculate indicative spend from the checked-in rate snapshot."""
    tokens = (
        assumptions["input_tokens_per_call"] * entry["input_usd_per_million"]
        + assumptions["output_tokens_per_call"] * entry["output_usd_per_million"]
    )
    return calls * tokens / 1e6


def build_plan(args, config, registry):
    """Resolve validated Cartesian products, costs and hard request ceilings."""
    entries = {a["id"]: a for a in registry["actors"] if a["id"] != "offline-scripted"}
    actors = select(args.actors or config["actors"], entries, "actors")
    harnesses = select(
        args.harnesses or config["harnesses"],
        [h["id"] for h in registry["harnesses"]],
        "harnesses",
    )
    suites = select(
        args.suites or config["suites"],
        ["documents", *(f"service-{s}" for s in CATALOGUES)],
        "suites",
    )
    context_mode = getattr(args, "context_mode", None) or config.get(
        "context_mode", DEFAULT_MODE
    )
    if context_mode not in CONTEXT_MODES:
        raise ValueError("Unknown context mode")
    intervention = args.intervention or config["intervention"]
    if intervention not in INTERVENTIONS or intervention == "fixture":
        raise ValueError("A live matrix requires a study intervention")
    if args.critic_actor and args.critic_actor not in entries:
        raise ValueError("Unknown critic model")
    if (intervention == "llm-critic") != bool(args.critic_actor):
        raise ValueError("--critic-actor is required exclusively for llm-critic")
    if intervention not in LEARNED and args.checkpoints:
        raise ValueError("This intervention does not load checkpoints")
    checkpoints = (
        list(map(str, args.checkpoints or [Path("outputs/selected-checkpoint")]))
        if intervention in LEARNED
        else [None]
    )
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("Duplicate checkpoints")
    seeds = config["seeds"] if args.seeds is None else args.seeds
    if seeds < 1:
        raise ValueError("At least one seed is required")
    assumptions = config["budget_assumptions_per_episode"]
    if any(
        assumptions[key] <= 0
        for key in (
            "actor_calls",
            "critic_calls_if_used",
            "input_tokens_per_call",
            "output_tokens_per_call",
        )
    ):
        raise ValueError("Budget planning assumptions must be positive")
    service_tasks = sum(split == "test" for split in SPLITS.values()) * len(MODES)
    jobs = []
    excluded = []
    for actor in actors:
        for harness in harnesses:
            if not supports_actor(harness, actor, registry):
                excluded.append({"actor": actor, "harness": harness})
                continue
            for suite in suites:
                for checkpoint in checkpoints:
                    pairs = seeds * (
                        len(PACKETS) * len(REQUESTS)
                        if suite == "documents"
                        else service_tasks
                    )
                    actor_cost = estimate(
                        entries[actor],
                        assumptions,
                        assumptions["actor_calls"] * 2 * pairs,
                    )
                    critic_cost = (
                        estimate(
                            entries[args.critic_actor],
                            assumptions,
                            assumptions["critic_calls_if_used"] * pairs,
                        )
                        if args.critic_actor
                        else 0
                    )
                    job = {
                        "actor": actor,
                        "harness": harness,
                        "suite": suite,
                        "checkpoint": checkpoint,
                        "intervention": intervention,
                        "context_mode": context_mode,
                        "critic_actor": args.critic_actor,
                        "packet_root": str(args.packet_root)
                        if suite == "documents" and args.packet_root
                        else None,
                        "seeds": seeds,
                        "pairs": pairs,
                        "max_actor_calls": 24 * pairs,
                        "max_critic_calls": 24 * pairs if args.critic_actor else 0,
                        "estimated_usd": round(actor_cost + critic_cost, 6),
                    }
                    digest = hashlib.sha256(
                        json.dumps(job, sort_keys=True).encode()
                    ).hexdigest()[:10]
                    job["directory"] = f"{len(jobs) + 1:03d}-{harness}-{suite}-{digest}"
                    jobs.append(job)
    if not jobs:
        raise ValueError("No compatible harness and actor combinations were selected")
    return {
        "catalogue_date": registry["checked"],
        "excluded_combinations": excluded,
        "estimate_assumptions": assumptions,
        "jobs": jobs,
        "cells": len(jobs),
        "pairs": sum(j["pairs"] for j in jobs),
        "estimated_usd": round(sum(j["estimated_usd"] for j in jobs), 6),
        "max_actor_calls": sum(j["max_actor_calls"] for j in jobs),
        "max_critic_calls": sum(j["max_critic_calls"] for j in jobs),
    }


def execute(plan, output, resume=False):
    """Persist exact inputs and continue acknowledged cells without duplicate requests."""
    if os.getenv("TCIN_ENABLE_LIVE") != "1" or not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("Execution requires TCIN_ENABLE_LIVE=1 and OPENROUTER_API_KEY")
    fingerprints = {}
    for job in plan["jobs"]:
        if job["checkpoint"] and not (Path(job["checkpoint"]) / "model.json").is_file():
            raise ValueError(f"Missing trained checkpoint: {job['checkpoint']}")
        if job["checkpoint"] and job["checkpoint"] not in fingerprints:
            fingerprints[job["checkpoint"]] = journal.checkpoint_hashes(
                Path(job["checkpoint"])
            )
        if job["intervention"] == "support-ranker":
            from tcin_model.support_ranker import verify_support_checkpoint

            verify_support_checkpoint(job["checkpoint"])
        if job["intervention"] == "catalogue-retrieval":
            config_path = ROOT / "configs/catalogue-retrieval.json"
            config = journal.read_json(config_path)
            spec = journal.read_json(Path(job["checkpoint"]) / "model.json")["encoder"]
            if any(
                spec[key] != config[key]
                for key in ("model_id", "revision", "context_tokens", "tool_tokens")
            ):
                raise ValueError(
                    "The catalogue-retrieval arm requires the calibrated Harrier 270M configuration"
                )
            fingerprints["catalogue-retrieval.json"] = hashlib.sha256(
                config_path.read_bytes()
            ).hexdigest()
        if job["packet_root"]:
            root = Path(job["packet_root"])
            if not all(
                (root / name).is_file()
                for name in ("original/cases.jsonl", "annotated/outcomes.jsonl")
            ):
                raise ValueError(f"Missing frozen packet files: {root}")
            for name in ("original/cases.jsonl", "annotated/outcomes.jsonl"):
                path = root / name
                fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    identity = {
        **plan,
        "inputs_sha256": fingerprints,
        "protocol_sha256": journal.digest(journal.protocol_hashes()),
        "actor_registry_sha256": journal.digest(catalog()),
    }
    with journal.run_lock(output):
        journal.verify_run(output, "matrix.json", identity, resume)
        run_cells(plan, output, resume)


def run_cells(plan, output, resume):
    """Run unfinished configurations and retain any acknowledged failed outcomes."""
    summaries = []
    for job in plan["jobs"]:
        summary = output / job["directory"] / "summary.json"
        if resume and summary.exists():
            saved = journal.read_json(summary)
            if saved["attempted_pairs"] != job["pairs"]:
                raise ValueError(f"Unexpected saved cohort size for {job['directory']}")
            summaries.append(saved)
            continue
        suite = job["suite"]
        command = [
            sys.executable,
            str(Path(__file__).with_name("run_pairs.py")),
            "--actor",
            job["actor"],
            "--harness",
            job["harness"],
            "--seeds",
            str(job["seeds"]),
            "--intervention",
            job["intervention"],
            "--context-mode",
            job["context_mode"],
            "--output",
            str(output / job["directory"]),
            "--suite",
            "documents" if suite == "documents" else "service",
        ]
        if suite.startswith("service-"):
            command.extend(["--catalogue", suite.removeprefix("service-")])
        for flag, value in [
            ("--packet-root", job["packet_root"]),
            ("--checkpoint", job["checkpoint"]),
            ("--critic-actor", job["critic_actor"]),
        ]:
            if value:
                command.extend([flag, value])
        if resume:
            command.append("--resume")
        subprocess.run(command, check=True)
        summaries.append(journal.read_json(summary))
    result = {
        "cells": len(summaries),
        "completed_pairs": sum(s["completed_pairs"] for s in summaries),
        "failed_pairs": sum(s["failed_pairs"] for s in summaries),
        "observed_cost_all_arms_usd": sum(
            s["observed_cost_all_arms_usd"] for s in summaries
        ),
        "interrupted_pairs_unknown_billing": sum(
            s["interrupted_pairs_unknown_billing"] for s in summaries
        ),
    }
    journal.save(output / "matrix-summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    """Default to dry-run with no network, credentials or checkpoint loads."""
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Continue the saved live matrix"
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/evaluation-matrix.json"
    )
    parser.add_argument("--actors", nargs="+")
    parser.add_argument("--harnesses", nargs="+")
    parser.add_argument("--suites", nargs="+")
    parser.add_argument("--context-mode", choices=CONTEXT_MODES)
    parser.add_argument("--intervention", choices=INTERVENTIONS)
    parser.add_argument("--critic-actor")
    parser.add_argument("--checkpoints", nargs="+", type=Path)
    parser.add_argument("--packet-root", type=Path)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/live-matrix")
    parser.add_argument("--plan-file", type=Path)
    args = parser.parse_args()
    if args.resume and not args.execute:
        parser.error("--resume is paired with --execute")
    if args.execute:
        from tcin_harness.settings import configure

        configure(("OPENROUTER_API_KEY", "TCIN_ENABLE_LIVE"))
    try:
        plan = build_plan(args, json.loads(args.config.read_text()), catalog())
        if args.plan_file:
            args.plan_file.parent.mkdir(parents=True, exist_ok=True)
            with args.plan_file.open("x", encoding="utf-8") as out:
                json.dump(plan, out, indent=2)
        print(json.dumps({k: v for k, v in plan.items() if k != "jobs"}, indent=2))
        if args.execute:
            execute(plan, args.output, resume=args.resume)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
