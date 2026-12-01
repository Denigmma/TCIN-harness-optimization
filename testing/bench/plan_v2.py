"""Plan and run a matched multi-arm study using one reusable silent control per case."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from tcin_harness.actors import catalog, supports_actor
from testing.bench import journal

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/study-v2.json"
CHECKPOINTS = ROOT / "testing/bench/results/trained-summary.json"
PROFILES = ("recommended", "full-four", "all-nine")


def sha(path):
    """Fingerprint a released file without interpreting its contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_index():
    """Return unique trained artifact identities, preserving the historical full run."""
    output = {}
    for rec in journal.read_json(CHECKPOINTS):
        alias = rec["encoder"]
        if rec["variant"] != "full":
            alias += "/" + rec["variant"]
        if alias in output:
            raise ValueError(f"Duplicate checkpoint identity: {alias}")
        output[alias] = rec["checkpoint"]
    return output


def blocks(cases, salt):
    """Pair ranks across families after a deterministic, outcome-independent shuffle."""
    grouped = defaultdict(list)
    for row in cases:
        grouped[row["family"]].append(row["id"])
    if (
        len({r["id"] for r in cases}) != len(cases)
        or len({len(v) for v in grouped.values()}) != 1
    ):
        raise ValueError("The study expects a balanced manifest with unique case IDs")
    ranked = [
        sorted(
            grouped[f], key=lambda s: hashlib.sha256(f"{salt}|{s}".encode()).digest()
        )
        for f in sorted(grouped)
    ]
    return [list(values) for values in zip(*ranked, strict=True)]


def resources(job, rates, settings, turns_per_case, count=None):
    """Compute uncached actor traffic; TCIN executes on the inference host."""
    cases = len(job["case_ids"]) if count is None else count
    calls = cases * turns_per_case * settings["calls_per_turn"]
    extra = settings["feedback_input_increment"] if job["condition"] != "silence" else 0
    if job["harness"] == "claude-agent-sdk":
        extra += settings["claude_extra_input_per_call"]
    input_count = calls * (settings["input_tokens_per_call"] + extra)
    output_count = calls * settings["output_tokens_per_call"]
    return {
        "requests": calls,
        "input_tokens": input_count,
        "output_tokens": output_count,
        "usd": (
            input_count * rates["input_usd_per_million"]
            + output_count * rates["output_usd_per_million"]
        )
        / 1_000_000,
    }


def cost_summary(jobs, entries, cfg, turns, *, redundant_controls=False):
    """Include explicit matched re-pairing as a separate pricing alternative."""
    totals = {}
    for level, setting in cfg["assumptions"].items():
        sums = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}
        for job in jobs:
            conditions = [job["condition"]]
            if redundant_controls:
                conditions = (
                    []
                    if job["condition"] == "silence"
                    else [job["condition"], "silence"]
                )
            for condition in conditions:
                traffic = resources(
                    {**job, "condition": condition},
                    entries[job["actor"]],
                    setting,
                    turns,
                )
                for field, value in traffic.items():
                    sums[field] += value
        sums["usd"] = round(sums["usd"], 4)
        totals[level] = sums
    return totals


def build(profile):
    """Resolve the actual case IDs, compatible model pairs and trained checkpoints."""
    cfg = journal.read_json(CONFIG)
    registry = catalog()
    entries = {
        row["id"]: row for row in registry["actors"] if row["id"] != "offline-scripted"
    }
    harnesses = [row["id"] for row in registry["harnesses"]]
    checkpoints = checkpoint_index()
    source = ROOT / cfg["benchmark"]
    manifest = journal.read_json(source.parents[1] / "manifest.json")
    for name in (source, ROOT / cfg["outcomes"]):
        if (
            sha(name)
            != manifest["sha256"][name.relative_to(source.parents[1]).as_posix()]
        ):
            raise ValueError(f"Unregistered benchmark payload: {name}")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    turns_set = {len(row["messages"]) for row in rows}
    if not rows or len(turns_set) != 1:
        raise ValueError("Expected fixed-turn, nonempty benchmark cases")
    turns = turns_set.pop()
    case_blocks = blocks(rows, cfg["case_subset_salt"])
    axes = (
        cfg["designs"]
        if profile == "recommended"
        else [
            {
                "name": profile,
                "actors": list(entries),
                "harnesses": harnesses,
                "conditions": cfg["full_models"]
                if profile == "full-four"
                else list(checkpoints),
                "per_family": len(case_blocks),
            }
        ]
    )
    requested = defaultdict(set)
    excluded = set()
    for axis in axes:
        if (
            not (0 < axis["per_family"] <= len(case_blocks))
            or set(axis["conditions"]) - checkpoints.keys()
        ):
            raise ValueError(f"Invalid condition or cohort for {axis['name']}")
        for actor in axis["actors"]:
            for harness in axis["harnesses"]:
                if actor not in entries or harness not in harnesses:
                    raise ValueError(f"Unknown actor or harness in {axis['name']}")
                if not supports_actor(harness, actor, registry):
                    excluded.add((actor, harness))
                    continue
                for index in range(axis["per_family"]):
                    requested[index, actor, harness].update(
                        ["silence", *axis["conditions"]]
                    )
    jobs = []
    for (index, actor, harness), conditions in sorted(requested.items()):
        # Rotate intervention order across blocks. Every control keeps its own actor and framework.
        order = sorted(conditions)
        offset = (
            index
            + int(hashlib.sha256(f"{actor}|{harness}".encode()).hexdigest()[:8], 16)
        ) % len(order)
        for condition in order[offset:] + order[:offset]:
            job = {
                "block": index + 1,
                "actor": actor,
                "harness": harness,
                "condition": condition,
                "case_ids": case_blocks[index],
            }
            jobs.append(job)
    baseline = sum(len(j["case_ids"]) for j in jobs if j["condition"] == "silence")
    comparisons = sum(len(j["case_ids"]) for j in jobs if j["condition"] != "silence")
    n = baseline + comparisons
    if not comparisons:
        raise ValueError("No compatible study cells")
    aliases = sorted({j["condition"] for j in jobs if j["condition"] != "silence"})
    checkpoint_ids = {
        k: {
            field: checkpoints[k][field]
            for field in ("directory", "base_id", "base_revision", "files")
        }
        for k in aliases
    }
    summary = {
        "profile": profile,
        "price_date": registry["checked"],
        "cases_in_benchmark": len(rows),
        "turns_per_case": turns,
        "actor_harness_pairs": len({(j["harness"], j["actor"]) for j in jobs}),
        "actor_harness_conditions": len(
            {(j["harness"], j["actor"], j["condition"]) for j in jobs}
        ),
        "silence_episodes": baseline,
        "advised_episodes": comparisons,
        "matched_comparisons": comparisons,
        "episodes": n,
        "user_turns": n * turns,
        "max_actor_decisions": n * turns * cfg["turn_call_limit"],
        "scenarios": cost_summary(jobs, entries, cfg, turns),
        "separate_control_per_checkpoint": cost_summary(
            jobs, entries, cfg, turns, redundant_controls=True
        ),
    }
    first_block = [job for job in jobs if job["block"] == 1]
    summary["first_block"] = {
        "episodes": sum(len(job["case_ids"]) for job in first_block),
        **cost_summary(first_block, entries, cfg, turns)["central"],
    }
    summary["by_actor"] = {
        actor: cost_summary(
            [j for j in jobs if j["actor"] == actor], entries, cfg, turns
        )["central"]
        for actor in sorted({j["actor"] for j in jobs})
    }
    return {
        "summary": summary,
        "seed": cfg["repetition_seed"],
        "config_sha256": sha(CONFIG),
        "cases_sha256": sha(source),
        "outcomes_sha256": sha(ROOT / cfg["outcomes"]),
        "registry_sha256": journal.digest(registry),
        "prices_sha256": sha(ROOT / cfg["registry_snapshot"]),
        "excluded_actor_harness_pairs": sorted([list(x) for x in excluded]),
        "checkpoints": checkpoint_ids,
        "jobs": jobs,
    }


def job_seal(folder, ids, child_protocol):
    """Only acknowledge a completed batch after checking all durable per-case receipts."""
    from testing.bench.run_v2 import FINAL

    header = journal.read_json(folder / "arm.json")
    if (
        journal.digest(header["protocol_sha256"]) != child_protocol
        or folder.name
        != header["identity"]["condition"]
        + "-"
        + journal.digest(header["identity"])[:24]
    ):
        raise ValueError("Child study header or runtime differs")
    receipts = {}
    counts = defaultdict(int)
    for ident in ids:
        path = folder / "receipts" / (ident + ".json")
        if not path.is_file():
            raise ValueError(f"Missing durable child receipt: {ident}")
        row = journal.read_json(path)
        if row.get("id") != ident or row.get("status") not in FINAL:
            raise ValueError(f"Incomplete or mismatched child receipt: {ident}")
        receipts[ident] = sha(path)
        counts[row["status"]] += 1
    summary = folder / ("summary-" + journal.digest(ids)[:12] + ".json")
    result = journal.read_json(summary)
    if (
        result.get("case_ids") != ids
        or result.get("arm_id") != folder.name
        or dict(counts) != result["status_counts"]
    ):
        raise ValueError("Child summary does not match signed case receipts")
    return {
        "arm": folder.name,
        "receipts_sha256": receipts,
        "observed_statuses": dict(counts),
    }


def execute(plan, output, resume, stop_after_block=None):
    """Check all weights and protocol inputs before dispatching versioned study blocks."""
    from tcin_harness.settings import configure
    from testing.bench.run_v2 import protocol_fingerprint, verify_live_base
    from testing.bench.study_outcomes import arm_folder, summarize_study

    configure(("OPENROUTER_API_KEY", "TCIN_ENABLE_LIVE"))
    if os.getenv("TCIN_ENABLE_LIVE") != "1" or not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError(
            "The live study needs an enabled environment and OpenRouter key"
        )
    for d in plan["checkpoints"].values():
        path = ROOT / d["directory"]
        expected = {name: spec["sha256"] for name, spec in d["files"].items()}
        if journal.checkpoint_hashes(path) != expected:
            raise ValueError(
                f"Complete checkpoint directory differs from the release inventory: {path}"
            )
        base = journal.read_json(path / "model.json")["encoder"]
        if (base["model_id"], base["revision"]) != (d["base_id"], d["base_revision"]):
            raise ValueError(
                f"Planned base model does not match the checkpoint: {path}"
            )
        verify_live_base(path)
    if journal.digest(catalog()) != plan["registry_sha256"]:
        raise ValueError("The effective actor registry changed after planning")
    child_protocol = journal.digest(protocol_fingerprint())
    protocol = {
        "child_protocol_sha256": child_protocol,
        **journal.protocol_hashes(),
        "testing/bench/study_outcomes.py": sha(
            ROOT / "testing/bench/study_outcomes.py"
        ),
        **{
            str(f.relative_to(ROOT)): sha(f)
            for f in (ROOT / "testing/bench").glob("*v2*.py")
        },
    }
    with journal.run_lock(output):
        journal.verify_run(
            output, "study.json", {"plan": plan, "protocol": protocol}, resume
        )
        for job in plan["jobs"]:
            if stop_after_block and job["block"] > stop_after_block:
                break
            folder = arm_folder(plan, output, job)
            command = [
                sys.executable,
                "-m",
                "testing.bench.run_v2",
                "--live",
                "--stop-on-uncertain",
                "--actor",
                job["actor"],
                "--harness",
                job["harness"],
                "--seed",
                str(plan["seed"]),
                "--output",
                str(output / "arms"),
                "--expected-arm-id",
                folder.name,
                "--expected-protocol",
                child_protocol,
                "--case-id",
                *job["case_ids"],
            ]
            alias = job["condition"]
            if alias == "silence":
                command.extend(["--condition", "silence"])
            else:
                command.extend(
                    [
                        "--condition",
                        "checkpoint",
                        "--checkpoint",
                        str(ROOT / plan["checkpoints"][alias]["directory"]),
                    ]
                )
            if folder.is_dir():
                command.append("--resume")
            signal_file = folder / (
                "checked-" + journal.digest(job["case_ids"])[:12] + ".json"
            )
            if resume and signal_file.is_file():
                if journal.read_json(signal_file) != job_seal(
                    folder, job["case_ids"], child_protocol
                ):
                    raise ValueError(
                        "A sealed study receipt changed. Inspect the existing study directory."
                    )
                continue
            try:
                subprocess.run(command, cwd=ROOT, check=True)
            except BaseException:
                # A child error or interrupt may follow acknowledged provider calls.
                journal.save(output / "outcomes.json", summarize_study(plan, output))
                raise
            summary = journal.read_json(
                folder / ("summary-" + journal.digest(job["case_ids"])[:12] + ".json")
            )
            if not summary["missing"]:
                journal.save(
                    signal_file, job_seal(folder, job["case_ids"], child_protocol)
                )
            if summary["new_uncertain_cases"] or summary["missing"]:
                journal.save(output / "outcomes.json", summarize_study(plan, output))
                raise RuntimeError(
                    "New infrastructure failure or uncertain billing; unsent cases are paused. Inspect outcomes.json before resuming."
                )
        journal.save(output / "outcomes.json", summarize_study(plan, output))


def main():
    """Print an offline estimate unless the operator explicitly selects live execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="recommended")
    parser.add_argument("--plan-file", type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stop-after-block",
        type=int,
        help="Stop after a complete balanced block and retain the original study identity for resume",
    )
    args = parser.parse_args()
    if args.stop_after_block is not None and (
        not args.execute or args.stop_after_block < 1
    ):
        parser.error("--stop-after-block requires --execute and a positive block index")
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    if args.execute and not args.output:
        parser.error("Choose a study directory with --output")
    plan = build(args.profile)
    if args.plan_file:
        args.plan_file.parent.mkdir(parents=True, exist_ok=True)
        args.plan_file.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan["summary"], indent=2), flush=True)
    if args.execute:
        execute(plan, args.output.resolve(), args.resume, args.stop_after_block)


if __name__ == "__main__":
    main()
