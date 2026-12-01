"""Join Workbench v2 arms on case identity and retain observed cost from incomplete runs."""

from collections import defaultdict
from random import Random

from tcin_harness.context import DEFAULT_MODE
from testing.bench import journal
from testing.bench.run_v2 import arm_identity, location, paired, summarize


def arm_folder(plan, output, job):
    """Locate exactly the arm produced by the single-condition runner."""
    alias = job["condition"]
    hashes = (
        {}
        if alias == "silence"
        else {n: v["sha256"] for n, v in plan["checkpoints"][alias]["files"].items()}
    )
    manifest = {
        "benchmark": "workbench-v2",
        "sha256": {
            "original/cases.jsonl": plan["cases_sha256"],
            "annotated/outcomes.jsonl": plan["outcomes_sha256"],
        },
    }
    identity = arm_identity(
        job["actor"],
        job["harness"],
        "silence" if alias == "silence" else "checkpoint",
        plan["seed"],
        DEFAULT_MODE,
        manifest,
        registered_hashes=hashes if alias != "silence" else None,
    )
    folder = location(output / "arms", identity)
    header = folder / "arm.json"
    if header.exists() and journal.read_json(header)["identity"] != identity:
        raise ValueError(f"Unexpected arm identity at {folder}")
    return folder


def gather(folder, ids):
    """Treat absent, interrupted or failed attempts as missing outcomes, retaining spend."""
    rows = []
    for key in ids:
        path = folder / "receipts" / (key + ".json")
        if path.exists():
            row = journal.read_json(path)
            if row["id"] != key:
                raise ValueError("Receipt case does not match its filename")
            rows.append(row)
    return rows


def cluster_ci(rows, control_folder):
    """Resample entire task families and retain all complete within-case pairs."""
    groups = defaultdict(list)
    for row in rows:
        path = control_folder / "receipts" / (row["id"] + ".json")
        if not path.is_file() or row["status"] not in ("completed", "actor_failure"):
            continue
        other = journal.read_json(path)
        if other["status"] in ("completed", "actor_failure"):
            groups[row["family"]].append(int(row["success"]) - int(other["success"]))
    if len(groups) < 2:
        return None
    samples = list(groups.values())
    sums = [(sum(v), len(v)) for v in samples]
    rng = Random(1701)
    draws = []
    for _ in range(2000):
        batch = rng.choices(sums, k=len(sums))
        draws.append(sum(x for x, _ in batch) / sum(n for _, n in batch))
    draws.sort()
    return [draws[49], draws[1949]]


def summarize_study(plan, output):
    """Count each observed condition once and re-pair every treatment after all blocks."""
    requested = defaultdict(list)
    for job in plan["jobs"]:
        requested[job["actor"], job["harness"], job["condition"]].extend(
            job["case_ids"]
        )
    results = []
    for (actor, harness, alias), ids in sorted(requested.items()):
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated planned case in the same arm")
        key = {"actor": actor, "harness": harness, "condition": alias}
        folder = arm_folder(plan, output, key)
        rows = gather(folder, ids)
        summary = summarize(ids, rows)
        cost = summary["observed_metrics"]["cost_usd"]
        successes = summary["successful_cases"]
        summary["observed_usd_per_success"] = cost / successes if successes else None
        if alias != "silence":
            control = arm_folder(plan, output, {**key, "condition": "silence"})
            comparison = paired(rows, control)
            comparison["missing_treatment_ids"] = summary["missing"]
            comparison["unknown_or_missing_pairs"] = len(ids) - comparison["matched"]
            comparison["family_cluster_ci95"] = cluster_ci(rows, control)
            summary["against_silence"] = comparison
        results.append({**key, **summary})
    return {
        "profile": plan["summary"]["profile"],
        "scheduled_episodes": sum(r["expected_cases"] for r in results),
        "recorded_episodes": sum(r["recorded_cases"] for r in results),
        "known_task_outcomes": sum(r["known_task_outcomes"] for r in results),
        "episodes_with_uncertain_final_billing": sum(
            r["episodes_with_uncertain_final_billing"] for r in results
        ),
        "provider_reported_cost_usd": sum(
            r["observed_metrics"]["provider_reported_cost_usd"] for r in results
        ),
        "usage_estimated_cost_usd": sum(
            r["observed_metrics"]["estimated_cost_usd"] for r in results
        ),
        "observed_cost_usd": sum(r["observed_metrics"]["cost_usd"] for r in results),
        "observed_actor_calls": sum(
            r["observed_metrics"]["model_calls"] for r in results
        ),
        "arms": results,
    }


def main():
    """Reconstruct outcomes after a stopped study without API credentials or checkpoint loading."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    with journal.run_lock(args.study):
        meta = journal.read_json(args.study / "study.json")
        result = summarize_study(meta["plan"], args.study)
        journal.save(args.study / "outcomes.json", result)
    print(f"Accounted for {result['recorded_episodes']} recorded episodes")


if __name__ == "__main__":
    main()
