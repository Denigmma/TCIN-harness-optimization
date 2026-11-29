"""Estimate the available improvement in the saved one-hint simulator experiment."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def read_states(path):
    """Check that each candidate has an aligned binary result for every shared seed."""
    seen = set()
    candidates = None
    for line in path.read_text(encoding="utf-8").splitlines():
        trace = json.loads(line)
        if trace["split"] != "test":
            continue
        arms = trace["arms"]
        labels = [a["hint"] for a in arms]
        if labels.count(None) != 1 or labels[0] is not None or len(arms) < 2:
            raise ValueError("The first arm must be the only silence control")
        if candidates is not None and candidates != labels:
            raise ValueError("Compared states use different candidate messages")
        candidates = labels
        outcomes = [[row["success"] for row in arm["runs"]] for arm in arms]
        n = len(outcomes[0])
        if n < 2 or any(
            len(r) != n or any(type(v) is not bool for v in r) for r in outcomes
        ):
            raise ValueError(
                "Cross-validation needs aligned binary seed-level outcomes"
            )
        if trace["id"] in seen:
            raise ValueError("Duplicate rollback state")
        seen.add(trace["id"])
        yield trace["id"], trace["case"]["id"], outcomes


def state_decisions(outcomes):
    """Use only the other seeds when selecting the leave-one-repetition-out advice."""
    folds = range(len(outcomes[0]))
    totals = [sum(row) for row in outcomes]
    # max preserves the frozen candidate ordering, with silence first on a tie.
    best_in_sample = max(range(len(totals)), key=totals.__getitem__)
    for k in folds:
        selected = max(
            range(len(totals)), key=lambda arm: totals[arm] - outcomes[arm][k]
        )
        yield {
            "control": outcomes[0][k],
            "prescient_seed": any(row[k] for row in outcomes),
            "best_same_seeds": outcomes[best_in_sample][k],
            "leave_one_seed_out": outcomes[selected][k],
            "heldout_selected_arm": selected,
        }


def clustered_interval(groups, *, seed=8317, repetitions=5000):
    """Resample original tasks, retaining all state and seed outcomes within each draw."""
    if len(groups) < 2:
        return None
    totals = [(sum(group), len(group)) for group in groups.values()]
    rng = random.Random(seed)
    values = []
    for _ in range(repetitions):
        batch = rng.choices(totals, k=len(totals))
        values.append(sum(x for x, _ in batch) / sum(n for _, n in batch))
    values.sort()
    return [values[int((repetitions - 1) * p)] for p in (0.025, 0.975)]


def analyze(path):
    """Summarize three distinct ceilings or selectors using the existing simulator data."""
    tasks, selections, rows = {}, Counter(), []
    for ident, task, outcomes in read_states(path):
        tasks[ident] = task
        for fold, result in enumerate(state_decisions(outcomes)):
            selections[result["heldout_selected_arm"]] += 1
            rows.append({"state": ident, "task": task, "fold": fold, **result})
    result = {}
    for name in ("prescient_seed", "best_same_seeds", "leave_one_seed_out"):
        groups = defaultdict(list)
        changes = []
        for row in rows:
            delta = int(row[name]) - int(row["control"])
            changes.append(delta)
            groups[row["task"]].append(delta)
        result[name] = {
            "success": mean(int(row[name]) for row in rows),
            "paired_difference": mean(changes),
            "rescued": changes.count(1),
            "harmed": changes.count(-1),
            "paired_task_ci95": clustered_interval(groups),
        }
    return {
        "corpus_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "states": len(tasks),
        "tasks": len(set(tasks.values())),
        "heldout_folds": len(rows),
        "silent_success": mean(int(row["control"]) for row in rows),
        "selection_counts_by_frozen_arm": dict(sorted(selections.items())),
        "methods": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/service-world/original/branch-runs.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("testing/bench/results/oracle-diagnostic.json"),
    )
    args = parser.parse_args()
    report = analyze(args.input)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
