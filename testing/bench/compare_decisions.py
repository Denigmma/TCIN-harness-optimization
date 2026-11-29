"""Compare complete saved test decisions with paired bootstrap by original task."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from tcin_model.data import NO_TOOL, STRATEGIES, describe_tools, load_records

METRICS = ("joint_accuracy", "gold_strategy_tool_mrr", "strategy_accuracy")
ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    """Hash the actual bytes that identify an input artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize_hashes(hashes):
    """Compare dataset-relative filenames regardless of a Kaggle mount prefix."""
    normalized = {}
    for key, value in hashes.items():
        canonical = "/".join(Path(key).parts[-3:])
        if canonical in normalized or not re.fullmatch("[a-f0-9]{64}", value):
            raise ValueError(f"Ambiguous or invalid dataset checksum for {key}")
        normalized[canonical] = value
    return normalized


def task_id(row):
    """Group constructed observations using the same goal boundary as preparation."""
    if row["source"] == "tau-retail-train":
        goal, boundary, observation = row["context"].rpartition("\n")
        if not boundary or not goal or not observation:
            raise ValueError(f"Missing retail goal/observation boundary in {row['id']}")
        return hashlib.sha256(goal.encode()).hexdigest()
    if row["source"].startswith("service-world/"):
        match = re.fullmatch(r"(.+)-s[0-9]+", row["id"])
        if match:
            return match[1]
    raise ValueError(f"Unknown task grouping for {row['source']} / {row['id']}")


def test_targets(data):
    """Load the frozen test corpus and build its catalogue and clustering keys."""
    splits, digests = load_records(data)
    targets = {}
    for row in splits["test"]:
        names, _ = describe_tools(row)
        targets[row["id"]] = {
            "source": row["source"],
            "family": row["family"],
            "task": task_id(row),
            "strategy": row["strategy"],
            "tools": sorted(set(row["positive_tools"] or [NO_TOOL])),
            "catalogue": set(names),
        }
    return targets, normalize_hashes(digests)


def model_identity(metadata, path, *, smoke):
    """Recover identities from the training manifest or the multi-checkpoint evaluator."""
    if smoke:
        method = metadata.get("method")
        if method not in {"fixed", "lexical"}:
            raise ValueError(
                "Baseline smoke requires saved fixed or lexical predictions"
            )
        return [{"method": method}]
    if "checkpoint" in metadata:
        manifests = [metadata["checkpoint"]]
    elif metadata.get("members"):
        report_root = path.parents[3] / "members.json"
        members = json.loads(report_root.read_bytes())
        manifests = [members[name]["manifest"] for name in metadata["members"]]
    else:
        raise ValueError(f"{path}: a trained checkpoint manifest is required")
    specs = []
    for manifest in manifests:
        encoder = manifest["encoder"]
        if manifest.get("format") != 1 or not all(
            encoder.get(k) for k in ("model_id", "revision", "variant")
        ):
            raise ValueError("Incomplete trained checkpoint identity")
        specs.append({k: encoder[k] for k in ("model_id", "revision", "variant")})
    return specs


def score(row, target):
    """Recompute state metrics and check stored target, catalogue and score integrity."""
    if (
        row["source"] != target["source"]
        or row["family"] != target["family"]
        or row["gold_strategy"] != target["strategy"]
        or sorted(row["gold_tools"]) != target["tools"]
    ):
        raise ValueError(f"Test target mismatch for {row['id']}")
    ranking = row.get("gold_strategy_ranking", [])
    names = target["catalogue"]
    if len(ranking) != len(names) or set(ranking) != names:
        raise ValueError(f"Missing or duplicate ranked tools for {row['id']}")
    strategy, tool = row["strategy"], row["tool"]
    if strategy not in STRATEGIES or tool not in names:
        raise ValueError(f"Invalid strategy or selected tool for {row['id']}")
    strategy_correct = strategy == target["strategy"]
    joint = strategy_correct and tool in target["tools"]
    mrr = 1.0 / (1 + min(ranking.index(tool) for tool in target["tools"]))
    if (
        row["strategy_correct"] is not strategy_correct
        or row["joint_correct"] is not joint
        or not math.isclose(row["tool_mrr"], mrr, rel_tol=1e-12)
    ):
        raise ValueError(f"Stored decision metrics disagree for {row['id']}")
    return int(joint), mrr, int(strategy_correct)


def read_predictions(name, path, targets, hashes, *, expected_hash=None, smoke=False):
    """Validate one entire test run before permitting a paired comparison."""
    if path.name != "predictions.jsonl":
        raise ValueError("Each input must be a saved predictions.jsonl")
    digest = sha256(path)
    if expected_hash is not None and digest != expected_hash.lower():
        raise ValueError(f"Prediction checksum mismatch for {name}")
    report_path = path.with_name("report.json")
    report = json.loads(report_path.read_bytes())
    meta = report["metadata"]
    if meta.get("split") != "test" or meta.get("pilot_cap", 0):
        raise ValueError(f"{name}: a full held-out test report is required")
    if normalize_hashes(meta["data_sha256"]) != hashes:
        raise ValueError(
            f"{name}: the recorded source checksums differ from the corpus"
        )
    models = model_identity(meta, path, smoke=smoke)
    scores = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            identifier = row["id"]
            if identifier in scores or identifier not in targets:
                raise ValueError(
                    f"{name}: duplicate or unexpected test ID {identifier}"
                )
            scores[identifier] = score(row, targets[identifier])
    if scores.keys() != targets.keys() or report["overall"]["n"] != len(scores):
        raise ValueError(f"{name}: test state coverage or report count mismatch")
    info = {
        "models": models,
        "predictions_sha256": digest,
        "report_sha256": sha256(report_path),
    }
    for index, field in enumerate(("joint_correct", "tool_mrr", "strategy_correct")):
        actual = sum(s[index] for s in scores.values()) / len(scores)
        if not math.isclose(actual, report["overall"][field], abs_tol=1e-10):
            raise ValueError(f"{name}: aggregate {field} differs from the saved report")
    return scores, info


def percentile(data, p):
    """Interpolate a percentile in sorted bootstrap estimates."""
    pos = (len(data) - 1) * p
    low = math.floor(pos)
    return data[low] + (data[math.ceil(pos)] - data[low]) * (pos - low)


def compare_source(ids, targets, reference, other, *, repetitions, seed):
    """Resample task clusters with shared draws for all paired row-level deltas."""
    tasks = defaultdict(list)
    for state in ids:
        tasks[targets[state]["task"]].append(state)
    metric_rows = {}
    for i, metric in enumerate(METRICS):
        pairs = [(reference[state][i], other[state][i]) for state in ids]
        deltas = [a - b for a, b in pairs]
        by_task = []
        for task in sorted(tasks):
            members = tasks[task]
            by_task.append(
                (len(members), sum(reference[s][i] - other[s][i] for s in members))
            )
        interval = None
        if len(tasks) >= 2:
            rng = random.Random(seed)
            draws = []
            for _ in range(repetitions):
                sampled = rng.choices(by_task, k=len(tasks))
                draws.append(
                    sum(total for _, total in sampled) / sum(n for n, _ in sampled)
                )
            draws.sort()
            interval = [percentile(draws, 0.025), percentile(draws, 0.975)]
        metric_rows[metric] = {
            "reference": sum(a for a, _ in pairs) / len(ids),
            "comparison": sum(b for _, b in pairs) / len(ids),
            "delta": sum(deltas) / len(ids),
            "ci95": interval,
            "wins": sum(d > 0 for d in deltas),
            "ties": sum(d == 0 for d in deltas),
            "losses": sum(d < 0 for d in deltas),
        }
    sizes = Counter(len(t) for t in tasks.values())
    return {
        "states": len(ids),
        "tasks": len(tasks),
        "states_per_task": dict(sorted(sizes.items())),
        "metrics": metric_rows,
    }


def compare(
    reference, others, *, data, checksums=None, smoke=False, repetitions=5000, seed=42
):
    """Compare each named test artifact to a fixed full Harrier 270M reference."""
    if repetitions < 2 or not others:
        raise ValueError("Supply a comparison and at least two bootstrap replicates")
    models = [reference, *others]
    names = [name for name, _ in models]
    files = [path.resolve() for _, path in models]
    if len(set(names)) != len(models) or len(set(files)) != len(models):
        raise ValueError("Model names and prediction paths must be distinct")
    checksums = checksums or {}
    if set(checksums) - set(names):
        raise ValueError("Unknown model alias in expected checksums")
    targets, hashes = test_targets(data)
    inputs, scores = {}, {}
    for name, path in models:
        scores[name], inputs[name] = read_predictions(
            name, path, targets, hashes, expected_hash=checksums.get(name), smoke=smoke
        )
    ref = reference[0]
    if not smoke:
        identity = inputs[ref]["models"]
        if (
            len(identity) != 1
            or identity[0]["model_id"] != "microsoft/harrier-oss-v1-270m"
            or identity[0]["variant"] != "full"
        ):
            raise ValueError(
                "The learned reference must be the full Harrier 270M checkpoint"
            )
    sources = defaultdict(list)
    for state in sorted(targets):
        sources[targets[state]["source"]].append(state)
    results = {
        name: {
            source: compare_source(
                ids,
                targets,
                scores[ref],
                scores[name],
                repetitions=repetitions,
                seed=seed,
            )
            for source, ids in sorted(sources.items())
        }
        for name, _ in others
    }
    return {
        "mode": "baseline-smoke" if smoke else "trained-test",
        "reference": ref,
        "seed": seed,
        "bootstrap_repetitions": repetitions,
        "data_sha256": hashes,
        "inputs": inputs,
        "comparisons": results,
    }


def markdown(report):
    """Format the source-specific point estimates, paired intervals and ties."""
    mode = (
        "Baseline integration smoke"
        if report["mode"] == "baseline-smoke"
        else "Held-out checkpoint comparison"
    )
    lines = [
        f"# {mode}",
        "",
        f"Reference: {report['reference']}. Differences are reference minus comparison.",
        "",
        "| Comparison | Source | States / tasks | Metric | Reference | Comparison | Difference [95% CI] | W / T / L |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for name, sources in report["comparisons"].items():
        for source, cell in sources.items():
            for metric, row in cell["metrics"].items():
                ci = row["ci95"]
                bounds = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "n/a"
                lines.append(
                    f"| {name} | {source} | {cell['states']} / {cell['tasks']} | {metric} | "
                    f"{row['reference']:.4f} | {row['comparison']:.4f} | {row['delta']:+.4f} {bounds} | "
                    f"{row['wins']} / {row['ties']} / {row['losses']} |"
                )
    return "\n".join(lines) + "\n"


def named(value):
    """Decode a human-readable run alias and artifact path or digest."""
    name, sep, item = value.partition("=")
    if not sep or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not item:
        raise argparse.ArgumentTypeError("Expected NAME=VALUE with a simple alias")
    return name, item


def main():
    """Run locally on saved artifacts and write both compact output formats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=named, required=True)
    parser.add_argument("--compare", type=named, action="append", required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--sha256", type=named, action="append", default=[])
    parser.add_argument("--baseline-smoke", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination directory"
    )
    args = parser.parse_args()
    if len(dict(args.sha256)) != len(args.sha256):
        parser.error("Each expected digest must identify a single artifact")
    ref_name, ref_path = args.reference
    report = compare(
        (ref_name, Path(ref_path)),
        [(n, Path(p)) for n, p in args.compare],
        data=args.data,
        checksums=dict(args.sha256),
        smoke=args.baseline_smoke,
        repetitions=args.bootstrap,
        seed=args.seed,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "paired-decisions.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (args.output / "paired-decisions.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
