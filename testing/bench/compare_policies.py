"""Compare learned and heuristic proxy policies on exactly matched environment runs."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tcin_model.proxy_eval import quantify

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "testing/bench/results"
REFERENCE = "harrier-270m"


def read(path):
    """Read structured model or experiment metadata."""
    return json.loads(path.read_text())


def find_results():
    """Use the latest collected version of each training arm and the replay evaluator."""
    output = ROOT / "outputs"
    directories = {}
    for receipt in output.glob("*/*/v*/provenance.json"):
        tier, variant, version = receipt.parent.relative_to(output).parts
        name = tier if variant == "full" else f"{tier}-{variant}"
        number = int(version[1:])
        if name not in directories or number > directories[name][0]:
            (metrics,) = receipt.parent.rglob("test.json")
            directories[name] = (number, metrics.parent)
    dirs = {k: v[1] for k, v in directories.items()}
    members = list(
        (output / "harrier-policy-evaluation").glob("v*/output/members.json")
    )
    if members:
        path = max(members, key=lambda p: int(p.parent.parent.name[1:]))
        for name in (*read(path), "ensemble"):
            candidate = path.parent / name
            if (
                name == "ensemble"
                or name not in dirs
                or not (dirs[name] / "details/test").exists()
            ):
                dirs[name] = candidate
    return {
        name: path
        for name, path in dirs.items()
        if (path / "details/test/predictions.jsonl").exists()
    }


def read_mode(proxy_dir, mode):
    """Verify policy results against the saved simulator summary and hash raw inputs."""
    path = proxy_dir / mode / "pairs.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rec = read(path.with_name("summary.json"))
    actual = quantify(rows)
    if any(actual[k] != rec[k] for k in actual) or rec["mode"] != mode:
        raise ValueError(f"Mismatch between paired rollouts and summary: {path}")
    by_key = {(r["state_id"], r["seed"]): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate state and continuation seed")
    return by_key, {
        "sha256": digest,
        "data_sha256": rec["source_sha256"],
        "seeds": rec["seed_namespace"],
        "metrics": actual,
    }


def compare(left, right):
    """Re-pair two advised outcomes directly and keep the shared original control."""
    if left.keys() != right.keys():
        raise ValueError("Policy results use different states or random seeds")
    pairs = []
    by_request = defaultdict(list)
    for key, ref in left.items():
        other = right[key]
        if any(ref[k] != other[k] for k in ("control", "request_id", "family")):
            raise ValueError("Policy results differ in their original control or task")
        pairs.append({**ref, "control": other["advised"]})
        by_request[ref["request_id"]].append(
            int(ref["advised"]["success"]) - int(other["advised"]["success"])
        )
    stats = quantify(pairs)
    fields = (
        "pairs",
        "request_clusters",
        "success_control",
        "success_advised",
        "paired_delta",
        "paired_cluster_ci95",
        "wins",
        "ties",
        "losses",
    )
    return {
        **{k: stats[k] for k in fields},
        "request_deltas": {k: sum(v) / len(v) for k, v in by_request.items()},
    }


def main():
    """Write a Git-sized table backed by full local transcripts for all downloaded policies."""
    policies = {k: v / "proxy" for k, v in find_results().items()}
    for baseline in ("silence", "fixed", "lexical"):
        policies[baseline] = ROOT / "outputs/proxy" / baseline
    modes, metadata = {}, {}
    table = [
        "# Paired proxy policy comparisons",
        "",
        "The reference is the full 270M TCIN. Each difference is its success rate minus that of the named policy on the same states, actor and random draws. The intervals resample whole requests. Each mode has eight independent requests and 192 paired continuations. Estimates describe this simulator and one training seed per variant.",
        "",
        "| Policy compared with 270M | Advice | 270M success | Other success | Difference, pp [95% interval] | 270M wins / ties / losses |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mode in ("once", "repeat"):
        data = {name: read_mode(path, mode) for name, path in sorted(policies.items())}
        if len({(r["data_sha256"], r["seeds"]) for _, r in data.values()}) != 1:
            raise ValueError("Different test data or seed namespaces")
        ref = data[REFERENCE][0]
        metadata[mode] = {name: info for name, (_, info) in data.items()}
        modes[mode] = {}
        for name, (records, _) in data.items():
            if name == REFERENCE:
                continue
            cell = compare(ref, records)
            modes[mode][name] = cell
            lo, hi = cell["paired_cluster_ci95"]
            table.append(
                f"| {name} | {mode} | {cell['success_advised']:.1%} | {cell['success_control']:.1%} | "
                f"{cell['paired_delta'] * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] | "
                f"{cell['wins']} / {cell['ties']} / {cell['losses']} |"
            )
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"reference": REFERENCE, "modes": modes, "input_provenance": metadata}
    (RESULTS / "paired-policies.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "docs/paired-policies.md").write_text("\n".join(table) + "\n")
    print("Verified", len(policies), "policies in both timing modes.")


if __name__ == "__main__":
    main()
