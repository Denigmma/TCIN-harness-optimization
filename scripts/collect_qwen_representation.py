"""Recompute the original, adapted and trained-head comparisons from downloaded 8B vectors."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from statistics import fmean, median

import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.collect_qwen_capacity import data_and_tokenizer, paired_ci
from tcin_model.data import describe_tools
from testing.bench.qwen_capacity import checksum, held_indices, read
from testing.bench.qwen_representation import METHODS, VIEWS, panel, scores

TARGET = ROOT / "testing/bench/results/qwen-representation-v1"


def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def recompute(download, version):
    """Verify raw geometry and joins at the request, context, catalogue and model levels."""
    (file,) = download.rglob("vectors.npz")
    src = file.parent
    env = read(src / "run.json")
    index = read(src / "index.json")
    compared = ROOT / "testing/bench/results/qwen-capacity-v1/qwen3-8b.jsonl"
    head = {r["id"]: r for r in lines(compared)}
    inputs = panel(ROOT)
    if (
        env["checkpoint_sha256"]
        != read(ROOT / "testing/bench/manifests/qwen-capacity-v1.json")[
            "weights_sha256"
        ]["qwen3-8b"]
    ):
        raise ValueError("Prior and new checkpoints differ")
    if (
        len(index) != env["contexts"]
        or env["contexts"] != 131
        or env["context_representation_width"] != 4096
    ):
        raise ValueError("Unexpected captured dimensions")
    encode, *_ = data_and_tokenizer()
    for r, claim in zip(inputs, index, strict=True):
        prior = head[r["id"]]
        names, texts = describe_tools(r)
        own = [checksum(s) for s in texts]
        saved = [env["schema_sha256"][i] for i in claim["schema_indices"]]
        ids = encode(r["context"])
        if (
            r["id"] != claim["id"]
            or r["gold"] != claim["gold"]
            or r["group"] != claim["group"]
            or own != saved
            or names[:-1] != claim["names"]
            or checksum(json.dumps(held_indices(ids, claim["limit"])))
            != claim["visible_sha256"]
            or prior["visible_ids_sha256"] != claim["visible_sha256"]
        ):
            raise ValueError("Representations and held-out heads use different input")
    with np.load(file, allow_pickle=False) as vectors:
        for name, n in (
            ("original", len(index)),
            ("adapted", len(index)),
            ("schemas", env["schemas"]),
        ):
            arr = vectors[name]
            if (
                arr.shape != (n, 4096)
                or not np.isfinite(arr).all()
                or not np.allclose(np.linalg.norm(arr, axis=1), 1, atol=2e-5)
            ):
                raise ValueError("Invalid floating point embeddings")
        predicted, pair_rows = scores(vectors, index)
    remote = lines(src / "ranks.jsonl")
    for a, b in zip(predicted, remote, strict=True):
        for m in METHODS:
            if (
                a["id"] != b["id"]
                or a[m]["rank_gold"] != b[m]["rank_gold"]
                or not all(
                    np.isclose(v, b[m]["scores"][k], atol=1e-10, rtol=0)
                    for k, v in a[m]["scores"].items()
                )
            ):
                raise ValueError("Independent cosine score recomputation failed")
    published = read(src / "pairs.json")
    for a, b in zip(pair_rows, published, strict=True):
        if a["states"] != b["states"] or any(
            not np.allclose(a[name][key], b[name][key], atol=1e-10, rtol=0)
            for name in METHODS
            for key in a[name]
        ):
            raise ValueError("Independent pair measurement failed")
    transfer = {}
    for source in ("API-Bank", "ToolACE"):
        rows = [r for r in predicted if r["source"] == source]
        groups = [r["group"] for r in rows]
        for r in rows:
            r["head_marginal"] = head[r["id"]]["marginal"]
        transfer[source] = {"n": len(rows), "clusters": len(set(groups))}
        for name in (*METHODS, "head_marginal"):
            transfer[source][name] = {
                k: fmean(r[name][k] for r in rows) for k in ("mrr", "recall3", "hit1")
            }
        for left, right in (
            ("original", "head_marginal"),
            ("adapted", "head_marginal"),
            ("original", "adapted"),
        ):
            transfer[source][left + "_minus_" + right] = paired_ci(
                groups, [r[left]["mrr"] - r[right]["mrr"] for r in rows]
            )
    placements = {}
    for v in VIEWS:
        part = [p for p in pair_rows if p["view"] == v]
        if len(part) != 12:
            raise ValueError("Incomplete constraint panel")
        placements[v] = {}
        for name in METHODS:
            ds = [p[name]["cosine_distance"] for p in part]
            if v == "middle" and max(ds) > 1e-12:
                raise ValueError("Identical inputs produced unequal vectors")
            margin = [p[name]["pair_margin"] for p in part]
            full = [r[name] for r in predicted if r["view"] == v]
            placements[v][name] = {
                "n_pairs": len(ds),
                "positive_distance": sum(x > 1e-12 for x in ds),
                "distance_min": min(ds),
                "median_distance": median(ds),
                "distance_max": max(ds),
                "mrr_full": fmean(r["mrr"] for r in full),
                "hit1_full": fmean(r["hit1"] for r in full),
                "pair_assignment_accuracy": fmean(
                    p[name]["correct_pair_assignment"] for p in part
                ),
                "assignment_wins_ties_losses": [
                    sum(x > 0 for x in margin),
                    sum(x == 0 for x in margin),
                    sum(x < 0 for x in margin),
                ],
                "two_choice_per_state_accuracy": fmean(
                    p[name]["single_two_choice_credit"] for p in part
                ),
                "both_two_choice_correct": sum(
                    p[name]["both_two_choice_correct"] for p in part
                ),
            }
    book = src / "executed-qwen-representation-v1.ipynb"
    parsed = nbformat.read(book, as_version=4)
    nbformat.validate(parsed)
    if any(
        c.execution_count is None or any(o.output_type == "error" for o in c.outputs)
        for c in parsed.cells
        if c.cell_type == "code"
    ):
        raise ValueError("Incomplete executed notebook")
    nb = f"tcin-qwen-representation-v1-v{version}.ipynb"
    shutil.copyfile(book, ROOT / "notebooks/executed" / nb)
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in ("ranks.jsonl", "pairs.json"):
        shutil.copyfile(src / name, TARGET / name)
    report = {
        "version": version,
        "executed_notebook": nb,
        "environment": env,
        "raw_vectors_sha256": checksum(file.read_bytes()),
        "index_sha256": checksum((src / "index.json").read_bytes()),
        "compared_head_file_sha256": checksum(compared.read_bytes()),
        "external_call_ranking": transfer,
        "constraint_geometry": placements,
    }
    (TARGET / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()
    recompute(args.download, args.version)
