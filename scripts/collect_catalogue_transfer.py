"""Validate Kaggle catalogue-growth measurements and write the compact results."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(download):
    """Rebuild every group from the row records and verify paired input identity."""
    from tcin_model.data import load_records
    from testing.bench.catalogue_transfer import (
        SEEDS,
        SIZES,
        catalogue,
        fingerprint,
        grouped,
        pool,
        select_panel,
    )

    (manifest,) = download.rglob("report.json")
    root = manifest.parent
    report = json.loads(manifest.read_text())
    rows = [
        json.loads(line)
        for line in (root / "predictions.jsonl").read_text().splitlines()
    ]
    groups, hashes = load_records(ROOT / "data")
    pinned = json.loads(
        (ROOT / "testing/bench/manifests/cpu-harrier-v1.json").read_text()
    )
    states = {r["id"]: r for r in select_panel(groups, pinned)}
    if (
        list(states) != report["ids"]
        or report["data_sha256"] != hashes
        or report["checkpoint_sha256"] != pinned["checkpoint_sha256"]["harrier-270m"]
    ):
        raise ValueError("Dataset, panel or learned weights have changed")
    expected = {(k, str(n), s) for k in states for n in SIZES for s in SEEDS}
    actual = {(r["id"], r["tier"], r["seed"]) for r in rows}
    if (
        actual != expected
        or len(rows) != len(expected)
        or grouped(rows) != report["groups"]
    ):
        raise ValueError("Incomplete panel or inconsistent subgroup metrics")
    candidates = pool()
    for r in rows:
        state = states[r["id"]]
        size = "base" if r["tier"] == "base" else int(r["tier"])
        names = [t["name"] for t in catalogue(state, size, r["seed"], candidates)]
        if fingerprint(json.dumps(names)) != r["catalogue_sha256"] or r["warm_ms"] <= 0:
            raise ValueError("Mismatched catalogue or invalid timing")
    book = root / "catalogue-transfer-executed.ipynb"
    cells = json.loads(book.read_text())["cells"]
    if not all(
        c["execution_count"] is not None
        and all(o["output_type"] != "error" for o in c["outputs"])
        for c in cells
        if c["cell_type"] == "code"
    ):
        raise ValueError("Incomplete notebook")
    return root, report


def write(root, report, version):
    """Publish verified subgroup metrics and a concise interpretation of the design."""
    target = ROOT / "testing/bench/results/catalogue-transfer"
    target.mkdir(exist_ok=True)
    for name in ("report.json", "predictions.jsonl", "retrieval.png", "groups.csv"):
        shutil.copyfile(root / name, target / name)
    book_name = f"tcin-catalogue-transfer-v{version}.ipynb"
    shutil.copyfile(
        root / "catalogue-transfer-executed.ipynb",
        ROOT / "notebooks/executed" / book_name,
    )
    lines = [
        "# Retrieval as the tool catalogue grows",
        "",
        (
            f"The trained Harrier 270M checkpoint ran on Kaggle CPU on {report['states']} distinct test states "
            f"representing {report['requests']} original requests. The panel extends the deployment latency study's "
            "16 retail and 16 Service World states with the four remaining test states labelled NO_TOOL. "
            "The weak retail labels and replay-derived Service World targets stay fixed throughout the comparison."
        ),
        "",
        "| Source | Target | Tier | States / requests | Hit@1 | MRR | Recall@3 | Distractor@1, gold / chosen strategy | Warm p50 / p95, ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    order = {"base": 0, "16": 1, "32": 2, "64": 3}
    grouped = defaultdict(dict)
    for r in sorted(
        report["groups"], key=lambda r: (r["source"], r["gold_type"], order[r["tier"]])
    ):
        source = r["source"]
        available = (
            (6 if source.startswith("service-world") else 14)
            if r["tier"] == "base"
            else r["tier"]
        )
        grouped[source, r["gold_type"]][r["tier"]] = r
        lines.append(
            f"| {source} | {r['gold_type']} | {available} | {r['n_states']} / {r['n_requests']} | {r['r1']:.3f} | {r['mrr']:.3f} | {r['r3']:.3f} | "
            f"{r['rank1_distractor']:.3f} / {r['selected_distractor']:.3f} | {r['warm_p50_ms']:.1f} / {r['warm_p95_ms']:.1f} |"
        )
    lines += [
        "",
        "![MRR by catalogue size](../testing/bench/results/catalogue-transfer/retrieval.png)",
        "",
    ]
    for (source, target_type), sizes in sorted(grouped.items()):
        small, large = sizes["base"], sizes["64"]
        lines.append(
            f"On {source} ({target_type}), expanding to 64 external APIs changed MRR by "
            f"{large['mrr'] - small['mrr']:+.3f} and Recall@3 by {large['r3'] - small['r3']:+.3f}."
        )
    lines += [
        "",
        "Each tier preserves all original tools, with NO_TOOL as one separate internal candidate. The 64 distractors combine archive-only order, profile, reservation and policy operations with unrelated sensor, map and media APIs. Their disjoint registries contain none of the live task records. Tier labels count external APIs only. A fixed seed controls membership and order, and the larger tiers contain each smaller catalogue in the same relative order. The two seeds per state are repeated measurements. Request counts group repeated proxy checkpoints and retail variants derived from the same request.",
        "",
        "MRR and Hit@1 use the first labelled relevant tool under the gold strategy. Recall@3 is the fraction of all labelled positives among the first three. Distractor@1 is reported separately under the gold strategy and the model's own strategy, before the gate decides whether to emit advice. Each timed predictor call follows an untimed warm-up on the same catalogue. Context encoding, set attention, ranking and template generation run again. Wall time includes no network call or model loading. The sample has five NO_TOOL states and two held-out proxy domains. This stress test measures interference from synthetic decoys. It cannot establish selection of genuinely novel useful APIs or task-level agent improvement.",
        "",
        f"[Kaggle version {version}](https://www.kaggle.com/code/denismuradyan/tcin-catalogue-transfer/versions/{version}) · [Executed notebook](../notebooks/executed/{book_name}) · [Complete results](../testing/bench/results/catalogue-transfer/)",
    ]
    (ROOT / "docs/catalogue-transfer.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()
    location, report = verify(args.download)
    write(location, report, args.version)
    print("Verified paired predictions, notebook and catalogue membership")
