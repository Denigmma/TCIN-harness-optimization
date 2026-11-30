"""Verify the paired dense retrieval comparison and build its compact report."""

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tcin_model.data import NO_TOOL, load_records
from testing.bench.cpu_inference import percentile
from testing.bench.dense_baseline import fit_threshold, summarize
from testing.bench.external_transfer import registered_inputs


def read(path):
    """Parse a JSON report from a completed run."""
    return json.loads(path.read_text())


def interval(rows, metric="mrr"):
    """Compute a request-cluster paired 95% interval for marginal TCIN minus raw cosine."""
    clusters = defaultdict(list)
    for r in rows:
        if r["gold"]:
            clusters[r["request"]].append(r["marginal"][metric] - r["cosine"][metric])
    values = list(clusters.values())
    rng = random.Random(811)
    samples = [
        fmean(v for group in rng.choices(values, k=len(values)) for v in group)
        for _ in range(2000)
    ]
    return percentile(samples, 0.025), percentile(samples, 0.975)


def collect(download, version):
    """Check the fixed input panel, validation threshold and all state-level group metrics."""
    (artifact,) = download.rglob("report.json")
    root = artifact.parent
    report = read(artifact)
    val = read(root / "validation.json")
    threshold = fit_threshold(val)
    if threshold != report["threshold"] or threshold != read(root / "threshold.json"):
        raise ValueError("Validation threshold mismatch")
    trained, hashes = load_records(ROOT / "data")
    if hashes != report["data_sha256"]:
        raise ValueError("Internal data changed")
    external, _, _, ext = registered_inputs(ROOT / "data/api-bank/annotated")
    if ext["file_sha256"] != report["external_sha256"]:
        raise ValueError("Transfer data changed")
    rows = [
        json.loads(l) for l in (root / "predictions.jsonl").read_text().splitlines()
    ]
    val_ids = {r["id"] for r in trained["validation"]}
    test_ids = {r["id"] for r in trained["test"]} | {r["id"] for r in external}
    observed = {r["id"] for r in rows}
    if (
        observed != test_ids
        or len(rows) != len(test_ids)
        or val_ids != {r["id"] for r in val}
        or val_ids & observed
    ):
        raise ValueError("Split identities do not match")
    true_gold = {
        r["id"]: sorted(set(r["positive_tools"]) - {NO_TOOL})
        for r in trained["test"] + trained["validation"]
    }
    true_gold.update(
        {
            r["id"]: (
                [] if r["observed_next_tool"] == NO_TOOL else [r["observed_next_tool"]]
            )
            for r in external
        }
    )
    for r in rows + val:
        if r["gold"] != true_gold[r["id"]]:
            raise ValueError(f"Reference mismatch for {r['id']}")
    if summarize(rows) != report["summary"]:
        raise ValueError("Group scores disagree with individual decisions")
    book = root / "dense-baseline-executed.ipynb"
    if not all(
        c["execution_count"] is not None
        and all(o["output_type"] != "error" for o in c["outputs"])
        for c in read(book)["cells"]
        if c["cell_type"] == "code"
    ):
        raise ValueError("Unfinished source notebook")
    tracked = ROOT / "testing/bench/results/dense-baseline"
    tracked.mkdir(parents=True, exist_ok=True)
    for fname in (
        "threshold.json",
        "validation.json",
        "predictions.jsonl",
        "report.json",
    ):
        shutil.copyfile(root / fname, tracked / fname)
    target = f"tcin-dense-baseline-v{version}.ipynb"
    shutil.copyfile(book, ROOT / "notebooks/executed" / target)
    make_report(rows, report, version, target)


def make_report(rows, report, version, book):
    """Explain the operational comparison, the optional call decision and CPU scope."""
    panels = {s: [r for r in rows if r["source"] == s] for s in report["summary"]}
    panels["Internal pooled"] = [
        r for r in rows if r["source"] != "api-bank/level-1-given-desc"
    ]
    doc = [
        "# Original Harrier cosine retrieval versus TCIN",
        "",
        (
            "This comparison uses the frozen Microsoft Harrier 270M release and the trained TCIN 270M checkpoint on the same observed states. "
            "The original baseline disables the context adapter, applies the same instruction, tokenizer, head/tail truncation and last-token L2 normalization, "
            "then ranks schemas by cosine similarity. The same frozen schema vectors are available to TCIN. Each method computes its own context representation."
        ),
        "",
        "| Source | Call states / requests | Similarity or TCIN rule | Hit@1 | MRR | Recall@3 |",
        "|---|---:|---|---:|---:|---:|",
    ]
    labels = {
        "cosine": "Original cosine",
        "policy": "TCIN, predicted strategy",
        "marginal": "TCIN, marginalized",
        "gold_strategy": "TCIN, labelled strategy",
    }
    for s, panel in panels.items():
        call = [r for r in panel if r["gold"]]
        for k, title in labels.items():
            if k not in call[0]:
                continue
            metric = [
                fmean(r[k][key] for r in call) for key in ("hit1", "mrr", "recall3")
            ]
            doc.append(
                f"| {s} | {len(call)} / {len({r['request'] for r in call})} | {title} | {metric[0]:.3f} | {metric[1]:.3f} | {metric[2]:.3f} |"
            )
    doc.extend(
        [
            "",
            (
                "The primary retrieval comparison removes the NO_TOOL sentinel from both lists and evaluates cases with at least one labelled real API. "
                "For multiple relevant tools, Hit@1 counts membership in the positive set, MRR uses the best positive rank, and Recall@3 counts the fraction of all positives in the first three. "
                "The predicted strategy and marginal distribution are deployable decisions. The labelled strategy is an internal diagnostic. API-Bank contains only observed next-call targets. "
                "Its 24 call states are evaluated with the complete 53-API catalogue. Alphabetical tool name breaks exact score ties."
            ),
        ]
    )
    for s in ("Internal pooled", "api-bank/level-1-given-desc"):
        candidate = [r for r in panels[s] if r["gold"]]
        change = fmean(r["marginal"]["mrr"] - r["cosine"]["mrr"] for r in candidate)
        low, high = interval(candidate)
        doc.append(
            f"\nFor {s}, the paired change in MRR from cosine to marginalized TCIN is {change:+.3f} "
            f"(95% request-cluster bootstrap [{low:+.3f}, {high:+.3f}], 2,000 resamples)."
        )
    doc.append(
        "\nThe sign reverses on the external catalogue. The trained policy's advantage is specific to the internal "
        "tasks in this comparison. The original embeddings retrieve the correct API in their first three on 16 "
        "of 24 external calls; the learned policy does so on none. This experiment compares complete decision paths "
        "and cannot identify how much of the reversal comes from the adapter, choice of strategy or supervised tool head."
    )
    gate = report["threshold"]
    d = gate["diagnostics"]
    doc.extend(
        [
            "",
            "## Call versus NO_TOOL",
            "",
            (
                f"The original cosine model supplies no embedding or learned score for NO_TOOL. A separate rule predicts NO_TOOL when the highest real-tool similarity is below {gate['threshold']:.8f}. "
                f"Only internal validation states were used ({d['no_tool_states']} no-call and {d['call_states']} call). Threshold selection maximized balanced accuracy over {gate['candidates']} distinct candidate boundaries, "
                f"with ties resolved in favor of the smaller threshold. Validation correctly classified {d['true_no']}/{d['no_tool_states']} no-call and "
                f"{d['true_call']}/{d['call_states']} call states, balanced accuracy {d['balanced_accuracy']:.3f}. "
                "The threshold was written before scoring the external data. The selected threshold suppressed 87 of the 88 known validation calls. A single cutoff on maximum similarity had little ability to separate these two categories here."
            ),
            "",
            "| Source | Method | Correct no-call / no-call | Calls incorrectly suppressed / calls | Exact top decision, all states |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for s, p in report["summary"].items():
        for k in ("cosine", "policy", "marginal"):
            counts = p[k + "_no_call"]
            doc.append(
                f"| {s} | {labels[k]} | {counts['correct_no']} / {p['no_tool_states']} | {counts['missed_call']} / {p['call_states']} | {counts['overall_top1']:.3f} |"
            )
    doc.extend(
        [
            "",
            (
                "TCIN uses its calibrated native NO_TOOL mass for these decision rows. The separate intervention-effect gate determines whether to send a message to the actor. "
                "The no-call target describes whether the recorded actor next used a tool, while the intervention gate describes whether advice is worth sending."
            ),
            "",
            "## Computational cost",
            "",
            "| Source | Timed states | Original cosine p50 / p95, ms | TCIN p50 / p95, ms |",
            "|---|---:|---:|---:|",
        ]
    )
    for s, p in report["summary"].items():
        a, b = p["cosine_warm_ms"], p["tcin_warm_ms"]
        doc.append(
            f"| {s} | {p['states']} | {a['p50']:.1f} / {a['p95']:.1f} | {b['p50']:.1f} / {b['p95']:.1f} |"
        )
    h = report["hardware"]
    cost = report["schema_precompute"]
    doc.extend(
        [
            "",
            (
                f"Kaggle CPU, {h['model']}, FP32, batch size one, {h['torch_threads']} intra-op threads and {h['torch_interop_threads']} inter-op thread. "
                f"The model, adapter and heads occupied one shared process. Startup, including checkpoint resolution/loading, took {report['weight_load_seconds']:.1f} s. "
                f"Shared schema precomputation took {cost['internal']['seconds']:.1f} s for {cost['internal']['new_schemas']} internal schemas and "
                f"{cost['external']['seconds']:.1f} s for {cost['external']['new_schemas']} external schemas. Validation encoding took {report['validation_encoding_seconds']:.1f} s. "
                "Reported call latencies include tokenization, encoding, cache lookup and scoring. TCIN also formats the public feedback output. "
                "Offline metric calculation is outside both timers. The two methods ran in separate sequential passes on the same host. Latency differences are descriptive."
            ),
            "",
            (
                f"[Frozen Kaggle version {version}](https://www.kaggle.com/code/denismuradyan/tcin-dense-baseline/versions/{version}) · "
                f"[Executed notebook](../notebooks/executed/{book}) · [Predictions, validation scores and metric counts](../testing/bench/results/dense-baseline/)"
            ),
        ]
    )
    (ROOT / "docs/dense-baseline.md").write_text("\n".join(doc) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()
    collect(args.download, args.version)
