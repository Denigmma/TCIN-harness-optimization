"""Audit the released Qwen size comparison and validate its prospective transfer experiment."""

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import nbformat
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.ablation_report import inspect_source
from tcin_model.data import NO_TOOL, describe_tools, load_records
from testing.bench.compare_policies import compare, read_mode
from testing.bench.qwen_capacity import (
    TIERS,
    VIEWS,
    checksum,
    constraints,
    external,
    held_indices,
    read,
)

TARGET = ROOT / "testing/bench/results/qwen-capacity-v1"


def percentile(x, fraction):
    x = sorted(x)
    i = (len(x) - 1) * fraction
    a = int(i)
    return x[a] + (x[min(a + 1, len(x) - 1)] - x[a]) * (i - a)


def describe_lengths(lengths, limit):
    return {
        "count": len(lengths),
        "min": min(lengths),
        "median": percentile(lengths, 0.5),
        "p95": percentile(lengths, 0.95),
        "max": max(lengths),
        "truncated": sum(n > limit for n in lengths),
        "tokens_dropped": sum(max(n - limit, 0) for n in lengths),
    }


def paired_ci(groups, values):
    """Use seeded request-cluster percentile resampling for the 8B-minus-4B difference."""
    cluster = defaultdict(list)
    for k, v in zip(groups, values, strict=True):
        cluster[k].append(v)
    stats = [(len(v), sum(v)) for v in cluster.values()]
    rng = random.Random(8317)
    distribution = []
    for _ in range(3000):
        sample = rng.choices(stats, k=len(stats))
        distribution.append(sum(v for n, v in sample) / sum(n for n, v in sample))
    return {
        "delta": fmean(values),
        "ci95": [percentile(distribution, p) for p in (0.025, 0.975)],
        "clusters": len(stats),
        "wins": sum(x > 0 for x in values),
        "ties": sum(x == 0 for x in values),
        "losses": sum(x < 0 for x in values),
    }


def summarize_pair(rows, fields):
    """Report each model and the direct paired difference on identically filtered rows."""
    if not rows:
        return {"states": 0}
    out = {"states": len(rows)}
    for field in fields:
        sample = [r for r in rows if all(r[tier][field] is not None for tier in TIERS)]
        if not sample:
            continue
        a, b = ([r[tier][field] for r in sample] for tier in TIERS)
        out[field] = {
            "n": len(sample),
            TIERS[0]: fmean(a),
            TIERS[1]: fmean(b),
            **paired_ci(
                [r["group"] for r in sample], [y - x for x, y in zip(a, b, strict=True)]
            ),
        }
    return out


def data_and_tokenizer():
    """Load immutable tokenizers only and verify identical IDs on both releases."""
    from tcin_model.encoder import QUERY

    cfg = read(ROOT / "configs/encoders.json")
    files = [
        ROOT
        / "outputs/backbones"
        / cfg[tier]["model_id"]
        / cfg[tier]["revision"]
        / "tokenizer.json"
        for tier in TIERS
    ]
    hashes = [checksum(p.read_bytes()) for p in files]
    if len(set(hashes)) != 1:
        raise ValueError("4B and 8B tokenizer files differ")
    tokenizer = Tokenizer.from_file(str(files[0]))
    groups, h = load_records(ROOT / "data")
    return (
        lambda c: tokenizer.encode(QUERY + c, add_special_tokens=True).ids,
        tokenizer,
        groups,
        h,
        hashes[0],
    )


def verify_training(tier):
    """Follow a versioned training receipt, including the actual archived command and code."""
    folder = ROOT / "outputs" / tier / "full/v1"
    provenance = read(folder / "provenance.json")
    for path, sha in provenance["sha256"].items():
        if checksum((folder / path).read_bytes()) != sha:
            raise ValueError("Training receipt checksum mismatch")
    (modeldir,) = [p.parent for p in folder.rglob("test.json")]
    files = {
        f: read(modeldir / f)
        for f in ("history.json", "test.json", "run.json", "selection.json")
    }
    src = ROOT / "outputs/qwen-capacity-v1/sources" / tier / ("tcin-" + tier + ".ipynb")
    actual = inspect_source(
        read(src), read(next(folder.rglob("training-executed.ipynb")))
    )
    return modeldir, {
        "kernel": provenance["kernel"],
        "data_sha256": {
            "/".join(Path(k).parts[-3:]): v
            for k, v in files["run.json"]["files_sha256"].items()
        },
        "training_source_sha256": actual["bundle_sha256"],
        "train_py_sha256": actual["files_sha256"]["src/tcin_model/train.py"],
        "backbone_py_sha256": actual["files_sha256"]["src/tcin_model/encoder.py"],
        "actual_settings": actual["settings"],
        "weights_and_metrics_sha256": provenance["sha256"],
        "budget": {
            k: v
            for k, v in files["run.json"]["budget"].items()
            if k not in ("config", "data", "output")
        },
        "effect_labels": files["run.json"]["effect_labels"],
        "trainable_parameters": files["run.json"]["trainable_parameters"],
        "selected_epoch": files["selection.json"]["epoch"],
        "history": [
            {k: v for k, v in h.items() if k != "validation"}
            | {
                "validation": {
                    k: h["validation"][k]
                    for k in ("loss", "joint_accuracy", "tool_mrr", "effect_mae")
                }
            }
            for h in files["history.json"]
        ],
        "heldout": files["test.json"],
    }


def training_audit():
    encode, tokenizer, groups, hashes, token_sha = data_and_tokenizer()
    catalog_length = {}
    view = {}
    rows = []
    for split, data in groups.items():
        by_source = defaultdict(list)
        for row in data:
            by_source[row["source"]].append(row)
        view[split] = {}
        for source, labelled in by_source.items():
            lengths = [len(encode(r["context"])) for r in labelled]
            schemas = {text for r in labelled for text in describe_tools(r)[1]}
            for text in schemas:
                if text not in catalog_length:
                    catalog_length[text] = len(tokenizer.encode(text).ids)
            view[split][source] = {
                "contexts": describe_lengths(lengths, 384),
                "distinct_schema_descriptions": describe_lengths(
                    [catalog_length[s] for s in schemas], 128
                ),
                "catalogue_size_distribution": dict(
                    sorted(Counter(len(r["tools"]) for r in labelled).items())
                ),
            }
            if split == "test":
                for r, nt in zip(labelled, lengths, strict=True):
                    group = (
                        r["id"].rsplit("-s", 1)[0]
                        if source.startswith("service-world")
                        else checksum(r["context"].rsplit("\n", 1)[0].strip())
                    )
                    rows.append(
                        {
                            "id": r["id"],
                            "source": source,
                            "group": group,
                            "tokens": nt,
                            "catalogue_size": len(r["tools"]),
                            "gold_strategy": r["strategy"],
                            "gold": set(r["positive_tools"] or [NO_TOOL]),
                        }
                    )
    models = {}
    paths = {}
    for tier in TIERS:
        path, models[tier] = verify_training(tier)
        if hashes != models[tier]["data_sha256"]:
            raise ValueError(
                f"Local annotated inputs differ from the training archive for {tier}"
            )
        paths[tier] = path
        byid = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in (path / "details/test/predictions.jsonl")
                .read_text()
                .splitlines()
            )
        }
        if byid.keys() != {r["id"] for r in rows}:
            raise ValueError("Different held-out IDs")
        for r in rows:
            pred = byid[r["id"]]
            y = r["gold"]
            if (
                set(pred["gold_tools"]) != y
                or r["gold_strategy"] != pred["gold_strategy"]
            ):
                raise ValueError("Target mismatch across checkpoints")
            rr = 1 / (1 + min(pred["gold_strategy_ranking"].index(t) for t in y))
            joint = pred["strategy"] == r["gold_strategy"] and pred["tool"] in y
            if rr != pred["tool_mrr"] or joint != pred["joint_correct"]:
                raise ValueError("State metrics disagree")
            r[tier] = {
                "joint_accuracy": int(joint),
                "mrr": rr,
                "selected_tool_mrr": 1
                / (1 + min(pred["selected_strategy_ranking"].index(t) for t in y)),
                "strategy_accuracy": int(pred["strategy_correct"]),
            }
    panels = {"all": rows}
    panels.update(
        {
            s: [r for r in rows if r["source"] == s]
            for s in sorted({r["source"] for r in rows})
        }
    )
    panels.update(
        {
            key: [r for r in rows if (r["tokens"] > 384) == d]
            for key, d in [("truncated", True), ("fits", False)]
        }
    )
    table = {
        k: summarize_pair(
            panel, ("joint_accuracy", "mrr", "selected_tool_mrr", "strategy_accuracy")
        )
        for k, panel in panels.items()
    }
    for tier in TIERS:
        if (
            max(
                abs(table["all"][k][tier] - models[tier]["heldout"][metric])
                for k, metric in (
                    ("joint_accuracy", "joint_accuracy"),
                    ("mrr", "tool_mrr"),
                )
            )
            > 1e-8
        ):
            raise ValueError(
                "Per-state recomputation differs from the original held-out result"
            )
    proxy = {}
    for mode in ("once", "repeat"):
        arms = {tier: read_mode(paths[tier] / "proxy", mode) for tier in TIERS}
        direct = compare(arms[TIERS[1]][0], arms[TIERS[0]][0])
        proxy[mode] = {**{k: v[1] for k, v in arms.items()}, "8b_minus_4b": direct}
    return {
        "version": 1,
        "data_sha256": hashes,
        "tokenizer_sha256": token_sha,
        "lengths": view,
        "models": models,
        "heldout_groups": table,
        "proxy": proxy,
    }


def validate_remote(download, version):
    """Independently match every observable prefix, visible token digest, target and rank statistic."""
    (file,) = download.rglob("run.json")
    root = file.parent
    env = read(file)
    plan = ROOT / "testing/bench/manifests/qwen-capacity-v1.json"
    if env["plan_sha256"] != checksum(plan.read_bytes()):
        raise ValueError("Different experiment manifest")
    panel = external(ROOT) + constraints()
    encode, *_ = data_and_tokenizer()
    by_id = {r["id"]: r for r in panel}
    if list(by_id) != read(plan)["ids"]:
        raise ValueError("Frozen experiment membership mismatch")
    joined = {}
    per_tier = {}
    for tier in TIERS:
        data = [
            json.loads(l) for l in (root / f"{tier}.jsonl").read_text().splitlines()
        ]
        per_tier[tier] = {r["id"]: r for r in data}
        if [r["id"] for r in data] != list(by_id):
            raise ValueError("Unexpected external state or order")
        for r in data:
            inp = by_id[r["id"]]
            ids = encode(inp["context"])
            gold = inp["gold"]
            if (
                r["input_sha256"] != checksum(inp["context"])
                or r["gold"] != gold
                or r["catalogue_sha256"]
                != checksum(json.dumps(inp["tools"], sort_keys=True))
                or r["context_tokens"] != len(ids)
                or r["visible_ids_sha256"]
                != checksum(json.dumps(held_indices(ids, r["input_budget"])))
            ):
                raise ValueError("Visible input mismatch")
            row = joined.setdefault(
                r["id"],
                {
                    "group": r["group"],
                    "source": r["source"],
                    "view": r["view"],
                    "gold": r["gold"],
                    "tokens": len(ids),
                    "catalogue_size": len(inp["tools"]),
                },
            )
            scored = {}
            for method in ("marginal", "conditional"):
                m = r[method]
                if gold and (
                    m["mrr"] != 1 / min(m["rank_gold"])
                    or m["recall3"] != fmean(i <= 3 for i in m["rank_gold"])
                    or m["hit1"] != int(m["top3"][0] in gold)
                ):
                    raise ValueError("Wrong saved rank metrics")
                scored.update(
                    {method + "_" + k: m[k] for k in ("mrr", "recall3", "hit1")}
                )
                scored[method + "_action_correct"] = m["decision"] in (
                    gold or [NO_TOOL]
                )
                scored[method + "_no_tool"] = m["decision"] == NO_TOOL
            row[tier] = scored
    scenarios = {}
    for source in ("API-Bank", "ToolACE"):
        group = [r for r in joined.values() if r["source"] == source]
        scenarios[source] = {}
        for label, sample in (
            ("call", [r for r in group if r["gold"]]),
            ("no_call", [r for r in group if not r["gold"]]),
            (
                "call_3_candidates",
                [r for r in group if r["gold"] and r["catalogue_size"] == 3],
            ),
            (
                "call_more_than_3_candidates",
                [r for r in group if r["gold"] and r["catalogue_size"] > 3],
            ),
            ("call_clipped", [r for r in group if r["gold"] and r["tokens"] > 384]),
            ("call_fits", [r for r in group if r["gold"] and r["tokens"] <= 384]),
        ):
            if not sample:
                continue
            fields = (
                "marginal_mrr",
                "conditional_mrr",
                "marginal_recall3",
                "marginal_hit1",
                "marginal_action_correct",
                "marginal_no_tool",
            )
            scenarios[source][label] = summarize_pair(sample, fields)
            scenarios[source][label]["context_lengths"] = describe_lengths(
                [r["tokens"] for r in sample], 384
            )
    placements = {}
    for tier in TIERS:
        placements[tier] = {}
        for view in VIEWS:
            rows = [r for r in per_tier[tier].values() if r["view"] == view]
            if len(rows) != 24:
                raise ValueError("Unexpected synthetic scenario count")
            by_group = defaultdict(list)
            for r in rows:
                by_group[r["group"]].append(r)
            if set(map(len, by_group.values())) != {2}:
                raise ValueError("Incomplete paired intent contrast")
            paired = list(by_group.values())
            equal = sum(
                a["visible_ids_sha256"] == b["visible_ids_sha256"] for a, b in paired
            )
            if equal != (len(paired) if view == "middle" else 0):
                raise ValueError(
                    "Constraint manipulation did not isolate the intended information"
                )
            placements[tier][view] = {
                "rows": len(rows),
                "intent_pairs": len(paired),
                "identical_visible_pairs": equal,
                "same_top1_pairs": sum(
                    a["marginal"]["top3"][0] == b["marginal"]["top3"][0]
                    for a, b in paired
                ),
                "both_correct_pairs": sum(
                    a["marginal"]["hit1"] and b["marginal"]["hit1"] for a, b in paired
                ),
                "marginal_mrr": fmean(r["marginal"]["mrr"] for r in rows),
                "marginal_hit1": fmean(r["marginal"]["hit1"] for r in rows),
                "lengths": describe_lengths(
                    [r["context_tokens"] for r in rows], rows[0]["input_budget"]
                ),
            }
    book = root / "executed-qwen-capacity-v1.ipynb"
    parsed = nbformat.read(book, as_version=4)
    nbformat.validate(parsed)
    if any(
        c.execution_count is None or any(o.output_type == "error" for o in c.outputs)
        for c in parsed.cells
        if c.cell_type == "code"
    ):
        raise ValueError("Unfinished experiment notebook")
    output_book = f"tcin-qwen-capacity-v1-v{version}.ipynb"
    shutil.copyfile(book, ROOT / "notebooks/executed" / output_book)
    for tier in TIERS:
        shutil.copyfile(root / f"{tier}.jsonl", TARGET / f"{tier}.jsonl")
    return {
        "version": version,
        "executed_notebook": output_book,
        "environment": env,
        "external": scenarios,
        "placement": placements,
        "raw_sha256": {
            tier: checksum((root / f"{tier}.jsonl").read_bytes()) for tier in TIERS
        },
    }


def plot_capacity(training, external_results):
    """Plot observed paired retrieval changes and reference placement sensitivity."""
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.0), layout="constrained")
    comparisons = {
        "Internal, gold strategy": training["heldout_groups"]["all"]["mrr"],
        "API-Bank, marginal": external_results["external"]["API-Bank"]["call"][
            "marginal_mrr"
        ],
        "ToolACE, marginal": external_results["external"]["ToolACE"]["call"][
            "marginal_mrr"
        ],
    }
    for i, (name, h) in enumerate(comparisons.items()):
        left.plot(h["ci95"], [i, i], color="#41657a", linewidth=2)
        left.plot(h["delta"], i, "o", color="#174b60")
    left.set_yticks(range(len(comparisons)), list(comparisons))
    left.axvline(0, color="0.6", linewidth=1)
    left.xaxis.set_major_locator(MaxNLocator(nbins=5))
    left.set_xlabel("Change in MRR, 8B minus 4B")
    left.set_title("Paired request intervals")
    order = ("short", "head", "middle", "tail", "middle_1024")
    for tier, color in zip(TIERS, ("#1e6770", "#ad592d"), strict=True):
        scores = [external_results["placement"][tier][v]["marginal_mrr"] for v in order]
        right.plot(range(len(order)), scores, marker="o", label=tier, color=color)
    right.set_xticks(
        range(len(order)), ["short", "head", "middle", "tail", "middle\n1,024"]
    )
    right.set_ylabel("Marginal tool MRR")
    right.set_ylim(0, 1.05)
    right.set_title("Position of the user constraint")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "docs/qwen-capacity-v1.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path)
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()
    TARGET.mkdir(exist_ok=True, parents=True)
    audit = training_audit()
    (TARGET / "training.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    if args.download:
        external_audit = validate_remote(args.download, args.version)
        plot_capacity(audit, external_audit)
        (TARGET / "external.json").write_text(
            json.dumps(external_audit, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
