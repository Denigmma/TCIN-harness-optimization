"""Recompute the frozen catalogue-routing comparisons and their paired dialogue intervals."""

import argparse
import json
import math
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from testing.bench.support_confirmation import (
    BOOTSTRAP,
    CONTRASTS,
    FREEZE,
    METHODS,
    SEED,
    SLUG,
    THRESHOLD,
    create_plan,
    digest,
    lines,
    read,
    records,
)

TARGET = ROOT / "testing/bench/results/support-confirmation-v1"
SCALARS = ("recall1", "recall3", "mrr")
NO_TOOL = "NO_TOOL"


def retrieval(order, gold):
    """Use macro per-state fraction of the labelled tools and first-relevant reciprocal rank."""
    if not gold:
        return None
    ranks = [order.index(k) + 1 for k in gold]
    return {
        "recall1": sum(r <= 1 for r in ranks) / len(ranks),
        "recall3": sum(r <= 3 for r in ranks) / len(ranks),
        "mrr": 1 / min(ranks),
    }


def interval(rows, effects):
    """Retain all paired rows within a dialogue and resample dialogues within source."""
    clusters = defaultdict(lambda: defaultdict(list))
    for row, x in zip(rows, effects, strict=True):
        clusters[row["source"]][row["dialogue_id"]].append(x)
    rng = np.random.default_rng(SEED)
    sums = np.zeros(BOOTSTRAP)
    counts = np.zeros(BOOTSTRAP)
    for _, groups in sorted(clusters.items()):
        members = [groups[k] for k in sorted(groups)]
        count = len(members)
        weights = rng.multinomial(count, np.full(count, 1 / count), size=BOOTSTRAP)
        sums += weights @ np.array([sum(v) for v in members])
        counts += weights @ np.array([len(v) for v in members])
    low, high = np.quantile(sums / counts, [0.025, 0.975])
    return {
        "delta": statistics.fmean(effects),
        "ci95": [float(low), float(high)],
        "wins": sum(x > 0 for x in effects),
        "harms": sum(x < 0 for x in effects),
        "ties": sum(x == 0 for x in effects),
        "n": len(rows),
        "dialogues": sum(map(len, clusters.values())),
    }


def operational(rows):
    """Report emitted and withheld feedback separately from closed-set ranking."""
    if not rows:
        return {"n": 0}
    out = {
        "n": len(rows),
        "dialogues": len({(r["source"], r["dialogue_id"]) for r in rows}),
        "identical_feedback": sum(r["native_feedback"] == r["feedback"] for r in rows),
        "identical_selected_tool": sum(r["native_tool"] == r["tool"] for r in rows),
        "withheld_native_intervention": sum(
            r["native_intervene"] and not r["intervene"] for r in rows
        ),
        "new_intervention": sum(
            not r["native_intervene"] and r["intervene"] for r in rows
        ),
    }
    out["native_abstentions"] = sum(not r["native_intervene"] for r in rows)
    out["native_abstentions_preserved"] = sum(
        not r["native_intervene"] and not r["intervene"] for r in rows
    )
    paired = []
    for r in rows:
        native_hit = bool(
            r["native_intervene"]
            and r["native_tool"] != NO_TOOL
            and r["native_tool"] in r["positive_tools"]
        )
        routed_hit = bool(
            r["intervene"] and r["tool"] != NO_TOOL and r["tool"] in r["positive_tools"]
        )
        paired.append((native_hit, routed_hit))
    out["paired_correct_real_sent"] = {
        "rescued": paired.count((False, True)),
        "lost": paired.count((True, False)),
        "both_correct": paired.count((True, True)),
        "neither": paired.count((False, False)),
    }
    for method, prefix in (("native", "native_"), ("rule", "")):
        issued = sum(bool(r[prefix + "intervene"]) for r in rows)
        suggested = [
            r for r in rows if r[prefix + "intervene"] and r[prefix + "tool"] != NO_TOOL
        ]
        hits = sum(r[prefix + "tool"] in r["positive_tools"] for r in suggested)
        no_tool = sum(r[prefix + "tool"] == NO_TOOL for r in rows)
        out[method] = {
            "interventions": issued,
            "intervention_rate": issued / len(rows),
            "real_tool_suggestions": len(suggested),
            "emitted_gold_real_tool": hits,
            "gold_rate_all_states": hits / len(rows),
            "precision_given_real_suggestion": hits / len(suggested)
            if suggested
            else None,
            "sent_no_tool": sum(
                r[prefix + "intervene"] and r[prefix + "tool"] == NO_TOOL for r in rows
            ),
            "selected_no_tool": no_tool,
            "selected_no_tool_rate": no_tool / len(rows),
            "silent_or_no_real_suggestion": len(rows) - len(suggested),
        }
    return out


def describe(rows):
    """Report natural workflow sizes and paired call-only comparisons for a stratum."""
    call = [r for r in rows if r["positive_tools"]]
    no = [r for r in rows if not r["positive_tools"]]
    result = {
        "total": len(rows),
        "calls": len(call),
        "no_calls": len(no),
        "dialogues": len({(r["source"], r["dialogue_id"]) for r in rows}),
        "catalogue_sizes": sorted({len(r["native_ranking"]) for r in rows}),
        "operational": {
            "all": operational(rows),
            "call": operational(call),
            "no_call": operational(no),
        },
    }
    if call:
        result["retrieval"] = {
            m: {k: statistics.fmean(r["metrics"][m][k] for r in call) for k in SCALARS}
            for m in METHODS
        }
        result["paired"] = {
            f"{a}_minus_{b}": {
                k: interval(
                    call, [r["metrics"][a][k] - r["metrics"][b][k] for r in call]
                )
                for k in SCALARS
            }
            for a, b in CONTRASTS
        }
    return result


def checked(row, raw):
    """Verify recorded route, probability and cosine rankings, gate and proposed action."""
    names = {t["name"] for t in row["tools"]}
    n = len(names)
    route = "semantic" if n > THRESHOLD else "learned"
    if (
        raw["id"] != row["id"]
        or raw["panel"] != row["panel"]
        or raw["pair"] != row.get("pair")
        or raw["dialogue_id"] != row["dialogue_id"]
        or raw["source"] != row["source"]
        or raw["positive_tools"] != row["positive_tools"]
        or raw["visible_sha256"] != digest({k: row[k] for k in ("context", "tools")})
        or raw["catalogue_route"] != route
    ):
        raise ValueError(f"Observation or route mismatch: {row['id']}")
    for method, lo, hi in (("marginal", 0, 1.00001), ("cosine", -1.00001, 1.00001)):
        mapping = raw[method]
        if set(mapping) != names or any(
            not math.isfinite(v) or not lo <= v <= hi for v in mapping.values()
        ):
            raise ValueError(f"Invalid candidate scores: {row['id']}")
    if sum(raw["marginal"].values()) > 1.00001:
        raise ValueError("Impossible total marginal mass over real tool candidates")
    effects = raw["native_effects"]
    if (
        not isinstance(effects, dict)
        or set(effects) != names | {NO_TOOL}
        or not all(math.isfinite(v) for v in effects.values())
    ):
        raise ValueError(
            "Invalid selected-strategy effect map for the release checkpoint"
        )
    if raw["native_tool"] not in effects or raw["native_intervene"] != (
        effects[raw["native_tool"]] > 0
    ):
        raise ValueError(
            "Native gate disagrees with the trained effect of its selected tool"
        )
    learned, cosine = (
        sorted(names, key=lambda x: (-raw[m][x], x)) for m in ("marginal", "cosine")
    )
    if learned != raw["native_ranking"] or raw["ranked_candidates"] != (
        cosine if route == "semantic" else learned
    ):
        raise ValueError("Frozen ranked outputs disagree with their scores")
    use_new = (
        route == "semantic"
        and raw["native_intervene"]
        and raw["native_tool"] != NO_TOOL
    )
    expected_tool = cosine[0] if use_new else raw["native_tool"]
    expected_effect = raw["native_effects"][expected_tool]
    expected_intervene = expected_effect > 0 if use_new else raw["native_intervene"]
    if (
        raw["tool"] != expected_tool
        or raw["estimated_effect"] != expected_effect
        or raw["intervene"] != expected_intervene
        or bool(raw["feedback"]) != expected_intervene
        or bool(raw["native_feedback"]) != raw["native_intervene"]
    ):
        raise ValueError("Recorded proposal or gate differs")
    expected_text = raw["native_feedback"]
    if expected_intervene and expected_tool != raw["native_tool"]:
        before = f"Suggested tool: {raw['native_tool']}. Use your own judgment."
        after = f"Suggested tool: {expected_tool}. Use your own judgment."
        if not expected_text.endswith(before):
            raise ValueError("Unknown template in the original checkpoint")
        expected_text = expected_text.removesuffix(before) + after
    if raw["feedback"] != (expected_text if expected_intervene else ""):
        raise ValueError("Feedback is inconsistent with the measured native message")
    return dict(
        raw,
        task_template=row.get("task_template"),
        search_between=row.get("search_between"),
        metrics={
            m: retrieval(o, row["positive_tools"])
            for m, o in zip(
                METHODS, (learned, cosine, raw["ranked_candidates"]), strict=True
            )
        },
    )


def stress_delta(rows):
    """Measure a paired catalogue boundary change at fixed goal and visible history."""
    groups = defaultdict(dict)
    for r in rows:
        groups[r["pair"]][r["panel"]] = r
    pairs = list(groups.values())
    small = [p["stress_14"] for p in pairs]
    out = {"pairs": len(pairs)}
    for m in METHODS:
        out[m] = {}
        for k in SCALARS:
            out[m][k] = interval(
                small,
                [
                    p["stress_15"]["metrics"][m][k] - p["stress_14"]["metrics"][m][k]
                    for p in pairs
                ],
            )
    return out


def timing(plan, run):
    """Recalculate all median warm paired times from the measured, synchronized samples."""
    expected = {
        (g, rid) for g, ids in plan["latency"]["ids_by_stratum"].items() for rid in ids
    }
    groups = defaultdict(list)
    for row in run["timings"]:
        g, rid = row["stratum"], row["id"]
        expected.remove((g, rid))
        for m in ("native", "rule"):
            value = row["samples_ms"][m]
            if (
                len(value) != 2
                or not all(v > 0 and math.isfinite(v) for v in value)
                or row["median_ms"][m] != statistics.median(value)
            ):
                raise ValueError("Invalid measured latency")
        groups[g].append(row["median_ms"])
    if expected:
        raise ValueError("Missing timed pairs")
    return {
        g: {
            "inputs": len(v),
            **{
                m + "_median_ms": statistics.median(t[m] for t in v)
                for m in ("native", "rule")
            },
            "median_paired_extra_ms": statistics.median(
                t["rule"] - t["native"] for t in v
            ),
        }
        for g, v in groups.items()
    }


def plot_contrasts(report, target):
    """Draw prespecified natural and controlled MRR results using the same paired intervals."""
    from matplotlib.figure import Figure

    rows = [
        ("API-Bank L3", report["natural"]["api-bank-l3"]),
        ("ToolACE", report["natural"]["toolace"]),
        ("Controlled, 14 APIs", report["stress"]["stress_14"]),
        ("Controlled, 15 APIs", report["stress"]["stress_15"]),
    ]
    fig = Figure(figsize=(9.2, 3.8), layout="constrained")
    score, delta = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1]})
    places = [3, 2, 0.7, -0.3]
    for m, offset, color, marker in (
        ("native", 0.16, "#4C78A8", "o"),
        ("cosine", 0, "#B1633C", "s"),
        ("rule", -0.16, "#207B68", "D"),
    ):
        score.scatter(
            [v["retrieval"][m]["mrr"] for _, v in rows],
            [y + offset for y in places],
            color=color,
            marker=marker,
            s=43,
            label=m,
        )
    score.set_xlim(0, 1.04)
    score.set_yticks(places, [f"{name} (n={v['calls']})" for name, v in rows])
    score.set_xlabel("Mean reciprocal rank on calls")
    score.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    for pos, (_, vals) in zip(places, rows, strict=True):
        eff = vals["paired"]["rule_minus_native"]["mrr"]
        low, high = eff["ci95"]
        delta.hlines(pos, low, high, color="#207B68", linewidth=2)
        delta.scatter(eff["delta"], pos, color="#207B68", s=32, zorder=3)
    delta.axvline(0, color="#656969", linestyle="--", linewidth=1)
    delta.set_xlabel("Paired MRR change, rule minus native")
    delta.set_yticks([])
    for ax in (score, delta):
        ax.set_ylim(-0.75, 3.5)
        ax.axhline(1.35, color="#B5BAB9", linewidth=0.8)
        ax.grid(axis="x", alpha=0.2)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
    fig.savefig(target, dpi=170)


def collect(version):
    """Verify every frozen comparison and prepare compact, reusable scientific outputs."""
    plan = read(ROOT / FREEZE)
    if plan != create_plan(ROOT):
        raise ValueError("Current panel differs from the original frozen selection")
    folder = ROOT / "outputs/support-confirmation" / f"v{version}/output"
    run = read(folder / "run.json")
    expected = {
        "source_sha256": digest((ROOT / FREEZE).read_bytes()),
        "ranks_sha256": digest((folder / "ranks.jsonl").read_bytes()),
        "worker_sha256": digest(
            (ROOT / "testing/bench/support_confirmation.py").read_bytes()
        ),
        "policy_sha256": digest(
            (ROOT / "src/tcin_model/support_ranker.py").read_bytes()
        ),
        "checkpoint_sha256": {
            k: v["sha256"] for k, v in plan["checkpoint"]["files"].items()
        },
    }
    if any(run[k] != v for k, v in expected.items()) or not run["gpu"]:
        raise ValueError("Unverified checkpoint, result, worker or policy")
    raw = lines(folder / "ranks.jsonl")
    scored = [
        checked(r, pred) for r, pred in zip(records(ROOT, plan), raw, strict=True)
    ]
    if run["records"] != len(scored):
        raise ValueError("Incorrect number of evaluated observations")
    natural = [r for r in scored if r["panel"] == "natural"]
    stress = [r for r in scored if r["panel"] != "natural"]
    result = {
        "kernel": f"denismuradyan/{SLUG}/{version}",
        "gpu": run["gpu"],
        "torch": run["torch"],
        "protocol_sha256": expected["source_sha256"],
        "raw_ranks_sha256": expected["ranks_sha256"],
        "checkpoint_sha256": expected["checkpoint_sha256"],
        "load_seconds": run["load_seconds"],
        "audit_seconds": run["audit_seconds"],
        "natural": {"pooled": describe(natural)},
        "stress": {},
        "warm_latency": timing(plan, run),
    }
    for source in sorted({r["source"] for r in natural}):
        rows = [r for r in natural if r["source"] == source]
        result["natural"][source] = describe(rows)
        by_width = defaultdict(list)
        for row in rows:
            by_width[len(row["native_ranking"])].append(row)
        result["natural"][source]["by_width"] = {
            str(w): describe(rr) for w, rr in sorted(by_width.items())
        }
    business = [
        r for r in natural if r["source"] == "api-bank-l3" and r["positive_tools"]
    ]
    result["api_bank_business_path"] = {
        tag: describe([r for r in business if r["search_between"] is discovery])
        for tag, discovery in (("after_discovery", True), ("direct", False))
    }
    template_rows = [dict(r, dialogue_id=r["task_template"]) for r in business]
    result["api_bank_template_sensitivity"] = {
        "templates": len({r["task_template"] for r in business}),
        "cases": len(business),
        "rule_minus_native": {
            k: interval(
                template_rows,
                [r["metrics"]["rule"][k] - r["metrics"]["native"][k] for r in business],
            )
            for k in SCALARS
        },
    }
    result["stress"] = {
        panel: describe([r for r in stress if r["panel"] == panel])
        for panel in ("stress_14", "stress_15")
    }
    result["stress"]["paired_15_minus_14"] = stress_delta(stress)
    notebook = folder / "support-confirmation-v1-executed.ipynb"
    book = read(notebook)
    if any(
        c["execution_count"] is None
        or any(o["output_type"] == "error" for o in c["outputs"])
        for c in book["cells"]
        if c["cell_type"] == "code"
    ):
        raise ValueError("Incomplete cloud notebook")
    result["executed_sha256"] = digest(notebook.read_bytes())
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in ("run.json", "ranks.jsonl"):
        shutil.copyfile(folder / name, TARGET / name)
    shutil.copyfile(
        notebook,
        ROOT / f"notebooks/executed/tcin-8b-support-confirmation-v{version}.ipynb",
    )
    (TARGET / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_contrasts(result, TARGET / "ranking-contrasts.png")
    print(
        f"Verified {len(natural)} natural observations and {len(stress) // 2} nested stress pairs."
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    collect(parser.parse_args().version)
