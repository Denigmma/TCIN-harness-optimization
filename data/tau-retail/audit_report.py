"""Score two blinded internal reviews, silver labels and optional checkpoint predictions."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from audit import KINDS, MODELS, snapshot
from prepare import OUT, STRATEGIES, read_jsonl

ASPECTS = ("goal_relevance", "progress", "sufficiency", "consistency")


def index(rows, ids, complete=False):
    """Require a unique review or inference row for every frozen public state."""
    selected = [r for r in rows if r["id"] in ids]
    by_id = {r["id"]: r for r in selected}
    if (
        set(by_id) != ids
        or len(selected) != len(by_id)
        or (complete and len(rows) != len(ids))
    ):
        raise ValueError("File has missing, extra or duplicate evaluation IDs")
    return by_id


def compare(left, right):
    """Compute symmetric categorical agreement and distance between numeric ratings."""
    if not left or len(left) != len(right):
        raise ValueError("Agreement needs aligned rows")
    n = len(left)
    l_class = Counter(r["strategy"] for r in left)
    r_class = Counter(r["strategy"] for r in right)
    confusion = {s: {t: 0 for t in STRATEGIES} for s in STRATEGIES}
    agreements = []
    identical = []
    jaccard = []
    overlaps = []
    aspect_errors = {s: [] for s in ASPECTS}
    for a, b in zip(left, right, strict=True):
        ca, cb = a["strategy"], b["strategy"]
        confusion[ca][cb] += 1
        agreements.append(ca == cb)
        tools_a, tools_b = set(a["positive_tools"]), set(b["positive_tools"])
        intersection, union = tools_a & tools_b, tools_a | tools_b
        identical.append(tools_a == tools_b)
        jaccard.append(len(intersection) / len(union) if union else 1.0)
        overlaps.append(bool(intersection) or not union)
        if a["aspects"] is not None and b["aspects"] is not None:
            for name, x, y in zip(ASPECTS, a["aspects"], b["aspects"], strict=True):
                aspect_errors[name].append(abs(x - y))
    observed = mean(agreements)
    expected = sum(l_class[s] * r_class[s] for s in STRATEGIES) / n**2
    dimensions = {k: mean(vals) if vals else None for k, vals in aspect_errors.items()}
    return {
        "states": n,
        "strategy_agreement": observed,
        "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
        "strategy_confusion": confusion,
        "tool_set_exact": mean(identical),
        "tool_set_jaccard": mean(jaccard),
        "tool_any_overlap_or_both_empty": mean(overlaps),
        "joint_strategy_and_tool_set_exact": mean(
            a and t for a, t in zip(agreements, identical, strict=True)
        ),
        "aspect_mae": dimensions,
        "macro_aspect_mae": mean(dimensions.values())
        if all(v is not None for v in dimensions.values())
        else None,
        "aspect_support": len(aspect_errors[ASPECTS[0]]),
    }


def predicted(row):
    """Treat the model's chosen tool as one candidate; an explicit NO_TOOL maps to []."""
    strategy = row["strategy"]
    if strategy not in STRATEGIES:
        raise ValueError("Checkpoint output is missing a selected strategy")
    tool = row["tool"]
    if not isinstance(tool, str) or not tool:
        raise ValueError("Checkpoint output is missing a selected tool")
    scores = row.get("aspects")
    if scores is not None:
        scores = [scores[k] for k in ASPECTS] if isinstance(scores, dict) else scores
        if len(scores) != 4 or not all(
            isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1
            for v in scores
        ):
            raise ValueError("Invalid aspect prediction")
    return {
        "id": row["id"],
        "strategy": strategy,
        "positive_tools": [] if tool == "NO_TOOL" else [tool],
        "aspects": scores,
    }


def summarize(panel, left, right):
    """Keep subgroup denominators and exclude matched IDs only if validation fails."""

    def group(members):
        ids = [r["id"] for r in members]
        return compare([left[i] for i in ids], [right[i] for i in ids])

    return {
        "overall": group(panel),
        "by_scenario": {
            kind: group([r for r in panel if r["scenario"] == kind]) for kind in KINDS
        },
    }


def report(predictions):
    """Evaluate independent opinions without treating either rater as the truth."""
    records, panel, prior = snapshot()
    ids = {r["id"] for r in panel}
    silver = index(records, ids)
    if any(
        r["label_source"] != "constructed-weak-v1" or r["split"] != "test"
        for r in silver.values()
    ):
        raise ValueError("Expected only previously unreviewed silver test targets")
    reviews = {
        name: index(read_jsonl(OUT / f"audit-{name}.jsonl"), ids, complete=True)
        for name in MODELS
    }
    cases = {r["id"]: r["case_id"] for r in panel}
    for who, rows in reviews.items():
        for ident, r in rows.items():
            if r["annotator"] != MODELS[who] or r["case_id"] != cases[ident]:
                raise ValueError("A review has mismatched provenance")
    result = {
        "states": len(panel),
        "unique_goals": len({r["goal_sha256"] for r in panel}),
        "previous_review_ids_excluded": len(prior),
        "rater_models": MODELS,
        "comparisons": {
            "terra_to_luna": summarize(panel, reviews["terra"], reviews["luna"]),
            **{
                f"{who}_to_silver": summarize(panel, rows, silver)
                for who, rows in reviews.items()
            },
        },
        "predictions": {},
    }
    for label, path in predictions:
        if label in result["predictions"]:
            raise ValueError("Duplicate checkpoint name")
        by_id = index(read_jsonl(Path(path)), ids)
        model = {i: predicted(row) for i, row in by_id.items()}
        for i, row in model.items():
            if not set(row["positive_tools"]) <= {
                s["name"] for s in silver[i]["tools"]
            }:
                raise ValueError("Model selected an unavailable tool")
        result["predictions"][label] = {
            ref: summarize(panel, model, rows)
            for ref, rows in {**reviews, "silver": silver}.items()
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        action="append",
        nargs=2,
        default=[],
        metavar=("NAME", "PREDICTIONS_JSONL"),
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = report(args.model)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for name, c in output["comparisons"].items():
        print(
            name, {k: v for k, v in c["overall"].items() if k != "strategy_confusion"}
        )
