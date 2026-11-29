"""Compute the same support-aware offline metrics for cheap and learned advisors."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .data import ASPECTS, NO_TOOL, STRATEGIES


def descending(scores):
    """Break exact score ties by tool name for reproducible retrieval metrics."""
    return sorted(scores, key=lambda name: (-scores[name], name))


def observation(row, prediction):
    """Join a state-level decision to its weak targets and measured counterfactual arms."""
    gold_strategy = row["strategy"]
    support = {
        (a["strategy"], a["tool"]): a["delta"]
        for a in row.get("intervention_effects", [])
    }
    gold_tools = set(row["positive_tools"] or [NO_TOOL])
    strategy = prediction.get("strategy")
    tool = prediction.get("tool")
    decision = (strategy, tool)
    send = prediction["intervene"]
    actual = support.get(decision)
    out = {
        "id": row["id"],
        "source": row.get("source", "unknown"),
        "family": row["family"],
        "gold_strategy": gold_strategy,
        "gold_tools": sorted(gold_tools),
        "gold_no_tool": gold_tools == {NO_TOOL},
        "strategy": strategy,
        "tool": tool,
        "intervene": send,
        "estimated_effect": prediction.get("estimated_effect"),
        "observed_arm_effect": actual,
        "replayed": bool(support),
        "observed_policy_effect": actual if send else (0.0 if support else None),
        "strategy_correct": strategy == gold_strategy if strategy is not None else None,
        "joint_correct": strategy == gold_strategy and tool in gold_tools
        if strategy is not None
        else None,
    }
    if "uncertainty" in prediction:
        out["uncertainty"] = prediction["uncertainty"]
    if "aspects" in prediction:
        out["aspects"] = prediction["aspects"]
        out["aspect_errors"] = {
            name: abs(prediction["aspects"][name] - gold)
            for name, gold in zip(ASPECTS, row["aspects"])
        }
    if "tools" in prediction:
        order = descending(prediction["tools"][gold_strategy])
        out["gold_strategy_ranking"] = order
        out["selected_strategy_ranking"] = descending(prediction["tools"][strategy])
        out["tool_mrr"] = 1 / (1 + min(order.index(t) for t in gold_tools))
        out["tool_recall_at_3"] = len(set(order[:3]) & gold_tools) / len(gold_tools)
        gain = sum(
            1 / math.log2(i + 2)
            for i, name in enumerate(order[:3])
            if name in gold_tools
        )
        ideal = sum(1 / math.log2(i + 2) for i in range(min(3, len(gold_tools))))
        out["tool_ndcg_at_3"] = gain / ideal
    if "strategies" in prediction:
        out["strategy_probabilities"] = prediction["strategies"]
    return out


def mean(values):
    """Preserve unknown score when a metric has no denominator."""
    return sum(values) / len(values) if values else None


def summary(rows):
    """Report policy support and worst-case missing-outcome bounds explicitly."""
    replayed = [row for row in rows if row["replayed"]]
    identified = [
        row["observed_policy_effect"]
        for row in replayed
        if row["observed_policy_effect"] is not None
    ]
    missing = len(replayed) - len(identified)
    metrics = {
        "n": len(rows),
        "families": len({r["family"] for r in rows}),
        "active": sum(r["intervene"] for r in rows),
        "gold_strategy_counts": dict(Counter(r["gold_strategy"] for r in rows)),
        "predicted_strategy_counts": dict(
            Counter(r["strategy"] for r in rows if r["strategy"] is not None)
        ),
        "predicted_no_tool": sum(r["tool"] == NO_TOOL for r in rows),
        "proxy_states": len(replayed),
        "identified_policy_states": len(identified),
        "unmeasured_active_states": missing,
        "mean_identified_proxy_delta": mean(identified),
        "proxy_delta_lower_bound": (sum(identified) - missing) / len(replayed)
        if replayed
        else None,
        "proxy_delta_upper_bound": (sum(identified) + missing) / len(replayed)
        if replayed
        else None,
    }
    for field in (
        "strategy_correct",
        "joint_correct",
        "tool_mrr",
        "tool_recall_at_3",
        "tool_ndcg_at_3",
    ):
        metrics[field] = mean(
            [row[field] for row in rows if row.get(field) is not None]
        )
    aspect_rows = [r["aspect_errors"] for r in rows if "aspect_errors" in r]
    if aspect_rows:
        metrics["aspect_mae"] = {
            name: mean([r[name] for r in aspect_rows]) for name in ASPECTS
        }
    return metrics


def write_reports(directory, observations, meta):
    """Write compact JSON metrics and one traceable decision per state without raw dialogue."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "predictions.jsonl").open("w") as stream:
        for row in observations:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    groups = {}
    for field in ("source", "gold_strategy", "gold_no_tool", "intervene"):
        members = defaultdict(list)
        for row in observations:
            members[str(row[field])].append(row)
        groups[field] = {key: summary(rows) for key, rows in sorted(members.items())}
    confusion = {
        gold: dict(
            Counter(
                str(r["strategy"]) for r in observations if r["gold_strategy"] == gold
            )
        )
        for gold in STRATEGIES
    }
    report = {
        "metadata": meta,
        "overall": summary(observations),
        "groups": groups,
        "strategy_confusion": confusion,
    }
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    )
    return report
