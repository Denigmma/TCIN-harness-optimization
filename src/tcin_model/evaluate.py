"""Offline diagnostic, conditional ranking and calibration measurements."""

import math
import time

import torch

from .data import NO_TOOL, STRATEGIES
from .network import objective


@torch.no_grad()
def collect(model, records):
    """Measure one uninterrupted pass over a split, synchronizing timed GPU work."""
    model.set_training(False)
    samples = []
    for row in records:
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        outputs, names = model.forward(row)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        elapsed = time.perf_counter() - start
        samples.append((row, names, tuple(v.detach().cpu() for v in outputs), elapsed))
    return samples


def fit_temperatures(samples):
    """Select two temperatures on validation NLL, retaining continuous critic scores."""
    grid = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
    strategy_loss = {t: 0.0 for t in grid}
    tool_loss = {t: 0.0 for t in grid}
    for row, names, (_, policy, tools, _), _ in samples:
        strategy = STRATEGIES.index(row["strategy"])
        gold = [names.index(x) for x in set(row["positive_tools"] or [NO_TOOL])]
        for t in grid:
            strategy_loss[t] -= (policy / t).log_softmax(0)[strategy].item()
            logs = (tools[strategy] / t).log_softmax(0)
            tool_loss[t] -= logs[gold].logsumexp(0).item()
    return {
        "strategy": min(grid, key=strategy_loss.get),
        "tools": min(grid, key=tool_loss.get),
    }


def summarize(samples, temperatures=None, cf_weight=1.0):
    """Evaluate gold-strategy retrieval, selected pairs, calibration and latency."""
    if not samples:
        raise ValueError("Cannot evaluate an empty split")
    temperatures = temperatures or {"strategy": 1.0, "tools": 1.0}
    aspect_errors, latency = [], []
    totals = {
        "loss": 0.0,
        "strategy_accuracy": 0.0,
        "strategy_nll": 0.0,
        "tool_nll": 0.0,
        "tool_recall_at_3": 0.0,
        "tool_mrr": 0.0,
        "tool_ndcg_at_3": 0.0,
        "joint_accuracy": 0.0,
    }
    correct_pairs = pairs = 0
    strategy_confidences = []
    effect_error, effect_arms = 0.0, 0
    effect_counts = {"negative": 0, "zero": 0, "positive": 0}
    covered, suggested, observed_gain = 0, 0, 0.0
    for row, names, logits, seconds in samples:
        critic, policy, tools, effects = logits
        strategy = STRATEGIES.index(row["strategy"])
        positive = {names.index(x) for x in (row["positive_tools"] or [NO_TOOL])}
        policy = (policy / temperatures["strategy"]).log_softmax(0)
        tools = (tools / temperatures["tools"]).log_softmax(1)
        order = tools[strategy].argsort(descending=True).tolist()
        picked = policy.argmax().item()
        aspect_errors.append((critic.sigmoid() - torch.tensor(row["aspects"])).abs())
        totals["loss"] += objective(logits, row, names, cf_weight=cf_weight).item()
        totals["strategy_accuracy"] += picked == strategy
        strategy_confidences.append(
            (policy[picked].exp().item(), float(picked == strategy))
        )
        observed = row.get("intervention_effects", [])
        by_arm = {(arm["strategy"], arm["tool"]): arm["delta"] for arm in observed}
        for (c, u), delta in by_arm.items():
            effect_error += abs(
                effects[STRATEGIES.index(c), names.index(u)].item() - delta
            )
            effect_arms += 1
            sign = "positive" if delta > 0 else "negative" if delta < 0 else "zero"
            effect_counts[sign] += 1
        chosen = tools[picked].argmax().item()
        key = (STRATEGIES[picked], names[chosen])
        if key in by_arm and cf_weight:
            covered += 1
            if effects[picked, chosen].item() > 0:
                suggested += 1
                observed_gain += by_arm[key]
        totals["strategy_nll"] -= policy[strategy].item()
        totals["tool_nll"] -= tools[strategy, list(positive)].logsumexp(0).item()
        totals["tool_recall_at_3"] += len(set(order[:3]) & positive) / len(positive)
        totals["tool_mrr"] += 1 / (1 + min(order.index(x) for x in positive))
        gain = sum(
            1 / math.log2(i + 2) for i, x in enumerate(order[:3]) if x in positive
        )
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(positive), 3)))
        totals["tool_ndcg_at_3"] += gain / ideal
        totals["joint_accuracy"] += (
            picked == strategy and tools[picked].argmax().item() in positive
        )
        joint = policy[:, None] + tools
        for pair in row.get("preferences", []):
            indices = [
                (STRATEGIES.index(pair[k]["strategy"]), names.index(pair[k]["tool"]))
                for k in ("better", "worse")
            ]
            correct_pairs += int(joint[indices[0]] > joint[indices[1]])
            pairs += 1
        latency.append(seconds * 1000)
    result = {k: v / len(samples) for k, v in totals.items()}
    ece = 0.0
    for bin_index in range(10):
        bucket = [
            (p, y) for p, y in strategy_confidences if min(int(p * 10), 9) == bin_index
        ]
        ece += abs(sum(p - y for p, y in bucket)) / len(samples)
    result.update(
        strategy_ece=ece,
        measured_effect_arms=effect_arms,
        effect_support=effect_counts,
        effect_mae=effect_error / effect_arms if cf_weight and effect_arms else None,
        supported_policy_states=covered,
        supported_policy_advice=suggested,
        supported_policy_gain=observed_gain / covered if covered else None,
        examples=len(samples),
        aspect_mae=torch.stack(aspect_errors).mean(0).tolist(),
        preference_pairs=pairs,
        preference_accuracy=correct_pairs / pairs if pairs else None,
        latency_p50_ms=torch.tensor(latency).median().item(),
        latency_p95_ms=torch.quantile(torch.tensor(latency), 0.95).item(),
    )
    return result
