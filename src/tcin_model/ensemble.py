"""Aggregate independently trained advisors using the joint strategy/tool distribution."""

from statistics import fmean, pstdev

from .data import ASPECTS, STRATEGIES
from .decision import decision, entropy


def combine(outputs):
    """Combine calibrated outputs evaluated on exactly the same state and catalog."""
    if len(outputs) < 2:
        raise ValueError("An ensemble requires at least two checkpoints")
    names = tuple(outputs[0]["tools"][STRATEGIES[0]])
    if any(set(row["tools"][c]) != set(names) for row in outputs for c in STRATEGIES):
        raise ValueError("All ensemble members must score the same catalogue")
    supervised = [row["conditional_effects"] is not None for row in outputs]
    if len(set(supervised)) != 1:
        raise ValueError("Use checkpoints with the same effect-supervision setting")
    aspects = {a: fmean(row["aspects"][a] for row in outputs) for a in ASPECTS}
    strategies = {c: fmean(row["strategies"][c] for row in outputs) for c in STRATEGIES}
    tools = {}
    for c in STRATEGIES:
        joint = {
            u: fmean(row["strategies"][c] * row["tools"][c][u] for row in outputs)
            for u in names
        }
        tools[c] = (
            {u: mass / strategies[c] for u, mass in joint.items()}
            if strategies[c]
            else {u: 1 / len(names) for u in names}
        )
    effects = None
    if all(supervised):
        effects = {
            c: {
                u: fmean(row["conditional_effects"][c][u] for row in outputs)
                for u in names
            }
            for c in STRATEGIES
        }
    result = decision(aspects, strategies, tools, effects)
    strategy, tool = result["strategy"], result["tool"]
    result["uncertainty"].update(
        members=len(outputs),
        aspect_std={a: pstdev(row["aspects"][a] for row in outputs) for a in ASPECTS},
        strategy_disagreement_nats=max(
            0.0,
            entropy(strategies.values())
            - fmean(entropy(row["strategies"].values()) for row in outputs),
        ),
        selected_effect_std=pstdev(
            row["conditional_effects"][strategy][tool] for row in outputs
        )
        if all(supervised)
        else None,
    )
    return result
