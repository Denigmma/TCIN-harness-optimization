"""Template rendering and predictive uncertainty shared by single models and ensembles."""

import math


def entropy(probabilities):
    """Return entropy in nats; zero-mass candidates contribute zero."""
    return -sum(p * math.log(p) for p in probabilities if p > 0)


def render_feedback(aspects, strategy, tool):
    """Render a trained advisor message for the selected strategy and tool."""
    diagnosis = ", ".join(f"{k}={v:.2f}" for k, v in aspects.items())
    return (
        f"Step assessment: {diagnosis}. Suggested strategy: {strategy}. "
        f"Suggested tool: {tool}. Use your own judgment."
    )


def decision(aspects, strategies, tools, effects):
    """Choose a strategy, rank its tools and gate the soft feedback on its measured-effect model."""
    strategy = max(strategies, key=strategies.get)
    tool = max(tools[strategy], key=tools[strategy].get)
    delta = effects[strategy][tool] if effects is not None else None
    send = delta is None or delta > 0
    feedback = render_feedback(aspects, strategy, tool)
    return {
        "aspects": aspects,
        "strategies": strategies,
        "tools": tools,
        "conditional_effects": effects,
        "strategy": strategy,
        "tool": tool,
        "estimated_effect": delta,
        "intervene": send,
        "feedback": feedback if send else "",
        "uncertainty": {
            "strategy_entropy_nats": entropy(strategies.values()),
            "selected_tool_entropy_nats": entropy(tools[strategy].values()),
        },
    }
