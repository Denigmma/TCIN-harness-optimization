"""Set-conditioned TCIN heads and their supervised and pairwise objectives."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import ASPECTS, NO_TOOL, STRATEGIES

VARIANTS = ("full", "parallel", "without_diagnosis", "without_strategy", "without_cf")


class TCINHeads(nn.Module):
    """Map one context and an unordered set of tool vectors to conditional scores."""

    def __init__(self, embedding_dim, width=128, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown ablation: {variant}")
        self.variant = variant
        self.context = nn.Linear(embedding_dim, width)
        self.tool = nn.Linear(embedding_dim, width)
        self.no_tool = nn.Parameter(torch.randn(1, width) * 0.02)
        self.attend = nn.MultiheadAttention(width, 4, batch_first=True)
        self.fuse = nn.LayerNorm(width)
        self.critic = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, len(ASPECTS))
        )
        self.strategy = nn.Linear(width + len(ASPECTS), len(STRATEGIES))
        self.strategy_embeddings = nn.Parameter(
            torch.randn(len(STRATEGIES), width) * 0.02
        )
        self.effect = nn.Sequential(
            nn.Linear(3 * width + len(ASPECTS), width),
            nn.GELU(),
            nn.Linear(width, 1),
            nn.Tanh(),
        )
        self.rank = nn.Sequential(
            nn.Linear(3 * width + len(ASPECTS), width), nn.GELU(), nn.Linear(width, 1)
        )

    def forward(self, context, tools):
        """Return critic, policy and per-strategy tool logits for one state."""
        query = self.context(context.float()).view(1, 1, -1)
        candidates = torch.cat((self.tool(tools.float()), self.no_tool), dim=0)
        catalogue = candidates.unsqueeze(0)
        attended, _ = self.attend(query, catalogue, catalogue, need_weights=False)
        joint = self.fuse(query + attended).flatten()
        critic = self.critic(joint)
        diagnosis = critic.sigmoid()
        if self.variant in {"parallel", "without_diagnosis"}:
            diagnosis = torch.zeros_like(diagnosis)
        state = torch.cat((joint, diagnosis))
        strategies = self.strategy(state)
        codes = self.strategy_embeddings
        if self.variant in {"parallel", "without_strategy"}:
            codes = torch.zeros_like(codes)
        features = torch.cat(
            (
                state.expand(len(codes), len(candidates), -1),
                codes[:, None].expand(-1, len(candidates), -1),
                candidates.expand(len(codes), -1, -1),
            ),
            dim=-1,
        )
        return (
            critic,
            strategies,
            self.rank(features).squeeze(-1),
            self.effect(features).squeeze(-1),
        )


def objective(outputs, record, names, cf_weight=1.0):
    """Train aspects, strategy, multi-positive tools and matched feedback preferences."""
    critic, policy, tools, effects = outputs
    strategy = STRATEGIES.index(record["strategy"])
    gold = [names.index(x) for x in set(record["positive_tools"] or [NO_TOOL])]
    log_policy = policy.log_softmax(dim=0)
    log_tools = tools.log_softmax(dim=1)
    loss = F.binary_cross_entropy_with_logits(
        critic, critic.new_tensor(record["aspects"])
    )
    loss = loss - log_policy[strategy] - log_tools[strategy, gold].logsumexp(dim=0)
    pairs = record.get("preferences", [])
    if cf_weight and pairs:
        joint = log_policy[:, None] + log_tools
        preference_loss = critic.new_zeros(())
        total_weight = 0.0
        for pair in pairs:
            indices = [
                (
                    STRATEGIES.index(pair[side]["strategy"]),
                    names.index(pair[side]["tool"]),
                )
                for side in ("better", "worse")
            ]
            preference_loss = preference_loss + pair["weight"] * F.softplus(
                joint[indices[1]] - joint[indices[0]]
            )
            total_weight += pair["weight"]
        loss = loss + cf_weight * preference_loss / total_weight
    observed = record.get("intervention_effects", [])
    if cf_weight and observed:
        predictions = torch.stack(
            [
                effects[STRATEGIES.index(arm["strategy"]), names.index(arm["tool"])]
                for arm in observed
            ]
        )
        targets = predictions.new_tensor([arm["delta"] for arm in observed])
        loss = loss + cf_weight * F.mse_loss(predictions, targets)
    return loss
