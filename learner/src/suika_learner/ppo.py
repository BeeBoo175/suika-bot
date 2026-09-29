"""One proximal policy optimisation (PPO) update on a collected round.

The policy moves toward drops that turned out better than the critic expected, but each step is
clipped so one round cannot change it much. Early on a pull toward the copied expert policy keeps
practice from forgetting the expert start while the critic is still poor; it fades to nothing over
`anchor_rounds`. During `value_warmup_rounds` the policy does not chase advantages, so the first
policy updates use a critic that has seen some games; the pull toward the expert still holds then,
because the critic's training also moves the encoder the policy reads.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from suika_learner.model import PolicyValueNet
from suika_learner.rollout import Rollout


@dataclass(frozen=True)
class PpoConfig:
    learning_rate: float = 3e-4
    epochs: int = 3
    minibatch: int = 4096
    clip: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.003
    anchor_weight: float = 1.0
    anchor_rounds: int = 300
    value_warmup_rounds: int = 10
    warmup_anchor_weight: float = 1.0
    max_grad_norm: float = 0.5


def anchor_weight(config: PpoConfig, round_number: int) -> float:
    """The pull toward the expert policy: full at the start, fading linearly to zero."""
    remaining = max(config.anchor_rounds - round_number, 0)
    return config.anchor_weight * remaining / config.anchor_rounds if config.anchor_rounds else 0.0


def explained_variance(predicted: torch.Tensor, target: torch.Tensor) -> float:
    """1 when the critic predicts the returns exactly, 0 when it does no better than their mean."""
    spread = target.var()
    return float(1 - (target - predicted).var() / spread) if spread > 0 else 0.0


def update(
    network: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    anchor: PolicyValueNet,
    rollout: Rollout,
    advantage: torch.Tensor,
    returns: torch.Tensor,
    config: PpoConfig,
    round_number: int,
) -> dict:
    observations = rollout.observations.flatten(0, 1)
    actions = rollout.actions.flatten()
    old_log_probs = rollout.log_probs.flatten()
    flat_advantage = advantage.flatten()
    flat_advantage = (flat_advantage - flat_advantage.mean()) / (flat_advantage.std() + 1e-8)
    flat_returns = returns.flatten()
    learn_policy = round_number >= config.value_warmup_rounds
    pull = anchor_weight(config, round_number)
    totals = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "anchor": 0.0, "clipped": 0.0}
    batches = 0
    network.train()
    for _ in range(config.epochs):
        order = torch.randperm(len(actions), device=actions.device)
        for start in range(0, len(order), config.minibatch):
            index = order[start : start + config.minibatch]
            logits, values = network(observations[index])
            distribution = torch.distributions.Categorical(logits=logits)
            log_probs = distribution.log_prob(actions[index])
            ratio = (log_probs - old_log_probs[index]).exp()
            unclipped = ratio * flat_advantage[index]
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip) * flat_advantage[index]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = nn.functional.mse_loss(values, flat_returns[index])
            entropy = distribution.entropy().mean()
            with torch.no_grad():
                expert_log_probs = torch.log_softmax(anchor(observations[index])[0], dim=-1)
            anchor_loss = nn.functional.kl_div(
                torch.log_softmax(logits, dim=-1),
                expert_log_probs,
                log_target=True,
                reduction="batchmean",
            )
            # The critic shares the board encoder with the policy, so the pull toward the expert
            # applies from the first round: without it the warm-up moves the policy too.
            loss = (
                config.value_weight * value_loss
                + max(pull, config.warmup_anchor_weight) * anchor_loss
            )
            if learn_policy:
                loss = loss + policy_loss - config.entropy_weight * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), config.max_grad_norm)
            optimizer.step()
            totals["policy"] += policy_loss.item()
            totals["value"] += value_loss.item()
            totals["entropy"] += entropy.item()
            totals["anchor"] += anchor_loss.item()
            totals["clipped"] += ((ratio - 1).abs() > config.clip).float().mean().item()
            batches += 1
    report = {name: total / batches for name, total in totals.items()}
    report["explainedVariance"] = explained_variance(rollout.values.flatten(), flat_returns)
    report["anchorWeight"] = pull
    report["learnsPolicy"] = learn_policy
    return report
