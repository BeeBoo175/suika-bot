"""AlphaZero-style play-time Policy+Value search over the exact Box2D physics engine.

At each drop, the trained policy head proposes the top-K candidate columns, the worker pool
non-destructively simulates those exact drops to rest (`EnvPool.probe`), and the trained value head
evaluates every surviving settled board in expectation over the remaining fruit bag (zero future
RNG peeking).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from suika_learner.env_pool import EnvPool
from suika_learner.model import PolicyValueNet
from suika_learner.rollout import RewardConfig

Policy = Callable[[np.ndarray], np.ndarray]
DEAD_SCORE = -1e6


@dataclass(frozen=True)
class SearchConfig:
    top_k: int = 8
    prior_weight: float = 0.02
    reward: RewardConfig = RewardConfig()


def _bag_expected_values(
    network: PolicyValueNet,
    probe_obs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    """Computes E_{next ~ bag}[V(s', next)] for [G, K, obs_size] without peeking at future RNG."""
    games, top_k, obs_size = probe_obs.shape
    layout = network.layout
    tail = layout.max_fruits * layout.fruit_fields
    next_idx = tail + 1
    bag_start = tail + 2
    bag_types = layout.bag_types

    flat = probe_obs.reshape(games * top_k, obs_size)
    bags = flat[:, bag_start : bag_start + bag_types]
    bag_totals = bags.sum(axis=1, keepdims=True)
    # When the bag is empty it refills with equal counts before the next draw.
    weights = np.where(bag_totals > 0, bags / np.maximum(bag_totals, 1.0), 1.0 / bag_types)

    expanded = np.repeat(flat[:, None, :], bag_types, axis=1)
    for fruit_offset in range(bag_types):
        expanded[:, fruit_offset, next_idx] = float(fruit_offset + 1)
        has_fruit = expanded[:, fruit_offset, bag_start + fruit_offset] > 0
        expanded[has_fruit, fruit_offset, bag_start + fruit_offset] -= 1.0

    rows = torch.from_numpy(expanded.reshape(-1, obs_size)).to(device, non_blocking=True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        values = network(rows)[1].float().cpu().numpy()
    values = values.reshape(games * top_k, bag_types)
    expected = (values * weights).sum(axis=1)
    return expected.reshape(games, top_k)


def search_policy(
    pool: EnvPool,
    network: PolicyValueNet,
    device: torch.device,
    config: SearchConfig = SearchConfig(),
) -> Policy:
    """1-ply policy-pruned physics lookahead scored by the trained value head."""
    top_k = min(max(config.top_k, 1), network.layout.columns)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    reward = config.reward

    @torch.no_grad()
    def choose(observations: np.ndarray) -> np.ndarray:
        network.eval()
        rows = torch.from_numpy(observations).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = network(rows)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        top_log_probs, top_cols = torch.topk(log_probs, k=top_k, dim=-1)
        candidates = top_cols.cpu().numpy()
        priors = top_log_probs.cpu().numpy()

        probed = pool.probe(candidates)
        expected_v = _bag_expected_values(network, probed.observations, device, use_bf16)

        clutter = np.maximum(probed.fruit_count - reward.clutter_threshold, 0) * (
            reward.clutter_penalty
        )
        immediate = (1.0 + reward.score_weight * probed.score_gain - clutter) * reward.reward_scale
        q_values = immediate + reward.discount * expected_v + config.prior_weight * priors
        q_values = np.where(probed.died, DEAD_SCORE + config.prior_weight * priors, q_values)

        best_idx = q_values.argmax(axis=1)
        return candidates[np.arange(len(candidates)), best_idx]

    return choose
