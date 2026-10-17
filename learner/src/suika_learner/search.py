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
from suika_learner.transitions import mirrored_rows

Policy = Callable[[np.ndarray], np.ndarray]
DEAD_SCORE = -1e6
VALUE_CHUNK_ROWS = 2048


@dataclass(frozen=True)
class SearchConfig:
    top_k: int = 8
    ply2_top_k: int = 0
    prior_weight: float = 0.02
    reward: RewardConfig = RewardConfig()
    # Plan from the exact world (speeds, spins and contacts kept) instead of fruit rebuilt at rest,
    # so a planned drop turns out as planned, as the browser's exact-state search does.
    exact_planning: bool = False
    # Share of the worst next-fruit answer mixed into the expected value of a move, 0 for the plain
    # expectation: a move that is fine for most fruit but fatal for one is ranked lower.
    risk_aversion: float = 0.0
    # Score each board as the mean of its value and its mirror image's: the container is symmetric,
    # so the average cancels the network's left-right bias at twice the inference cost.
    mirror_values: bool = False


def _bag_expected_values(
    network: PolicyValueNet,
    probe_obs: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    fill_held_from_bag: bool = False,
    dead_mask: np.ndarray | None = None,
    risk_aversion: float = 0.0,
    mirror_values: bool = False,
) -> np.ndarray:
    """Computes E_{fruit ~ bag}[V(s')] for [..., obs_size] without peeking at future RNG.

    Skips GPU evaluation for dead leaves and zero-weight bag entries (bit-identical math, ~2x less
    GPU inference work). With `risk_aversion` r the result is (1 - r) * expectation + r * the value
    after the worst fruit the bag can still deal.
    """
    leading_shape = probe_obs.shape[:-1]
    obs_size = probe_obs.shape[-1]
    count = int(np.prod(leading_shape))
    layout = network.layout
    tail = layout.max_fruits * layout.fruit_fields
    held_idx = tail
    next_idx = tail + 1
    bag_start = tail + 2
    bag_types = layout.bag_types

    flat = probe_obs.reshape(count, obs_size)
    bags = flat[:, bag_start : bag_start + bag_types]
    bag_totals = bags.sum(axis=1, keepdims=True)
    # When the bag is empty it refills with equal counts before the next draw.
    weights = np.where(bag_totals > 0, bags / np.maximum(bag_totals, 1.0), 1.0 / bag_types)

    alive = np.ones((count, 1), dtype=bool)
    if dead_mask is not None:
        alive = ~dead_mask.reshape(count, 1)
    active = alive & (weights > 0)
    if not active.any():
        return np.zeros(leading_shape, dtype=np.float32)

    expanded = np.repeat(flat[:, None, :], bag_types, axis=1)
    for fruit_offset in range(bag_types):
        target_idx = held_idx if fill_held_from_bag else next_idx
        expanded[:, fruit_offset, target_idx] = float(fruit_offset + 1)
        has_fruit = expanded[:, fruit_offset, bag_start + fruit_offset] > 0
        expanded[has_fruit, fruit_offset, bag_start + fruit_offset] -= 1.0
        if fill_held_from_bag:
            # Set `next` to the most likely remaining fruit type in the post-draw bag.
            rem = expanded[:, fruit_offset, bag_start : bag_start + bag_types]
            mode_next = rem.argmax(axis=1) + 1
            expanded[:, fruit_offset, next_idx] = mode_next.astype(np.float32)

    active_flat = active.reshape(-1)
    active_obs = expanded.reshape(-1, obs_size)[active_flat]
    # Large pools put thousands of boards through the network at once; chunking keeps the GPU's
    # activation memory small (the answers are the same) so a run leaves room for other programs.
    chunks = []
    for start in range(0, len(active_obs), VALUE_CHUNK_ROWS):
        rows = torch.from_numpy(active_obs[start : start + VALUE_CHUNK_ROWS]).to(
            device, non_blocking=True
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            chunk_values = network.forward_value(rows).float()
            if mirror_values:
                flipped = torch.from_numpy(
                    mirrored_rows(
                        active_obs[start : start + VALUE_CHUNK_ROWS],
                        layout.max_fruits,
                        layout.fruit_fields,
                    )
                ).to(device, non_blocking=True)
                chunk_values = 0.5 * (chunk_values + network.forward_value(flipped).float())
            chunks.append(chunk_values.cpu().numpy())
    active_vals = np.concatenate(chunks)

    values = np.zeros(count * bag_types, dtype=np.float32)
    values[active_flat] = active_vals
    per_draw = values.reshape(count, bag_types)
    expected = (per_draw * weights).sum(axis=1)
    if risk_aversion > 0.0:
        worst = np.where(active, per_draw, np.inf).min(axis=1)
        worst = np.where(np.isinf(worst), 0.0, worst)
        expected = (1.0 - risk_aversion) * expected + risk_aversion * worst
    return expected.reshape(leading_shape)


def _step_reward(
    score_gain: np.ndarray, fruit_count: np.ndarray, reward: RewardConfig
) -> np.ndarray:
    clutter = np.maximum(fruit_count - reward.clutter_threshold, 0) * reward.clutter_penalty
    return (1.0 + reward.score_weight * score_gain - clutter) * reward.reward_scale


def _q_to_policy_targets(
    candidates: np.ndarray, q_values: np.ndarray, columns: int, temperature: float
) -> np.ndarray:
    """Converts per-candidate search Q-values [G, K] into a full policy target [G, columns]."""
    games = len(candidates)
    shifted = (q_values - q_values.max(axis=1, keepdims=True)) / max(temperature, 1e-4)
    weights = np.exp(np.clip(shifted, -40.0, 0.0))
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    targets = np.zeros((games, columns), dtype=np.float32)
    row_idx = np.arange(games)[:, None]
    targets[row_idx, candidates] = weights.astype(np.float32)
    return targets


def search_policy_with_targets(
    pool: EnvPool,
    network: PolicyValueNet,
    device: torch.device,
    config: SearchConfig = SearchConfig(),
    target_temperature: float = 0.05,
    sample_temperature: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """1-ply or 2-ply search returning both chosen actions [G] and soft target policies [G, C]."""
    columns = network.layout.columns
    top_k = min(max(config.top_k, 1), columns)
    ply2_k = min(max(config.ply2_top_k, 0), columns)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    reward = config.reward
    generator = rng or np.random.default_rng(0)

    @torch.no_grad()
    def choose_with_targets(observations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # The pool may serve several policies in turn, so each call sets what it plans from.
        pool.set_exact_planning(config.exact_planning)
        network.eval()
        rows = torch.from_numpy(observations).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = network(rows)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        top_log_probs, top_cols = torch.topk(log_probs, k=top_k, dim=-1)
        candidates = top_cols.cpu().numpy()
        priors = top_log_probs.cpu().numpy()

        probed1 = pool.probe(candidates)
        r1 = _step_reward(probed1.score_gain, probed1.fruit_count, reward)

        if ply2_k <= 0:
            expected_v = _bag_expected_values(
                network,
                probed1.observations,
                device,
                use_bf16,
                dead_mask=probed1.died,
                risk_aversion=config.risk_aversion,
                mirror_values=config.mirror_values,
            )
            q1 = r1 + reward.discount * expected_v + config.prior_weight * priors
            q1 = np.where(probed1.died, DEAD_SCORE + config.prior_weight * priors, q1)
        else:
            games, k1, obs_size = probed1.observations.shape
            ply1_rows = torch.from_numpy(probed1.observations.reshape(games * k1, obs_size)).to(
                device, non_blocking=True
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits2, _ = network(ply1_rows)
            top_cols2 = torch.topk(logits2.float(), k=ply2_k, dim=-1).indices
            candidates2 = top_cols2.cpu().numpy().reshape(games, k1, ply2_k)

            probed2 = pool.probe2(candidates, candidates2)
            dead_branch = probed1.died[:, :, None] | probed2.died
            expected_v2 = _bag_expected_values(
                network,
                probed2.observations,
                device,
                use_bf16,
                fill_held_from_bag=True,
                dead_mask=dead_branch,
                risk_aversion=config.risk_aversion,
                mirror_values=config.mirror_values,
            )
            r2 = _step_reward(probed2.score_gain, probed2.fruit_count, reward)
            q2 = (
                r1[:, :, None]
                + reward.discount * (r2 + reward.discount * expected_v2)
                + config.prior_weight * priors[:, :, None]
            )
            q2 = np.where(dead_branch, DEAD_SCORE + config.prior_weight * priors[:, :, None], q2)
            q1 = q2.max(axis=2)

        targets = _q_to_policy_targets(candidates, q1, columns, target_temperature)
        if sample_temperature > 0:
            sample_probs = _q_to_policy_targets(candidates, q1, columns, sample_temperature)
            actions = np.array(
                [generator.choice(columns, p=row) for row in sample_probs], dtype=np.int64
            )
        else:
            best_idx = q1.argmax(axis=1)
            actions = candidates[np.arange(len(candidates)), best_idx]
        return actions, targets

    return choose_with_targets


def search_policy(
    pool: EnvPool,
    network: PolicyValueNet,
    device: torch.device,
    config: SearchConfig = SearchConfig(),
) -> Policy:
    """1-ply or 2-ply policy-pruned physics lookahead scored by the trained value head."""
    choose_with_targets = search_policy_with_targets(pool, network, device, config)

    def choose(observations: np.ndarray) -> np.ndarray:
        return choose_with_targets(observations)[0]

    return choose
