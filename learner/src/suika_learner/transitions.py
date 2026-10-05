"""N-step transitions for afterstate value learning: building them from recorded expert games and
from self-play segments, storing them in a ring buffer, and mirroring them left to right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from suika_learner.expert_data import ExpertData
from suika_learner.model import LEFT_WALL_INNER_X, RIGHT_WALL_INNER_X
from suika_learner.rollout import RewardConfig

MIRROR_AXIS_X = 0.5 * (LEFT_WALL_INNER_X + RIGHT_WALL_INNER_X)


def _cumulative_merge_table(size: int = 32) -> np.ndarray:
    """Cumulative merge score embodied in a fruit of type k (k=1..11, 0 for empty)."""
    table = np.zeros(size, dtype=np.float64)
    for tier in range(2, 12):
        table[tier] = 2.0 * table[tier - 1] + (tier * (tier - 1)) / 2.0
    return table


_CUMULATIVE_SCORE = _cumulative_merge_table()


@dataclass(frozen=True)
class TransitionBatch:
    obs: np.ndarray  # [N, obs_size] float32
    next_obs: np.ndarray  # [N, obs_size] float32 (n-step ahead observation)
    returns_n: np.ndarray  # [N] float32 (n-step discounted reward sum)
    gamma_n: np.ndarray  # [N] float32 (0.0 if terminal within n steps, else discount**k)


def _board_score_potential(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    types = np.clip(slots[:, :, 0].astype(np.int32), 0, len(_CUMULATIVE_SCORE) - 1)
    return _CUMULATIVE_SCORE[types].sum(axis=1)


def _board_fruit_counts(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    return (slots[:, :, 0] > 0).sum(axis=1)


def build_nstep_episode(
    obs_seq: np.ndarray,
    next_obs_seq: np.ndarray,
    rew_seq: np.ndarray,
    died_seq: np.ndarray,
    n_step: int,
    discount: float,
) -> TransitionBatch:
    """Computes exact n-step (s_t, R_n, s_{t+k}, gamma^k) transitions for one episode."""
    length = len(rew_seq)
    returns_n = np.zeros(length, dtype=np.float32)
    gamma_n = np.zeros(length, dtype=np.float32)
    boot_obs = np.zeros_like(obs_seq)
    for t in range(length):
        acc = 0.0
        pow_g = 1.0
        end = min(t + n_step, length)
        terminated = False
        for k in range(t, end):
            acc += pow_g * float(rew_seq[k])
            pow_g *= discount
            if died_seq[k]:
                terminated = True
                break
        returns_n[t] = acc
        if not terminated:
            gamma_n[t] = pow_g
            boot_obs[t] = next_obs_seq[end - 1]
    return TransitionBatch(obs_seq, boot_obs, returns_n, gamma_n)


def extract_grandmaster_transitions(
    data: ExpertData, reward: RewardConfig | None = None, n_step: int = 20
) -> TransitionBatch:
    """Builds exact n-step transitions with merge-score rewards from recorded expert games."""
    reward = reward or RewardConfig()
    n = len(data.observations)
    layout = data.layout
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = data.games[:-1] == data.games[1:]

    next_obs = np.empty_like(data.observations)
    next_obs[:-1] = data.observations[1:]
    next_obs[-1] = data.observations[-1]
    next_obs[~same_next] = 0.0

    pot_now = _board_score_potential(data.observations, layout.max_fruits, layout.fruit_fields)
    pot_next = _board_score_potential(next_obs, layout.max_fruits, layout.fruit_fields)
    held_idx = layout.max_fruits * layout.fruit_fields
    held_types = np.clip(
        data.observations[:, held_idx].astype(np.int32), 0, len(_CUMULATIVE_SCORE) - 1
    )
    raw_delta = pot_next - pot_now - _CUMULATIVE_SCORE[held_types]
    score_gain = np.where(raw_delta < -1000.0, 66.0, np.maximum(raw_delta, 0.0))

    counts_next = _board_fruit_counts(next_obs, layout.max_fruits, layout.fruit_fields)
    clutter = np.maximum(counts_next - reward.clutter_threshold, 0) * reward.clutter_penalty
    alive_r = (1.0 + reward.score_weight * score_gain - clutter) * reward.reward_scale
    death_r = -reward.death_penalty * reward.reward_scale
    step_rewards = np.where(same_next, alive_r, death_r).astype(np.float32)
    step_died = ~same_next

    # Split into contiguous game segments and compute exact n-step returns per game.
    boundaries = np.flatnonzero(~same_next) + 1
    starts = np.concatenate([[0], boundaries[:-1]])
    parts = [
        build_nstep_episode(
            data.observations[s:e],
            next_obs[s:e],
            step_rewards[s:e],
            step_died[s:e],
            n_step,
            reward.discount,
        )
        for s, e in zip(starts.tolist(), boundaries.tolist(), strict=True)
        if e > s
    ]
    return TransitionBatch(
        obs=np.concatenate([p.obs for p in parts], axis=0),
        next_obs=np.concatenate([p.next_obs for p in parts], axis=0),
        returns_n=np.concatenate([p.returns_n for p in parts], axis=0),
        gamma_n=np.concatenate([p.gamma_n for p in parts], axis=0),
    )


class TransitionBuffer:
    """Fixed-capacity ring buffer storing off-policy n-step transitions."""

    def __init__(self, capacity: int, obs_size: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.returns_n = np.zeros(capacity, dtype=np.float32)
        self.gamma_n = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def add(self, batch: TransitionBatch) -> None:
        count = len(batch.returns_n)
        if count == 0:
            return
        if count >= self.capacity:
            sl = slice(count - self.capacity, count)
            self.obs[:] = batch.obs[sl]
            self.next_obs[:] = batch.next_obs[sl]
            self.returns_n[:] = batch.returns_n[sl]
            self.gamma_n[:] = batch.gamma_n[sl]
            self.size = self.capacity
            self.cursor = 0
            return
        first = min(count, self.capacity - self.cursor)
        self.obs[self.cursor : self.cursor + first] = batch.obs[:first]
        self.next_obs[self.cursor : self.cursor + first] = batch.next_obs[:first]
        self.returns_n[self.cursor : self.cursor + first] = batch.returns_n[:first]
        self.gamma_n[self.cursor : self.cursor + first] = batch.gamma_n[:first]
        rem = count - first
        if rem > 0:
            self.obs[:rem] = batch.obs[first:]
            self.next_obs[:rem] = batch.next_obs[first:]
            self.returns_n[:rem] = batch.returns_n[first:]
            self.gamma_n[:rem] = batch.gamma_n[first:]
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, count: int, rng: np.random.Generator) -> TransitionBatch:
        idx = rng.integers(0, self.size, size=count)
        return TransitionBatch(
            obs=self.obs[idx],
            next_obs=self.next_obs[idx],
            returns_n=self.returns_n[idx],
            gamma_n=self.gamma_n[idx],
        )


def _mirror_obs_inplace(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> None:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    present = slots[:, :, 0] > 0
    slots[:, :, 1] = np.where(present, 2.0 * MIRROR_AXIS_X - slots[:, :, 1], slots[:, :, 1])
    obs[:, : max_fruits * fruit_fields] = slots.reshape(-1, max_fruits * fruit_fields)


def mirror_transitions(
    batch: TransitionBatch, max_fruits: int, fruit_fields: int, rng: np.random.Generator
) -> TransitionBatch:
    """Randomly horizontally mirrors 50% of transitions for exact left-right symmetry."""
    flip = rng.random(len(batch.returns_n)) < 0.5
    if not flip.any():
        return batch
    obs = batch.obs.copy()
    next_obs = batch.next_obs.copy()
    _mirror_obs_inplace(obs[flip], max_fruits, fruit_fields)
    _mirror_obs_inplace(next_obs[flip], max_fruits, fruit_fields)
    return TransitionBatch(obs, next_obs, batch.returns_n, batch.gamma_n)
