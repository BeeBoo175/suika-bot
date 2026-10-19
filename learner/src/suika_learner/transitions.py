"""N-step transitions for afterstate value learning: building them from recorded expert games and
from self-play segments, storing them in a ring buffer, and mirroring them left to right.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from suika_learner.expert_data import ExpertData
from suika_learner.model import LEFT_WALL_INNER_X, RIGHT_WALL_INNER_X, WATERMELON_TYPE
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
    policy_targets: np.ndarray | None = None  # [N, columns] float32 search targets
    has_policy_target: np.ndarray | None = None  # [N] bool mask (True on self-play rows)
    # [N] float32: 1 when a watermelon forms within the next drops, 0 when it does not, -1 unknown.
    melon_soon: np.ndarray | None = None


def _board_score_potential(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    types = np.clip(slots[:, :, 0].astype(np.int32), 0, len(_CUMULATIVE_SCORE) - 1)
    return _CUMULATIVE_SCORE[types].sum(axis=1)


def _board_fruit_counts(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    return (slots[:, :, 0] > 0).sum(axis=1)


def _watermelon_counts(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    return (slots[:, :, 0] == WATERMELON_TYPE).sum(axis=1)


def melon_labels(
    obs_seq: np.ndarray,
    next_obs_seq: np.ndarray,
    died_seq: np.ndarray,
    horizon: int,
    max_fruits: int,
    fruit_fields: int,
) -> np.ndarray:
    """Whether a watermelon forms within `horizon` drops of each step of one episode segment.

    A step whose window runs past the segment's end without a watermelon or a death is unknown
    (-1), because what came after was not recorded.
    """
    length = len(died_seq)
    formed = _watermelon_counts(next_obs_seq, max_fruits, fruit_fields) > _watermelon_counts(
        obs_seq, max_fruits, fruit_fields
    )
    labels = np.full(length, -1.0, dtype=np.float32)
    for t in range(length):
        window = slice(t, t + horizon)
        if formed[window].any():
            labels[t] = 1.0
        elif t + horizon <= length or died_seq[window].any():
            labels[t] = 0.0
    return labels


def with_melon_labels(
    batch: TransitionBatch,
    next_obs_seq: np.ndarray,
    died_seq: np.ndarray,
    horizon: int,
    max_fruits: int,
    fruit_fields: int,
) -> TransitionBatch:
    """The episode's transitions with their watermelon-soon labels attached."""
    labels = melon_labels(batch.obs, next_obs_seq, died_seq, horizon, max_fruits, fruit_fields)
    return replace(batch, melon_soon=labels)


def pair_merge_game_rows(data: ExpertData) -> np.ndarray:
    """Indices of the recorded rows whose game merged a watermelon pair (a fruit above the
    watermelon tier only exists after two watermelons merged)."""
    layout = data.layout
    slots = data.observations[:, : layout.max_fruits * layout.fruit_fields]
    types = slots.reshape(len(data.observations), layout.max_fruits, layout.fruit_fields)[:, :, 0]
    merged_games = np.unique(data.games[types.max(axis=1) > WATERMELON_TYPE])
    return np.flatnonzero(np.isin(data.games, merged_games))


def repeat_rows(batch: TransitionBatch, rows: np.ndarray, extra_copies: int) -> TransitionBatch:
    """The batch with the given rows added `extra_copies` more times, so they are drawn that much
    more often when batches are sampled uniformly."""
    if extra_copies <= 0 or len(rows) == 0:
        return batch
    order = np.concatenate([np.arange(len(batch.returns_n)), np.tile(rows, extra_copies)])
    return replace(
        batch,
        obs=batch.obs[order],
        next_obs=batch.next_obs[order],
        returns_n=batch.returns_n[order],
        gamma_n=batch.gamma_n[order],
        policy_targets=None if batch.policy_targets is None else batch.policy_targets[order],
        has_policy_target=None
        if batch.has_policy_target is None
        else batch.has_policy_target[order],
        melon_soon=None if batch.melon_soon is None else batch.melon_soon[order],
    )


def build_nstep_episode(
    obs_seq: np.ndarray,
    next_obs_seq: np.ndarray,
    rew_seq: np.ndarray,
    died_seq: np.ndarray,
    n_step: int,
    discount: float,
    policy_targets_seq: np.ndarray | None = None,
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
    has_target = np.ones(length, dtype=bool) if policy_targets_seq is not None else None
    return TransitionBatch(obs_seq, boot_obs, returns_n, gamma_n, policy_targets_seq, has_target)


def extract_grandmaster_transitions(
    data: ExpertData,
    reward: RewardConfig | None = None,
    n_step: int = 20,
    melon_horizon: int = 0,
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
    parts = []
    for s, e in zip(starts.tolist(), boundaries.tolist(), strict=True):
        if e <= s:
            continue
        part = build_nstep_episode(
            data.observations[s:e],
            next_obs[s:e],
            step_rewards[s:e],
            step_died[s:e],
            n_step,
            reward.discount,
        )
        if melon_horizon > 0:
            part = with_melon_labels(
                part,
                next_obs[s:e],
                step_died[s:e],
                melon_horizon,
                layout.max_fruits,
                layout.fruit_fields,
            )
        parts.append(part)
    melon_soon = (
        np.concatenate([p.melon_soon for p in parts], axis=0) if melon_horizon > 0 else None
    )
    return TransitionBatch(
        obs=np.concatenate([p.obs for p in parts], axis=0),
        next_obs=np.concatenate([p.next_obs for p in parts], axis=0),
        returns_n=np.concatenate([p.returns_n for p in parts], axis=0),
        gamma_n=np.concatenate([p.gamma_n for p in parts], axis=0),
        melon_soon=melon_soon,
    )


class TransitionBuffer:
    """Fixed-capacity ring buffer storing off-policy n-step transitions."""

    def __init__(self, capacity: int, obs_size: int, columns: int = 0):
        self.capacity = capacity
        self.columns = columns
        self.obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.returns_n = np.zeros(capacity, dtype=np.float32)
        self.gamma_n = np.zeros(capacity, dtype=np.float32)
        self.policy_targets = (
            np.zeros((capacity, columns), dtype=np.float32) if columns > 0 else None
        )
        self.has_policy_target = np.zeros(capacity, dtype=bool) if columns > 0 else None
        self.melon_soon = np.full(capacity, -1.0, dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def _resolve_targets(self, batch: TransitionBatch) -> tuple[np.ndarray, np.ndarray]:
        count = len(batch.returns_n)
        if batch.policy_targets is None:
            return np.zeros((count, self.columns), dtype=np.float32), np.zeros(count, dtype=bool)
        mask = (
            batch.has_policy_target
            if batch.has_policy_target is not None
            else np.ones(count, dtype=bool)
        )
        return batch.policy_targets, mask

    def add(self, batch: TransitionBatch) -> None:
        count = len(batch.returns_n)
        if count == 0:
            return
        targets_and_mask = self._resolve_targets(batch) if self.policy_targets is not None else None
        labels = (
            batch.melon_soon
            if batch.melon_soon is not None
            else np.full(count, -1.0, dtype=np.float32)
        )
        if count >= self.capacity:
            sl = slice(count - self.capacity, count)
            self.obs[:] = batch.obs[sl]
            self.next_obs[:] = batch.next_obs[sl]
            self.returns_n[:] = batch.returns_n[sl]
            self.gamma_n[:] = batch.gamma_n[sl]
            self.melon_soon[:] = labels[sl]
            if targets_and_mask is not None and self.policy_targets is not None:
                assert self.has_policy_target is not None
                self.policy_targets[:] = targets_and_mask[0][sl]
                self.has_policy_target[:] = targets_and_mask[1][sl]
            self.size = self.capacity
            self.cursor = 0
            return
        first = min(count, self.capacity - self.cursor)
        self.obs[self.cursor : self.cursor + first] = batch.obs[:first]
        self.next_obs[self.cursor : self.cursor + first] = batch.next_obs[:first]
        self.returns_n[self.cursor : self.cursor + first] = batch.returns_n[:first]
        self.gamma_n[self.cursor : self.cursor + first] = batch.gamma_n[:first]
        self.melon_soon[self.cursor : self.cursor + first] = labels[:first]
        if targets_and_mask is not None and self.policy_targets is not None:
            assert self.has_policy_target is not None
            self.policy_targets[self.cursor : self.cursor + first] = targets_and_mask[0][:first]
            self.has_policy_target[self.cursor : self.cursor + first] = targets_and_mask[1][:first]
        rem = count - first
        if rem > 0:
            self.obs[:rem] = batch.obs[first:]
            self.next_obs[:rem] = batch.next_obs[first:]
            self.returns_n[:rem] = batch.returns_n[first:]
            self.gamma_n[:rem] = batch.gamma_n[first:]
            self.melon_soon[:rem] = labels[first:]
            if targets_and_mask is not None and self.policy_targets is not None:
                assert self.has_policy_target is not None
                self.policy_targets[:rem] = targets_and_mask[0][first:]
                self.has_policy_target[:rem] = targets_and_mask[1][first:]
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, count: int, rng: np.random.Generator) -> TransitionBatch:
        idx = rng.integers(0, self.size, size=count)
        return TransitionBatch(
            obs=self.obs[idx],
            next_obs=self.next_obs[idx],
            returns_n=self.returns_n[idx],
            gamma_n=self.gamma_n[idx],
            policy_targets=self.policy_targets[idx] if self.policy_targets is not None else None,
            has_policy_target=(
                self.has_policy_target[idx] if self.has_policy_target is not None else None
            ),
            melon_soon=self.melon_soon[idx],
        )


def _mirror_obs_inplace(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> None:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    present = slots[:, :, 0] > 0
    slots[:, :, 1] = np.where(present, 2.0 * MIRROR_AXIS_X - slots[:, :, 1], slots[:, :, 1])
    obs[:, : max_fruits * fruit_fields] = slots.reshape(-1, max_fruits * fruit_fields)


def mirrored_rows(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    """A copy of the observation rows flipped left to right."""
    flipped = obs.copy()
    _mirror_obs_inplace(flipped, max_fruits, fruit_fields)
    return flipped


def mirror_transitions(
    batch: TransitionBatch, max_fruits: int, fruit_fields: int, rng: np.random.Generator
) -> TransitionBatch:
    """Randomly horizontally mirrors 50% of transitions for exact left-right symmetry."""
    flip = rng.random(len(batch.returns_n)) < 0.5
    if not flip.any():
        return batch
    obs = batch.obs.copy()
    next_obs = batch.next_obs.copy()
    obs_flipped = obs[flip]
    _mirror_obs_inplace(obs_flipped, max_fruits, fruit_fields)
    obs[flip] = obs_flipped
    next_flipped = next_obs[flip]
    _mirror_obs_inplace(next_flipped, max_fruits, fruit_fields)
    next_obs[flip] = next_flipped
    policy_targets = batch.policy_targets
    if policy_targets is not None:
        policy_targets = policy_targets.copy()
        policy_targets[flip] = policy_targets[flip, ::-1]
    return TransitionBatch(
        obs,
        next_obs,
        batch.returns_n,
        batch.gamma_n,
        policy_targets,
        batch.has_policy_target,
        batch.melon_soon,
    )
