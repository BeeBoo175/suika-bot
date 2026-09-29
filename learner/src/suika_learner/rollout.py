"""Collects practice: every game plays a fixed number of drops per round with the current policy.

The reward is one point per drop survived plus a small share of the game's points, scaled down so
the critic predicts numbers near one. A death ends an episode with nothing after it; a game cut off
at the drop cap did not end, so the critic's estimate of its final board stands in for the rest.
Advantages (how much better each drop turned out than the critic expected) use generalised
advantage estimation over each game's sequence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from suika_learner.env_pool import EnvPool
from suika_learner.model import PolicyValueNet
from suika_learner.starts import StartSampler


@dataclass(frozen=True)
class RewardConfig:
    discount: float = 0.997
    gae_lambda: float = 0.95
    # Points per drop are about ten; this weight rewards merges that clear and compact the pile.
    score_weight: float = 0.025
    death_penalty: float = 0.5
    clutter_penalty: float = 0.015
    clutter_threshold: int = 12
    # Values reach about 1 / (1 - discount) drops; scaled so the critic predicts numbers near one.
    reward_scale: float = 0.01
    max_episode_drops: int = 2000


@dataclass
class Rollout:
    observations: torch.Tensor  # [T, G, observation_size]
    actions: torch.Tensor  # [T, G] long
    log_probs: torch.Tensor  # [T, G]
    values: torch.Tensor  # [T, G]
    rewards: torch.Tensor  # [T, G]
    dones: torch.Tensor  # [T, G] bool: the episode ended after this drop
    last_values: torch.Tensor  # [G] critic's value of the board after the last drop


@dataclass
class EpisodeLog:
    """Episodes finished since the last read: how long they lasted and what they scored."""

    drops: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    capped: int = 0

    def take(self) -> EpisodeLog:
        taken = EpisodeLog(self.drops, self.scores, self.capped)
        self.drops, self.scores, self.capped = [], [], 0
        return taken


class Collector:
    def __init__(
        self,
        pool: EnvPool,
        network: PolicyValueNet,
        starts: StartSampler,
        reward: RewardConfig,
        device: torch.device,
        seed: int,
    ):
        self.pool = pool
        self.network = network
        self.starts = starts
        self.reward = reward
        self.device = device
        self.use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.next_seed = seed
        self.episodes = EpisodeLog()
        self.restart()

    def restart(self) -> None:
        """Starts every game afresh, after an evaluation used the workers for other games."""
        games = list(range(self.pool.size))
        self.observations = self.pool.reset(
            games, self._seeds(len(games)), self.starts.sample(len(games)), self._replacement
        )
        self.scores = np.zeros(self.pool.size)

    def _replacement(self) -> dict | None:
        return self.starts.sample(1)[0]

    def _seeds(self, count: int) -> list[int]:
        seeds = list(range(self.next_seed, self.next_seed + count))
        self.next_seed += count
        return seeds

    @torch.no_grad()
    def _act(self, observations: np.ndarray) -> tuple[torch.Tensor, ...]:
        rows = torch.from_numpy(observations).to(self.device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits, values = self.network(rows)
        logits = logits.float()
        values = values.float()
        distribution = torch.distributions.Categorical(logits=logits)
        actions = distribution.sample()
        return rows, actions, distribution.log_prob(actions), values

    @torch.no_grad()
    def _values(self, observations: np.ndarray) -> torch.Tensor:
        rows = torch.from_numpy(observations).to(self.device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            return self.network(rows)[1].float()

    def _finish_half(
        self,
        game_offset: int,
        batch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        config = self.reward
        end_offset = game_offset + len(batch.score_gain)
        self.scores[game_offset:end_offset] += batch.score_gain
        alive = (~batch.died).astype(np.float32)
        clutter = np.maximum(batch.fruit_count - config.clutter_threshold, 0) * (
            config.clutter_penalty
        )
        step_points = 1.0 + config.score_weight * batch.score_gain - clutter
        died_penalty = batch.died.astype(np.float32) * config.death_penalty
        rewards = (alive * step_points - died_penalty) * config.reward_scale
        capped = (batch.drops >= config.max_episode_drops) & ~batch.died
        rewards_t = torch.from_numpy(rewards.astype(np.float32)).to(self.device, non_blocking=True)
        if capped.any():
            rewards_t[capped] += config.discount * self._values(batch.observations[capped])
        done = batch.died | capped
        self.observations[game_offset:end_offset] = batch.observations
        ended_local = np.flatnonzero(done).tolist()
        if ended_local:
            ended_global = [game_offset + idx for idx in ended_local]
            self._end(ended_global, batch.drops[ended_local], capped[ended_local])
        return rewards_t, torch.from_numpy(done).to(self.device, non_blocking=True)

    def collect(self, steps: int) -> Rollout:
        self.network.eval()
        record: dict[str, list[torch.Tensor]] = {
            name: []
            for name in ("observations", "actions", "log_probs", "values", "rewards", "dones")
        }
        worker_count = getattr(self.pool, "worker_count", 1)
        if worker_count >= 2:
            mid_worker = worker_count // 2
            mid_game = mid_worker * self.pool.games_per_worker
            slice_a = slice(0, mid_worker)
            slice_b = slice(mid_worker, worker_count)
            for _ in range(steps):
                rows_a, act_a, logp_a, val_a = self._act(self.observations[:mid_game])
                self.pool.step_start(slice_a, act_a.cpu().numpy())

                rows_b, act_b, logp_b, val_b = self._act(self.observations[mid_game:])
                self.pool.step_start(slice_b, act_b.cpu().numpy())

                batch_a = self.pool.step_finish(slice_a)
                rew_a, done_a = self._finish_half(0, batch_a)

                batch_b = self.pool.step_finish(slice_b)
                rew_b, done_b = self._finish_half(mid_game, batch_b)

                for name, value in (
                    ("observations", torch.cat([rows_a, rows_b], dim=0)),
                    ("actions", torch.cat([act_a, act_b], dim=0)),
                    ("log_probs", torch.cat([logp_a, logp_b], dim=0)),
                    ("values", torch.cat([val_a, val_b], dim=0)),
                    ("rewards", torch.cat([rew_a, rew_b], dim=0)),
                    ("dones", torch.cat([done_a, done_b], dim=0)),
                ):
                    record[name].append(value)
        else:
            for _ in range(steps):
                rows, actions, log_probs, values = self._act(self.observations)
                batch = self.pool.step(actions.cpu().numpy())
                rewards, dones = self._finish_half(0, batch)
                for name, value in (
                    ("observations", rows),
                    ("actions", actions),
                    ("log_probs", log_probs),
                    ("values", values),
                    ("rewards", rewards),
                    ("dones", dones),
                ):
                    record[name].append(value)
        return Rollout(
            **{name: torch.stack(values) for name, values in record.items()},
            last_values=self._values(self.observations),
        )

    def _end(self, games: list[int], drops: np.ndarray, capped: np.ndarray) -> None:
        for idx, game in enumerate(games):
            self.episodes.drops.append(int(drops[idx]))
            self.episodes.scores.append(float(self.scores[game]))
            self.episodes.capped += int(capped[idx])
            self.scores[game] = 0
        self.observations[games] = self.pool.reset(
            games, self._seeds(len(games)), self.starts.sample(len(games)), self._replacement
        )


def advantages(rollout: Rollout, reward: RewardConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimates [T, G] and the critic's targets (advantage + value)."""
    steps = rollout.rewards.shape[0]
    gae = torch.zeros_like(rollout.last_values)
    result = torch.zeros_like(rollout.rewards)
    for step in reversed(range(steps)):
        following = rollout.last_values if step == steps - 1 else rollout.values[step + 1]
        alive = (~rollout.dones[step]).float()
        delta = rollout.rewards[step] + reward.discount * following * alive - rollout.values[step]
        gae = delta + reward.discount * reward.gae_lambda * alive * gae
        result[step] = gae
    return result, result + rollout.values
