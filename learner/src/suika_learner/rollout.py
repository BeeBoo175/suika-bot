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
    discount: float = 0.995
    gae_lambda: float = 0.95
    # Points per drop are about ten; this weight makes them worth about a tenth of surviving.
    score_weight: float = 0.01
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
        rows = torch.from_numpy(observations).to(self.device)
        logits, values = self.network(rows)
        distribution = torch.distributions.Categorical(logits=logits)
        actions = distribution.sample()
        return rows, actions, distribution.log_prob(actions), values

    @torch.no_grad()
    def _values(self, observations: np.ndarray) -> torch.Tensor:
        return self.network(torch.from_numpy(observations).to(self.device))[1]

    def collect(self, steps: int) -> Rollout:
        self.network.eval()
        record: dict[str, list[torch.Tensor]] = {
            name: []
            for name in ("observations", "actions", "log_probs", "values", "rewards", "dones")
        }
        config = self.reward
        for _ in range(steps):
            rows, actions, log_probs, values = self._act(self.observations)
            batch = self.pool.step(actions.cpu().numpy())
            self.scores += batch.score_gain
            rewards = (1.0 + config.score_weight * batch.score_gain) * config.reward_scale
            capped = (batch.drops >= config.max_episode_drops) & ~batch.died
            rewards = torch.from_numpy(rewards.astype(np.float32)).to(self.device)
            if capped.any():
                rewards[capped] += config.discount * self._values(batch.observations[capped])
            done = batch.died | capped
            for name, value in (
                ("observations", rows),
                ("actions", actions),
                ("log_probs", log_probs),
                ("values", values),
                ("rewards", rewards),
                ("dones", torch.from_numpy(done).to(self.device)),
            ):
                record[name].append(value)
            self.observations = batch.observations
            ended = np.flatnonzero(done).tolist()
            if ended:
                self._end(ended, batch.drops, capped)
        return Rollout(
            **{name: torch.stack(values) for name, values in record.items()},
            last_values=self._values(self.observations),
        )

    def _end(self, games: list[int], drops: np.ndarray, capped: np.ndarray) -> None:
        for game in games:
            self.episodes.drops.append(int(drops[game]))
            self.episodes.scores.append(float(self.scores[game]))
            self.episodes.capped += int(capped[game])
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
