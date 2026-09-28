"""Plays a trained network against random columns on identical fruit sequences (slice 2's check).

Both players get the same seeds; each game runs until death or the drop cap. The report gives drops
survived and score for both, and the paired difference per seed with a bootstrap 95% interval. The
check passes when the interval for drops survived lies above zero.
Usage: cd learner; uv run suika-play-check --model ../.cache/models/imitation.pt
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from suika_learner.env_pool import EnvPool
from suika_learner.imitation import default_model
from suika_learner.log import Log
from suika_learner.model import load_network, pick_device

SOURCE = "play-check"
BOOTSTRAP_SAMPLES = 4000
SPARE_CORES = 2
Policy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class GameRecord:
    seed: int
    drops: int
    score: float
    capped: bool


def play(
    pool: EnvPool, policy: Policy, seeds: list[int], max_drops: int, log: Log
) -> list[GameRecord]:
    """Plays one game per seed with `policy`. Games that end early free their slot for the next
    seed; once every seed has a slot, idle slots play throwaway games that are not recorded."""
    queue = list(seeds)
    current: list[int | None] = []
    for _ in range(pool.size):
        current.append(queue.pop(0) if queue else None)
    throwaway = -1
    starting = [seed if seed is not None else throwaway for seed in current]
    observations = pool.reset(list(range(pool.size)), starting)
    scores = np.zeros(pool.size)
    records: list[GameRecord] = []
    while len(records) < len(seeds):
        batch = pool.step(policy(observations))
        observations = batch.observations
        scores += batch.score_gain
        finished = batch.died | (batch.drops >= max_drops)
        restart_games, restart_seeds = [], []
        for game in np.flatnonzero(finished).tolist():
            if current[game] is not None:
                records.append(
                    GameRecord(
                        current[game],
                        int(batch.drops[game]),
                        float(scores[game]),
                        not batch.died[game],
                    )
                )
            current[game] = queue.pop(0) if queue else None
            restart_games.append(game)
            restart_seeds.append(current[game] if current[game] is not None else throwaway)
            scores[game] = 0
        if restart_games:
            observations[restart_games] = pool.reset(restart_games, restart_seeds)
        if finished.any():
            log.info(SOURCE, f"{len(records)}/{len(seeds)} games done")
    return sorted(records, key=lambda record: record.seed)


def network_policy(model: Path) -> Policy:
    device = pick_device()
    network = load_network(model, device)

    @torch.no_grad()
    def choose(observations: np.ndarray) -> np.ndarray:
        logits, _ = network(torch.from_numpy(observations).to(device))
        return logits.argmax(-1).cpu().numpy()

    return choose


def random_policy(columns: int, seed: int) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda observations: rng.integers(0, columns, size=len(observations))


def paired_interval(differences: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(differences, size=(BOOTSTRAP_SAMPLES, len(differences)), replace=True)
    means = samples.mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def describe(name: str, records: list[GameRecord]) -> str:
    drops = np.array([record.drops for record in records])
    scores = np.array([record.score for record in records])
    capped = sum(record.capped for record in records)
    return (
        f"{name}: drops survived mean {drops.mean():.0f}, median {np.median(drops):.0f}, "
        f"10th percentile {np.percentile(drops, 10):.0f}; score mean {scores.mean():.0f}; "
        f"{capped} of {len(records)} reached the cap"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--seeds", type=int, default=64, help="games per player")
    parser.add_argument("--first-seed", type=int, default=100_000)
    parser.add_argument("--max-drops", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 4) - SPARE_CORES, 1))
    parser.add_argument("--games", type=int, default=2, help="games per worker")
    parser.add_argument("--log", type=Path, help="also append the log to this file")
    args = parser.parse_args()
    log = Log(args.log)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    policy = network_policy(args.model)
    with EnvPool(args.workers, args.games, policy_columns(args.model), log) as pool:
        log.info(SOURCE, f"network {args.model.name} on {len(seeds)} seeds")
        trained = play(pool, policy, seeds, args.max_drops, log)
        log.info(SOURCE, "random columns on the same seeds")
        baseline = play(pool, random_policy(pool.layout.columns, 0), seeds, args.max_drops, log)
    log.info(SOURCE, describe("network", trained))
    log.info(SOURCE, describe("random", baseline))
    differences = np.array([a.drops - b.drops for a, b in zip(trained, baseline, strict=True)])
    low, high = paired_interval(differences)
    verdict = "PASS" if low > 0 else "FAIL"
    log.info(
        SOURCE,
        f"network minus random, drops survived per seed: mean {differences.mean():+.0f} "
        f"[{low:+.0f}, {high:+.0f}]; check: {verdict}",
    )


def policy_columns(model: Path) -> int:
    saved = torch.load(model, map_location="cpu", weights_only=True)
    return saved["layout"]["columns"]


if __name__ == "__main__":
    main()
