"""Plays two players on identical fruit sequences and starting boards, and compares them.

The player is a saved network; the opponent is another saved network (`--baseline`) or random
columns. Every seed is played from an empty container, and `--late` more seeds start from fixed
recorded boards. Each game runs until death or the drop cap. The report gives drops survived and
score for both, and the paired difference per game with a bootstrap 95% interval; the check passes
when that interval for drops survived lies above zero.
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
from suika_learner.expert_data import DEFAULT_COLUMNS, default_dataset, load
from suika_learner.imitation import default_model
from suika_learner.log import Log
from suika_learner.model import (
    LEFT_WALL_INNER_X,
    RIGHT_WALL_INNER_X,
    PolicyValueNet,
    load_network,
    pick_device,
)
from suika_learner.search import SearchConfig, search_policy
from suika_learner.starts import fixed_late_starts

SOURCE = "play-check"
BOOTSTRAP_SAMPLES = 4000
SPARE_CORES = 2
THROWAWAY_SEED = -1
LATE_START_SEED = 7
Policy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class GameRecord:
    seed: int
    drops: int
    score: float
    capped: bool


def play(
    pool: EnvPool,
    policy: Policy,
    seeds: list[int],
    max_drops: int,
    log: Log,
    starts: dict[int, dict] | None = None,
) -> list[GameRecord]:
    """Plays one game per seed with `policy`, from `starts[seed]` when given. Games that end early
    free their slot for the next seed; once every seed has a slot, idle slots play throwaway games
    that are not recorded."""
    starts = starts or {}
    queue = list(seeds)
    current: list[int | None] = [queue.pop(0) if queue else None for _ in range(pool.size)]

    def reset(games: list[int]) -> np.ndarray:
        seeds_now = [current[g] if current[g] is not None else THROWAWAY_SEED for g in games]
        return pool.reset(games, seeds_now, [starts.get(seed) for seed in seeds_now])

    observations = reset(list(range(pool.size)))
    scores = np.zeros(pool.size)
    records: list[GameRecord] = []
    while len(records) < len(seeds):
        batch = pool.step(policy(observations))
        observations = batch.observations
        scores += batch.score_gain
        finished = np.flatnonzero(batch.died | (batch.drops >= max_drops)).tolist()
        for game in finished:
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
            scores[game] = 0
        if finished:
            observations[finished] = reset(finished)
            log.info(SOURCE, f"{len(records)}/{len(seeds)} games done")
    return sorted(records, key=lambda record: record.seed)


def greedy_policy(
    network: PolicyValueNet | list[PolicyValueNet],
    device: torch.device,
    mirror_tta: bool = False,
) -> Policy:
    """The network's (or ensemble's) highest-scoring column every drop, optionally mirror-TTA."""
    networks = network if isinstance(network, list) else [network]
    layout = networks[0].layout
    mirror_sum_x = LEFT_WALL_INNER_X + RIGHT_WALL_INNER_X

    @torch.no_grad()
    def choose(observations: np.ndarray) -> np.ndarray:
        if not mirror_tta:
            batch = torch.from_numpy(observations).to(device)
            logits_sum: torch.Tensor | None = None
            for net in networks:
                net.eval()
                logits, _ = net(batch)
                logits_sum = logits if logits_sum is None else logits_sum + logits
            assert logits_sum is not None
            return logits_sum.argmax(-1).cpu().numpy()
        flipped = observations.copy()
        slots = flipped[:, : layout.max_fruits * layout.fruit_fields].reshape(
            len(flipped), layout.max_fruits, layout.fruit_fields
        )
        occupied = slots[:, :, 0] > 0
        slots[:, :, 1] = np.where(occupied, mirror_sum_x - slots[:, :, 1], 0.0)
        both = torch.from_numpy(np.concatenate([observations, flipped], axis=0)).to(device)
        n = len(observations)
        logits_sum = None
        for net in networks:
            net.eval()
            logits, _ = net(both)
            sym = 0.5 * (logits[:n] + logits[n:].flip(dims=[-1]))
            logits_sum = sym if logits_sum is None else logits_sum + sym
        assert logits_sum is not None
        return logits_sum.argmax(-1).cpu().numpy()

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
    over_3k = int((scores >= 3000).sum())
    over_5500 = int((scores >= 5500).sum())
    return (
        f"{name}: drops survived mean {drops.mean():.0f}, median {np.median(drops):.0f}, "
        f"p10 {np.percentile(drops, 10):.0f}, p90 {np.percentile(drops, 90):.0f}, "
        f"max {drops.max():.0f}; score mean {scores.mean():.0f}, "
        f"p90 {np.percentile(scores, 90):.0f}, max {scores.max():.0f}, "
        f">=3k {over_3k}/{len(records)}, >=5.5k {over_5500}/{len(records)}; "
        f"{capped} of {len(records)} reached the cap"
    )


def compare(player: list[GameRecord], baseline: list[GameRecord]) -> str:
    differences = np.array([a.drops - b.drops for a, b in zip(player, baseline, strict=True)])
    low, high = paired_interval(differences)
    verdict = "PASS" if low > 0 else "FAIL"
    return (
        f"player minus baseline, drops survived per game: mean {differences.mean():+.0f} "
        f"[{low:+.0f}, {high:+.0f}]; check: {verdict}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        type=str,
        default=str(default_model()),
        help="checkpoint path, or comma-separated paths for a 0-ply logit ensemble",
    )
    parser.add_argument("--baseline", type=Path, help="a saved network; random columns if unset")
    parser.add_argument("--seeds", type=int, default=64, help="games from an empty container")
    parser.add_argument("--late", type=int, default=0, help="extra games from recorded boards")
    parser.add_argument("--first-seed", type=int, default=100_000)
    parser.add_argument("--max-drops", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 4) - SPARE_CORES, 1))
    parser.add_argument("--games", type=int, default=2, help="games per worker")
    parser.add_argument(
        "--search-top-k",
        type=int,
        default=0,
        help="if > 0, run policy+value physics lookahead over the top-K ply-1 policy columns",
    )
    parser.add_argument(
        "--search-ply2-k",
        type=int,
        default=0,
        help="if > 0 with --search-top-k, expand top-K2 ply-2 follow-ups for the known next fruit",
    )
    parser.add_argument(
        "--prior-weight",
        type=float,
        default=0.02,
        help="policy log-prior tie-breaker weight during search",
    )
    parser.add_argument(
        "--mirror-tta",
        action="store_true",
        help="average 0-ply logits with their left-right mirrored board",
    )
    parser.add_argument(
        "--baseline-mirror-tta",
        action="store_true",
        help="also enable mirror-tta for the baseline model",
    )
    parser.add_argument("--log", type=Path, help="also append the log to this file")
    args = parser.parse_args()
    log = Log(args.log)
    device = pick_device()
    model_paths = [Path(part.strip()) for part in args.model.split(",") if part.strip()]
    networks = [load_network(path, device) for path in model_paths]
    network = networks[0]
    model_label = "+".join(path.name for path in model_paths)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds + args.late))
    starts: dict[int, dict] = {}
    if args.late:
        boards = fixed_late_starts(
            load(default_dataset(DEFAULT_COLUMNS)), args.late, LATE_START_SEED
        )
        starts = dict(zip(seeds[args.seeds :], boards, strict=True))
    with EnvPool(args.workers, args.games, network.layout.columns, log) as pool:
        if args.search_top_k > 0:
            player_policy = search_policy(
                pool,
                network,
                device,
                SearchConfig(
                    top_k=args.search_top_k,
                    ply2_top_k=args.search_ply2_k,
                    prior_weight=args.prior_weight,
                ),
            )
            depth_tag = (
                f"2-ply {args.search_top_k}x{args.search_ply2_k}"
                if args.search_ply2_k > 0
                else f"1-ply top-{args.search_top_k}"
            )
            player_label = f"{model_label} ({depth_tag})"
        else:
            player_policy = greedy_policy(networks, device, mirror_tta=args.mirror_tta)
            tta_tag = " (mirror-tta)" if args.mirror_tta else ""
            player_label = f"{model_label}{tta_tag}"
        log.info(SOURCE, f"player {player_label}: {args.seeds} empty and {args.late} late games")
        player = play(pool, player_policy, seeds, args.max_drops, log, starts)
        if args.baseline:
            baseline_policy = greedy_policy(
                load_network(args.baseline, device), device, mirror_tta=args.baseline_mirror_tta
            )
            base_tta = " (mirror-tta)" if args.baseline_mirror_tta else ""
            baseline_name = f"{args.baseline.name}{base_tta}"
        else:
            baseline_policy = random_policy(pool.layout.columns, 0)
            baseline_name = "random columns"
        log.info(SOURCE, f"baseline {baseline_name} on the same games")
        baseline = play(pool, baseline_policy, seeds, args.max_drops, log, starts)
    log.info(SOURCE, describe("player", player))
    log.info(SOURCE, describe("baseline", baseline))
    log.info(SOURCE, compare(player, baseline))


if __name__ == "__main__":
    main()
