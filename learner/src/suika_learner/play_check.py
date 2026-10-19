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
import time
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
from suika_learner.starts import count_watermelons, fixed_late_starts

SOURCE = "play-check"
BOOTSTRAP_SAMPLES = 4000
SPARE_CORES = 2
THROWAWAY_SEED = -1
LATE_START_SEED = 7
SCORE_FAIL_UPPER_BOUND = 100.0
Policy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class GameRecord:
    seed: int
    drops: int
    score: float
    capped: bool
    watermelons: int = 0
    # Where the game went wrong, for diagnosis. Drops of 0 mean the event never happened.
    pair_merges: int = 0  # two watermelons merged into one
    first_melon_drop: int = 0
    first_melon_score: float = 0.0
    second_melon_drop: int = 0
    max_tier: int = 0  # the highest fruit type seen on the board
    final_fruits: int = 0
    final_min_y: float = 0.0  # extent of the last board's fruit
    final_max_y: float = 0.0

    def as_row(self) -> dict:
        """The record as one JSON line of a per-game evaluation file."""
        return {
            "seed": self.seed,
            "drops": self.drops,
            "score": self.score,
            "died": not self.capped,
            "watermelons": self.watermelons,
            "pairMerges": self.pair_merges,
            "firstMelonDrop": self.first_melon_drop,
            "firstMelonScore": self.first_melon_score,
            "secondMelonDrop": self.second_melon_drop,
            "maxTier": self.max_tier,
            "finalFruits": self.final_fruits,
            "finalMinY": self.final_min_y,
            "finalMaxY": self.final_max_y,
        }


def _board_summary(
    observations: np.ndarray, layout
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per game: highest fruit type, fruit count, and the lowest and highest fruit y."""
    slots = observations[:, : layout.max_fruits * layout.fruit_fields].reshape(
        len(observations), layout.max_fruits, layout.fruit_fields
    )
    occupied = slots[:, :, 0] > 0
    heights = slots[:, :, 2]
    lowest = np.where(occupied, heights, np.inf).min(axis=1)
    highest = np.where(occupied, heights, -np.inf).max(axis=1)
    empty = ~occupied.any(axis=1)
    return (
        slots[:, :, 0].max(axis=1).astype(np.int64),
        occupied.sum(axis=1),
        np.where(empty, 0.0, lowest),
        np.where(empty, 0.0, highest),
    )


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
    prev_melons = count_watermelons(observations, pool.layout)
    watermelons = np.zeros(pool.size, dtype=np.int64)
    pair_merges = np.zeros(pool.size, dtype=np.int64)
    first_melon_drop = np.zeros(pool.size, dtype=np.int64)
    first_melon_score = np.zeros(pool.size)
    second_melon_drop = np.zeros(pool.size, dtype=np.int64)
    max_tier = np.zeros(pool.size, dtype=np.int64)
    records: list[GameRecord] = []
    while len(records) < len(seeds):
        batch = pool.step(policy(observations))
        observations = batch.observations
        scores += batch.score_gain
        next_melons = count_watermelons(observations, pool.layout)
        # Watermelons only disappear by merging with each other. A second one that forms and merges
        # in the same drop lowers the count by one, so an odd decrease also counts as a formation.
        vanished = np.maximum(prev_melons - next_melons, 0)
        watermelons += np.maximum(next_melons - prev_melons, 0) + vanished % 2
        pair_merges += (vanished + 1) // 2
        prev_melons = next_melons
        first_now = (watermelons >= 1) & (first_melon_drop == 0)
        first_melon_drop[first_now] = batch.drops[first_now]
        first_melon_score[first_now] = scores[first_now]
        second_now = (watermelons >= 2) & (second_melon_drop == 0)
        second_melon_drop[second_now] = batch.drops[second_now]
        tier, fruits, lowest, highest = _board_summary(observations, pool.layout)
        max_tier = np.maximum(max_tier, tier)
        finished = np.flatnonzero(batch.died | (batch.drops >= max_drops)).tolist()
        for game in finished:
            if current[game] is not None:
                records.append(
                    GameRecord(
                        current[game],
                        int(batch.drops[game]),
                        float(scores[game]),
                        not batch.died[game],
                        int(watermelons[game]),
                        int(pair_merges[game]),
                        int(first_melon_drop[game]),
                        float(first_melon_score[game]),
                        int(second_melon_drop[game]),
                        int(max_tier[game]),
                        int(fruits[game]),
                        float(lowest[game]),
                        float(highest[game]),
                    )
                )
            current[game] = queue.pop(0) if queue else None
            scores[game] = 0
            watermelons[game] = 0
            pair_merges[game] = 0
            first_melon_drop[game] = 0
            first_melon_score[game] = 0.0
            second_melon_drop[game] = 0
            max_tier[game] = 0
        if finished:
            observations[finished] = reset(finished)
            prev_melons[finished] = count_watermelons(observations[finished], pool.layout)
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


def paired_p10_interval(
    player_values: np.ndarray, baseline_values: np.ndarray, seed: int = 0
) -> tuple[float, float, float]:
    """Paired bootstrap 95% interval for p10(player) - p10(baseline) over resampled seeds."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(player_values), size=(BOOTSTRAP_SAMPLES, len(player_values)))
    p10_diff = np.percentile(player_values[idx], 10, axis=1) - np.percentile(
        baseline_values[idx], 10, axis=1
    )
    point = float(np.percentile(player_values, 10) - np.percentile(baseline_values, 10))
    return point, float(np.percentile(p10_diff, 2.5)), float(np.percentile(p10_diff, 97.5))


def describe(name: str, records: list[GameRecord], wall_seconds: float | None = None) -> str:
    drops = np.array([record.drops for record in records])
    scores = np.array([record.score for record in records])
    melons = np.array([record.watermelons for record in records])
    capped = sum(record.capped for record in records)
    over_3k = int((scores >= 3000).sum())
    over_5500 = int((scores >= 5500).sum())
    melons_1 = int((melons >= 1).sum())
    melons_2 = int((melons >= 2).sum())
    timing = ""
    if wall_seconds is not None and drops.sum() > 0:
        ms_per_drop = (wall_seconds * 1000.0) / float(drops.sum())
        timing = f"; wall {wall_seconds:.1f}s ({ms_per_drop:.2f} ms/drop)"
    return (
        f"{name}: drops survived mean {drops.mean():.0f}, median {np.median(drops):.0f}, "
        f"p10 {np.percentile(drops, 10):.0f}, p90 {np.percentile(drops, 90):.0f}, "
        f"max {drops.max():.0f}; score mean {scores.mean():.0f}, median {np.median(scores):.0f}, "
        f"p10 {np.percentile(scores, 10):.0f}, p90 {np.percentile(scores, 90):.0f}, "
        f"max {scores.max():.0f}, >=3k {over_3k}/{len(records)}, "
        f">=5.5k {over_5500}/{len(records)}, "
        f"melons >=1 {melons_1}/{len(records)}, >=2 {melons_2}/{len(records)}; "
        f"{capped} of {len(records)} reached the cap{timing}"
    )


def score_verdict(low: float, high: float) -> str:
    if low > 0:
        return "PASS"
    if high < SCORE_FAIL_UPPER_BOUND:
        return "FAIL"
    return "UNCLEAR"


def compare(player: list[GameRecord], baseline: list[GameRecord]) -> str:
    drop_diffs = np.array([a.drops - b.drops for a, b in zip(player, baseline, strict=True)])
    drop_low, drop_high = paired_interval(drop_diffs)
    drop_verdict = "PASS" if drop_low > 0 else "FAIL"
    player_scores = np.array([a.score for a in player], dtype=np.float64)
    baseline_scores = np.array([b.score for b in baseline], dtype=np.float64)
    score_diffs = player_scores - baseline_scores
    score_low, score_high = paired_interval(score_diffs)
    verdict = score_verdict(score_low, score_high)
    p10_diff, p10_low, p10_high = paired_p10_interval(player_scores, baseline_scores)
    return (
        f"player minus baseline, score per game: mean {score_diffs.mean():+.0f} "
        f"[{score_low:+.0f}, {score_high:+.0f}] (score check: {verdict}); "
        f"p10 score: {p10_diff:+.0f} [{p10_low:+.0f}, {p10_high:+.0f}]; "
        f"drops survived per game: mean {drop_diffs.mean():+.0f} "
        f"[{drop_low:+.0f}, {drop_high:+.0f}] (drops check: {drop_verdict})"
    )


def _build_search_label(model_label: str, top_k: int, ply2_k: int) -> str:
    depth_tag = f"2-ply {top_k}x{ply2_k}" if ply2_k > 0 else f"1-ply top-{top_k}"
    return f"{model_label} ({depth_tag})"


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
        "--baseline-search-top-k",
        type=int,
        default=0,
        help="if > 0 with --baseline, run search_policy over the top-K ply-1 columns for baseline",
    )
    parser.add_argument(
        "--baseline-search-ply2-k",
        type=int,
        default=0,
        help="if > 0 with --baseline-search-top-k, expand top-K2 ply-2 follow-ups for baseline",
    )
    parser.add_argument(
        "--exact-planning",
        action="store_true",
        help="search from the exact world (speeds and contacts kept) instead of fruit at rest",
    )
    parser.add_argument(
        "--risk-aversion",
        type=float,
        default=0.0,
        help="share of the worst next-fruit answer mixed into a move's expected value (0 = plain)",
    )
    parser.add_argument(
        "--baseline-exact-planning",
        action="store_true",
        help="the same for the baseline's search",
    )
    parser.add_argument(
        "--baseline-prior-weight",
        type=float,
        default=0.02,
        help="policy log-prior tie-breaker weight during baseline search",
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
                    exact_planning=args.exact_planning,
                    risk_aversion=args.risk_aversion,
                ),
            )
            player_label = _build_search_label(model_label, args.search_top_k, args.search_ply2_k)
        else:
            player_policy = greedy_policy(networks, device, mirror_tta=args.mirror_tta)
            tta_tag = " (mirror-tta)" if args.mirror_tta else ""
            player_label = f"{model_label}{tta_tag}"
        log.info(SOURCE, f"player {player_label}: {args.seeds} empty and {args.late} late games")
        player_start = time.monotonic()
        player = play(pool, player_policy, seeds, args.max_drops, log, starts)
        player_seconds = time.monotonic() - player_start
        if args.baseline:
            baseline_net = load_network(args.baseline, device)
            if args.baseline_search_top_k > 0:
                baseline_policy = search_policy(
                    pool,
                    baseline_net,
                    device,
                    SearchConfig(
                        top_k=args.baseline_search_top_k,
                        ply2_top_k=args.baseline_search_ply2_k,
                        prior_weight=args.baseline_prior_weight,
                        exact_planning=args.baseline_exact_planning,
                    ),
                )
                baseline_name = _build_search_label(
                    args.baseline.name,
                    args.baseline_search_top_k,
                    args.baseline_search_ply2_k,
                )
            else:
                baseline_policy = greedy_policy(
                    baseline_net, device, mirror_tta=args.baseline_mirror_tta
                )
                base_tta = " (mirror-tta)" if args.baseline_mirror_tta else ""
                baseline_name = f"{args.baseline.name}{base_tta}"
        else:
            baseline_policy = random_policy(pool.layout.columns, 0)
            baseline_name = "random columns"
        log.info(SOURCE, f"baseline {baseline_name} on the same games")
        baseline_start = time.monotonic()
        baseline = play(pool, baseline_policy, seeds, args.max_drops, log, starts)
        baseline_seconds = time.monotonic() - baseline_start
    log.info(SOURCE, describe("player", player, player_seconds))
    log.info(SOURCE, describe("baseline", baseline, baseline_seconds))
    log.info(SOURCE, compare(player, baseline))


if __name__ == "__main__":
    main()
