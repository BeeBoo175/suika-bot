"""Throughput check (slice 1 of the plan): how many drops per hour this machine plays.

Random columns in every game, finished games restarted at once, for a fixed time. The answer decides
whether reinforcement learning is affordable here: below about 2 million drops per hour it is not.
Random play dies early, on light boards; `--start-replay` and `--start-drop` start every game from
a recorded game's board instead, to measure the heavier late game.
Usage: cd learner; uv run suika-throughput --seconds 120
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from suika_learner.env_pool import REPO_ROOT, EnvPool
from suika_learner.log import Log

SOURCE = "throughput"
GATE_DROPS_PER_HOUR = 2_000_000
SECONDS_PER_HOUR = 3600
PROGRESS_EVERY_SECONDS = 10
DEFAULT_COLUMNS = 32
SPARE_CORES = 2


@dataclass(frozen=True)
class ThroughputResult:
    drops: int
    seconds: float
    finished_games: int
    finished_game_drops: list[int]

    @property
    def drops_per_hour(self) -> float:
        return self.drops / self.seconds * SECONDS_PER_HOUR


def _starts(count: int, replay: Path | None, drop: int) -> list[dict | None]:
    if replay is None:
        return [None] * count
    return [{"replay": str(replay), "drop": drop}] * count


def measure(
    pool: EnvPool,
    seconds: float,
    log: Log,
    replay: Path | None = None,
    start_drop: int = 0,
    seed: int = 0,
) -> ThroughputResult:
    rng = np.random.default_rng(seed)
    next_seed = 0

    def fresh_seeds(count: int) -> list[int]:
        nonlocal next_seed
        seeds = list(range(next_seed, next_seed + count))
        next_seed += count
        return seeds

    games = list(range(pool.size))
    pool.reset(games, fresh_seeds(pool.size), _starts(pool.size, replay, start_drop))
    drops = 0
    finished: list[int] = []
    started = time.monotonic()
    last_report = started
    while time.monotonic() - started < seconds:
        batch = pool.step(rng.integers(0, pool.layout.columns, size=pool.size))
        drops += pool.size
        over = np.flatnonzero(batch.died).tolist()
        if over:
            finished.extend(batch.drops[over].tolist())
            pool.reset(over, fresh_seeds(len(over)), _starts(len(over), replay, start_drop))
        now = time.monotonic()
        if now - last_report >= PROGRESS_EVERY_SECONDS:
            last_report = now
            rate = drops / (now - started) * SECONDS_PER_HOUR
            log.info(
                SOURCE,
                f"{drops} drops in {now - started:.0f} s ({rate:,.0f}/h), "
                f"{len(finished)} games over",
            )
    return ThroughputResult(drops, time.monotonic() - started, len(finished), finished)


def summary(result: ThroughputResult) -> str:
    lengths = np.asarray(result.finished_game_drops or [0])
    verdict = "PASS" if result.drops_per_hour >= GATE_DROPS_PER_HOUR else "FAIL"
    return (
        f"{result.drops} drops in {result.seconds:.0f} s = {result.drops_per_hour:,.0f} drops/h; "
        f"{result.finished_games} games over, drops per game median {np.median(lengths):.0f}, "
        f"mean {lengths.mean():.0f}; gate {GATE_DROPS_PER_HOUR:,}/h: {verdict}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 4) - SPARE_CORES, 1))
    parser.add_argument("--games", type=int, default=4, help="games per worker")
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMNS)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument(
        "--start-replay", type=Path, help="start every game from this replay's board"
    )
    parser.add_argument(
        "--start-drop", type=int, default=0, help="drops into the replay to start at"
    )
    parser.add_argument("--log", type=Path, help="also append the log to this file")
    args = parser.parse_args()

    log = Log(args.log)
    replay = (REPO_ROOT / args.start_replay).resolve() if args.start_replay else None
    log.info(
        SOURCE, f"starting {args.workers} workers x {args.games} games, {args.columns} columns"
    )
    with EnvPool(args.workers, args.games, args.columns, log) as pool:
        result = measure(pool, args.seconds, log, replay, args.start_drop)
    log.info(SOURCE, summary(result))


if __name__ == "__main__":
    main()
