"""Builds the fixed boards every network's value and policy are measured on, held out from training.

A hand-built value picks the best of every column one drop ahead, so no trained network shapes the
boards, on fruit orders no training, test or evaluation game uses. Boards are taken at even steps
through those games, from the opening to the end.
Usage: cd learner; uv run suika-board-set --value <heuristic.json> --output <boards.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from suika_learner.env_pool import EnvPool
from suika_learner.evaluate import write_atomically
from suika_learner.expert_data import DEFAULT_COLUMNS
from suika_learner.heuristic_value import load_board_value
from suika_learner.log import Log
from suika_learner.model import PolicyValueNet, pick_device
from suika_learner.search import SearchConfig, search_policy
from suika_learner.starts import MIN_START_DROP, board_from_row

SOURCE = "board-set"
BOARD_COUNT = 256
# Fruit orders of the games the boards come from, outside every other range.
SOURCE_FIRST_SEED = 321_000
PICK_SEED = 29
GAMES = 64
WORKERS = 16
# A board is kept every this many drops, so one game gives boards far apart.
KEEP_EVERY = 10
MOST_DROPS = 600


def pick_boards(rows: np.ndarray, count: int, seed: int) -> np.ndarray:
    """`count` of the collected rows, the same ones every time, in their collected order."""
    if len(rows) < count:
        raise ValueError(f"only {len(rows)} boards collected, {count} wanted")
    picked = np.random.default_rng(seed).choice(len(rows), size=count, replace=False)
    return rows[np.sort(picked)]


def collect_rows(pool: EnvPool, choose, seeds: list[int]) -> np.ndarray:
    """The observation rows at every `KEEP_EVERY`th drop of one game per seed, to its death."""
    games = list(range(len(seeds)))
    observations = pool.reset(games, seeds)
    running = np.ones(len(seeds), dtype=bool)
    rows = []
    for drop in range(1, MOST_DROPS + 1):
        batch = pool.step(choose(observations))
        observations = batch.observations
        running &= ~batch.died
        if drop >= MIN_START_DROP and drop % KEEP_EVERY == 0:
            rows.append(observations[running].copy())
        finished = np.flatnonzero(batch.died).tolist()
        if finished:
            observations[finished] = pool.reset(finished, [-1] * len(finished))
        if not running.any():
            break
    return np.concatenate(rows)


def build_boards(value_path: Path, count: int, games: int, workers: int) -> list[dict]:
    device = pick_device()
    log = Log(echo=False)
    with EnvPool(workers, games // workers, DEFAULT_COLUMNS, log) as pool:
        # Never asked for a value, and with every column searched its column scores decide nothing.
        torch.manual_seed(PICK_SEED)
        network = PolicyValueNet(pool.layout).to(device).eval()
        config = SearchConfig(
            top_k=DEFAULT_COLUMNS,
            prior_weight=0.0,
            exact_planning=True,
            board_value=load_board_value(value_path),
        )
        choose = search_policy(pool, network, device, config)
        seeds = list(range(SOURCE_FIRST_SEED, SOURCE_FIRST_SEED + games))
        rows = collect_rows(pool, choose, seeds)
        layout = pool.layout
    return [
        {"board": board_from_row(row, layout.max_fruits, layout.fruit_fields)}
        for row in pick_boards(rows, count, PICK_SEED)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--value", type=Path, required=True, help="hand-built value weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boards", type=int, default=BOARD_COUNT)
    parser.add_argument("--games", type=int, default=GAMES)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    if args.boards < 1 or args.workers < 1 or args.games < args.workers:
        parser.error("--boards and --workers must be at least 1 and --games at least --workers")
    if args.games % args.workers:
        parser.error("--games must divide over --workers")
    boards = build_boards(args.value, args.boards, args.games, args.workers)
    write_atomically(json.dumps(boards) + "\n", args.output)
    Log().info(SOURCE, f"{len(boards)} boards written to {args.output}")


if __name__ == "__main__":
    main()
