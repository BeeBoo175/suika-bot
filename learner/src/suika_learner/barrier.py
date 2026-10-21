"""Measures whether a model can build a second watermelon from boards that already hold one.

Most games end after the first watermelon with a full board, and the games that go on to a second
one supply about half of all score. This check plays the model from the same recorded boards, each
holding exactly one watermelon, and reports the share that build another one. The start boards and
fruit sequences are fixed, so two models are compared on identical positions, and the outcome is
nearly yes or no, which makes it much less noisy than whole games.
Usage: cd learner; uv run suika-barrier --model ../.cache/models/imitation.pt --output out.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import DEFAULT_COLUMNS, ExpertData, default_dataset, load
from suika_learner.heuristic_value import load_weights
from suika_learner.log import Log
from suika_learner.model import load_network, pick_device
from suika_learner.play_check import GameRecord, play
from suika_learner.search import SearchConfig, search_policy
from suika_learner.starts import board_from_row, one_watermelon_rows

SOURCE = "barrier"
DEFAULT_STARTS = 128
START_PICK_SEED = 11
FIRST_GAME_SEED = 500_000
DEFAULT_MAX_DROPS = 300
DEFAULT_WORKERS = 22
GAMES_PER_WORKER = 2


def one_watermelon_starts(data: ExpertData, count: int, seed: int) -> list[dict]:
    """The same `count` recorded boards every time, each holding exactly one watermelon."""
    rows = one_watermelon_rows(data)
    if len(rows) < count:
        raise ValueError(f"only {len(rows)} recorded boards hold one watermelon, need {count}")
    picked = np.random.default_rng(seed).choice(len(rows), size=count, replace=False)
    return [
        {"board": board_from_row(rows[index], data.layout.max_fruits, data.layout.fruit_fields)}
        for index in sorted(picked)
    ]


def second_watermelon_rate(records: list[GameRecord]) -> float:
    """The share of games that built at least one more watermelon after their start board."""
    return sum(record.watermelons >= 1 for record in records) / len(records)


def write_records(records: list[GameRecord], output: Path) -> None:
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            row = record.as_row()
            handle.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=DEFAULT_STARTS)
    parser.add_argument("--max-drops", type=int, default=DEFAULT_MAX_DROPS)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--ply2-k", type=int, default=4)
    parser.add_argument("--risk", type=float, default=0.3)
    parser.add_argument(
        "--mirror-values",
        action="store_true",
        help="score every board as the mean of its value and its mirror image's",
    )
    parser.add_argument(
        "--deep-moves",
        type=int,
        default=0,
        help="re-rank this many first drops with a third drop on watermelon boards (0 = off)",
    )
    parser.add_argument("--deep-ply2-k", type=int, default=3)
    parser.add_argument(
        "--heuristic-weights",
        type=Path,
        help="score boards with this linear heuristic value instead of the network",
    )
    parser.add_argument("--deep-ply3-k", type=int, default=3)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--no-exact-planning", action="store_true")
    args = parser.parse_args()
    log = Log(echo=False)
    device = pick_device()
    network = load_network(args.model, device)
    starts = one_watermelon_starts(
        load(default_dataset(DEFAULT_COLUMNS)), args.starts, START_PICK_SEED
    )
    seeds = [FIRST_GAME_SEED + index for index in range(len(starts))]
    config = SearchConfig(
        top_k=args.top_k,
        ply2_top_k=args.ply2_k,
        exact_planning=not args.no_exact_planning,
        risk_aversion=args.risk,
        mirror_values=args.mirror_values,
        deep_moves=args.deep_moves,
        deep_ply2_k=args.deep_ply2_k,
        deep_ply3_k=args.deep_ply3_k,
        heuristic_weights=(
            None
            if args.heuristic_weights is None
            else tuple(load_weights(args.heuristic_weights).tolist())
        ),
    )
    with EnvPool(args.workers, GAMES_PER_WORKER, network.layout.columns, log) as pool:
        policy = search_policy(pool, network, device, config)
        records = play(
            pool, policy, seeds, args.max_drops, log, dict(zip(seeds, starts, strict=True))
        )
    write_records(records, args.output)
    mean_score = sum(record.score for record in records) / len(records)
    print(
        f"{len(records)} starts: second watermelon {second_watermelon_rate(records):.1%}, "
        f"mean score {mean_score:.0f}"
    )


if __name__ == "__main__":
    main()
