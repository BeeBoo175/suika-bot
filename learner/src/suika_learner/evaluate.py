"""Evaluates a network on held-out seeds with the play-time search and writes one line per game.

The defaults are the dev evaluation: seeds 300000-300511, exact planning, the 8x4 two-drop search,
risk aversion 0.3 and a cap of 2,000 drops. The number of workers sets how games share a search
batch, which changes individual games slightly, so compare networks at the same setting.
Usage: cd learner; uv run suika-evaluate --model <best.pt> --output <games.jsonl>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from suika_learner.env_pool import EnvPool
from suika_learner.log import Log
from suika_learner.model import load_network, pick_device
from suika_learner.play_check import GameRecord, play
from suika_learner.search import SearchConfig, search_policy
from suika_learner.seed_ranges import DEV_FIRST_SEED

SOURCE = "evaluate"
DEV_GAMES = 512
DEFAULT_MAX_DROPS = 2_000
GAMES_PER_WORKER = 2


def write_games(records: list[GameRecord], path: Path) -> None:
    """Writes the per-game file whole: a reader never sees a part of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f"{path.name}.part")
    with unfinished.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.as_row()) + "\n")
    unfinished.replace(path)


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="per-game JSON lines file")
    parser.add_argument("--first-seed", type=int, default=DEV_FIRST_SEED)
    parser.add_argument("--games", type=int, default=DEV_GAMES)
    parser.add_argument("--max-drops", type=int, default=DEFAULT_MAX_DROPS)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--ply2-k", type=int, default=4)
    parser.add_argument("--exact-planning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--risk-aversion", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=22)
    parsed = parser.parse_args(arguments)
    if parsed.games < 1 or parsed.max_drops < 1 or parsed.workers < 1:
        parser.error("--games, --max-drops and --workers must be at least 1")
    return parsed


def main() -> None:
    args = parse_arguments()
    device = pick_device()
    network = load_network(args.model, device)
    log = Log(echo=False)
    config = SearchConfig(
        top_k=args.top_k,
        ply2_top_k=args.ply2_k,
        exact_planning=args.exact_planning,
        risk_aversion=args.risk_aversion,
    )
    seeds = list(range(args.first_seed, args.first_seed + args.games))
    with EnvPool(args.workers, GAMES_PER_WORKER, network.layout.columns, log) as pool:
        policy = search_policy(pool, network, device, config)
        records = play(pool, policy, seeds, args.max_drops, log)
    write_games(records, args.output)
    mean = sum(record.score for record in records) / len(records)
    Log().info(SOURCE, f"{len(records)} games, mean score {mean:.0f}, written to {args.output}")


if __name__ == "__main__":
    main()
