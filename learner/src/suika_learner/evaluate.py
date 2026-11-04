"""Evaluates a network on held-out seeds with the play-time search and writes one line per game.

The defaults are the dev evaluation: seeds 300000-300511, exact planning, the 8x4 two-drop search,
risk aversion 0.3 and a cap of 2,000 drops. The number of workers sets how games share a search
batch, which changes individual games slightly, so compare networks at the same setting.
`--halves` plays equal shares of the seeds in separate processes at once. Beside the games a
`.meta.json` file records the settings, the network's checksum and the time taken.
Usage: cd learner; uv run suika-evaluate --model <best.pt> --output <games.jsonl>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import string
import subprocess
import sys
import time
from pathlib import Path

import torch

from suika_learner.env_pool import EnvPool
from suika_learner.heuristic_value import load_board_value
from suika_learner.log import Log
from suika_learner.model import PolicyValueNet, load_network, pick_device
from suika_learner.play_check import (
    GameRecord,
    Policy,
    greedy_policy,
    play,
    random_policy,
)
from suika_learner.search import SearchConfig, search_policy
from suika_learner.seed_ranges import DEV_FIRST_SEED

SOURCE = "evaluate"
DEV_GAMES = 512
DEFAULT_MAX_DROPS = 2_000
DEFAULT_PRIOR_WEIGHT = SearchConfig().prior_weight
GAMES_PER_WORKER = 2
LARGEST_PARTS = len(string.ascii_lowercase)


def write_atomically(text: str, path: Path) -> None:
    """Writes the file whole: a reader never sees a part of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f"{path.name}.part")
    unfinished.write_text(text, encoding="utf-8")
    unfinished.replace(path)


def write_games(records: list[GameRecord], path: Path) -> None:
    write_atomically("".join(json.dumps(record.as_row()) + "\n" for record in records), path)


def meta_path(output: Path) -> Path:
    return output.with_suffix(".meta.json")


def write_meta(args: argparse.Namespace, seconds: float, drops: int) -> None:
    """Records what produced the games of `args.output`, for the report and for reruns."""
    settings = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    meta = {
        **settings,
        "modelSha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "device": str(pick_device()),
        "seconds": seconds,
        "drops": drops,
    }
    write_atomically(json.dumps(meta, indent=2) + "\n", meta_path(args.output))


def part_ranges(first_seed: int, games: int, parts: int) -> list[tuple[int, int]]:
    """(first seed, games) of each of `parts` equal shares of the seeds."""
    share, extra = divmod(games, parts)
    ranges = []
    for part in range(parts):
        count = share + (1 if part < extra else 0)
        ranges.append((first_seed, count))
        first_seed += count
    return ranges


def part_commands(args: argparse.Namespace) -> list[tuple[Path, list[str]]]:
    """The output and command of each separate process of a `--halves` evaluation."""
    commands = []
    ranges = part_ranges(args.first_seed, args.games, args.halves)
    for letter, (first_seed, games) in zip(string.ascii_lowercase, ranges, strict=False):
        output = args.output.with_name(f"{args.output.stem}-{letter}{args.output.suffix}")
        flags = {
            "--model": args.model,
            "--output": output,
            "--first-seed": first_seed,
            "--games": games,
            "--max-drops": args.max_drops,
            "--top-k": args.top_k,
            "--ply2-k": args.ply2_k,
            "--risk-aversion": args.risk_aversion,
            "--prior-weight": args.prior_weight,
            "--workers": args.workers,
        }
        command = [sys.executable, "-m", "suika_learner.evaluate"]
        for flag, value in flags.items():
            command.extend((flag, str(value)))
        command.append("--exact-planning" if args.exact_planning else "--no-exact-planning")
        if args.board_value:
            command.extend(("--board-value", str(args.board_value)))
        if args.random:
            command.append("--random")
        commands.append((output, command))
    return commands


def run_parts(args: argparse.Namespace) -> None:
    """Runs the shares at once and joins their games into `args.output` only if all succeed."""
    started = time.monotonic()
    commands = part_commands(args)
    processes = [subprocess.Popen(command) for _, command in commands]
    codes = [process.wait() for process in processes]
    if any(codes):
        raise SystemExit(f"evaluation part failed (exit codes {codes}); {args.output} not written")
    lines = "".join(output.read_text(encoding="utf-8") for output, _ in commands)
    drops = sum(json.loads(line)["drops"] for line in lines.splitlines())
    write_meta(args, time.monotonic() - started, drops)
    write_atomically(lines, args.output)


def build_policy(
    args: argparse.Namespace, pool: EnvPool, network: PolicyValueNet, device: torch.device
) -> Policy:
    if args.random:
        return random_policy(network.layout.columns, args.first_seed)
    if args.top_k == 0:
        return greedy_policy(network, device)
    config = SearchConfig(
        top_k=args.top_k,
        ply2_top_k=args.ply2_k,
        prior_weight=args.prior_weight,
        exact_planning=args.exact_planning,
        risk_aversion=args.risk_aversion,
        board_value=load_board_value(args.board_value) if args.board_value else None,
    )
    return search_policy(pool, network, device, config)


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="per-game JSON lines file")
    parser.add_argument("--first-seed", type=int, default=DEV_FIRST_SEED)
    parser.add_argument("--games", type=int, default=DEV_GAMES)
    parser.add_argument("--max-drops", type=int, default=DEFAULT_MAX_DROPS)
    parser.add_argument(
        "--top-k", type=int, default=8, help="first drops searched; 0 plays without search"
    )
    parser.add_argument("--ply2-k", type=int, default=4)
    parser.add_argument("--exact-planning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--risk-aversion", type=float, default=0.3)
    parser.add_argument("--prior-weight", type=float, default=DEFAULT_PRIOR_WEIGHT)
    parser.add_argument(
        "--board-value",
        type=Path,
        help="reference player: search with this hand-built value (heuristic_value.py) instead "
        "of the network's",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="reference player: random columns; the network only names the board layout",
    )
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument(
        "--halves", type=int, default=1, help="separate processes sharing the seeds"
    )
    parsed = parser.parse_args(arguments)
    if parsed.games < 1 or parsed.max_drops < 1 or parsed.workers < 1:
        parser.error("--games, --max-drops and --workers must be at least 1")
    if parsed.top_k < 0:
        parser.error("--top-k cannot be negative")
    if not 1 <= parsed.halves <= min(parsed.games, LARGEST_PARTS):
        parser.error(f"--halves must lie between 1 and the games, at most {LARGEST_PARTS}")
    return parsed


def main() -> None:
    args = parse_arguments()
    if args.halves > 1:
        run_parts(args)
        return
    started = time.monotonic()
    device = pick_device()
    network = load_network(args.model, device)
    log = Log(echo=False)
    seeds = list(range(args.first_seed, args.first_seed + args.games))
    with EnvPool(args.workers, GAMES_PER_WORKER, network.layout.columns, log) as pool:
        policy = build_policy(args, pool, network, device)
        records = play(pool, policy, seeds, args.max_drops, log)
    write_meta(args, time.monotonic() - started, sum(record.drops for record in records))
    write_games(records, args.output)
    mean = sum(record.score for record in records) / len(records)
    Log().info(SOURCE, f"{len(records)} games, mean score {mean:.0f}, written to {args.output}")


if __name__ == "__main__":
    main()
