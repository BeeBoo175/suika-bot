"""How often each first move leads to the second watermelon, measured by playing it out.

For boards that already hold one watermelon, every candidate column the network proposes is played
as the first move, and the game then continues with a fast search for a fixed number of drops,
many times with different fruit futures. The share of playouts that make a fruit above the
watermelon (the blueberry that exists only after two watermelons merged) is the label: a measure
of the barrier itself, not of an estimated value. The boards are set up with the fruit the original
player held and the next fruit, using the seed table of `relabel_expert`.
Usage: cd learner; uv run python -m suika_learner.playout_labels --model best.pt --output F.npz
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import DEFAULT_COLUMNS, default_dataset, load
from suika_learner.expert_labels import approach_window_rows
from suika_learner.log import Log
from suika_learner.model import WATERMELON_TYPE, load_network, pick_device
from suika_learner.relabel_expert import seeds_by_first_two_fruit
from suika_learner.rollout import RewardConfig
from suika_learner.search import SearchConfig, search_policy
from suika_learner.starts import board_from_row

SOURCE = "playout"
CANDIDATES = 6
PLAYOUTS = 12
HORIZON = 150
APPROACH_WINDOW = 150
BARRIER_TIER = WATERMELON_TYPE + 1
THROWAWAY_SEED = -1


def candidate_columns(network, rows: np.ndarray, device: torch.device, count: int) -> np.ndarray:
    """The network's top `count` columns for each board, best first."""
    with torch.no_grad():
        logits, _ = network(torch.from_numpy(rows).to(device))
    return torch.topk(logits.float(), k=count, dim=-1).indices.cpu().numpy()


def separation(shares: np.ndarray, chosen: np.ndarray) -> dict[str, float]:
    """How much the first move matters.

    `shares` is [boards, candidates] of playout success shares, and `chosen` the index of the
    network's own pick (0 when it picks its first candidate).
    """
    best = shares.max(axis=1)
    own = shares[np.arange(len(shares)), chosen]
    return {
        "mean_best_share": float(best.mean()),
        "mean_own_share": float(own.mean()),
        "mean_range": float((best - shares.min(axis=1)).mean()),
        "boards_where_another_move_is_better": float((best > own + 1e-9).mean()),
    }


def run_playouts(
    boards: np.ndarray,
    columns: np.ndarray,
    pool: EnvPool,
    policy,
    layout,
    generator,
    log: Log,
    playouts: int = PLAYOUTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Successes and playout counts [boards, candidates] for every board and first column."""
    seed_table = seeds_by_first_two_fruit()
    tail = layout.max_fruits * layout.fruit_fields
    wanted = [(int(row[tail]), int(row[tail + 1])) for row in boards]
    tasks = deque(
        (b, c, k)
        for b in range(len(boards))
        for c in range(columns.shape[1])
        for k in range(playouts)
    )
    wins = np.zeros(columns.shape, dtype=np.int64)
    plays = np.zeros(columns.shape, dtype=np.int64)
    size = layout.max_fruits * layout.fruit_fields
    current: list[tuple[int, int, int] | None] = [None] * pool.size
    steps = [0] * pool.size
    top = [0] * pool.size
    observations = np.zeros((pool.size, layout.observation_size), dtype=np.float32)

    def idle(slot: int) -> None:
        """Keeps a slot without a task alive on a throwaway game; the search probes every slot."""
        current[slot] = None
        observations[slot] = pool.reset([slot], [THROWAWAY_SEED], [None])[0]

    def start(slot: int) -> None:
        if not tasks:
            idle(slot)
            return
        board, candidate, _ = tasks.popleft()
        current[slot] = (board, candidate, 0)
        steps[slot], top[slot] = 0, 0
        seed = int(generator.choice(seed_table[wanted[board]]))
        start_board = {
            "board": board_from_row(boards[board], layout.max_fruits, layout.fruit_fields)
        }
        observations[slot] = pool.reset([slot], [seed], [start_board])[0]

    for slot in range(pool.size):
        start(slot)
    active = sum(task is not None for task in current)
    while active > 0:
        actions = policy(observations)
        for slot, task in enumerate(current):
            if task is not None and steps[slot] == 0:
                actions[slot] = columns[task[0], task[1]]
        batch = pool.step(actions)
        observations = batch.observations
        tiers = (
            observations[:, :size].reshape(pool.size, layout.max_fruits, -1)[:, :, 0].max(axis=1)
        )
        for slot, task in enumerate(current):
            if task is None:
                if batch.died[slot]:
                    idle(slot)
                continue
            steps[slot] += 1
            top[slot] = max(top[slot], int(tiers[slot]))
            done = batch.died[slot] or steps[slot] >= HORIZON or top[slot] >= BARRIER_TIER
            if done:
                board, candidate, _ = task
                plays[board, candidate] += 1
                wins[board, candidate] += int(top[slot] >= BARRIER_TIER)
                start(slot)
                if current[slot] is None:
                    active -= 1
        log.info(SOURCE, f"{int(plays.sum())}/{plays.size * playouts} playouts")
    return wins, plays


def informative_boards(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Boards (and their candidate columns) of an earlier labelling whose pooled share is mixed."""
    earlier = np.load(path)
    pooled = (earlier["shares"] * earlier["plays"]).sum(axis=1) / earlier["plays"].sum(axis=1)
    keep = (pooled > 0.05) & (pooled < 0.95)
    return earlier["boards"][keep], earlier["columns"][keep]


def load_boards(path: Path | None, limit: int, layout_data) -> np.ndarray:
    """Approach-window solo expert boards, plus traced boards when a file is given."""
    approach = approach_window_rows(layout_data, APPROACH_WINDOW)
    expert = layout_data.observations[np.flatnonzero(approach)]
    rng = np.random.default_rng(0)
    parts = [expert[rng.choice(len(expert), size=min(limit, len(expert)), replace=False)]]
    if path is not None:
        traced = np.load(path)["boards"]
        parts.append(traced[rng.choice(len(traced), size=min(limit, len(traced)), replace=False)])
    return np.concatenate(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--traced", type=Path, help="traced-boards.npz of behavior_gap.py")
    parser.add_argument("--boards", type=int, default=100, help="boards from each source")
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--playouts", type=int, default=PLAYOUTS, help="playouts per first move")
    parser.add_argument(
        "--resample",
        type=Path,
        help="labels of an earlier run; only its boards whose success share was neither near 0 "
        "nor near 1 are played again, with the same candidate columns",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log = Log(args.output.with_suffix(".log"))
    device = pick_device()
    network = load_network(args.model, device)
    data = load(default_dataset(DEFAULT_COLUMNS))
    if args.resample is not None:
        boards, columns = informative_boards(args.resample)
    else:
        boards = load_boards(args.traced, args.boards, data)
        columns = candidate_columns(network, boards, device, CANDIDATES)
    config = SearchConfig(top_k=4, ply2_top_k=0, exact_planning=True, reward=RewardConfig())
    generator = np.random.default_rng(1)
    with EnvPool(args.workers, 2, network.layout.columns, log) as pool:
        policy = search_policy(pool, network, device, config)
        wins, plays = run_playouts(
            boards, columns, pool, policy, network.layout, generator, log, args.playouts
        )
    shares = wins / np.maximum(plays, 1)
    np.savez_compressed(args.output, boards=boards, columns=columns, shares=shares, plays=plays)
    summary = separation(shares, np.zeros(len(shares), dtype=np.int64))
    log.info(SOURCE, f"finished: {len(boards)} boards; {summary}")
    print(summary)


if __name__ == "__main__":
    main()
