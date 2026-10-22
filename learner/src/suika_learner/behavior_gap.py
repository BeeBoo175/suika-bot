"""Where the model's boards differ from the experts' in the stretch before the second watermelon.

The model plays games with the search; every tenth board from the first watermelon on is kept
with the game's outcome (a blueberry, the fruit that exists only after two watermelons merged,
or not). The same measures are taken on the solo expert games' boards that hold one watermelon.
The report compares expert boards, the model's boards in games that went on to win and the
model's boards in games that failed, and saves the traced boards so they can be reused as the
board set for outcome labelling.
Usage: cd learner; uv run python -m suika_learner.behavior_gap --model best.pt --output DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import (
    DEFAULT_COLUMNS,
    ExpertData,
    ObservationLayout,
    default_dataset,
    load,
)
from suika_learner.expert_games import solo_game_ids
from suika_learner.heuristic_value import board_features
from suika_learner.log import Log
from suika_learner.model import (
    FRUIT_RADII,
    LEFT_WALL_INNER_X,
    RIGHT_WALL_INNER_X,
    WATERMELON_TYPE,
    load_network,
    pick_device,
)
from suika_learner.rollout import RewardConfig
from suika_learner.search import SearchConfig, search_policy

FIRST_SEED = 700_000
TRACE_EVERY = 10
MAX_DROPS = 2500
BIG_TIER = 8
MEASURES = (
    "fruit_count",
    "kill_line_clearance",
    "bumpiness",
    "touching_pairs",
    "highest_tier",
    "big_fruit_count",
    "largest_fruit_wall_gap",
    "big_pair_gap",
)


def _slots(rows: np.ndarray, layout: ObservationLayout) -> np.ndarray:
    size = layout.max_fruits * layout.fruit_fields
    return rows[:, :size].reshape(len(rows), layout.max_fruits, layout.fruit_fields)


def gap_measures(rows: np.ndarray, layout: ObservationLayout) -> dict[str, np.ndarray]:
    """Per board: the measures a player reads off the pile before building a big merge."""
    base = board_features(rows, layout)
    slots = _slots(rows, layout)
    types = slots[:, :, 0].astype(np.int64)
    x, y = slots[:, :, 1], slots[:, :, 2]
    radii = np.asarray(FRUIT_RADII)[np.clip(types, 0, len(FRUIT_RADII) - 1)]
    width = RIGHT_WALL_INNER_X - LEFT_WALL_INNER_X

    top_type = types.max(axis=1)
    biggest = np.argmax(types, axis=1)
    rows_index = np.arange(len(rows))
    to_left = x[rows_index, biggest] - radii[rows_index, biggest] - LEFT_WALL_INNER_X
    to_right = RIGHT_WALL_INNER_X - x[rows_index, biggest] - radii[rows_index, biggest]
    wall_gap = np.where(top_type > 0, np.minimum(to_left, to_right) / width, 0.0)

    big = types >= BIG_TIER
    distance = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    same_big = (
        (types[:, :, None] == types[:, None, :])
        & big[:, :, None]
        & big[:, None, :]
        & ~np.eye(layout.max_fruits, dtype=bool)[None]
    )
    reach = radii[:, :, None] + radii[:, None, :]
    ratio = np.where(same_big, distance / np.maximum(reach, 1e-9), np.inf).min(axis=(1, 2))
    return {
        "fruit_count": base[:, 2] * 32.0,
        "kill_line_clearance": base[:, 4],
        "bumpiness": base[:, 5],
        "touching_pairs": base[:, 3] * 32.0,
        "highest_tier": top_type.astype(np.float64),
        "big_fruit_count": big.sum(axis=1).astype(np.float64),
        "largest_fruit_wall_gap": wall_gap,
        "big_pair_gap": np.where(np.isfinite(ratio), ratio, np.nan),
    }


def expert_boards(data: ExpertData, limit: int) -> np.ndarray:
    """Solo expert boards that hold exactly one watermelon, thinned to at most `limit`."""
    solo = np.isin(data.games, solo_game_ids(data))
    slots = _slots(data.observations, data.layout)
    one = (slots[:, :, 0] == WATERMELON_TYPE).sum(axis=1) == 1
    rows = np.flatnonzero(solo & one)
    picked = np.random.default_rng(0).choice(rows, size=min(limit, len(rows)), replace=False)
    return data.observations[np.sort(picked)]


def trace_model_games(args: argparse.Namespace, log: Log) -> tuple[np.ndarray, np.ndarray]:
    """Boards from the first watermelon on, every tenth drop, and 1 for boards of won games."""
    device = pick_device()
    network = load_network(args.model, device)
    layout = network.layout
    config = SearchConfig(
        top_k=8, ply2_top_k=4, exact_planning=True, risk_aversion=0.3, reward=RewardConfig()
    )
    boards: list[np.ndarray] = []
    outcomes: list[int] = []
    with EnvPool(args.workers, 2, layout.columns, log) as pool:
        policy = search_policy(pool, network, device, config)
        seeds = list(range(FIRST_SEED, FIRST_SEED + pool.size))
        observations = pool.reset(list(range(pool.size)), seeds, [None] * pool.size)
        next_seed = FIRST_SEED + pool.size
        kept: list[list[np.ndarray]] = [[] for _ in range(pool.size)]
        top = [0] * pool.size
        finished = 0
        while finished < args.games:
            actions = policy(observations)
            batch = pool.step(actions)
            observations = batch.observations
            tiers = _slots(observations, layout)[:, :, 0].max(axis=1).astype(int)
            for g in range(pool.size):
                top[g] = max(top[g], int(tiers[g]))
                if top[g] >= WATERMELON_TYPE and batch.drops[g] % TRACE_EVERY == 0:
                    kept[g].append(observations[g].copy())
            for g in np.flatnonzero(batch.died | (batch.drops >= MAX_DROPS)).tolist():
                won = int(top[g] > WATERMELON_TYPE)
                boards.extend(kept[g])
                outcomes.extend([won] * len(kept[g]))
                kept[g], top[g] = [], 0
                finished += 1
                observations[g] = pool.reset([g], [next_seed], [None])[0]
                next_seed += 1
            log.info("trace", f"{finished}/{args.games} games traced, {len(boards)} boards")
    return np.stack(boards), np.asarray(outcomes)


def summarise(measures: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {
        name: {
            "mean": float(np.nanmean(values)),
            "p25": float(np.nanpercentile(values, 25)),
            "p75": float(np.nanpercentile(values, 75)),
        }
        for name, values in measures.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=160)
    parser.add_argument("--workers", type=int, default=22)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log = Log(args.output / "trace.log")
    data = load(default_dataset(DEFAULT_COLUMNS))
    traced, won = trace_model_games(args, log)
    np.savez_compressed(args.output / "traced-boards.npz", boards=traced, won=won)
    groups = {
        "expert (solo, one watermelon)": expert_boards(data, 20_000),
        "model, games that won": traced[won == 1],
        "model, games that failed": traced[won == 0],
    }
    report = {name: summarise(gap_measures(rows, data.layout)) for name, rows in groups.items()}
    report["boards"] = {name: int(len(rows)) for name, rows in groups.items()}
    (args.output / "gap-report.json").write_text(json.dumps(report, indent=2) + chr(10))
    width = max(len(name) for name in groups)
    for measure in MEASURES:
        print(measure)
        for name in groups:
            stats = report[name][measure]
            print(
                f"  {name:<{width}}  mean {stats['mean']:.3f}  "
                f"p25 {stats['p25']:.3f}  p75 {stats['p75']:.3f}"
            )


if __name__ == "__main__":
    main()
