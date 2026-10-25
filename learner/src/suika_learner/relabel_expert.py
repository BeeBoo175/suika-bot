"""Search values for the recorded expert boards, so imitation sees more than the expert's one move.

Each recorded board is set up in the exact engine with the fruit the expert held and the next
fruit, and a 2-ply search with a trained network scores every candidate column. The scores become
soft policy targets saved in shards next to the dataset; `imitation --search-targets` blends them
with the expert's own move. The unseen part of the fruit bag is a fresh bag, which differs from the
expert's true bag only in the odds of fruit beyond the next one.
Usage: cd learner; uv run python -m suika_learner.relabel_expert --model best.pt --output DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from suika_learner.ensemble_net import EnsembleNet
from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import DEFAULT_COLUMNS, ExpertData, default_dataset, load
from suika_learner.log import Log
from suika_learner.model import PolicyValueNet, load_network, pick_device
from suika_learner.rollout import RewardConfig
from suika_learner.search import SearchConfig, search_policy_with_targets
from suika_learner.starts import board_from_row

SOURCE = "relabel"
FINISHED_FILE = "finished.txt"
SHARD_ROWS = 8192
SEED_TABLE_SIZE = 200_000
TARGET_TEMPERATURE = 0.05
BAG = (1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
LCG_MULTIPLIER = 1_664_525
LCG_INCREMENT = 1_013_904_223
LCG_MODULUS = 2**32


def first_two_fruit(seed: int) -> tuple[int, int]:
    """The held and next fruit a game seeded with `seed` starts with (the engine's fruit queue)."""
    state = seed % LCG_MODULUS
    bag = list(BAG)
    for i in range(len(bag) - 1, 0, -1):
        state = (state * LCG_MULTIPLIER + LCG_INCREMENT) % LCG_MODULUS
        j = int(state / LCG_MODULUS * (i + 1))
        bag[i], bag[j] = bag[j], bag[i]
    return bag[-1], bag[-2]


def seeds_by_first_two_fruit(count: int = SEED_TABLE_SIZE) -> dict[tuple[int, int], np.ndarray]:
    """For each (held, next) pair, the seeds that start a game with exactly those two fruit."""
    pairs: dict[tuple[int, int], list[int]] = {}
    for seed in range(count):
        pairs.setdefault(first_two_fruit(seed), []).append(seed)
    return {pair: np.asarray(seeds, dtype=np.int64) for pair, seeds in pairs.items()}


def held_and_next(rows: np.ndarray, data: ExpertData) -> list[tuple[int, int]]:
    tail = data.layout.max_fruits * data.layout.fruit_fields
    return [(int(row[tail]), int(row[tail + 1])) for row in rows]


def relabel_rows(
    rows: np.ndarray,
    data: ExpertData,
    network: PolicyValueNet | EnsembleNet,
    pool: EnvPool,
    device: torch.device,
    seed_table: dict[tuple[int, int], np.ndarray],
    generator: np.random.Generator,
) -> np.ndarray:
    """Search targets [len(rows), columns]; an all-zero row means the board could not be set up."""
    layout = data.layout
    config = SearchConfig(top_k=6, ply2_top_k=3, exact_planning=True, reward=RewardConfig())
    choose = search_policy_with_targets(
        pool, network, device, config, target_temperature=TARGET_TEMPERATURE
    )
    targets = np.zeros((len(rows), layout.columns), dtype=np.float32)
    wanted = held_and_next(rows, data)
    for start in range(0, len(rows), pool.size):
        chunk = list(range(start, min(start + pool.size, len(rows))))
        padded = chunk + [chunk[-1]] * (pool.size - len(chunk))
        seeds = [int(generator.choice(seed_table[wanted[i]])) for i in padded]
        starts = [
            {"board": board_from_row(rows[i], layout.max_fruits, layout.fruit_fields)}
            for i in padded
        ]
        observations = pool.reset(list(range(pool.size)), seeds, starts, lambda: None)
        _, batch_targets = choose(observations)
        fruit_count = (
            observations[:, : layout.max_fruits * layout.fruit_fields].reshape(
                len(observations), layout.max_fruits, layout.fruit_fields
            )[:, :, 0]
            > 0
        ).sum(axis=1)
        for slot, i in enumerate(chunk):
            expected = int(
                (
                    rows[i][: layout.max_fruits * layout.fruit_fields].reshape(
                        layout.max_fruits, layout.fruit_fields
                    )[:, 0]
                    > 0
                ).sum()
            )
            if fruit_count[slot] == expected:
                targets[i] = batch_targets[slot]
    return targets


def shard_path(directory: Path, index: int) -> Path:
    return directory / f"shard-{index:04d}.npy"


def load_search_targets(directory: Path, rows: int, columns: int) -> np.ndarray:
    """All saved shards as one [rows, columns] array in dataset order."""
    targets = np.zeros((rows, columns), dtype=np.float32)
    for index in range((rows + SHARD_ROWS - 1) // SHARD_ROWS):
        path = shard_path(directory, index)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; rerun the relabelling to finish it")
        shard = np.load(path).astype(np.float32)
        targets[index * SHARD_ROWS : index * SHARD_ROWS + len(shard)] = shard
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        type=Path,
        nargs="+",
        required=True,
        help="the teacher network, or several whose values and policies are averaged",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=0, help="only the first rows (0 = all)")
    parser.add_argument("--workers", type=int, default=22)
    args = parser.parse_args()
    log = Log(args.output / "relabel.log")
    args.output.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    networks = [load_network(path, device) for path in args.model]
    network = networks[0] if len(networks) == 1 else EnsembleNet(networks)
    data = load(default_dataset(DEFAULT_COLUMNS))
    total = args.rows or len(data.observations)
    seed_table = seeds_by_first_two_fruit()
    generator = np.random.default_rng(0)
    with EnvPool(args.workers, 2, network.layout.columns, log) as pool:
        for index in range((total + SHARD_ROWS - 1) // SHARD_ROWS):
            path = shard_path(args.output, index)
            if path.exists():
                continue
            rows = data.observations[index * SHARD_ROWS : min((index + 1) * SHARD_ROWS, total)]
            targets = relabel_rows(rows, data, network, pool, device, seed_table, generator)
            np.save(path, targets.astype(np.float16))
            log.info(SOURCE, f"shard {index} saved ({len(rows)} boards)")
    (args.output / FINISHED_FILE).write_text("finished" + chr(10), encoding="utf-8")
    log.info(SOURCE, "finished")


if __name__ == "__main__":
    main()
