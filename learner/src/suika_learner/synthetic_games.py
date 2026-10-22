"""Games the search player wins, recorded as new training games.

The recorded expert games are fixed, but the system can play unlimited games, and the ones that
pass the second-watermelon barrier (a fruit above the watermelon tier exists only after two
watermelons merged) show the behaviour we want more of. This plays games with the search, keeps
every move of the successful ones together with the search scores for that board, and saves them
in shards that `imitation --synthetic` adds to the expert data. Games that fail are dropped.
Usage: cd learner; uv run python -m suika_learner.synthetic_games --models a.pt b.pt --output DIR
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from suika_learner.ensemble_net import EnsembleNet
from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import ExpertData
from suika_learner.log import Log
from suika_learner.model import WATERMELON_TYPE, load_network, pick_device
from suika_learner.rollout import RewardConfig
from suika_learner.search import SearchConfig, search_policy_with_targets

SOURCE = "synthetic"
FIRST_SEED = 600_000
SEEDS_PER_SHARD = 10_000
GAME_ID_OFFSET = 1_000_000
SHARD_GAMES = 20
MAX_DROPS = 3000
TARGET_TEMPERATURE = 0.05
BARRIER_TIER = WATERMELON_TYPE + 1


def passed_the_barrier(top_tier: int) -> bool:
    """A fruit above the watermelon exists only after two watermelons merged."""
    return top_tier >= BARRIER_TIER


def shard_path(directory: Path, index: int) -> Path:
    return directory / f"games-{index:04d}.npz"


def save_shard(path: Path, games: list[dict[str, np.ndarray]], first_game_id: int) -> None:
    """Writes whole games: observations, the chosen columns, the search scores, game ids, drops."""
    lengths = [len(game["columns"]) for game in games]
    np.savez_compressed(
        path,
        observations=np.concatenate([game["observations"] for game in games]),
        columns=np.concatenate([game["columns"] for game in games]),
        games=np.concatenate([np.full(n, first_game_id + i) for i, n in enumerate(lengths)]),
        drops=np.concatenate([np.arange(n) for n in lengths]),
        targets=np.concatenate([game["targets"] for game in games]).astype(np.float16),
    )


def load_shards(directory: Path) -> dict[str, np.ndarray]:
    """All saved shards joined into one set of arrays."""
    paths = sorted(directory.glob("games-*.npz"))
    if not paths:
        raise FileNotFoundError(f"no synthetic game shards in {directory}")
    parts = [np.load(path) for path in paths]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0].files}


def add_synthetic_games(
    data: ExpertData, search_targets: np.ndarray | None, shards: dict[str, np.ndarray]
) -> tuple[ExpertData, np.ndarray]:
    """The expert data followed by the synthetic games, with a search target for every row.

    Expert rows without scores get all-zero targets, which imitation reads as "no scores".
    """
    columns = data.layout.columns
    expert_targets = (
        np.zeros((len(data.observations), columns), dtype=np.float32)
        if search_targets is None
        else search_targets
    )
    merged = replace(
        data,
        observations=np.concatenate([data.observations, shards["observations"]]),
        columns=np.concatenate([data.columns, shards["columns"]]),
        games=np.concatenate([data.games, shards["games"]]),
        drops=np.concatenate([data.drops, shards["drops"]]),
    )
    targets = np.concatenate([expert_targets, shards["targets"].astype(np.float32)])
    return merged, targets


def _new_slot() -> dict:
    return {"obs": [], "act": [], "tgt": [], "top": 0}


def play_games(args: argparse.Namespace, log: Log) -> None:
    device = pick_device()
    network = EnsembleNet([load_network(path, device) for path in args.models])
    config = SearchConfig(
        top_k=8, ply2_top_k=4, exact_planning=True, risk_aversion=0.3, reward=RewardConfig()
    )
    layout = network.layout
    tail = layout.max_fruits * layout.fruit_fields
    args.output.mkdir(parents=True, exist_ok=True)
    shard_index = len(list(args.output.glob("games-*.npz")))
    saved = shard_index * SHARD_GAMES
    kept: list[dict[str, np.ndarray]] = []
    played = 0
    with EnvPool(args.workers, 2, layout.columns, log) as pool:
        choose = search_policy_with_targets(
            pool, network, device, config, target_temperature=TARGET_TEMPERATURE
        )
        next_seed = FIRST_SEED + shard_index * SEEDS_PER_SHARD
        observations = pool.reset(
            list(range(pool.size)),
            list(range(next_seed, next_seed + pool.size)),
            [None] * pool.size,
        )
        next_seed += pool.size
        slots = [_new_slot() for _ in range(pool.size)]
        while saved + len(kept) < args.games:
            actions, targets = choose(observations)
            for g, slot in enumerate(slots):
                slot["obs"].append(observations[g].copy())
                slot["act"].append(int(actions[g]))
                slot["tgt"].append(targets[g].astype(np.float16))
            batch = pool.step(actions)
            observations = batch.observations
            board = observations[:, :tail].reshape(
                pool.size, layout.max_fruits, layout.fruit_fields
            )
            tiers = board[:, :, 0].max(axis=1)
            for g, slot in enumerate(slots):
                slot["top"] = max(slot["top"], int(tiers[g]))
            ended = np.flatnonzero(batch.died | (batch.drops >= MAX_DROPS)).tolist()
            for g in ended:
                slot = slots[g]
                played += 1
                if passed_the_barrier(slot["top"]):
                    kept.append(
                        {
                            "observations": np.stack(slot["obs"]),
                            "columns": np.asarray(slot["act"], dtype=np.int64),
                            "targets": np.stack(slot["tgt"]),
                        }
                    )
                slots[g] = _new_slot()
            if ended:
                seeds = list(range(next_seed, next_seed + len(ended)))
                next_seed += len(ended)
                observations[ended] = pool.reset(ended, seeds, [None] * len(ended))
                log.info(SOURCE, f"{played} games played, {saved + len(kept)} kept")
            while len(kept) >= SHARD_GAMES:
                first_id = GAME_ID_OFFSET + shard_index * SHARD_GAMES
                save_shard(shard_path(args.output, shard_index), kept[:SHARD_GAMES], first_id)
                kept = kept[SHARD_GAMES:]
                saved += SHARD_GAMES
                shard_index += 1
    if kept:
        first_id = GAME_ID_OFFSET + shard_index * SHARD_GAMES
        save_shard(shard_path(args.output, shard_index), kept, first_id)
        saved += len(kept)
    log.info(SOURCE, f"finished: {saved} kept games saved in {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=100, help="successful games to collect")
    parser.add_argument("--workers", type=int, default=22)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    play_games(args, Log(args.output / "synthetic.log"))


if __name__ == "__main__":
    main()
