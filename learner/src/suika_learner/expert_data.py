"""The expert dataset: every drop of the top players' recorded games as (observation, column).

`build` replays the recordings on the exact engine in parallel Node processes, one shard each
(`packages/sim/scripts/expert-dataset.ts`); `load` reads the shards back as one set of arrays, with
game ids numbered across shards so held-out splits keep whole games together.
Usage: cd learner; uv run suika-expert-data
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from suika_learner.env_pool import REPO_ROOT, SERVER_SCRIPT, VITE_NODE
from suika_learner.log import Log

SOURCE = "expert-data"
REPLAY_DIRECTORIES = (Path(".cache/inputs/replays"), Path(".cache/inputs/replays-coop"))
DATASET_SCRIPT = SERVER_SCRIPT.parent / "expert-dataset.ts"
DEFAULT_COLUMNS = 32
SPARE_CORES = 2


@dataclass(frozen=True)
class ObservationLayout:
    """How an observation row is laid out; written by the Node side, never assumed here."""

    observation_size: int
    max_fruits: int
    fruit_fields: int
    bag_types: int
    columns: int


@dataclass(frozen=True)
class ExpertData:
    observations: np.ndarray  # [N, observation_size] float32
    columns: np.ndarray  # [N] int64, the expert's column
    games: np.ndarray  # [N] int64, game id across all shards
    drops: np.ndarray  # [N] int64, drop index within the game
    layout: ObservationLayout
    mirror_axis_x: float
    game_names: list[str]


def default_dataset(columns: int) -> Path:
    return REPO_ROOT / ".cache" / "datasets" / f"expert-c{columns}"


def build(output: Path, columns: int, workers: int, log: Log) -> None:
    """Writes `output/shard-<i>` for every share of the replay files, all shards in parallel."""
    replays = sorted(
        path for directory in REPLAY_DIRECTORIES for path in (REPO_ROOT / directory).glob("*.bin")
    )
    if not replays:
        raise FileNotFoundError(f"no replay files under {REPLAY_DIRECTORIES} in {REPO_ROOT}")
    shards = [replays[index::workers] for index in range(workers) if replays[index::workers]]
    log.info(SOURCE, f"{len(replays)} replay files in {len(shards)} shards, {columns} columns")
    processes = []
    for index, files in enumerate(shards):
        command = [
            "node",
            str(VITE_NODE),
            str(DATASET_SCRIPT),
            str(output / f"shard-{index}"),
            str(columns),
            *map(str, files),
        ]
        process = subprocess.Popen(
            command, cwd=REPO_ROOT, stderr=subprocess.PIPE, text=True, encoding="utf-8"
        )
        relay = threading.Thread(target=_relay, args=(process, f"shard-{index}", log), daemon=True)
        relay.start()
        processes.append((index, process, relay))
    failed = []
    for index, process, relay in processes:
        if process.wait() != 0:
            failed.append(index)
        relay.join()
    if failed:
        raise RuntimeError(f"dataset shards {failed} failed; their error lines are in the log")


def _relay(process: subprocess.Popen, source: str, log: Log) -> None:
    for line in process.stderr:
        if line.strip():
            log.info(source, line.rstrip())


def load(directory: Path) -> ExpertData:
    shards = sorted(directory.glob("shard-*"), key=lambda path: int(path.name.split("-")[1]))
    if not shards:
        raise FileNotFoundError(f"no dataset shards in {directory}; run suika-expert-data first")
    observations, columns, games, drops, names = [], [], [], [], []
    meta = None
    for shard in shards:
        shard_meta = json.loads((shard / "meta.json").read_text(encoding="utf-8"))
        if meta is not None and shard_meta["layout"] != meta["layout"]:
            raise ValueError(f"{shard} has a different observation layout from {shards[0]}")
        meta = shard_meta
        size = shard_meta["layout"]["observationSize"]
        observations.append(
            np.fromfile(shard / "observations.f32", dtype=np.float32).reshape(-1, size)
        )
        columns.append(np.fromfile(shard / "columns.i32", dtype=np.int32).astype(np.int64))
        games.append(np.fromfile(shard / "games.i32", dtype=np.int32).astype(np.int64) + len(names))
        drops.append(np.fromfile(shard / "drops.i32", dtype=np.int32).astype(np.int64))
        names.extend(f"{game['file']}#{game['board']}" for game in shard_meta["games"])
    layout = meta["layout"]
    return ExpertData(
        observations=np.concatenate(observations),
        columns=np.concatenate(columns),
        games=np.concatenate(games),
        drops=np.concatenate(drops),
        layout=ObservationLayout(
            observation_size=layout["observationSize"],
            max_fruits=layout["maxFruits"],
            fruit_fields=layout["fruitFields"],
            bag_types=layout["bagTypes"],
            columns=layout["columns"],
        ),
        mirror_axis_x=meta["mirrorAxisX"],
        game_names=names,
    )


def mirrored(
    observations: np.ndarray, columns: np.ndarray, layout: ObservationLayout, axis_x: float
) -> tuple[np.ndarray, np.ndarray]:
    """The same decisions flipped left to right: the container, gravity and fruit are symmetric."""
    flipped = observations.copy()
    slots = flipped[:, : layout.max_fruits * layout.fruit_fields].reshape(
        len(flipped), layout.max_fruits, layout.fruit_fields
    )
    occupied = slots[:, :, 0] > 0
    slots[:, :, 1] = np.where(occupied, 2 * axis_x - slots[:, :, 1], 0)
    return flipped, layout.columns - 1 - columns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMNS)
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 4) - SPARE_CORES, 1))
    parser.add_argument("--output", type=Path, help="defaults to .cache/datasets/expert-c<columns>")
    args = parser.parse_args()
    log = Log()
    output = args.output or default_dataset(args.columns)
    build(output, args.columns, args.workers, log)
    data = load(output)
    log.info(
        SOURCE,
        f"{len(data.columns)} examples from {len(data.game_names)} games written to {output}",
    )


if __name__ == "__main__":
    main()
