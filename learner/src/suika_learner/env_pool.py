"""Many suika.world games on the exact engine, played by Node worker processes.

Each worker (`packages/sim/scripts/env-server.ts`) hosts several games and answers one JSON line
per request. A step sends every worker its games' columns first and then reads every answer, so
the workers simulate in parallel while Python waits once. Workers announce their observation layout
when they start, so Python keeps no copy of it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from suika_learner.log import Log

REPO_ROOT = Path(__file__).resolve().parents[3]
RUST_DIR = REPO_ROOT / ".cache" / "rust"
VITE_NODE = Path("node_modules/vite-node/vite-node.mjs")
SERVER_SCRIPT = Path("packages/sim/scripts/env-server.ts")
CLOSE_TIMEOUT_SECONDS = 10
# A start board lost as soon as it settles is replaced this many times, then the container starts
# empty (an empty container can never be lost).
START_RETRIES = 3
# Workers get their own process group, so a Ctrl+C or stop signal meant for the run reaches only
# Python, which saves and then closes them; a worker exits once its input closes.
OWN_PROCESS_GROUP = (
    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    if os.name == "nt"
    else {"start_new_session": True}
)


class EnvWorkerError(RuntimeError):
    """A worker rejected a request, or stopped; the message names the worker and why."""


@dataclass(frozen=True)
class Layout:
    games: int
    columns: int
    observation_size: int
    max_fruits: int
    fruit_fields: int
    bag_types: int


@dataclass(frozen=True)
class StepBatch:
    """One drop in every game; arrays are indexed by game across all workers."""

    observations: np.ndarray  # [games, observation_size] float32
    score_gain: np.ndarray  # [games] float32
    died: np.ndarray  # [games] bool
    drops: np.ndarray  # [games] int, drops since each game's last reset
    fruit_count: np.ndarray  # [games] int


@dataclass(frozen=True)
class ProbeBatch:
    """Non-destructive lookahead results for K candidate columns per game."""

    observations: np.ndarray  # [games, K, observation_size] float32
    score_gain: np.ndarray  # [games, K] float32
    died: np.ndarray  # [games, K] bool
    fruit_count: np.ndarray  # [games, K] int


@dataclass(frozen=True)
class Probe3Batch:
    """Non-destructive 3-ply lookahead: the third fruit is tried as every type the bag can deal."""

    observations: np.ndarray  # [games, K1, K2, bag_types, K3, observation_size] float32
    score_gain: np.ndarray  # [games, K1, K2, bag_types, K3] float32
    died: np.ndarray  # [games, K1, K2, bag_types, K3] bool
    fruit_count: np.ndarray  # [games, K1, K2, bag_types, K3] int


@dataclass(frozen=True)
class Probe2Batch:
    """Non-destructive 2-ply lookahead results for K1 x K2 candidate column pairs per game."""

    observations: np.ndarray  # [games, K1, K2, observation_size] float32
    score_gain: np.ndarray  # [games, K1, K2] float32
    died: np.ndarray  # [games, K1, K2] bool
    fruit_count: np.ndarray  # [games, K1, K2] int


def _layout(ready: dict) -> Layout:
    return Layout(
        games=ready["games"],
        columns=ready["columns"],
        observation_size=ready["observationSize"],
        max_fruits=ready["maxFruits"],
        fruit_fields=ready["fruitFields"],
        bag_types=ready["bagTypes"],
    )


class _Worker:
    def __init__(self, index: int, games: int, columns: int, log: Log, node: str, root: Path):
        self.index = index
        self.name = f"worker-{index}"
        self.process = subprocess.Popen(
            [node, str(VITE_NODE), str(SERVER_SCRIPT), str(games), str(columns)],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            **OWN_PROCESS_GROUP,
        )
        self._relay = threading.Thread(target=self._relay_errors, args=(log,), daemon=True)
        self._relay.start()
        self.layout: Layout | None = None

    def wait_ready(self) -> Layout:
        ready = self.receive()
        if "error" in ready:
            raise EnvWorkerError(f"{self.name}: {ready['error']}")
        if "ready" not in ready:
            raise EnvWorkerError(f"{self.name} did not announce itself: {ready}")
        self.layout = _layout(ready["ready"])
        return self.layout

    def _relay_errors(self, log: Log) -> None:
        for line in self.process.stderr:
            if line.strip():
                log.warn(self.name, line.rstrip())

    def send(self, request: dict) -> None:
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except OSError as error:
            raise EnvWorkerError(f"{self.name} stopped taking requests: {error}") from error

    def receive(self) -> dict:
        """The next answer; a rejected request comes back as {"error": ...}, see `answers`."""
        line = self.process.stdout.readline()
        if not line:
            code = self.process.poll()
            raise EnvWorkerError(
                f"{self.name} stopped (exit code {code}); its error stream is in the log"
            )
        return json.loads(line)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(CLOSE_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def _answers(workers: list[_Worker]) -> list[dict]:
    """Reads one answer from each worker before reporting any rejection, so no answer is left
    unread in a pipe to be mistaken for the answer to the next request."""
    answers = [worker.receive() for worker in workers]
    for worker, answer in zip(workers, answers, strict=True):
        if "error" in answer:
            raise EnvWorkerError(f"{worker.name}: {answer['error']}")
    return answers


def _load_rust_pool():
    # Where ops/cloud/build_rust.sh puts the extension; last, so an installed one wins.
    if str(RUST_DIR) not in sys.path:
        sys.path.append(str(RUST_DIR))
    try:
        import suika_rust_env

        return suika_rust_env.RustPool
    except ImportError:
        return None


def rust_backend_built() -> bool:
    return _load_rust_pool() is not None


def _rust_starts(starts: list[dict | None]) -> list[list[tuple[int, float, float]] | None]:
    converted: list[list[tuple[int, float, float]] | None] = []
    for item in starts:
        if item is None:
            converted.append(None)
        elif "board" in item:
            converted.append(
                [(int(f["type"]), float(f["x"]), float(f["y"])) for f in item["board"]]
            )
        else:
            raise EnvWorkerError(f"rust-pool: unsupported start payload {item}")
    return converted


class EnvPool:
    """`workers` simulated workers with `games_per_worker` games each, all with `columns` columns.

    Uses the in-process Rayon-parallel Rust extension (`suika_rust_env`) automatically when built,
    falling back to Node.js worker processes (or when `backend="node"` / `SUIKA_ENV_BACKEND=node`).
    """

    def __init__(
        self,
        workers: int,
        games_per_worker: int,
        columns: int,
        log: Log,
        node: str = "node",
        root: Path = REPO_ROOT,
        backend: str = "auto",
    ):
        if workers < 1 or games_per_worker < 1:
            raise ValueError(
                f"need at least one worker and one game, not {workers} x {games_per_worker}"
            )
        self._workers: list[_Worker] = []
        self._rust = None
        self._pending_rust: dict[tuple[int | None, int | None, int | None], StepBatch] = {}
        self.worker_count = workers
        self.games_per_worker = games_per_worker
        self.size = workers * games_per_worker
        self.replaced_starts = 0

        mode = os.environ.get("SUIKA_ENV_BACKEND", "auto") if backend == "auto" else backend
        rust_cls = _load_rust_pool() if mode in ("auto", "rust") else None
        if mode == "rust" and rust_cls is None:
            raise ImportError("suika_rust_env Rust extension is not installed")
        if rust_cls is not None:
            self._rust = rust_cls(self.size, columns)
            self.layout = Layout(
                games=games_per_worker,
                columns=columns,
                observation_size=self._rust.observation_size,
                max_fruits=self._rust.max_fruits,
                fruit_fields=self._rust.fruit_fields,
                bag_types=self._rust.bag_types,
            )
            self.backend = "rust"
            return

        try:
            for index in range(workers):
                self._workers.append(_Worker(index, games_per_worker, columns, log, node, root))
            for worker in self._workers:
                worker.wait_ready()
        except Exception:
            self.close()
            raise
        self.layout = self._workers[0].layout
        self.backend = "node"

    def reset(
        self,
        games: list[int],
        seeds: list[int],
        starts: list[dict | None] | None = None,
        replace_start: Callable[[], dict | None] | None = None,
    ) -> np.ndarray:
        """Restarts the listed games (indices across all workers); returns their observations.

        A start board can already be lost once it settles; such games are reset again with
        `replace_start()` (or an empty container without one, and after `START_RETRIES` tries), so
        every returned game can step. `replaced_starts` counts these replacements."""
        starts = starts if starts is not None else [None] * len(games)
        if not len(games) == len(seeds) == len(starts):
            raise ValueError(
                f"{len(games)} games, {len(seeds)} seeds and {len(starts)} starts differ"
            )
        observations, over = self._reset_once(games, seeds, starts)
        attempt = 0
        while over.any():
            if attempt > START_RETRIES:
                lost_games = [games[i] for i in np.flatnonzero(over)]
                raise EnvWorkerError(f"games {lost_games} stay lost even from an empty container")
            lost = np.flatnonzero(over).tolist()
            self.replaced_starts += len(lost)
            use_replacement = replace_start is not None and attempt < START_RETRIES
            retry = [replace_start() if use_replacement else None for _ in lost]
            again, still_over = self._reset_once(
                [games[i] for i in lost], [seeds[i] for i in lost], retry
            )
            observations[lost] = again
            over[lost] = still_over
            attempt += 1
        return observations

    def _reset_once(
        self, games: list[int], seeds: list[int], starts: list[dict | None]
    ) -> tuple[np.ndarray, np.ndarray]:
        for game in games:
            if not 0 <= game < self.size:
                raise ValueError(f"no game {game}; the pool has {self.size}")
        if self._rust is not None:
            obs_bytes, over = self._rust.reset(games, seeds, _rust_starts(starts))
            observations = (
                np.frombuffer(obs_bytes, dtype=np.float32)
                .reshape(len(games), self.layout.observation_size)
                .copy()
            )
            return observations, np.asarray(over, dtype=bool)
        by_worker: dict[int, list[int]] = {}
        for position, game in enumerate(games):
            by_worker.setdefault(game // self.games_per_worker, []).append(position)
        for worker, positions in by_worker.items():
            self._workers[worker].send(
                {
                    "op": "reset",
                    "envs": [games[p] % self.games_per_worker for p in positions],
                    "seeds": [seeds[p] for p in positions],
                    "starts": [starts[p] for p in positions],
                }
            )
        answers = _answers([self._workers[worker] for worker in by_worker])
        observations = np.zeros((len(games), self.layout.observation_size), dtype=np.float32)
        over = np.zeros(len(games), dtype=bool)
        for positions, answer in zip(by_worker.values(), answers, strict=True):
            observations[positions] = np.asarray(answer["observations"], dtype=np.float32)
            over[positions] = answer["over"]
        return observations, over

    def step_start(self, worker_slice: slice, columns: np.ndarray) -> None:
        """Dispatches a drop step to a subset of workers without blocking for answers."""
        start_w, stop_w, step_w = worker_slice.indices(self.worker_count)
        expected = len(range(start_w, stop_w, step_w)) * self.games_per_worker
        columns = np.asarray(columns, dtype=np.int64)
        if columns.shape != (expected,):
            raise ValueError(f"need one column per game ({expected}), got shape {columns.shape}")
        if columns.min() < 0 or columns.max() >= self.layout.columns:
            raise ValueError(f"columns must lie in 0..{self.layout.columns - 1}")
        if self._rust is not None:
            if step_w != 1:
                raise ValueError("rust backend requires contiguous worker slices")
            obs_bytes, gain, died, drops, fc = self._rust.step_range(
                start_w * self.games_per_worker, columns.tolist()
            )
            key = (worker_slice.start, worker_slice.stop, worker_slice.step)
            self._pending_rust[key] = StepBatch(
                observations=np.frombuffer(obs_bytes, dtype=np.float32)
                .reshape(expected, self.layout.observation_size)
                .copy(),
                score_gain=np.asarray(gain, dtype=np.float32),
                died=np.asarray(died, dtype=bool),
                drops=np.asarray(drops, dtype=np.int64),
                fruit_count=np.asarray(fc, dtype=np.int64),
            )
            return
        subset = self._workers[worker_slice]
        per_worker = columns.reshape(len(subset), self.games_per_worker)
        for worker, actions in zip(subset, per_worker, strict=True):
            worker.send({"op": "step", "actions": actions.tolist()})

    def step_finish(self, worker_slice: slice) -> StepBatch:
        """Collects the answers for a worker subset previously started with `step_start`."""
        if self._rust is not None:
            key = (worker_slice.start, worker_slice.stop, worker_slice.step)
            return self._pending_rust.pop(key)
        answers = _answers(self._workers[worker_slice])
        results = [result for answer in answers for result in answer["results"]]
        return StepBatch(
            observations=np.asarray(
                [row for answer in answers for row in answer["observations"]], dtype=np.float32
            ),
            score_gain=np.asarray([r["scoreGain"] for r in results], dtype=np.float32),
            died=np.asarray([r["died"] for r in results], dtype=bool),
            drops=np.asarray([r["drops"] for r in results], dtype=np.int64),
            fruit_count=np.asarray([r["fruitCount"] for r in results], dtype=np.int64),
        )

    def step(self, columns: np.ndarray) -> StepBatch:
        """Drops every game's held fruit at its column; every game must be running."""
        all_workers = slice(None)
        self.step_start(all_workers, columns)
        return self.step_finish(all_workers)

    def set_exact_planning(self, enabled: bool) -> None:
        """Chooses what `probe` and `probe2` simulate from: the exact world (every fruit's speed,
        spin and contacts kept, as the real step continues it) or the fruit at rest, the default.
        Only the Rust backend supports the exact world."""
        if self._rust is None:
            if enabled:
                raise ValueError("exact planning needs the Rust backend")
            return
        self._rust.set_exact_planning(enabled)

    def probe(self, candidates: np.ndarray) -> ProbeBatch:
        """Non-destructively simulates K candidate columns per game across all workers."""
        arr = np.asarray(candidates, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[0] != self.size or arr.shape[1] < 1:
            raise ValueError(f"probe needs shape ({self.size}, K) with K >= 1, got {arr.shape}")
        if arr.min() < 0 or arr.max() >= self.layout.columns:
            raise ValueError(f"columns must lie in 0..{self.layout.columns - 1}")
        if self._rust is not None:
            k = arr.shape[1]
            obs_bytes, gain, died, fc = self._rust.probe(arr.tolist())
            return ProbeBatch(
                observations=np.frombuffer(obs_bytes, dtype=np.float32)
                .reshape(self.size, k, self.layout.observation_size)
                .copy(),
                score_gain=np.asarray(gain, dtype=np.float32).reshape(self.size, k),
                died=np.asarray(died, dtype=bool).reshape(self.size, k),
                fruit_count=np.asarray(fc, dtype=np.int64).reshape(self.size, k),
            )
        per_worker = arr.reshape(len(self._workers), self.games_per_worker, arr.shape[1])
        for worker, cand_slice in zip(self._workers, per_worker, strict=True):
            worker.send({"op": "probe", "candidates": cand_slice.tolist()})
        answers = _answers(self._workers)
        obs = np.asarray(
            [game_obs for answer in answers for game_obs in answer["observations"]],
            dtype=np.float32,
        )
        results = [game_res for answer in answers for game_res in answer["results"]]
        score_gain = np.asarray(
            [[r["scoreGain"] for r in game_res] for game_res in results], dtype=np.float32
        )
        died = np.asarray([[r["died"] for r in game_res] for game_res in results], dtype=bool)
        fruit_count = np.asarray(
            [[r["fruitCount"] for r in game_res] for game_res in results], dtype=np.int64
        )
        return ProbeBatch(
            observations=obs,
            score_gain=score_gain,
            died=died,
            fruit_count=fruit_count,
        )

    def probe2(self, col1: np.ndarray, col2: np.ndarray) -> Probe2Batch:
        """Non-destructively simulates K1 ply-1 columns x K2 ply-2 columns per game."""
        c1 = np.asarray(col1, dtype=np.int64)
        c2 = np.asarray(col2, dtype=np.int64)
        if c1.ndim != 2 or c1.shape[0] != self.size or c1.shape[1] < 1:
            raise ValueError(f"probe2 col1 needs shape ({self.size}, K1), got {c1.shape}")
        if c2.ndim != 3 or c2.shape[:2] != c1.shape or c2.shape[2] < 1:
            raise ValueError(f"probe2 col2 needs shape ({c1.shape}, K2), got {c2.shape}")
        if c1.min() < 0 or c1.max() >= self.layout.columns:
            raise ValueError(f"col1 must lie in 0..{self.layout.columns - 1}")
        if c2.min() < 0 or c2.max() >= self.layout.columns:
            raise ValueError(f"col2 must lie in 0..{self.layout.columns - 1}")
        if self._rust is not None:
            k1, k2 = c1.shape[1], c2.shape[2]
            obs_bytes, gain, died, fc = self._rust.probe2(c1.tolist(), c2.tolist())
            return Probe2Batch(
                observations=np.frombuffer(obs_bytes, dtype=np.float32)
                .reshape(self.size, k1, k2, self.layout.observation_size)
                .copy(),
                score_gain=np.asarray(gain, dtype=np.float32).reshape(self.size, k1, k2),
                died=np.asarray(died, dtype=bool).reshape(self.size, k1, k2),
                fruit_count=np.asarray(fc, dtype=np.int64).reshape(self.size, k1, k2),
            )
        gpw = self.games_per_worker
        for w_idx, worker in enumerate(self._workers):
            start = w_idx * gpw
            branches = [
                [{"col1": int(c1[g, k1]), "col2s": c2[g, k1].tolist()} for k1 in range(c1.shape[1])]
                for g in range(start, start + gpw)
            ]
            worker.send({"op": "probe2", "branches": branches})
        answers = _answers(self._workers)
        obs = np.asarray(
            [game_obs for answer in answers for game_obs in answer["observations"]],
            dtype=np.float32,
        )
        results = [game_res for answer in answers for game_res in answer["results"]]
        score_gain = np.asarray(
            [[[r["scoreGain"] for r in b] for b in g] for g in results], dtype=np.float32
        )
        died = np.asarray([[[r["died"] for r in b] for b in g] for g in results], dtype=bool)
        fruit_count = np.asarray(
            [[[r["fruitCount"] for r in b] for b in g] for g in results], dtype=np.int64
        )
        return Probe2Batch(
            observations=obs,
            score_gain=score_gain,
            died=died,
            fruit_count=fruit_count,
        )

    def probe3(
        self, col1: np.ndarray, col2: np.ndarray, col3: np.ndarray, active: np.ndarray
    ) -> Probe3Batch:
        """Simulates the third drop after the columns of the last `probe` and of `probe2`.

        `col3` holds K3 columns for each third-fruit type the bag can deal, so the search can pick
        the best column once the type is known. Games that are not `active` are not simulated. Only
        the Rust pool offers this lookahead.
        """
        if self._rust is None:
            raise NotImplementedError("the 3-ply lookahead needs the Rust pool")
        c1 = np.asarray(col1, dtype=np.int64)
        c2 = np.asarray(col2, dtype=np.int64)
        c3 = np.asarray(col3, dtype=np.int64)
        mask = np.asarray(active, dtype=bool)
        bag_types = self.layout.bag_types
        if c1.ndim != 2 or c1.shape[0] != self.size:
            raise ValueError(f"probe3 col1 needs shape ({self.size}, K1), got {c1.shape}")
        if c2.ndim != 3 or c2.shape[:2] != c1.shape:
            raise ValueError(f"probe3 col2 needs shape ({c1.shape}, K2), got {c2.shape}")
        if c3.ndim != 5 or c3.shape[:3] != c2.shape or c3.shape[3] != bag_types:
            raise ValueError(
                f"probe3 col3 needs shape ({c2.shape}, {bag_types}, K3), got {c3.shape}"
            )
        if mask.shape != (self.size,):
            raise ValueError(f"probe3 needs one active flag per game, got {mask.shape}")
        k1, k2, k3 = c1.shape[1], c2.shape[2], c3.shape[4]
        obs_bytes, gain, died, fc = self._rust.probe3(
            c1.tolist(), c2.tolist(), c3.tolist(), mask.tolist()
        )
        shape = (self.size, k1, k2, bag_types, k3)
        return Probe3Batch(
            observations=np.frombuffer(obs_bytes, dtype=np.float32)
            .reshape(*shape, self.layout.observation_size)
            .copy(),
            score_gain=np.asarray(gain, dtype=np.float32).reshape(shape),
            died=np.asarray(died, dtype=bool).reshape(shape),
            fruit_count=np.asarray(fc, dtype=np.int64).reshape(shape),
        )

    def close(self) -> None:
        for worker in self._workers:
            worker.close()

    def __enter__(self) -> EnvPool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
