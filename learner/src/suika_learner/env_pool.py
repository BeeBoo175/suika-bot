"""Many suika.world games on the exact engine, played by Node worker processes.

Each worker (`packages/sim/scripts/env-server.ts`) hosts several games and answers one JSON line
per request. A step sends every worker its games' columns first and then reads every answer, so
the workers simulate in parallel while Python waits once. Workers announce their observation layout
when they start, so Python keeps no copy of it.
"""

from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from suika_learner.log import Log

REPO_ROOT = Path(__file__).resolve().parents[3]
VITE_NODE = Path("node_modules/vite-node/vite-node.mjs")
SERVER_SCRIPT = Path("packages/sim/scripts/env-server.ts")
CLOSE_TIMEOUT_SECONDS = 10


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
        )
        self._relay = threading.Thread(target=self._relay_errors, args=(log,), daemon=True)
        self._relay.start()
        ready = self.receive()
        if "error" in ready:
            raise EnvWorkerError(f"{self.name}: {ready['error']}")
        if "ready" not in ready:
            raise EnvWorkerError(f"{self.name} did not announce itself: {ready}")
        self.layout = _layout(ready["ready"])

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


class EnvPool:
    """`workers` Node processes with `games_per_worker` games each, all with `columns` columns."""

    def __init__(
        self,
        workers: int,
        games_per_worker: int,
        columns: int,
        log: Log,
        node: str = "node",
        root: Path = REPO_ROOT,
    ):
        if workers < 1 or games_per_worker < 1:
            raise ValueError(
                f"need at least one worker and one game, not {workers} x {games_per_worker}"
            )
        self._workers: list[_Worker] = []
        try:
            for index in range(workers):
                self._workers.append(_Worker(index, games_per_worker, columns, log, node, root))
        except Exception:
            self.close()
            raise
        self.layout = self._workers[0].layout
        self.games_per_worker = games_per_worker
        self.size = workers * games_per_worker

    def reset(
        self, games: list[int], seeds: list[int], starts: list[dict | None] | None = None
    ) -> np.ndarray:
        """Restarts the listed games (indices across all workers); returns their observations."""
        starts = starts if starts is not None else [None] * len(games)
        if not len(games) == len(seeds) == len(starts):
            raise ValueError(
                f"{len(games)} games, {len(seeds)} seeds and {len(starts)} starts differ"
            )
        by_worker: dict[int, list[int]] = {}
        for position, game in enumerate(games):
            if not 0 <= game < self.size:
                raise ValueError(f"no game {game}; the pool has {self.size}")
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
        for positions, answer in zip(by_worker.values(), answers, strict=True):
            observations[positions] = np.asarray(answer["observations"], dtype=np.float32)
        return observations

    def step(self, columns: np.ndarray) -> StepBatch:
        """Drops every game's held fruit at its column; every game must be running."""
        columns = np.asarray(columns, dtype=np.int64)
        if columns.shape != (self.size,):
            raise ValueError(f"need one column per game ({self.size}), got shape {columns.shape}")
        # Checked here so a bad column reaches no worker and every game stays in step.
        if columns.min() < 0 or columns.max() >= self.layout.columns:
            raise ValueError(f"columns must lie in 0..{self.layout.columns - 1}")
        per_worker = columns.reshape(len(self._workers), self.games_per_worker)
        for worker, actions in zip(self._workers, per_worker, strict=True):
            worker.send({"op": "step", "actions": actions.tolist()})
        answers = _answers(self._workers)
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

    def close(self) -> None:
        for worker in self._workers:
            worker.close()

    def __enter__(self) -> EnvPool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
