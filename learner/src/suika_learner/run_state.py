"""Everything a training run needs to continue after it was stopped, kept small on disk.

A run saves a snapshot every few rounds and whenever it is paused: the networks, the optimizer, the
random generators, the counters and the board ring. The self-play replay buffer is the large part,
so each round's new transitions are written once to a chunk file and a snapshot only lists which
chunks are still in the buffer; chunks that fell out of it are deleted. Nothing is rewritten, so
saving often costs little and the disk holds one copy of the buffer at most.
Games in flight are not saved: a resumed run starts fresh games, as it does after every test.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from suika_learner.starts import NearDeathRing
from suika_learner.transitions import TransitionBatch, TransitionBuffer

# Exit status of a stage that paused: its state is saved and the same command resumes it.
PAUSED_EXIT_CODE = 75
STATE_FILE = "state.pt"
PREVIOUS_STATE_FILE = "state.prev.pt"
CHUNK_DIR = "chunks"
CHUNK_NAME = "round-{round:05d}.npz"
# Settings that may differ between the first run and a resume without changing what is trained.
RESUME_SAFE_SETTINGS = frozenset(
    {
        "rounds",
        "save_every",
        "workers",
        "checkpoint_every",
        "pause_file",
        "log",
        "gate_reference",
        "gate_grace",
        "gate_cap",
        "gate_metric",
    }
)
BATCH_FIELDS = (
    "obs",
    "next_obs",
    "returns_n",
    "gamma_n",
    "policy_targets",
    "has_policy_target",
    "melon_soon",
)


class RunPausedError(Exception):
    """Raised by a stage that saved its state and stopped because a pause was requested."""


class StateMismatchError(RuntimeError):
    """The run directory holds a snapshot made with different training settings."""


@dataclass(frozen=True)
class Snapshot:
    """The restorable state of one run at the end of a round."""

    round: int
    settings: dict[str, Any]
    online: dict[str, Any]
    target: dict[str, Any]
    optimizer: dict[str, Any]
    torch_rng: torch.Tensor
    generators: dict[str, dict[str, Any]]
    counters: dict[str, float]
    chunk_log: list[tuple[int, int]]
    ring: dict[str, Any] | None
    # The running weight average; None for a run without one and in older snapshots.
    averaged: dict[str, Any] | None = None


def training_settings(arguments: dict[str, Any]) -> dict[str, Any]:
    """The settings that decide what a run learns; a resume must match them."""
    return {
        name: str(value) for name, value in arguments.items() if name not in RESUME_SAFE_SETTINGS
    }


# Settings added after runs were already started. A snapshot made before one existed ran with its
# default, so a missing entry reads as that default and a paused run still resumes.
ADDED_SETTING_DEFAULTS = {
    "own_melon_share": "0.0",
    "gm_n_step": "0",
    "gm_success_repeat": "0",
    "expert_games": "all",
    "keep_weights": "best",
    "teacher_models": "None",
    "rich_columns": "None",
    "raycast": "True",
}


def check_settings(saved: dict[str, Any], current: dict[str, Any], run_dir: Path) -> None:
    saved = {
        **{name: value for name, value in ADDED_SETTING_DEFAULTS.items() if name in current},
        **saved,
    }
    differing = sorted(
        name for name in saved.keys() | current.keys() if saved.get(name) != current.get(name)
    )
    if not differing:
        return
    details = ", ".join(f"{name}: {saved.get(name)} -> {current.get(name)}" for name in differing)
    raise StateMismatchError(
        f"{run_dir} was started with different settings ({details}); "
        "use a new run name, or delete the run directory to start over"
    )


class ChunkStore:
    """One compressed file per round holding the transitions that round added to the buffer."""

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def path(self, round_number: int) -> Path:
        return self.directory / CHUNK_NAME.format(round=round_number)

    def write(self, round_number: int, batch: TransitionBatch) -> None:
        fields = {
            name: getattr(batch, name) for name in BATCH_FIELDS if getattr(batch, name) is not None
        }
        temporary = self.path(round_number).with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **fields)
        os.replace(temporary, self.path(round_number))

    def read(self, round_number: int) -> TransitionBatch:
        with np.load(self.path(round_number)) as stored:
            return TransitionBatch(**{name: stored[name] for name in stored.files})

    def prune(self, keep: set[int]) -> None:
        for file in self.directory.glob("round-*.npz"):
            if int(file.stem.split("-")[1]) not in keep:
                file.unlink()


def chunks_to_keep(chunk_log: list[tuple[int, int]], capacity: int) -> list[int]:
    """The newest rounds whose transitions fill a buffer of `capacity`; older rows are gone."""
    kept: list[int] = []
    rows = 0
    for round_number, count in reversed(chunk_log):
        if rows >= capacity:
            break
        kept.append(round_number)
        rows += count
    return sorted(kept)


def restore_buffer(buffer: TransitionBuffer, store: ChunkStore, rounds: list[int]) -> None:
    """Refills the buffer oldest chunk first, so its newest rows are the newest chunks."""
    for round_number in rounds:
        buffer.add(store.read(round_number))


def generator_state(generator: np.random.Generator) -> dict[str, Any]:
    return generator.bit_generator.state


def restore_generator(generator: np.random.Generator, state: dict[str, Any]) -> None:
    generator.bit_generator.state = state


def save_snapshot(run_dir: Path, snapshot: Snapshot) -> None:
    """Saves the snapshot atomically, keeping the previous one in case this write is cut short."""
    current = run_dir / STATE_FILE
    temporary = run_dir / f"{STATE_FILE}.tmp"
    torch.save(snapshot, temporary)
    if current.exists():
        os.replace(current, run_dir / PREVIOUS_STATE_FILE)
    os.replace(temporary, current)


def load_snapshot(run_dir: Path) -> Snapshot | None:
    """The newest readable snapshot of the run, or None when it has none."""
    for name in (STATE_FILE, PREVIOUS_STATE_FILE):
        path = run_dir / name
        if not path.exists():
            continue
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception:  # noqa: BLE001 - a half-written file must fall back to the older one
            continue
    return None


def write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Saves one checkpoint file atomically, so a stop mid-write leaves the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_checkpoint(path: Path) -> dict[str, Any] | None:
    """The checkpoint at `path`, or None when it is missing or unreadable."""
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - a half-written file counts as no checkpoint
        return None


def clear_state(run_dir: Path) -> None:
    """Removes the snapshots and chunks of a run that ended for good."""
    for name in (STATE_FILE, PREVIOUS_STATE_FILE, f"{STATE_FILE}.tmp"):
        (run_dir / name).unlink(missing_ok=True)
    chunk_dir = run_dir / CHUNK_DIR
    if chunk_dir.exists():
        for file in chunk_dir.iterdir():
            file.unlink()
        chunk_dir.rmdir()


@dataclass
class RunPersistence:
    """Saves and restores one run: the pieces are the live objects the training loop owns."""

    run_dir: Path
    settings: dict[str, Any]
    online: torch.nn.Module
    target: torch.nn.Module
    optimizer: torch.optim.Optimizer
    buffer: TransitionBuffer
    generators: dict[str, np.random.Generator]
    ring: NearDeathRing | None
    averaged: torch.nn.Module | None = None
    chunks: ChunkStore = field(init=False)
    chunk_log: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.chunks = ChunkStore(self.run_dir / CHUNK_DIR)

    def restore(self) -> tuple[int, dict[str, float]] | None:
        """Loads the newest snapshot into the live objects; returns its round and counters."""
        snapshot = load_snapshot(self.run_dir)
        if snapshot is None:
            return None
        check_settings(snapshot.settings, self.settings, self.run_dir)
        self.online.load_state_dict(snapshot.online)
        self.target.load_state_dict(snapshot.target)
        self.optimizer.load_state_dict(snapshot.optimizer)
        if self.averaged is not None:
            # A snapshot without an average restarts it from the live weights.
            self.averaged.load_state_dict(snapshot.averaged or snapshot.online)
        torch.set_rng_state(snapshot.torch_rng)
        for name, generator in self.generators.items():
            restore_generator(generator, snapshot.generators[name])
        if self.ring is not None and snapshot.ring is not None:
            self.ring.restore(snapshot.ring)
        self.chunk_log = list(snapshot.chunk_log)
        restore_buffer(
            self.buffer, self.chunks, [round_number for round_number, _ in self.chunk_log]
        )
        return snapshot.round, snapshot.counters

    def record_round(self, round_number: int, batch: TransitionBatch) -> None:
        """Stores the transitions a round added to the buffer."""
        self.chunks.write(round_number, batch)
        self.chunk_log.append((round_number, len(batch.returns_n)))

    def save(self, round_number: int, counters: dict[str, float]) -> None:
        """Snapshots the run after `round_number` and drops chunks the buffer no longer holds."""
        kept = chunks_to_keep(self.chunk_log, self.buffer.capacity)
        self.chunk_log = [entry for entry in self.chunk_log if entry[0] in kept]
        save_snapshot(
            self.run_dir,
            Snapshot(
                round=round_number,
                settings=self.settings,
                online=self.online.state_dict(),
                target=self.target.state_dict(),
                optimizer=self.optimizer.state_dict(),
                torch_rng=torch.get_rng_state(),
                generators={name: generator_state(g) for name, g in self.generators.items()},
                counters=counters,
                chunk_log=self.chunk_log,
                ring=self.ring.snapshot() if self.ring is not None else None,
                averaged=None if self.averaged is None else self.averaged.state_dict(),
            ),
        )
        self.chunks.prune(set(kept))
