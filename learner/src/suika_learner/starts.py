"""Where practice games begin: an empty container, or a top player's board from the recordings.

Starting part of the games on recorded mid- and late-game boards spends practice on the phase
where games are lost, instead of replaying the easy opening every time. The boards come from the
expert dataset (every recorded drop's board), so no game has to be replayed to reach them; the
environment settles them at rest before the first drop.
"""

from __future__ import annotations

import numpy as np

from suika_learner.expert_data import ExpertData

# Boards this many drops into a recorded game or later hold enough fruit to be worth starting from.
MIN_START_DROP = 50
NEAR_DEATH_MIN_BEFORE = 20
NEAR_DEATH_MAX_BEFORE = 60
NEAR_DEATH_MIN_READY = 2000
NEAR_DEATH_RING_CAPACITY = 20_000


def board_from_row(row: np.ndarray, max_fruits: int, fruit_fields: int) -> list[dict]:
    """The fruit of one observation row as a start board for the environment."""
    slots = row[: max_fruits * fruit_fields].reshape(max_fruits, fruit_fields)
    return [
        {"type": int(kind), "x": float(x), "y": float(y)} for kind, x, y in slots[:, :3] if kind > 0
    ]


class NearDeathRing:
    """Fixed-capacity ring buffer of observation rows saved 20–60 drops before self-play deaths."""

    def __init__(self, capacity: int, obs_size: int):
        self.capacity = capacity
        self._rows = np.zeros((capacity, obs_size), dtype=np.float32)
        self.size = 0
        self._cursor = 0

    def add(self, rows: np.ndarray) -> None:
        count = len(rows)
        if count == 0:
            return
        if count >= self.capacity:
            self._rows[:] = rows[count - self.capacity :]
            self.size = self.capacity
            self._cursor = 0
            return
        first = min(count, self.capacity - self._cursor)
        self._rows[self._cursor : self._cursor + first] = rows[:first]
        rem = count - first
        if rem > 0:
            self._rows[:rem] = rows[first:]
        self._cursor = (self._cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample_row(self, rng: np.random.Generator) -> np.ndarray:
        return self._rows[rng.integers(self.size)]

    def snapshot(self) -> dict:
        """The stored rows and the write position, for a run that must continue after a stop."""
        return {"rows": self._rows[: self.size].copy(), "cursor": self._cursor}

    def restore(self, snapshot: dict) -> None:
        rows = snapshot["rows"]
        self._rows[: len(rows)] = rows
        self.size = len(rows)
        self._cursor = snapshot["cursor"]


class StartSampler:
    """Draws starts: shares from near-death ring and recorded boards, the rest empty."""

    def __init__(
        self,
        data: ExpertData,
        late_share: float,
        rng: np.random.Generator,
        near_death_share: float = 0.0,
        near_death_ring: NearDeathRing | None = None,
        near_death_min_ready: int = NEAR_DEATH_MIN_READY,
    ):
        if not 0 <= late_share <= 1:
            raise ValueError(f"late_share must lie in 0..1, not {late_share}")
        if not 0 <= near_death_share <= 1 or late_share + near_death_share > 1.0 + 1e-9:
            raise ValueError(
                f"late_share + near_death_share must lie in 0..1, "
                f"got {late_share} + {near_death_share}"
            )
        self._rows = data.observations[data.drops >= MIN_START_DROP]
        if late_share > 0 and len(self._rows) == 0:
            raise ValueError(f"no recorded board is {MIN_START_DROP} drops or more into its game")
        self._layout = data.layout
        self._late_share = late_share
        self._near_death_share = near_death_share
        self._near_death_ring = near_death_ring
        self._near_death_min_ready = near_death_min_ready
        self._rng = rng

    def sample(self, count: int) -> list[dict | None]:
        starts: list[dict | None] = []
        ring_ready = (
            self._near_death_ring is not None
            and self._near_death_share > 0
            and self._near_death_ring.size >= self._near_death_min_ready
        )
        for _ in range(count):
            roll = self._rng.random()
            if ring_ready and roll < self._near_death_share:
                assert self._near_death_ring is not None
                row = self._near_death_ring.sample_row(self._rng)
                starts.append(
                    {
                        "board": board_from_row(
                            row, self._layout.max_fruits, self._layout.fruit_fields
                        )
                    }
                )
                continue
            late_cutoff = (
                self._near_death_share + self._late_share if ring_ready else self._late_share
            )
            if roll < late_cutoff:
                row = self._rows[self._rng.integers(len(self._rows))]
                starts.append(
                    {
                        "board": board_from_row(
                            row, self._layout.max_fruits, self._layout.fruit_fields
                        )
                    }
                )
                continue
            starts.append(None)
        return starts


def fixed_late_starts(data: ExpertData, count: int, seed: int) -> list[dict]:
    """The same recorded boards every time, for evaluations that must stay comparable."""
    rows = data.observations[data.drops >= MIN_START_DROP]
    picked = np.random.default_rng(seed).choice(len(rows), size=count, replace=False)
    return [
        {"board": board_from_row(rows[index], data.layout.max_fruits, data.layout.fruit_fields)}
        for index in sorted(picked)
    ]
