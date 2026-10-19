"""Where practice games begin: an empty container, or a top player's board from the recordings.

Starting part of the games on recorded mid- and late-game boards spends practice on the phase
where games are lost, instead of replaying the easy opening every time. The boards come from the
expert dataset (every recorded drop's board), so no game has to be replayed to reach them; the
environment settles them at rest before the first drop.
"""

from __future__ import annotations

import numpy as np

from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.model import WATERMELON_TYPE

# Boards this many drops into a recorded game or later hold enough fruit to be worth starting from.
MIN_START_DROP = 50
NEAR_DEATH_MIN_BEFORE = 20
NEAR_DEATH_MAX_BEFORE = 60
NEAR_DEATH_MIN_READY = 2000
NEAR_DEATH_RING_CAPACITY = 20_000
MELON_RING_CAPACITY = 5_000
MELON_RING_MIN_READY = 100


def count_watermelons(observations: np.ndarray, layout: ObservationLayout) -> np.ndarray:
    """Counts type-11 (watermelon) fruits currently on the board for each row in `observations`."""
    fruit_types = observations[:, 0 : layout.max_fruits * layout.fruit_fields : layout.fruit_fields]
    return np.sum(fruit_types == WATERMELON_TYPE, axis=1, dtype=np.int64)


def one_watermelon_rows(data: ExpertData) -> np.ndarray:
    """Recorded boards far enough into their game that already hold exactly one watermelon."""
    eligible = (count_watermelons(data.observations, data.layout) == 1) & (
        data.drops >= MIN_START_DROP
    )
    return data.observations[eligible]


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
        melon_share: float = 0.0,
        own_melon_ring: NearDeathRing | None = None,
        own_melon_share: float = 0.0,
        own_melon_min_ready: int = MELON_RING_MIN_READY,
    ):
        if not 0 <= late_share <= 1:
            raise ValueError(f"late_share must lie in 0..1, not {late_share}")
        if not 0 <= near_death_share <= 1 or late_share + near_death_share > 1.0 + 1e-9:
            raise ValueError(
                f"late_share + near_death_share must lie in 0..1, "
                f"got {late_share} + {near_death_share}"
            )
        shares = melon_share + late_share + near_death_share + own_melon_share
        if not 0 <= melon_share <= 1 or not 0 <= own_melon_share <= 1 or shares > 1.0 + 1e-9:
            raise ValueError(
                f"the start shares must add up to at most 1, got near-death {near_death_share}, "
                f"late {late_share}, one-watermelon {melon_share}, own watermelon "
                f"{own_melon_share}"
            )
        self._melon_rows = one_watermelon_rows(data) if melon_share > 0 else None
        if self._melon_rows is not None and len(self._melon_rows) == 0:
            raise ValueError("no recorded board holds exactly one watermelon")
        self._melon_share = melon_share
        self._rows = data.observations[data.drops >= MIN_START_DROP]
        if late_share > 0 and len(self._rows) == 0:
            raise ValueError(f"no recorded board is {MIN_START_DROP} drops or more into its game")
        self._layout = data.layout
        self._late_share = late_share
        self._near_death_share = near_death_share
        self._near_death_ring = near_death_ring
        self._near_death_min_ready = near_death_min_ready
        self._own_melon_ring = own_melon_ring
        self._own_melon_share = own_melon_share
        self._own_melon_min_ready = own_melon_min_ready
        self._rng = rng

    def sample(self, count: int) -> list[dict | None]:
        """One start per game: a ring board, a one-watermelon board, a late board or empty.

        The shares are laid out in that order on a single roll, so a share of zero leaves the other
        draws exactly as they were.
        """
        ring_ready = (
            self._near_death_ring is not None
            and self._near_death_share > 0
            and self._near_death_ring.size >= self._near_death_min_ready
        )
        ring_cutoff = self._near_death_share if ring_ready else 0.0
        own_ready = (
            self._own_melon_ring is not None
            and self._own_melon_share > 0
            and self._own_melon_ring.size >= self._own_melon_min_ready
        )
        own_cutoff = ring_cutoff + (self._own_melon_share if own_ready else 0.0)
        melon_cutoff = own_cutoff + self._melon_share
        late_cutoff = melon_cutoff + self._late_share
        starts: list[dict | None] = []
        for _ in range(count):
            roll = self._rng.random()
            if roll < ring_cutoff:
                assert self._near_death_ring is not None
                starts.append(self._start_from(self._near_death_ring.sample_row(self._rng)))
            elif roll < own_cutoff:
                assert self._own_melon_ring is not None
                starts.append(self._start_from(self._own_melon_ring.sample_row(self._rng)))
            elif roll < melon_cutoff:
                assert self._melon_rows is not None
                starts.append(self._start_from(self._melon_rows[self._draw(len(self._melon_rows))]))
            elif roll < late_cutoff:
                starts.append(self._start_from(self._rows[self._draw(len(self._rows))]))
            else:
                starts.append(None)
        return starts

    def _draw(self, size: int) -> int:
        return int(self._rng.integers(size))

    def _start_from(self, row: np.ndarray) -> dict:
        return {"board": board_from_row(row, self._layout.max_fruits, self._layout.fruit_fields)}


def fixed_late_starts(data: ExpertData, count: int, seed: int) -> list[dict]:
    """The same recorded boards every time, for evaluations that must stay comparable."""
    rows = data.observations[data.drops >= MIN_START_DROP]
    picked = np.random.default_rng(seed).choice(len(rows), size=count, replace=False)
    return [
        {"board": board_from_row(rows[index], data.layout.max_fruits, data.layout.fruit_fields)}
        for index in sorted(picked)
    ]
