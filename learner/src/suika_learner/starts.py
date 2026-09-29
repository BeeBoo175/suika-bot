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


def board_from_row(row: np.ndarray, max_fruits: int, fruit_fields: int) -> list[dict]:
    """The fruit of one observation row as a start board for the environment."""
    slots = row[: max_fruits * fruit_fields].reshape(max_fruits, fruit_fields)
    return [
        {"type": int(kind), "x": float(x), "y": float(y)} for kind, x, y in slots[:, :3] if kind > 0
    ]


class StartSampler:
    """Draws starts: a share `late_share` from recorded boards, the rest from an empty container."""

    def __init__(self, data: ExpertData, late_share: float, rng: np.random.Generator):
        if not 0 <= late_share <= 1:
            raise ValueError(f"late_share must lie in 0..1, not {late_share}")
        self._rows = data.observations[data.drops >= MIN_START_DROP]
        if late_share > 0 and len(self._rows) == 0:
            raise ValueError(f"no recorded board is {MIN_START_DROP} drops or more into its game")
        self._layout = data.layout
        self._late_share = late_share
        self._rng = rng

    def sample(self, count: int) -> list[dict | None]:
        starts: list[dict | None] = []
        for _ in range(count):
            if self._rng.random() >= self._late_share:
                starts.append(None)
                continue
            row = self._rows[self._rng.integers(len(self._rows))]
            starts.append(
                {"board": board_from_row(row, self._layout.max_fruits, self._layout.fruit_fields)}
            )
        return starts


def fixed_late_starts(data: ExpertData, count: int, seed: int) -> list[dict]:
    """The same recorded boards every time, for evaluations that must stay comparable."""
    rows = data.observations[data.drops >= MIN_START_DROP]
    picked = np.random.default_rng(seed).choice(len(rows), size=count, replace=False)
    return [
        {"board": board_from_row(rows[index], data.layout.max_fruits, data.layout.fruit_fields)}
        for index in sorted(picked)
    ]
