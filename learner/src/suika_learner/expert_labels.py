"""Planning targets read off the recorded games, for the imitation stage.

A recorded game shows what the player did next, and also what came of it: the columns of the next
few drops, and whether a watermelon formed or a watermelon pair merged within the next drops.
Learning to predict those from the board pushes the network to represent a plan toward the merge,
not only the next move. Rows are ordered by game and drop, as the dataset stores them.
"""

from __future__ import annotations

import numpy as np

from suika_learner.expert_data import ExpertData
from suika_learner.model import WATERMELON_TYPE

UNKNOWN = -1


def _game_slices(games: np.ndarray) -> list[slice]:
    edges = np.concatenate([[0], np.flatnonzero(np.diff(games) != 0) + 1, [len(games)]])
    return [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def next_columns(data: ExpertData, count: int) -> np.ndarray:
    """[rows, count] columns of the next `count` drops of the same game; -1 past the game's end."""
    columns = np.full((len(data.columns), count), UNKNOWN, dtype=np.int64)
    for game in _game_slices(data.games):
        recorded = data.columns[game]
        for step in range(count):
            shifted = recorded[step + 1 :]
            columns[game][: len(shifted), step] = shifted
    return columns


def soon_labels(length: int, event_row: int | None, horizon: int) -> np.ndarray:
    """1 when the event comes within `horizon` rows, 0 when it does not, -1 when unknowable.

    A window that runs past the end of a game without the event cannot say it never came, and a
    row after the event cannot say anything about it.
    """
    labels = np.full(length, float(UNKNOWN), dtype=np.float32)
    rows = np.arange(length)
    if event_row is None:
        labels[rows + horizon < length] = 0.0
        return labels
    ahead = rows < event_row
    labels[ahead] = (event_row - rows[ahead] <= horizon).astype(np.float32)
    return labels


def _event_rows(data: ExpertData, minimum_tier: int) -> dict[slice, int | None]:
    layout = data.layout
    slots = data.observations[:, : layout.max_fruits * layout.fruit_fields]
    top = slots.reshape(len(slots), layout.max_fruits, layout.fruit_fields)[:, :, 0].max(axis=1)
    found = {}
    for game in _game_slices(data.games):
        hits = np.flatnonzero(top[game] >= minimum_tier)
        found[(game.start, game.stop)] = int(hits[0]) if len(hits) else None
    return found


def soon_targets(data: ExpertData, horizon: int) -> np.ndarray:
    """[rows, 2]: a watermelon forms within `horizon` drops; a pair of them merges within them."""
    targets = np.full((len(data.games), 2), float(UNKNOWN), dtype=np.float32)
    first = _event_rows(data, WATERMELON_TYPE)
    pair = _event_rows(data, WATERMELON_TYPE + 1)
    for game in _game_slices(data.games):
        key = (game.start, game.stop)
        length = game.stop - game.start
        targets[game, 0] = soon_labels(length, first[key], horizon)
        targets[game, 1] = soon_labels(length, pair[key], horizon)
    return targets


def approach_window_rows(data: ExpertData, window: int) -> np.ndarray:
    """True for the rows in the `window` drops before a game's watermelon pair merges."""
    inside = np.zeros(len(data.games), dtype=bool)
    pair = _event_rows(data, WATERMELON_TYPE + 1)
    for game in _game_slices(data.games):
        merge = pair[(game.start, game.stop)]
        if merge is None:
            continue
        rows = np.arange(game.stop - game.start)
        inside[game] = (rows < merge) & (merge - rows <= window)
    return inside
