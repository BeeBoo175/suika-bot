"""Choosing which recorded games to learn from.

The recordings mix two kinds of games: solo games, one board per file, and cooperative files that
hold two boards, one per player. The cooperative boards are shorter and weaker (fewer merge a
watermelon pair), so a learner may do better with the solo games only, or with the solo games plus
the cooperative boards that scored well. A board's score is read from its last recorded position.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from suika_learner.expert_data import ExpertData
from suika_learner.transitions import _board_score_potential

MODES = ("all", "solo", "strong")
# The last recorded board of a solo game is worth at least this much; the weakest cooperative boards
# fall far below it.
STRONG_BOARD_SCORE = 6000.0


def solo_game_ids(data: ExpertData) -> np.ndarray:
    """Ids of the games whose recording file holds only that one board."""
    files = [name.split("#")[0] for name in data.game_names]
    per_file = Counter(files)
    return np.array([game for game, file in enumerate(files) if per_file[file] == 1])


def strong_game_ids(data: ExpertData) -> np.ndarray:
    """Ids of the solo games and of the cooperative boards that ended with a strong position."""
    layout = data.layout
    potential = _board_score_potential(data.observations, layout.max_fruits, layout.fruit_fields)
    last_row = {game: row for row, game in enumerate(data.games)}
    strong = [game for game, row in last_row.items() if potential[row] >= STRONG_BOARD_SCORE]
    return np.union1d(solo_game_ids(data), np.array(strong, dtype=np.int64))


def games_for_mode(data: ExpertData, mode: str) -> np.ndarray:
    if mode == "solo":
        return solo_game_ids(data)
    if mode == "strong":
        return strong_game_ids(data)
    if mode == "all":
        return np.unique(data.games)
    raise ValueError(f"expert games must be one of {MODES}, not {mode!r}")


def select_games(data: ExpertData, game_ids: np.ndarray) -> ExpertData:
    """The recorded rows of the given games, in their original order."""
    keep = np.isin(data.games, game_ids)
    return replace(
        data,
        observations=data.observations[keep],
        columns=data.columns[keep],
        games=data.games[keep],
        drops=data.drops[keep],
    )
