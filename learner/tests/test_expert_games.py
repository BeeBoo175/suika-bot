"""Tests for choosing which recorded games to learn from."""

import numpy as np
import pytest

from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.expert_games import (
    games_for_mode,
    select_games,
    solo_game_ids,
    strong_game_ids,
)

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)
STRONG_FRUITS = 8


def recorded_games() -> ExpertData:
    """Game 0: solo. Games 1 and 2: one cooperative file, board 1 strong and board 2 weak."""
    boards = np.zeros((6, LAYOUT.observation_size), dtype=np.float32)
    boards[1, 0 : 3 * STRONG_FRUITS : 3] = 11.0
    boards[3, 0 : 3 * STRONG_FRUITS : 3] = 11.0
    games = np.array([0, 0, 1, 1, 2, 2])
    return ExpertData(
        observations=boards,
        columns=np.zeros(6, dtype=np.int64),
        games=games,
        drops=np.array([0, 1, 0, 1, 0, 1]),
        layout=LAYOUT,
        mirror_axis_x=0.0,
        game_names=["a.bin#x", "b.bin#y", "b.bin#z"],
    )


def test_solo_games_are_the_files_with_one_board():
    assert solo_game_ids(recorded_games()).tolist() == [0]


def test_strong_games_add_the_cooperative_boards_that_ended_well():
    data = recorded_games()

    assert strong_game_ids(data).tolist() == [0, 1]


def test_selecting_games_keeps_their_rows_in_order():
    data = recorded_games()

    chosen = select_games(data, games_for_mode(data, "strong"))

    assert chosen.games.tolist() == [0, 0, 1, 1]
    assert len(chosen.observations) == 4


def test_an_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="expert games"):
        games_for_mode(recorded_games(), "best")
