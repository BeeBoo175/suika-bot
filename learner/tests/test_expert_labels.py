"""Tests for the planning targets read off the recorded games."""

import numpy as np
import pytest
import torch

from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.expert_labels import (
    approach_window_rows,
    next_columns,
    soon_labels,
    soon_targets,
)
from suika_learner.imitation import planning_loss
from suika_learner.model import WATERMELON_TYPE, NetworkConfig, PolicyValueNet

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def two_games() -> ExpertData:
    """Game 0 forms a watermelon at row 2 and merges a pair at row 5 (of 8); game 1 never does."""
    boards = np.zeros((12, LAYOUT.observation_size), dtype=np.float32)
    boards[2:8, 0] = WATERMELON_TYPE
    boards[5:8, 0] = WATERMELON_TYPE + 5
    return ExpertData(
        observations=boards,
        columns=np.arange(12, dtype=np.int64) % LAYOUT.columns,
        games=np.array([0] * 8 + [1] * 4),
        drops=np.array(list(range(8)) + list(range(4))),
        layout=LAYOUT,
        mirror_axis_x=0.0,
        game_names=["a#x", "b#y"],
    )


def test_next_columns_look_ahead_inside_the_game_and_stop_at_its_end():
    data = two_games()

    ahead = next_columns(data, 3)

    assert ahead[0].tolist() == [1, 2, 3]
    assert ahead[6].tolist() == [7, -1, -1]
    assert ahead[8].tolist() == [1, 2, 3]
    assert ahead[11].tolist() == [-1, -1, -1]


def test_soon_labels_mark_the_window_before_the_event_and_unknowable_rows():
    labels = soon_labels(10, event_row=6, horizon=3)

    assert labels.tolist() == [0, 0, 0, 1, 1, 1, -1, -1, -1, -1]
    assert soon_labels(10, None, 3).tolist() == [0, 0, 0, 0, 0, 0, 0, -1, -1, -1]


def test_soon_targets_follow_the_watermelon_and_the_pair_merge_of_each_game():
    data = two_games()

    targets = soon_targets(data, horizon=2)

    assert targets[1].tolist() == [1.0, 0.0]
    assert targets[4].tolist() == [-1.0, 1.0]
    assert targets[8].tolist() == [0.0, 0.0]


def test_the_approach_window_covers_the_drops_before_a_pair_merge_only():
    data = two_games()

    window = approach_window_rows(data, 2)

    assert np.flatnonzero(window).tolist() == [3, 4]


def test_planning_loss_ignores_unknown_labels_and_trains_every_output():
    torch.manual_seed(0)
    network = PolicyValueNet(LAYOUT, NetworkConfig(aux_dim=2 * LAYOUT.columns + 2))
    rows = torch.zeros((4, LAYOUT.observation_size))
    chunks = torch.tensor([[1, 2], [3, -1], [-1, -1], [0, 1]])
    soon = torch.tensor([[1.0, 0.0], [-1.0, -1.0], [0.0, 1.0], [-1.0, 0.0]])

    _, _, aux = network.forward_with_aux(rows)
    loss = planning_loss(aux, chunks, soon, LAYOUT.columns)
    loss.backward()

    assert aux.shape == (4, 2 * LAYOUT.columns + 2)
    assert loss.item() > 0.0
    assert network.aux.weight.grad is not None
    with pytest.raises(ValueError, match="planning-target"):
        PolicyValueNet(LAYOUT).forward_with_aux(rows)
