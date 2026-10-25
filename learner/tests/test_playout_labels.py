"""Tests for the playout labels that measure how much a first move matters."""

import numpy as np
import torch

from suika_learner.expert_data import ObservationLayout
from suika_learner.model import NetworkConfig, PolicyValueNet
from suika_learner.playout_labels import candidate_columns, separation

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def test_separation_reports_how_far_the_best_move_is_from_the_networks_own_pick():
    shares = np.array([[0.1, 0.5, 0.3], [0.4, 0.4, 0.4]])

    summary = separation(shares, np.array([0, 0]))

    assert summary["mean_best_share"] == np.mean([0.5, 0.4])
    assert summary["mean_own_share"] == np.mean([0.1, 0.4])
    assert summary["boards_where_another_move_is_better"] == 0.5
    assert np.isclose(summary["mean_range"], np.mean([0.4, 0.0]))


def test_candidate_columns_are_distinct_and_ranked_best_first():
    torch.manual_seed(0)
    network = PolicyValueNet(LAYOUT, NetworkConfig()).eval()
    rows = np.zeros((3, LAYOUT.observation_size), dtype=np.float32)

    columns = candidate_columns(network, rows, torch.device("cpu"), 4)

    assert columns.shape == (3, 4)
    assert all(len(set(row)) == 4 for row in columns.tolist())
    with torch.no_grad():
        logits, _ = network(torch.from_numpy(rows))
    assert columns[0, 0] == int(logits[0].argmax())


def test_only_boards_with_a_mixed_success_share_are_played_again(tmp_path):
    from suika_learner.playout_labels import informative_boards

    shares = np.array([[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]])
    plays = np.full((3, 2), 12)
    np.savez(
        tmp_path / "labels.npz",
        boards=np.arange(3)[:, None] * np.ones((3, 4), dtype=np.float32),
        columns=np.array([[1, 2], [3, 4], [5, 6]]),
        shares=shares,
        plays=plays,
    )

    boards, columns = informative_boards(tmp_path / "labels.npz")

    assert boards.shape == (1, 4)
    assert columns.tolist() == [[3, 4]]
