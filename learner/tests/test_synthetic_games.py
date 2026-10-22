"""Tests for the won self-play games that join the expert data."""

import numpy as np
import pytest

from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.synthetic_games import (
    add_synthetic_games,
    load_shards,
    passed_the_barrier,
    save_shard,
)

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def one_game(length: int) -> dict[str, np.ndarray]:
    return {
        "observations": np.ones((length, LAYOUT.observation_size), dtype=np.float32),
        "columns": np.arange(length, dtype=np.int64) % LAYOUT.columns,
        "targets": np.full((length, LAYOUT.columns), 1.0 / LAYOUT.columns, dtype=np.float32),
    }


def expert_rows(count: int) -> ExpertData:
    return ExpertData(
        observations=np.zeros((count, LAYOUT.observation_size), dtype=np.float32),
        columns=np.zeros(count, dtype=np.int64),
        games=np.zeros(count, dtype=np.int64),
        drops=np.arange(count, dtype=np.int64),
        layout=LAYOUT,
        mirror_axis_x=0.0,
        game_names=["a#x"],
    )


def test_only_a_fruit_above_the_watermelon_counts_as_passing_the_barrier():
    assert not passed_the_barrier(11)
    assert passed_the_barrier(12)
    assert passed_the_barrier(23)


def test_shards_round_trip_with_game_ids_and_drop_numbers(tmp_path):
    save_shard(tmp_path / "games-0000.npz", [one_game(3), one_game(2)], first_game_id=1000)

    shards = load_shards(tmp_path)

    assert shards["games"].tolist() == [1000, 1000, 1000, 1001, 1001]
    assert shards["drops"].tolist() == [0, 1, 2, 0, 1]
    assert shards["targets"].dtype == np.float16
    with pytest.raises(FileNotFoundError):
        load_shards(tmp_path / "missing")


def test_synthetic_rows_follow_the_expert_rows_with_aligned_targets(tmp_path):
    save_shard(tmp_path / "games-0000.npz", [one_game(4)], first_game_id=1000)
    shards = load_shards(tmp_path)
    expert = expert_rows(6)
    expert_targets = np.full((6, LAYOUT.columns), 0.5, dtype=np.float32)

    merged, targets = add_synthetic_games(expert, expert_targets, shards)
    none_merged, none_targets = add_synthetic_games(expert, None, shards)

    assert len(merged.observations) == len(targets) == 10
    assert merged.games[-1] == 1000
    assert targets[0, 0] == 0.5 and targets[-1, 0] == pytest.approx(1.0 / LAYOUT.columns, rel=1e-2)
    assert none_targets[:6].sum() == 0.0 and none_targets[6:].sum() > 0.0
    assert len(none_merged.columns) == 10
