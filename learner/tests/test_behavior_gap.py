"""Tests for the board measures that compare the model's piles with the experts'."""

import numpy as np

from suika_learner.behavior_gap import MEASURES, gap_measures
from suika_learner.expert_data import ObservationLayout
from suika_learner.model import LEFT_WALL_INNER_X, RIGHT_WALL_INNER_X

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)
MIDDLE = 0.5 * (LEFT_WALL_INNER_X + RIGHT_WALL_INNER_X)


def boards() -> np.ndarray:
    rows = np.zeros((2, LAYOUT.observation_size), dtype=np.float32)
    rows[0, 0:3] = [9.0, LEFT_WALL_INNER_X + 0.03, 0.30]
    rows[0, 3:6] = [9.0, MIDDLE, 0.30]
    rows[1, 0:3] = [9.0, MIDDLE, 0.30]
    return rows


def test_every_measure_is_reported_for_every_board():
    measures = gap_measures(boards(), LAYOUT)

    assert set(MEASURES) <= set(measures)
    assert all(len(values) == 2 for values in measures.values())


def test_a_big_fruit_next_to_the_wall_has_a_smaller_wall_gap_than_one_in_the_middle():
    measures = gap_measures(boards(), LAYOUT)

    assert measures["largest_fruit_wall_gap"][0] < measures["largest_fruit_wall_gap"][1]


def test_the_gap_between_two_big_same_tier_fruit_is_measured_only_when_there_are_two():
    measures = gap_measures(boards(), LAYOUT)

    assert np.isfinite(measures["big_pair_gap"][0])
    assert np.isnan(measures["big_pair_gap"][1])
    assert measures["big_fruit_count"].tolist() == [2.0, 1.0]
