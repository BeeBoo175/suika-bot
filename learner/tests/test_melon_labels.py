"""Tests for the watermelon-soon labels attached to episode transitions."""

import numpy as np

from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.model import WATERMELON_TYPE
from suika_learner.transitions import (
    TransitionBatch,
    TransitionBuffer,
    melon_labels,
    pair_merge_game_rows,
    repeat_rows,
)

MAX_FRUITS = 4
FIELDS = 3


def _boards(melons_per_step: list[int]) -> np.ndarray:
    boards = np.zeros((len(melons_per_step), MAX_FRUITS * FIELDS + 1), dtype=np.float32)
    for row, count in enumerate(melons_per_step):
        for slot in range(count):
            boards[row, slot * FIELDS] = WATERMELON_TYPE
    return boards


def test_labels_mark_the_steps_that_see_a_watermelon_form_within_the_horizon():
    obs = _boards([0, 0, 0, 0, 1, 1])
    after = _boards([0, 0, 0, 1, 1, 1])
    died = np.zeros(6, dtype=bool)

    labels = melon_labels(obs, after, died, horizon=2, max_fruits=MAX_FRUITS, fruit_fields=FIELDS)

    # The watermelon forms at step 3, so steps 2 and 3 see it within two drops; the others whose
    # window is recorded know it does not; the last step's window runs past the recorded end.
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, 0, -1])


def test_a_death_inside_the_window_settles_the_label_as_no_watermelon():
    obs = _boards([0, 0, 0])
    after = _boards([0, 0, 0])
    died = np.array([False, False, True])

    labels = melon_labels(obs, after, died, horizon=5, max_fruits=MAX_FRUITS, fruit_fields=FIELDS)

    np.testing.assert_array_equal(labels, [0, 0, 0])


def test_buffer_keeps_labels_and_marks_rows_without_them_unknown():
    from suika_learner.transitions import TransitionBatch

    size = MAX_FRUITS * FIELDS + 1

    def batch(count: int, labels: np.ndarray | None) -> TransitionBatch:
        zeros = np.zeros(count, dtype=np.float32)
        obs = np.zeros((count, size), dtype=np.float32)
        return TransitionBatch(obs, obs, zeros, zeros, melon_soon=labels)

    buffer = TransitionBuffer(5, size)
    buffer.add(batch(3, np.array([1, 0, -1], dtype=np.float32)))
    buffer.add(batch(2, None))
    sampled = buffer.sample(200, np.random.default_rng(0))

    assert sampled.melon_soon is not None
    assert set(np.unique(sampled.melon_soon)) == {-1.0, 0.0, 1.0}
    assert (buffer.melon_soon[3:5] == -1.0).all()


def test_games_that_merged_a_watermelon_pair_are_found_by_the_fruit_above_the_watermelon():
    layout = ObservationLayout(
        observation_size=MAX_FRUITS * FIELDS + 1,
        max_fruits=MAX_FRUITS,
        fruit_fields=FIELDS,
        bag_types=0,
        columns=8,
    )
    boards = np.zeros((4, layout.observation_size), dtype=np.float32)
    boards[0, 0] = WATERMELON_TYPE
    boards[3, 0] = WATERMELON_TYPE + 12
    data = ExpertData(
        observations=boards,
        columns=np.zeros(4, dtype=np.int64),
        games=np.array([0, 0, 1, 1]),
        drops=np.arange(4),
        layout=layout,
        mirror_axis_x=0.0,
        game_names=["a", "b"],
    )

    assert pair_merge_game_rows(data).tolist() == [2, 3]


def test_repeated_rows_appear_extra_times_in_every_field():
    batch = TransitionBatch(
        obs=np.arange(8, dtype=np.float32).reshape(4, 2),
        next_obs=np.zeros((4, 2), dtype=np.float32),
        returns_n=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        gamma_n=np.zeros(4, dtype=np.float32),
    )

    repeated = repeat_rows(batch, np.array([1, 3]), extra_copies=2)

    assert repeated.returns_n.tolist() == [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 2.0, 4.0]
    assert repeated.obs.shape == (8, 2)
    assert repeat_rows(batch, np.array([1]), extra_copies=0) is batch
