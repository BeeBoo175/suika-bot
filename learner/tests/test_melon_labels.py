"""Tests for the watermelon-soon labels attached to episode transitions."""

import numpy as np

from suika_learner.model import WATERMELON_TYPE
from suika_learner.transitions import TransitionBuffer, melon_labels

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
