"""Tests for the choice between keeping a run's best-tested weights and its final weights."""

from suika_learner.weight_choice import judge_test, plateaued


def test_a_test_that_beats_the_best_by_the_minimum_gain_is_a_new_best():
    improved, best, no_gain = judge_test("best", 3510.0, 3500.0, 2, 5.0)

    assert improved
    assert best == 3510.0
    assert no_gain == 0


def test_a_test_inside_the_minimum_gain_counts_as_no_gain():
    improved, best, no_gain = judge_test("best", 3504.0, 3500.0, 2, 5.0)

    assert not improved
    assert best == 3500.0
    assert no_gain == 3


def test_keeping_the_final_weights_ignores_even_a_large_test_gain():
    improved, best, no_gain = judge_test("final", 9000.0, 3500.0, 2, 5.0)

    assert not improved
    assert best == 3500.0
    assert no_gain == 2


def test_only_a_run_that_keeps_the_best_stops_on_a_plateau():
    assert plateaued("best", no_gain=4, patience=4)
    assert not plateaued("best", no_gain=3, patience=4)
    assert not plateaued("final", no_gain=40, patience=4)
