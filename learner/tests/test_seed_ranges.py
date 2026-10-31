import pytest

from suika_learner.afterstate import EVAL_FIRST_SEED
from suika_learner.evaluate import DEV_GAMES
from suika_learner.seed_ranges import (
    DEV_FIRST_SEED,
    FINAL_FIRST_SEED,
    LARGEST_RUN_SEED,
    SEEDS_PER_RUN,
    selfplay_first_seed,
)

ENGINE_SEEDS = 2**32


def test_no_run_trains_on_a_test_or_held_out_game():
    held_out_end = FINAL_FIRST_SEED + DEV_GAMES

    assert EVAL_FIRST_SEED < DEV_FIRST_SEED < FINAL_FIRST_SEED
    assert DEV_FIRST_SEED + DEV_GAMES <= FINAL_FIRST_SEED
    assert selfplay_first_seed(0) > held_out_end


def test_run_seeds_have_separate_ranges_the_engine_can_hold():
    assert selfplay_first_seed(1) - selfplay_first_seed(0) == SEEDS_PER_RUN
    assert selfplay_first_seed(LARGEST_RUN_SEED) + SEEDS_PER_RUN <= ENGINE_SEEDS


@pytest.mark.parametrize("run_seed", [-1, LARGEST_RUN_SEED + 1])
def test_a_run_seed_outside_the_ranges_is_rejected(run_seed: int):
    with pytest.raises(ValueError, match="run seed"):
        selfplay_first_seed(run_seed)
