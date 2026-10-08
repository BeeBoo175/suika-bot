"""Exact planning: a lookahead from the exact world must turn out exactly as the real step does."""

import numpy as np

from suika_learner.env_pool import EnvPool
from suika_learner.log import Log

COLUMNS = 8
GAMES = 12
STEPS = 60
FRUIT_VALUES = 64 * 3


def _mismatching_plans(exact: bool) -> tuple[int, int]:
    """Plans every column for every game, takes one random step, and counts plans that differ from
    what the step then produced (fruit positions or score gain)."""
    rng = np.random.default_rng(5)
    mismatches = comparisons = 0
    next_seed = 1000
    with EnvPool(workers=1, games_per_worker=GAMES, columns=COLUMNS, log=Log(echo=False)) as pool:
        pool.set_exact_planning(exact)
        pool.reset(list(range(GAMES)), list(range(100, 100 + GAMES)))
        every_column = np.tile(np.arange(COLUMNS), (GAMES, 1))
        for _ in range(STEPS):
            probed = pool.probe(every_column)
            chosen = rng.integers(0, COLUMNS, size=GAMES)
            stepped = pool.step(chosen)
            for game in range(GAMES):
                column = chosen[game]
                if probed.died[game, column] or stepped.died[game]:
                    assert probed.died[game, column] == stepped.died[game]
                    continue
                comparisons += 1
                planned = probed.observations[game, column, :FRUIT_VALUES]
                actual = stepped.observations[game, :FRUIT_VALUES]
                same_gain = probed.score_gain[game, column] == stepped.score_gain[game]
                if not (np.array_equal(planned, actual) and same_gain):
                    mismatches += 1
            finished = np.flatnonzero(stepped.died).tolist()
            if finished:
                seeds = list(range(next_seed, next_seed + len(finished)))
                next_seed += len(finished)
                pool.reset(finished, seeds)
    return mismatches, comparisons


def test_exact_planning_matches_the_real_step_exactly():
    mismatches, comparisons = _mismatching_plans(exact=True)
    assert comparisons > 400
    assert mismatches == 0


def test_planning_from_fruit_at_rest_is_the_default_and_can_differ():
    mismatches, comparisons = _mismatching_plans(exact=False)
    assert comparisons > 400
    assert mismatches > 0
