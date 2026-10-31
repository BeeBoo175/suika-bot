"""The fruit-order seeds each use of the game draws from, kept apart so nothing is judged on games
it learned from.

Every test and evaluation seed lies below `SELFPLAY_FIRST_SEED`; self-play starts there. Seeds
must fit the engine's 32-bit fruit queue.
"""

from __future__ import annotations

# The tests a training run makes while it trains.
IN_RUN_TEST_FIRST_SEED = 200_000
# Held-out games: dev seeds compare and choose, final seeds only confirm.
DEV_FIRST_SEED = 300_000
FINAL_FIRST_SEED = 310_000
SELFPLAY_FIRST_SEED = 1_000_000_000
SEEDS_PER_RUN = 1_000_000
LARGEST_RUN_SEED = 999


def selfplay_first_seed(run_seed: int) -> int:
    """The first self-play game of the run with `run_seed`; each run seed has its own range."""
    if not 0 <= run_seed <= LARGEST_RUN_SEED:
        raise ValueError(f"a run seed lies between 0 and {LARGEST_RUN_SEED}, not {run_seed}")
    return SELFPLAY_FIRST_SEED + run_seed * SEEDS_PER_RUN + 1
