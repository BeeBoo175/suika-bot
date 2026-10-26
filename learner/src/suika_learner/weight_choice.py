"""Which weights a training run keeps: the best of its noisy tests, or simply the last ones.

An in-run test plays a few dozen games, so its score moves by far more than a round of training
changes the network. Keeping the weights of the luckiest test (and stopping when no test beats it)
can return a network from round 0 or a few rounds in. `final` ignores the tests for both decisions:
the run trains for all its rounds and keeps the last weights, and the tests only chart the progress.
"""

from __future__ import annotations

KEEP_BEST = "best"
KEEP_FINAL = "final"
KEEP_CHOICES = (KEEP_BEST, KEEP_FINAL)


def judge_test(
    keep_weights: str, test_value: float, best_value: float, no_gain: int, min_gain: float
) -> tuple[bool, float, int]:
    """Whether a test earns a new best, with the updated best value and count of tests without gain.

    A run that keeps the final weights has no best: nothing improves and nothing is counted.
    """
    if keep_weights == KEEP_FINAL:
        return False, best_value, no_gain
    if test_value > best_value + min_gain:
        return True, test_value, 0
    return False, best_value, no_gain + 1


def plateaued(keep_weights: str, no_gain: int, patience: int) -> bool:
    """Whether the run stops because `patience` tests in a row brought no gain."""
    return keep_weights == KEEP_BEST and no_gain >= patience
