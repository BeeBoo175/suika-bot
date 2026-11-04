"""The report's numbers: what one run's held-out games show and how two recipes differ.

Pure calculations over per-game rows; report.py reads the files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from suika_learner.gates import BREAKTHROUGH_SCORE

HIGH_SCORE = 15_000
MOST_WATERMELONS = 4
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 17
CONFIDENCE = 0.95


def interquartile_mean(values: np.ndarray) -> float:
    """The mean of the middle half, which a few huge or failed games cannot move far."""
    ordered = np.sort(np.asarray(values, dtype=np.float64), axis=None)
    cut = len(ordered) // 4
    return float(ordered[cut : len(ordered) - cut].mean())


def barrier_share(scores: np.ndarray) -> float:
    return float((np.asarray(scores) >= BREAKTHROUGH_SCORE).mean())


def mean_score(scores: np.ndarray) -> float:
    return float(np.mean(scores))


# Declared before the final run: models are ranked and decided on this measure alone; the others
# describe them.
PRIMARY_METRIC = "barrier share"
SIGNIFICANCE = 1.0 - CONFIDENCE
# The measures recipes are compared on, each over the scores of a set of games.
COMPARED_METRICS = {
    "barrier share": barrier_share,
    "mean score": mean_score,
    "interquartile mean score": interquartile_mean,
}


def run_metrics(games: list[dict]) -> dict[str, float | None]:
    """Every score and behaviour measure of one run's games; None where no game shows it."""
    scores = np.array([game["score"] for game in games], dtype=np.float64)
    drops = np.array([game["drops"] for game in games], dtype=np.float64)
    watermelons = np.array([game["watermelons"] for game in games])
    between = [
        game["secondMelonDrop"] - game["firstMelonDrop"]
        for game in games
        if game["secondMelonDrop"] > 0
    ]
    metrics = {
        "games": len(games),
        "barrier share": barrier_share(scores),
        "second watermelon share": float(np.mean([game["secondMelonDrop"] > 0 for game in games])),
        "mean score": float(scores.mean()),
        "interquartile mean score": interquartile_mean(scores),
        "median score": float(np.median(scores)),
        "p10 score": float(np.percentile(scores, 10)),
        "p90 score": float(np.percentile(scores, 90)),
        "share at 15000 or more": float((scores >= HIGH_SCORE).mean()),
        "max score": float(scores.max()),
        "median drops": float(np.median(drops)),
        "share reaching the drop cap": float(np.mean([not game["died"] for game in games])),
        "median drops from first to second watermelon": (
            float(np.median(between)) if between else None
        ),
    }
    for count in range(MOST_WATERMELONS):
        metrics[f"share with {count} watermelons"] = float((watermelons == count).mean())
    metrics[f"share with {MOST_WATERMELONS} or more watermelons"] = float(
        (watermelons >= MOST_WATERMELONS).mean()
    )
    return metrics


def survival_curve(games: list[dict], drops: np.ndarray) -> np.ndarray:
    """The share of games still alive after each number of drops in `drops`.

    A game stopped by the cap counts as alive up to the cap.
    """
    lengths = np.array([game["drops"] for game in games])
    capped = np.array([not game["died"] for game in games])
    alive = (lengths[None, :] > drops[:, None]) | (
        capped[None, :] & (lengths[None, :] >= drops[:, None])
    )
    return alive.mean(axis=1)


@dataclass(frozen=True)
class Difference:
    """How much higher one recipe scores than another, with a 95% bootstrap interval."""

    value: float
    low: float
    high: float
    # Two-sided bootstrap p-value of no difference, uncorrected.
    p_value: float = 1.0

    @property
    def clear(self) -> bool:
        return self.low > 0.0 or self.high < 0.0


def paired_difference(
    ours: np.ndarray, theirs: np.ndarray, metric: str, resamples: int = BOOTSTRAP_RESAMPLES
) -> Difference:
    """`ours` minus `theirs` on one metric; both are [training seeds, test games] of scores.

    Training seed n of each recipe shares its start and self-play seeds, and test game m is the
    same fruit order for every run, so both are resampled in pairs: first the training seeds, then
    the test games.
    """
    if ours.shape != theirs.shape:
        raise ValueError(
            f"recipes are paired run by run and game by game: {ours.shape} != {theirs.shape}"
        )
    measure = COMPARED_METRICS[metric]
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    seeds, games = ours.shape
    samples = np.empty(resamples)
    for index in range(resamples):
        rows = generator.integers(0, seeds, size=seeds)
        columns = generator.integers(0, games, size=games)
        picked = np.ix_(rows, columns)
        samples[index] = np.mean(
            [measure(a) - measure(b) for a, b in zip(ours[picked], theirs[picked], strict=True)]
        )
    tail = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(samples, [tail, 1.0 - tail])
    point = np.mean([measure(a) - measure(b) for a, b in zip(ours, theirs, strict=True)])
    # Counting the observed sample too keeps a finite number of resamples from claiming zero.
    beyond = min((samples <= 0.0).sum(), (samples >= 0.0).sum())
    p_value = min(1.0, 2.0 * (beyond + 1) / (resamples + 1))
    return Difference(float(point), float(low), float(high), float(p_value))


def holm_adjusted(p_values: list[float]) -> list[float]:
    """p-values corrected for making several comparisons at once (Holm, 1979)."""
    order = np.argsort(p_values, kind="stable")
    adjusted = [0.0] * len(p_values)
    largest = 0.0
    for rank, index in enumerate(order):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = float(largest)
    return adjusted


def performance_profile(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """The share of games scoring at least each threshold."""
    return (np.asarray(scores).reshape(1, -1) >= thresholds[:, None]).mean(axis=1)


def probability_of_improvement(ours: np.ndarray, theirs: np.ndarray) -> float:
    """The chance that a run of `ours` outscores a run of `theirs` on the same test game.

    Every training run of one is set against every run of the other; a tie counts half
    (Agarwal et al., 2021).
    """
    ahead = ours[:, None, :] > theirs[None, :, :]
    tied = ours[:, None, :] == theirs[None, :, :]
    return float(ahead.mean() + 0.5 * tied.mean())
