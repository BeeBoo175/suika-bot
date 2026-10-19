"""Stops an experiment that is not proving itself, using a reference run's tests at the same rounds.

Every in-run test plays the same fixed seeds, so a variant and its reference can be compared game
by game. The gate pools the last few tests, bootstraps the paired difference and decides:
  - before the grace round nothing is decided, so a method that starts slowly is not killed;
  - after it, a variant that is clearly worse than the reference stops (`worse`);
  - a variant whose interval lies above zero is promoted early (`promote`);
  - at the grace round, a variant whose paired difference is not above `futile_below` stops
    (`futile`): an idea with no positive sign halfway through is not worth the other half;
  - at the cap round, a variant that did not clearly gain stops as indistinguishable from noise
    (`noise`), because more rounds of an unproven method cost compute and rarely change the answer.
Tests are noisy, so these rules are conservative; they remove clear failures and unproven runs,
and the final judgement is still the large held-out evaluation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

TESTS_FILE = "tests.jsonl"
VERDICT_FILE = "verdict.json"
BREAKTHROUGH_SCORE = 5500.0
METRICS = ("drops", "score", "breakthrough")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 17


@dataclass(frozen=True)
class EvalRecord:
    """One in-run test: the per-game outcomes of the fixed test seeds at the end of a round."""

    round: int
    seeds: list[int]
    drops: list[float]
    scores: list[float]


@dataclass(frozen=True)
class GatePolicy:
    grace_round: int
    cap_round: int
    metric: str = "drops"
    window: int = 3
    confidence: float = 0.9
    futile_below: float | None = None

    def __post_init__(self) -> None:
        if self.metric not in METRICS:
            raise ValueError(f"gate metric must be one of {METRICS}, not {self.metric!r}")
        if self.grace_round > self.cap_round:
            raise ValueError("the grace round cannot come after the cap round")


@dataclass(frozen=True)
class Verdict:
    action: str  # continue, worse, futile, promote or noise
    reason: str
    round: int
    difference: float = 0.0
    low: float = 0.0
    high: float = 0.0

    @property
    def stops(self) -> bool:
        return self.action in ("worse", "futile", "noise")


def append_test(directory: Path, record: EvalRecord) -> None:
    with (directory / TESTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record)) + "\n")


def read_tests(directory: Path) -> list[EvalRecord]:
    path = directory / TESTS_FILE
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [EvalRecord(**row) for row in rows]


def write_verdict(directory: Path, verdict: Verdict) -> None:
    (directory / VERDICT_FILE).write_text(json.dumps(asdict(verdict)) + "\n", encoding="utf-8")


def metric_values(record: EvalRecord, metric: str) -> np.ndarray:
    if metric == "drops":
        return np.asarray(record.drops, dtype=np.float64)
    scores = np.asarray(record.scores, dtype=np.float64)
    if metric == "score":
        return scores
    return (scores >= BREAKTHROUGH_SCORE).astype(np.float64)


def consistency_value(record: EvalRecord) -> float:
    """Mean score with every game capped at the breakthrough score.

    A game that already passed the barrier adds no more than the barrier, so a few huge games cannot
    outweigh the many that die before it; this ranks tests by how consistently games get that far.
    """
    scores = np.asarray(record.scores, dtype=np.float64)
    return float(np.minimum(scores, BREAKTHROUGH_SCORE).mean())


def paired_difference(
    variant: list[EvalRecord],
    reference: list[list[EvalRecord]],
    metric: str,
    confidence: float,
) -> tuple[float, float, float]:
    """Mean difference (variant minus reference) per seed over the paired tests, with its interval.

    Each test is compared with the mean of the reference runs' tests at that round, so several
    reference runs average out the luck of any one training seed. Each seed's difference is
    averaged over the tests, then the seeds are bootstrapped.
    """
    per_test = [
        metric_values(ours, metric)
        - np.mean([metric_values(theirs, metric) for theirs in group], axis=0)
        for ours, group in zip(variant, reference, strict=True)
    ]
    per_seed = np.mean(per_test, axis=0)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    picks = generator.integers(0, len(per_seed), size=(BOOTSTRAP_RESAMPLES, len(per_seed)))
    means = per_seed[picks].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(per_seed.mean()), float(low), float(high)


def paired_tests(
    variant: list[EvalRecord], references: list[list[EvalRecord]]
) -> tuple[list[EvalRecord], list[list[EvalRecord]]]:
    """The variant's tests that every reference run also made at the same round on the same seeds.

    Returns them oldest first, each with the matching test of every reference run.
    """
    by_round = [{record.round: record for record in reference} for reference in references]
    ours: list[EvalRecord] = []
    groups: list[list[EvalRecord]] = []
    for record in variant:
        matches = [rounds.get(record.round) for rounds in by_round]
        if all(match is not None and match.seeds == record.seeds for match in matches):
            ours.append(record)
            groups.append([match for match in matches if match is not None])
    return ours, groups


def decide(
    policy: GatePolicy,
    round_number: int,
    variant: list[EvalRecord],
    references: list[list[EvalRecord]],
) -> Verdict:
    """The gate's decision after the test of `round_number`."""
    if round_number < policy.grace_round:
        return Verdict("continue", "inside the grace period", round_number)
    ours, theirs = paired_tests(variant, references)
    ours, theirs = ours[-policy.window :], theirs[-policy.window :]
    if len(ours) < policy.window:
        return Verdict("continue", "too few paired tests to judge", round_number)
    difference, low, high = paired_difference(ours, theirs, policy.metric, policy.confidence)
    figures = f"{policy.metric} {difference:+.3f} [{low:+.3f}, {high:+.3f}] vs the reference"
    if high < 0.0:
        return Verdict("worse", f"clearly worse: {figures}", round_number, difference, low, high)
    if policy.futile_below is not None and round_number == policy.grace_round:
        if difference <= policy.futile_below:
            reason = f"no positive sign at the grace round: {figures}"
            return Verdict("futile", reason, round_number, difference, low, high)
    if low > 0.0:
        return Verdict("promote", f"clearly better: {figures}", round_number, difference, low, high)
    if round_number >= policy.cap_round:
        reason = f"not distinguishable from the reference at the cap: {figures}"
        return Verdict("noise", reason, round_number, difference, low, high)
    return Verdict("continue", f"undecided: {figures}", round_number, difference, low, high)
