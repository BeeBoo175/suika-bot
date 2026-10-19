from pathlib import Path

import numpy as np
import pytest

from suika_learner.gates import (
    EvalRecord,
    GatePolicy,
    append_test,
    consistency_value,
    decide,
    paired_difference,
    paired_tests,
    read_tests,
)

SEEDS = list(range(200_000, 200_128))


def record(round_number: int, drops: np.ndarray, scores: np.ndarray | None = None) -> EvalRecord:
    scores = scores if scores is not None else drops * 12.0
    return EvalRecord(round_number, SEEDS, drops.tolist(), scores.tolist())


def outcomes_at(
    rounds: list[int], base: np.ndarray, shift: float, noise_seed: int = 5
) -> list[EvalRecord]:
    generator = np.random.default_rng(noise_seed)
    return [
        record(round_number, base + shift + generator.normal(0, 4, len(base)))
        for round_number in rounds
    ]


BASE = np.random.default_rng(1).normal(330, 60, len(SEEDS))
POLICY = GatePolicy(grace_round=30, cap_round=60)
ROUNDS = [20, 30, 40, 50, 60]


def test_nothing_is_decided_inside_the_grace_period():
    verdict = decide(
        POLICY, 20, outcomes_at([10, 20], BASE, -200), [outcomes_at([10, 20], BASE, 0)]
    )

    assert verdict.action == "continue"


def test_a_variant_that_is_clearly_worse_stops_after_the_grace_period():
    verdict = decide(POLICY, 50, outcomes_at(ROUNDS, BASE, -40), [outcomes_at(ROUNDS, BASE, 0)])

    assert verdict.action == "worse" and verdict.stops


def test_a_variant_that_is_clearly_better_is_promoted():
    verdict = decide(POLICY, 50, outcomes_at(ROUNDS, BASE, 40), [outcomes_at(ROUNDS, BASE, 0)])

    assert verdict.action == "promote" and not verdict.stops


def test_an_undecided_variant_keeps_going_before_the_cap_and_stops_as_noise_at_it():
    variant = outcomes_at(ROUNDS, BASE, 0, noise_seed=6)
    reference = outcomes_at(ROUNDS, BASE, 0, noise_seed=7)

    before = decide(POLICY, 50, variant, [reference])
    at_cap = decide(POLICY, 60, variant, [reference])

    assert before.action == "continue"
    assert at_cap.action == "noise" and at_cap.stops


def test_too_few_paired_tests_are_never_judged():
    verdict = decide(
        POLICY, 40, outcomes_at([30, 40], BASE, -100), [outcomes_at([30, 40], BASE, 0)]
    )

    assert verdict.action == "continue"


def test_tests_on_different_seeds_are_not_paired():
    other_seeds = [seed + 1 for seed in SEEDS]
    reference = [
        EvalRecord(item.round, other_seeds, item.drops, item.scores)
        for item in outcomes_at(ROUNDS, BASE, 0)
    ]

    verdict = decide(POLICY, 60, outcomes_at(ROUNDS, BASE, -100), [reference])

    assert verdict.action == "continue"


def test_the_breakthrough_metric_counts_games_past_the_score_barrier():
    ours = [record(1, BASE, np.full(len(SEEDS), 6000.0))]
    theirs = [record(1, BASE, np.full(len(SEEDS), 3000.0))]

    difference, low, high = paired_difference(ours, [[theirs[0]]], "breakthrough", 0.9)

    assert difference == 1.0 and low == 1.0 and high == 1.0


def test_the_consistency_value_caps_games_past_the_barrier():
    many_just_short = record(1, BASE, np.full(len(SEEDS), 3600.0))
    few_huge = record(1, BASE, np.where(np.arange(len(SEEDS)) < 16, 40000.0, 3000.0))

    assert consistency_value(few_huge) < consistency_value(many_just_short)
    assert consistency_value(record(1, BASE, np.full(len(SEEDS), 9000.0))) == 5500.0


def test_tests_round_trip_through_the_file(tmp_path: Path):
    first = record(10, BASE[:4], BASE[:4] * 2)
    second = record(20, BASE[:4], BASE[:4] * 3)

    append_test(tmp_path, first)
    append_test(tmp_path, second)

    assert read_tests(tmp_path) == [
        EvalRecord(10, SEEDS, first.drops, first.scores),
        EvalRecord(20, SEEDS, second.drops, second.scores),
    ]


def test_a_run_without_tests_reads_as_empty(tmp_path: Path):
    assert read_tests(tmp_path) == []


def test_a_grace_round_after_the_cap_is_rejected():
    with pytest.raises(ValueError, match="grace round"):
        GatePolicy(grace_round=70, cap_round=60)


def test_an_unknown_metric_is_rejected():
    with pytest.raises(ValueError, match="gate metric"):
        GatePolicy(grace_round=10, cap_round=20, metric="luck")


def test_several_references_are_averaged_before_the_comparison():
    ours = [record(1, BASE, np.full(len(SEEDS), 6000.0))]
    lucky = record(1, BASE, np.full(len(SEEDS), 6000.0))
    unlucky = record(1, BASE, np.full(len(SEEDS), 3000.0))

    difference, _, _ = paired_difference(ours, [[lucky, unlucky]], "breakthrough", 0.9)

    assert difference == 0.5


def test_a_test_is_paired_only_when_every_reference_made_it():
    variant = outcomes_at(ROUNDS, BASE, 0)
    short = outcomes_at([20, 30], BASE, 0, noise_seed=8)
    full = outcomes_at(ROUNDS, BASE, 0, noise_seed=9)

    ours, groups = paired_tests(variant, [short, full])

    assert [item.round for item in ours] == [20, 30]
    assert all(len(group) == 2 for group in groups)


FUTILE_POLICY = GatePolicy(grace_round=30, cap_round=60, futile_below=0.0)
EARLY_ROUNDS = [20, 25, 30]


def test_a_variant_with_no_positive_sign_stops_as_futile_at_the_grace_round():
    reference = outcomes_at(EARLY_ROUNDS, BASE, 0)

    verdict = decide(FUTILE_POLICY, 30, reference, [reference])

    assert verdict.action == "futile"
    assert verdict.stops


def test_a_variant_ahead_at_the_grace_round_is_not_futile():
    verdict = decide(
        FUTILE_POLICY, 30, outcomes_at(EARLY_ROUNDS, BASE, 40), [outcomes_at(EARLY_ROUNDS, BASE, 0)]
    )

    assert verdict.action == "promote"


def test_without_a_futility_threshold_an_unproven_variant_keeps_going_to_the_cap():
    reference = outcomes_at(EARLY_ROUNDS, BASE, 0)

    verdict = decide(POLICY, 30, reference, [reference])

    assert verdict.action == "continue"
