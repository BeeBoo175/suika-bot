import json
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import pytest

from suika_learner.evaluate import parse_arguments, write_games, write_meta
from suika_learner.play_check import GameRecord
from suika_learner.report import ReportError, build_report, markdown
from suika_learner.report_charts import line_chart, nice_ticks
from suika_learner.report_metrics import (
    interquartile_mean,
    paired_difference,
    probability_of_improvement,
    run_metrics,
    survival_curve,
)


def game(score: float, drops: int = 100, died: bool = True, melons: int = 0, second: int = 0):
    record = GameRecord(
        seed=0,
        drops=drops,
        score=score,
        capped=not died,
        watermelons=melons,
        first_melon_drop=second // 2,
        second_melon_drop=second,
    )
    return record.as_row()


def evaluation(folder: Path, run: str, scores: list[float], max_drops: int = 15_000) -> None:
    """Writes an evaluation exactly as suika-evaluate does."""
    model = folder / "model.pt"
    model.write_bytes(b"weights")
    output = folder / f"{run}-dev.jsonl"
    args = parse_arguments(
        ["--model", str(model), "--output", str(output), "--games", str(len(scores))]
        + ["--max-drops", str(max_drops)]
    )
    records = [
        GameRecord(seed=300_000 + n, drops=50 + n, score=score, capped=False)
        for n, score in enumerate(scores)
    ]
    write_meta(args, seconds=1.0, drops=sum(record.drops for record in records))
    write_games(records, output)


def test_the_interquartile_mean_ignores_the_outer_quarters():
    assert interquartile_mean(np.array([0, 4, 6, 1000])) == 5


def test_run_metrics_count_the_barrier_and_the_watermelons():
    metrics = run_metrics(
        [game(6000, melons=2, second=400), game(1000), game(20_000, melons=5, second=200)]
    )

    assert metrics["barrier share"] == pytest.approx(2 / 3)
    assert metrics["share at 15000 or more"] == pytest.approx(1 / 3)
    assert metrics["share with 0 watermelons"] == pytest.approx(1 / 3)
    assert metrics["share with 4 or more watermelons"] == pytest.approx(1 / 3)
    assert metrics["median drops from first to second watermelon"] == 150


def test_a_capped_game_counts_as_alive_up_to_the_cap():
    games = [game(1, drops=10), game(1, drops=20, died=False)]

    curve = survival_curve(games, np.array([0, 9, 10, 20, 21]))

    assert curve.tolist() == [1.0, 1.0, 0.5, 0.5, 0.0]


def test_a_difference_every_run_shows_is_clear_and_noise_is_not():
    generator = np.random.default_rng(0)
    theirs = generator.uniform(2000, 9000, size=(3, 64))

    better = paired_difference(theirs + 500, theirs, "mean score", resamples=500)
    noise = paired_difference(generator.permuted(theirs, axis=1), theirs, "mean score", 500)

    assert better.clear and better.low == pytest.approx(500) and better.high == pytest.approx(500)
    assert not noise.clear


def test_probability_of_improvement_counts_ties_as_half():
    ours = np.array([[2.0, 1.0]])

    assert probability_of_improvement(ours, np.array([[1.0, 1.0]])) == 0.75


def test_only_recipes_with_every_seed_enter_the_report(tmp_path: Path):
    for seed in range(3):
        evaluation(tmp_path, f"avg-r200-g4-s{seed}", [1000, 6000, 7000, 8000])
        evaluation(tmp_path, f"avg-r400-g4-s{seed}", [6000, 7000, 8000, 9000])
    evaluation(tmp_path, "avg-r200-g8-s0", [1, 2, 3, 4])

    report, charts = build_report(tmp_path, tmp_path, "dev")

    assert list(report["recipes"]) == ["avg-r200-g4", "avg-r400-g4"]
    assert "avg-r200-g8" in report["left out"]
    assert report["differences"]["avg-r400-g4"]["barrier share"]["value"] == 0.25
    assert "avg-r400-g4" in markdown(report)
    for chart in charts.values():
        ElementTree.fromstring(chart)


def test_evaluations_with_different_settings_are_refused(tmp_path: Path):
    for seed in range(3):
        evaluation(tmp_path, f"avg-r200-g4-s{seed}", [1000, 6000])
        evaluation(tmp_path, f"avg-r400-g4-s{seed}", [1000, 6000], max_drops=2000)

    with pytest.raises(ReportError, match="differ"):
        build_report(tmp_path, tmp_path, "dev")


def test_a_search_variant_is_compared_with_the_same_models_full_search(tmp_path: Path):
    for seed in range(3):
        evaluation(tmp_path, f"avg-r200-g4-s{seed}", [6000, 7000])
        full = tmp_path / f"avg-r200-g4-s{seed}-dev"
        reduced = tmp_path / f"avg-r200-g4-s{seed}-dev-no-risk"
        for suffix in (".jsonl", ".meta.json"):
            text = full.with_name(full.name + suffix).read_text(encoding="utf-8")
            reduced.with_name(reduced.name + suffix).write_text(text, encoding="utf-8")

    report, _ = build_report(tmp_path, tmp_path, "dev")

    change = report["search"]["avg-r200-g4, no-risk"]["mean score"]
    assert (change["value"], change["low"], change["high"]) == (0, 0, 0)


def test_ticks_cover_the_values_with_round_steps():
    assert nice_ticks(37.1, 55.5) == [35, 40, 45, 50, 55, 60]


def test_a_chart_refuses_more_lines_than_it_can_tell_apart():
    series = [(str(n), [0, 1], [0, n]) for n in range(6)]

    with pytest.raises(ValueError):
        line_chart("title", "note", series, "x")


def test_metrics_stay_valid_json_without_a_second_watermelon(tmp_path: Path):
    for seed in range(3):
        evaluation(tmp_path, f"avg-r200-g4-s{seed}", [10, 20])

    report, _ = build_report(tmp_path, tmp_path, "dev")

    json.dumps(report, allow_nan=False)
