"""Builds the comparison report's tables, numbers and charts from finished runs.

Only complete work enters: a recipe is reported when every training seed has its evaluation, and
everything left out is listed. Runs evaluated with different settings are refused.
Writes `report.md`, `metrics.json` and SVG charts into `--output`.
Usage: cd learner; uv run suika-report --eval-set dev
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from suika_learner.env_pool import REPO_ROOT
from suika_learner.gates import TESTS_FILE
from suika_learner.log import Log
from suika_learner.pipeline_stages import RESULTS_DIR, RUNS_DIR
from suika_learner.recipes import (
    ABLATIONS,
    MAIN_RECIPES,
    REFERENCE,
    REFERENCE_RECIPE,
    SEARCH_VARIANTS,
    SEEDS,
    Recipe,
)
from suika_learner.report_charts import dot_chart, line_chart
from suika_learner.report_metrics import (
    COMPARED_METRICS,
    barrier_share,
    paired_difference,
    probability_of_improvement,
    run_metrics,
    survival_curve,
)

SOURCE = "report"
REPORT_DIR = REPO_ROOT / ".cache" / "report"
# Settings that must match for two evaluations to be compared.
SHARED_SETTINGS = (
    "first_seed",
    "games",
    "max_drops",
    "top_k",
    "ply2_k",
    "exact_planning",
    "risk_aversion",
    "prior_weight",
    "workers",
    "halves",
)
SURVIVAL_POINTS = 100
TABLE_METRICS = (
    "barrier share",
    "mean score",
    "interquartile mean score",
    "median score",
    "p10 score",
    "p90 score",
    "share at 15000 or more",
    "max score",
    "median drops",
    "share reaching the drop cap",
)


class ReportError(ValueError):
    """The finished runs cannot be compared as they stand."""


def read_games(path: Path) -> list[dict]:
    games = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return sorted(games, key=lambda game: game["seed"])


def result_path(results: Path, run: str, eval_set: str, variant: str = "") -> Path:
    suffix = f"-{variant}" if variant else ""
    return results / f"{run}-{eval_set}{suffix}.jsonl"


def load_recipe(results: Path, recipe: Recipe, eval_set: str, variant: str = "") -> dict | None:
    """The games and settings of every seed of a recipe, or None while any seed is missing."""
    paths = [result_path(results, recipe.run_name(seed), eval_set, variant) for seed in SEEDS]
    if not all(path.is_file() for path in paths):
        return None
    metas = [
        json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8")) for path in paths
    ]
    games = [read_games(path) for path in paths]
    first = [game["seed"] for game in games[0]]
    for path, rows, meta in zip(paths, games, metas, strict=True):
        if [game["seed"] for game in rows] != first or len(rows) != meta["games"]:
            raise ReportError(f"{path} does not hold the same test games as {paths[0]}")
    return {"games": games, "metas": metas}


def check_same_settings(loaded: dict[str, dict]) -> dict:
    """The settings every evaluation shares; refuses a mix."""
    seen: dict[tuple, str] = {}
    for name, data in loaded.items():
        for meta in data["metas"]:
            seen.setdefault(tuple(meta[key] for key in SHARED_SETTINGS), name)
    if len(seen) > 1:
        raise ReportError(
            f"evaluations differ in {', '.join(SHARED_SETTINGS)}: "
            + "; ".join(f"{name} {values}" for values, name in seen.items())
        )
    return dict(zip(SHARED_SETTINGS, next(iter(seen)), strict=True))


def scores_of(data: dict) -> np.ndarray:
    """[training seeds, test games] of scores."""
    return np.array(
        [[game["score"] for game in games] for games in data["games"]], dtype=np.float64
    )


def _mean_of_seeds(values: list[float | None]) -> float | None:
    """The mean over the seeds that show a measure, None when none does."""
    shown = [value for value in values if value is not None]
    return float(np.mean(shown)) if shown else None


def recipe_summary(data: dict) -> dict:
    per_seed = [run_metrics(games) for games in data["games"]]
    seconds = sum(meta["seconds"] for meta in data["metas"])
    drops = sum(meta["drops"] for meta in data["metas"])
    return {
        "per seed": per_seed,
        "mean": {key: _mean_of_seeds([seed[key] for seed in per_seed]) for key in per_seed[0]},
        # Games share the GPU in batches, so this is throughput, not the wait for one move.
        "evaluation milliseconds per drop": 1000.0 * seconds / max(drops, 1),
    }


def comparison(data: dict, reference: dict) -> dict:
    ours, theirs = scores_of(data), scores_of(reference)
    return {
        **{metric: asdict(paired_difference(ours, theirs, metric)) for metric in COMPARED_METRICS},
        "probability of improvement": probability_of_improvement(ours, theirs),
    }


def in_run_curve(runs: Path, recipe: Recipe) -> tuple[list[int], list[float]] | None:
    """Barrier share of the in-run tests by round, averaged over the seeds that share a round."""
    curves = []
    for seed in SEEDS:
        path = runs / f"{recipe.run_name(seed)}-distill" / TESTS_FILE
        if not path.is_file():
            return None
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        curves.append(
            {record["round"]: barrier_share(np.array(record["scores"])) for record in records}
        )
    rounds = sorted(set.intersection(*(set(curve) for curve in curves)))
    if not rounds:
        return None
    return rounds, [100.0 * float(np.mean([curve[at] for curve in curves])) for at in rounds]


def build_charts(loaded: dict[str, dict], runs: Path, eval_set: str) -> dict[str, str]:
    charts = {}
    groups = {
        "recipes": (REFERENCE_RECIPE, *MAIN_RECIPES),
        "ablations": (REFERENCE_RECIPE, *ABLATIONS),
    }
    for group, recipes in groups.items():
        present = [recipe for recipe in recipes if recipe.name in loaded]
        # The reference alone compares nothing.
        if all(recipe is REFERENCE_RECIPE for recipe in present):
            continue
        rows = [
            (recipe.name, [100.0 * barrier_share(row) for row in scores_of(loaded[recipe.name])])
            for recipe in present
        ]
        charts[f"{group}-barrier.svg"] = dot_chart(
            f"Games past the barrier, {group} (%)",
            f"Each dot is one training seed on the {eval_set} games; the bar is their mean.",
            rows,
        )
        survival = []
        for recipe in present:
            games = [game for seed in loaded[recipe.name]["games"] for game in seed]
            drops = np.linspace(0, max(game["drops"] for game in games), SURVIVAL_POINTS)
            share = 100.0 * survival_curve(games, drops)
            survival.append((recipe.name, drops.tolist(), share.tolist()))
        charts[f"{group}-survival.svg"] = line_chart(
            f"Games still alive, {group} (%)",
            "All training seeds pooled; games stopped by the cap count as alive up to it.",
            survival,
            "drops",
        )
        curves = [(recipe.name, in_run_curve(runs, recipe)) for recipe in present]
        drawn = [(name, curve[0], curve[1]) for name, curve in curves if curve is not None]
        if drawn:
            charts[f"{group}-learning.svg"] = line_chart(
                f"In-run tests past the barrier, {group} (%)",
                "Live weights on the in-run test games, mean of seeds: progress only, not results.",
                drawn,
                "distillation round",
            )
    return charts


def _format(metric: str, value: float) -> str:
    return f"{100.0 * value:.1f}%" if "share" in metric else f"{value:,.0f}"


def _change(metric: str, change: dict) -> str:
    scale, unit = (100.0, " points") if "share" in metric else (1.0, "")
    digits = 1 if "share" in metric else 0
    text = (
        f"{scale * change['value']:+,.{digits}f}{unit} "
        f"[{scale * change['low']:+,.{digits}f}, {scale * change['high']:+,.{digits}f}]"
    )
    clear = change["low"] > 0.0 or change["high"] < 0.0
    return text if clear else f"{text} (not clear)"


def markdown(report: dict) -> str:
    settings = ", ".join(f"{key} {value}" for key, value in report["settings"].items())
    lines = [
        f"# Comparison on the {report['evaluation set']} games",
        "",
        f"Evaluation settings: {settings}.",
        "",
        "Values are means over the training seeds.",
        "",
        "| Model | " + " | ".join(TABLE_METRICS) + " |",
        "|---|" + "---|" * len(TABLE_METRICS),
    ]
    for name, summary in report["recipes"].items():
        cells = [_format(metric, summary["mean"][metric]) for metric in TABLE_METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    for title, key in (
        (f"Difference from {REFERENCE}", "differences"),
        ("Difference from the full search", "search"),
    ):
        if not report[key]:
            continue
        lines += [
            "",
            f"## {title}",
            "",
            "95% bootstrap intervals over training seeds and test games.",
            "",
            "| Model | " + " | ".join(COMPARED_METRICS) + " | chance of outscoring |",
            "|---|" + "---|" * (len(COMPARED_METRICS) + 1),
        ]
        for name, change in report[key].items():
            cells = [_change(metric, change[metric]) for metric in COMPARED_METRICS]
            chance = f"{100.0 * change['probability of improvement']:.1f}%"
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {chance} |")
    if report["charts"]:
        lines += ["", "## Charts", ""]
        lines += [f"![{name}]({name})" for name in report["charts"]]
    if report["left out"]:
        lines += ["", "## Left out as incomplete", ""]
        lines += [f"- {name}" for name in report["left out"]]
    return "\n".join(lines) + "\n"


def build_report(results: Path, runs: Path, eval_set: str) -> tuple[dict, dict[str, str]]:
    """The report's data and its charts, from the finished evaluations in `results`."""
    recipes = (REFERENCE_RECIPE, *MAIN_RECIPES, *ABLATIONS)
    loaded, left_out = {}, []
    for recipe in recipes:
        data = load_recipe(results, recipe, eval_set)
        if data is None:
            left_out.append(recipe.name)
        else:
            loaded[recipe.name] = data
    if not loaded:
        raise ReportError(f"no recipe has all its {eval_set} evaluations in {results}")
    settings = check_same_settings(loaded)
    search = {}
    for recipe in recipes:
        if recipe.name not in loaded:
            continue
        for variant in SEARCH_VARIANTS:
            data = load_recipe(results, recipe, eval_set, variant)
            if data is not None:
                search[f"{recipe.name}, {variant}"] = comparison(data, loaded[recipe.name])
    differences = {}
    if REFERENCE in loaded:
        differences = {
            name: comparison(data, loaded[REFERENCE])
            for name, data in loaded.items()
            if name != REFERENCE
        }
    charts = build_charts(loaded, runs, eval_set)
    report = {
        "evaluation set": eval_set,
        "settings": settings,
        "recipes": {name: recipe_summary(data) for name, data in loaded.items()},
        "differences": differences,
        "search": search,
        "charts": list(charts),
        "left out": left_out,
    }
    return report, charts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-set", choices=("dev", "final"), default="dev")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--output", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    try:
        report, charts = build_report(args.results, args.runs, args.eval_set)
    except ReportError as error:
        raise SystemExit(f"error: {error}") from None
    folder = args.output / args.eval_set
    folder.mkdir(parents=True, exist_ok=True)
    for name, chart in charts.items():
        (folder / name).write_text(chart, encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (folder / "report.md").write_text(markdown(report), encoding="utf-8")
    Log().info(SOURCE, f"{len(report['recipes'])} complete recipes written to {folder}")


if __name__ == "__main__":
    main()
