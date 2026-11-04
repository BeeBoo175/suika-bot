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
from suika_learner.report_measurements import (
    checks_section,
    cost_section,
    learning_section,
    measurement_markdown,
    quality_section,
    reference_section,
)
from suika_learner.report_metrics import (
    COMPARED_METRICS,
    PRIMARY_METRIC,
    SIGNIFICANCE,
    barrier_share,
    holm_adjusted,
    paired_difference,
    performance_profile,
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
CURVE_POINTS = 100
# Pairs that spend the same self-play drops differently, compared head to head.
EQUAL_COMPUTE_PAIRS = (("avg-r400-g4", "avg-r200-g8"),)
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


def build_charts(loaded: dict[str, dict], eval_set: str) -> dict[str, str]:
    charts = {}
    groups = {
        "recipes": (REFERENCE_RECIPE, *MAIN_RECIPES),
        "ablations": (REFERENCE_RECIPE, *ABLATIONS),
    }
    for group, recipes in groups.items():
        present = [recipe.name for recipe in recipes if recipe.name in loaded]
        # The reference alone compares nothing.
        if all(name == REFERENCE for name in present):
            continue
        rows = [
            (name, [100.0 * barrier_share(row) for row in scores_of(loaded[name])])
            for name in present
        ]
        charts[f"{group}-barrier.svg"] = dot_chart(
            f"Games past the barrier, {group} (%)",
            f"Each dot is one training seed on the {eval_set} games; the bar is their mean.",
            rows,
        )
        highest = max(scores_of(loaded[name]).max() for name in present)
        thresholds = np.linspace(0.0, highest, CURVE_POINTS)
        profiles = [
            (
                name,
                thresholds.tolist(),
                (100.0 * performance_profile(scores_of(loaded[name]), thresholds)).tolist(),
            )
            for name in present
        ]
        charts[f"{group}-profile.svg"] = line_chart(
            f"Games reaching each score, {group} (%)",
            "All training seeds pooled; a higher line is better at that score.",
            profiles,
            "score",
        )
        survival = []
        for name in present:
            games = [game for seed in loaded[name]["games"] for game in seed]
            drops = np.linspace(0, max(game["drops"] for game in games), CURVE_POINTS)
            share = 100.0 * survival_curve(games, drops)
            survival.append((name, drops.tolist(), share.tolist()))
        charts[f"{group}-survival.svg"] = line_chart(
            f"Games still alive, {group} (%)",
            "All training seeds pooled; games stopped by the cap count as alive up to it.",
            survival,
            "drops",
        )
    return charts


def differences_from_reference(loaded: dict[str, dict]) -> dict[str, dict]:
    """Every recipe against the reference, the primary measure corrected within each family."""
    if REFERENCE not in loaded:
        return {}
    differences = {}
    for family in (MAIN_RECIPES, ABLATIONS):
        names = [recipe.name for recipe in family if recipe.name in loaded]
        compared = {name: comparison(loaded[name], loaded[REFERENCE]) for name in names}
        adjusted = holm_adjusted([compared[name][PRIMARY_METRIC]["p_value"] for name in names])
        for name, p_value in zip(names, adjusted, strict=True):
            compared[name]["corrected p"] = p_value
        differences.update(compared)
    return differences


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
        f"**Primary measure, declared in advance: {report['primary measure']}.** A model counts as "
        f"better only when its difference stays below p = {SIGNIFICANCE:.2f} after Holm's "
        "correction for the comparisons made in its family. The other measures describe the "
        "models and decide nothing. With three training seeds the intervals understate the "
        "spread between runs.",
        "",
        "| Model | " + " | ".join(TABLE_METRICS) + " |",
        "|---|" + "---|" * len(TABLE_METRICS),
    ]
    for name, summary in report["recipes"].items():
        cells = [_format(metric, summary["mean"][metric]) for metric in TABLE_METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    for title, key in (
        (f"Difference from {REFERENCE}", "differences"),
        ("Same self-play drops, head to head", "equal compute"),
        ("Difference from the full search", "search"),
    ):
        if not report[key]:
            continue
        corrected = key == "differences"
        columns = [*COMPARED_METRICS, "chance of outscoring"]
        columns += ["corrected p of the primary measure"] if corrected else []
        lines += [
            "",
            f"## {title}",
            "",
            "95% bootstrap intervals over training seeds and test games.",
            "",
            "| Model | " + " | ".join(columns) + " |",
            "|---|" + "---|" * len(columns),
        ]
        for name, change in report[key].items():
            cells = [_change(metric, change[metric]) for metric in COMPARED_METRICS]
            cells.append(f"{100.0 * change['probability of improvement']:.1f}%")
            if corrected:
                verdict = "clear" if change["corrected p"] < SIGNIFICANCE else "not clear"
                cells.append(f"{change['corrected p']:.3f} ({verdict})")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += measurement_markdown(report)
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
    differences = differences_from_reference(loaded)
    equal_compute = {
        f"{first} against {second}": comparison(loaded[first], loaded[second])
        for first, second in EQUAL_COMPUTE_PAIRS
        if first in loaded and second in loaded
    }
    charts = build_charts(loaded, eval_set)
    checks = checks_section(results)
    finished = [recipe for recipe in recipes if recipe.name in loaded]
    quality, quality_charts = quality_section(results, finished)
    learning, learning_charts = learning_section(results, eval_set, finished)
    charts.update(quality_charts | learning_charts)
    report = {
        "evaluation set": eval_set,
        "settings": settings,
        "recipes": {name: recipe_summary(data) for name, data in loaded.items()},
        "primary measure": PRIMARY_METRIC,
        "differences": differences,
        "equal compute": equal_compute,
        "search": search,
        "references": reference_section(results, eval_set, settings, checks),
        "quality": quality,
        "cost": cost_section(runs, finished),
        "learning": learning,
        "checks": checks,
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
