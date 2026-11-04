"""The report's sections beyond the main evaluation: reference players, board quality, cost,
learning curves and the validity checks.

Each takes only what is complete: a model appears in a section when every seed has the files it
needs. Hours are the wall time of a pipeline job, which may share its GPU with another job.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from suika_learner.measurements import checkpoint_rounds
from suika_learner.pipeline_stages import DISTILL_ARGUMENTS, WARM_UP_ARGUMENTS, recipe_stages
from suika_learner.recipes import REFERENCE, SEEDS, Recipe
from suika_learner.report_charts import SERIES_COLOURS, line_chart
from suika_learner.report_metrics import barrier_share, run_metrics

# afterstate's default, which no recipe changes.
STEPS_PER_ROUND = 96
REFERENCE_PLAYERS = ("random", "hand-value", "imitation", "warm-up")
REFERENCE_METRICS = ("barrier share", "mean score", "median score", "p90 score", "max score")
QUALITY_COLUMNS = {
    "value error": ("value", "mean absolute error"),
    "value bias": ("value", "bias"),
    "value R squared": ("value", "r squared"),
    "calibration error": ("value", "calibration error"),
    "search agrees with first": ("policy", "search column is the policy's first"),
    "search agrees in top 3": ("policy", "search column is in the policy's top 3"),
    "ms per searched drop": ("milliseconds per searched drop",),
    "parameters": ("parameters",),
}
LOG_LINE = re.compile(
    r"^(?P<at>\S+Z) \[pipeline\] INFO "
    r"(?:(?P<paused>paused during )stage \d+/\d+ (?P<paused_stage>[^;]+);"
    r"|stage \d+/\d+ (?P<stage>[^:]+): (?P<text>.*))"
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _games(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _short(path: str) -> str:
    """The folder and file of a path, the same on the box that wrote a log and on this machine."""
    return "/".join(re.split(r"[\\/]", path.strip())[-2:])


def stage_hours(logs: list[str]) -> dict[str, float]:
    """Hours spent building each stage output named in pipeline logs, resumed parts included."""
    hours: dict[str, float] = {}
    for log in logs:
        started: dict[str, datetime] = {}
        spent: dict[str, float] = {}
        for line in log.splitlines():
            match = LOG_LINE.match(line)
            if match is None:
                continue
            at = datetime.fromisoformat(match["at"].replace("Z", "+00:00"))
            stage = match["stage"] or match["paused_stage"]
            text = match["text"] or ""
            if " -m " in text:
                started[stage] = at
                continue
            if stage not in started or not (match["paused"] or text.startswith("wrote ")):
                continue
            spent[stage] = spent.get(stage, 0.0) + (at - started.pop(stage)).total_seconds() / 3600
            if text.startswith("wrote "):
                hours[_short(text.removeprefix("wrote "))] = spent.pop(stage)
    return hours


def _setting(arguments: tuple[str, ...], overrides: dict, flag: str) -> int:
    return int(overrides.get(flag) or arguments[arguments.index(flag) + 1])


def training_amounts(recipe: Recipe) -> dict[str, int]:
    """Self-play drops and learner updates of the warm-up and distillation of one run."""
    totals = {"self-play drops": 0, "learner updates": 0}
    for arguments, overrides in (
        (WARM_UP_ARGUMENTS, recipe.warm),
        (DISTILL_ARGUMENTS, recipe.distill),
    ):
        rounds, games, workers, updates = (
            _setting(arguments, overrides, flag)
            for flag in ("--rounds", "--games", "--workers", "--updates-per-round")
        )
        totals["self-play drops"] += rounds * games * workers * STEPS_PER_ROUND
        totals["learner updates"] += rounds * updates
    return totals


def cost_section(runs: Path, recipes: list[Recipe]) -> dict[str, dict]:
    logs = [path.read_text(encoding="utf-8") for path in sorted(runs.glob("*-pipeline.log"))]
    hours = stage_hours(logs)
    section = {}
    for recipe in recipes:
        per_seed = []
        for seed in SEEDS:
            built = recipe_stages(recipe, seed)[1:4]
            keys = [_short(str(stage.output)) for stage in built]
            if all(key in hours for key in keys):
                per_seed.append(sum(hours[key] for key in keys))
        complete = len(per_seed) == len(SEEDS)
        section[recipe.name] = {
            **training_amounts(recipe),
            "training job hours": float(np.mean(per_seed)) if complete else None,
        }
    return section


def reference_section(
    results: Path, eval_set: str, settings: dict, checks: dict | None
) -> dict[str, dict]:
    """Each reference player's mean measures; random play has one seed, the others all.

    The recorded players come from the replay check: their own games, not the test games.
    """
    section = {}
    for player in REFERENCE_PLAYERS:
        seeds = SEEDS[:1] if player == "random" else SEEDS
        paths = [results / f"ref-{player}-s{seed}-{eval_set}.jsonl" for seed in seeds]
        if not all(path.is_file() for path in paths):
            continue
        for path in paths:
            meta = _json(path.with_suffix(".meta.json"))
            for key in ("first_seed", "games", "max_drops"):
                if meta[key] != settings[key]:
                    raise ValueError(f"{path} was evaluated with another {key} than the recipes")
        per_seed = [run_metrics(_games(path)) for path in paths]
        section[player] = {
            metric: float(np.mean([seed[metric] for seed in per_seed]))
            for metric in REFERENCE_METRICS
        }
    scores = (checks or {}).get("engine", {}).get("recorded scores")
    if scores:
        played = np.array(scores, dtype=np.float64)
        section["recorded players (their own games)"] = {
            "barrier share": barrier_share(played),
            "mean score": float(played.mean()),
            "median score": float(np.median(played)),
            "p90 score": float(np.percentile(played, 90)),
            "max score": float(played.max()),
        }
    return section


def quality_section(results: Path, recipes: list[Recipe]) -> tuple[dict, dict[str, str]]:
    section, charts, seen = {}, {}, set()
    for recipe in recipes:
        paths = [results / f"{recipe.run_name(seed)}-boards.json" for seed in SEEDS]
        if not all(path.is_file() for path in paths):
            continue
        measured = [_json(path) for path in paths]
        sets = {(item["board set sha256"], item["horizon"]) for item in measured}
        seen |= sets
        if len(seen) > 1:
            raise ValueError(f"the board measurements of {recipe.name} used different board sets")
        row = {}
        for column, keys in QUALITY_COLUMNS.items():
            values = []
            for item in measured:
                for key in keys:
                    item = item[key]
                values.append(item)
            shown = [value for value in values if value is not None]
            row[column] = float(np.mean(shown)) if shown else None
        section[recipe.name] = row
        if recipe.name == REFERENCE:
            charts["calibration.svg"] = _calibration_chart(measured)
    return section, charts


def _calibration_chart(measured: list[dict]) -> str:
    bins = [item["value"]["calibration"] for item in measured]
    tenths = list(range(1, len(bins[0]) + 1))
    series = [
        (
            name,
            tenths,
            [float(np.mean([seed[at][name] for seed in bins])) for at in range(len(tenths))],
        )
        for name in ("predicted", "realised")
    ]
    return line_chart(
        f"Predicted and realised return, {REFERENCE}",
        "Fixed boards grouped by predicted value, lowest tenth first; mean of seeds.",
        series,
        "group of boards",
    )


def learning_section(
    results: Path, eval_set: str, recipes: list[Recipe]
) -> tuple[dict, dict[str, str]]:
    """Held-out barrier share at each checkpoint against the self-play behind it."""
    section = {}
    for recipe in recipes:
        warm = training_amounts(recipe)
        rounds = int(recipe.distill["--rounds"])
        per_round = {
            "self-play drops": int(recipe.distill["--games"])
            * _setting(DISTILL_ARGUMENTS, {}, "--workers")
            * STEPS_PER_ROUND,
            "learner updates": _setting(DISTILL_ARGUMENTS, {}, "--updates-per-round"),
        }
        before = {key: warm[key] - rounds * per_round[key] for key in per_round}
        points = []
        for at in checkpoint_rounds(rounds):
            paths = [
                results / f"{recipe.run_name(seed)}-{eval_set}-r{at:04d}.jsonl" for seed in SEEDS
            ]
            if not all(path.is_file() for path in paths):
                break
            shares = [run_metrics(_games(path))["barrier share"] for path in paths]
            points.append(
                {
                    "round": at,
                    **{key: before[key] + at * per_round[key] for key in per_round},
                    "barrier share": float(np.mean(shares)),
                }
            )
        if len(points) == len(checkpoint_rounds(rounds)):
            section[recipe.name] = points
    charts = {}
    drawn = list(section.items())
    # A chart tells only so many lines apart, so further recipes get a chart of their own.
    for number, first in enumerate(range(0, len(drawn), len(SERIES_COLOURS)), start=1):
        series = [
            (
                name,
                [point["self-play drops"] / 1e6 for point in points],
                [100.0 * point["barrier share"] for point in points],
            )
            for name, points in drawn[first : first + len(SERIES_COLOURS)]
        ]
        charts[f"learning-{number}.svg"] = line_chart(
            f"Held-out games past the barrier (%), {eval_set} checkpoints",
            "Saved weights at each quarter of the distillation, mean of seeds.",
            series,
            "self-play drops, millions (warm-up included)",
        )
    return section, charts


def checks_section(results: Path) -> dict | None:
    path = results / "checks.json"
    return _json(path) if path.is_file() else None


def _cell(value: float | None, column: str) -> str:
    if value is None:
        return "not measured"
    if "share" in column or "agrees" in column:
        return f"{100.0 * value:.1f}%"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def _table(title: str, note: str, rows: dict[str, dict]) -> list[str]:
    if not rows:
        return []
    columns = list(next(iter(rows.values())))
    lines = ["", f"## {title}", "", note, "", "| | " + " | ".join(columns) + " |"]
    lines.append("|---|" + "---|" * len(columns))
    for name, row in rows.items():
        cells = [_cell(row[column], column) for column in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def measurement_markdown(report: dict) -> list[str]:
    lines = _table(
        "Reference players",
        "The same held-out games, with the same search except for random play.",
        report["references"],
    )
    lines += _table(
        "Value and policy on the fixed boards",
        "Held-out boards no network trained on; returns as the training discounts them. "
        "Training aims the value at an upper expectile, so some optimism is expected.",
        report["quality"],
    )
    lines += _table(
        "Training cost",
        "Warm-up and distillation self-play; hours include the shared imitation and warm-up and "
        "are wall time of a job that may share its GPU.",
        report["cost"],
    )
    checks = report["checks"]
    if checks:
        lines += ["", "## Validity checks", ""]
        for name, check in checks.items():
            detail = ", ".join(
                f"{key} {value}"
                for key, value in check.items()
                if key not in ("passed", "recorded scores")
            )
            lines.append(f"- {name}: {'passed' if check['passed'] else 'FAILED'} ({detail})")
    else:
        lines += ["", "Validity checks have not been run (`suika-checks`)."]
    return lines
