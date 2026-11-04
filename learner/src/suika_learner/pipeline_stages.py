"""What each stage of a rebuild is: its command, its arguments and the file proving it ended.

Nothing here runs anything; pipeline.py runs the stages.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

from suika_learner.afterstate import FINISHED_FILE
from suika_learner.env_pool import REPO_ROOT
from suika_learner.evaluate import DEV_GAMES
from suika_learner.expert_data import DEFAULT_COLUMNS, default_dataset
from suika_learner.practice import BEST_FILE
from suika_learner.recipes import SEARCH_VARIANTS, SMOKE_PREFIX, SMOKE_SETTINGS, Recipe
from suika_learner.seed_ranges import DEV_FIRST_SEED, FINAL_FIRST_SEED

DEFAULT_SEED = 4
RUNS_DIR = REPO_ROOT / ".cache" / "runs"
MODELS_DIR = REPO_ROOT / ".cache" / "models"
RESULTS_DIR = REPO_ROOT / ".cache" / "replay"
# Fixed so that a rebuild does not depend on the machine's core count: each self-play round collects
# workers x games x steps drops, and the number of dataset shards sets the order of the examples.
SELF_PLAY_WORKERS = "23"
DATASET_ARGUMENTS = ("--workers", "22")

IMITATION_ARGUMENTS = (
    "--pairwise",
    "--edge-values",
    "--column-attn",
    "--queue-in-encoder",
    "--dropout",
    "0.2",
    "--width",
    "256",
    "--layers",
    "6",
    "--heads",
    "8",
    "--hidden",
    "512",
    "--held-out-share",
    "0",
    "--epochs",
    "10",
)
# Warm-up: no search targets yet, a strong pull back to the imitation policy, fast learning.
WARM_UP_ARGUMENTS = (
    "--workers",
    SELF_PLAY_WORKERS,
    "--rounds",
    "40",
    "--games",
    "6",
    "--updates-per-round",
    "120",
    "--n-step",
    "30",
    "--lr",
    "1.5e-4",
    "--kl-weight",
    "0.5",
    "--policy-weight",
    "0",
    "--search-top-k",
    "8",
    "--eval-every",
    "5",
    "--eval-seeds",
    "64",
    "--patience",
    "4",
)
# Distillation: two-drop search (6 first moves, 3 follow-ups) teaches the policy and the value.
# Long cosine-decayed training that keeps the running weight average of its last rounds measured
# 53% of dev games past the second watermelon on three seeds (200 rounds: about 47%); the in-run
# tests only chart progress, so the final weights are kept.
DISTILL_ARGUMENTS = (
    "--workers",
    SELF_PLAY_WORKERS,
    "--rounds",
    "400",
    "--lr-final-fraction",
    "0.1",
    "--average-decay",
    "0.8",
    "--keep-weights",
    "final",
    "--save-every",
    "25",
    "--games",
    "4",
    "--updates-per-round",
    "240",
    "--n-step",
    "30",
    "--lr",
    "5e-5",
    "--kl-weight",
    "0.1",
    "--policy-weight",
    "1.0",
    "--search-top-k",
    "6",
    "--search-ply2-k",
    "3",
    "--eval-every",
    "50",
    "--eval-seeds",
    "128",
    "--patience",
    "4",
    "--min-gain",
    "3",
)


# The evaluation every recipe ends with: the held-out games in two processes of 16 workers each, as
# how games share a search batch changes them slightly, and a cap far past any recorded game.
EVAL_FIRST_SEEDS = {"dev": DEV_FIRST_SEED, "final": FINAL_FIRST_SEED}
EVALUATION_ARGUMENTS = (
    "--games",
    str(DEV_GAMES),
    "--halves",
    "2",
    "--workers",
    "16",
    "--max-drops",
    "15000",
)


def with_overrides(arguments: tuple[str, ...], overrides: dict[str, str]) -> tuple[str, ...]:
    """`arguments` with each flag in `overrides` given its new value, added when absent."""
    replaced = list(arguments)
    for flag, value in overrides.items():
        if flag in replaced:
            replaced[replaced.index(flag) + 1] = value
        else:
            replaced.extend((flag, value))
    return tuple(replaced)


def parse_settings(settings: list[str]) -> dict[str, dict[str, str]]:
    """Turns `stage:--flag=value` experiment settings into per-stage overrides."""
    parsed: dict[str, dict[str, str]] = {}
    for setting in settings:
        stage, _, assignment = setting.partition(":")
        flag, equals, value = assignment.partition("=")
        if stage not in STAGE_KEYS or not flag.startswith("--") or not equals:
            raise SystemExit(f"bad --set {setting!r}; use <{'|'.join(STAGE_KEYS)}>:--flag=value")
        parsed.setdefault(stage, {})[flag] = value
    return parsed


@dataclass(frozen=True)
class Stage:
    """One process of the pipeline: its module, its arguments and the file proving it ended."""

    name: str
    module: str
    arguments: tuple[str, ...]
    output: Path
    # Held while the stage is checked and run, for stages several pipelines may want at once.
    lock: Path | None = None

    def command(self) -> list[str]:
        return [sys.executable, "-m", self.module, *self.arguments]


def pause_path(name: str) -> Path:
    """The file whose existence asks every stage of the run `name` to save its state and stop."""
    return RUNS_DIR / f"{name}.pause"


# Rounds of grace and of proof per stage: a variant is judged against its reference between them.
GATE_ROUNDS = {"warm": (15, 30), "distill": (30, 60)}
STAGE_KEYS = ("imitation", "warm", "distill")
STAGE_NAMES = {
    "imitation": "imitation",
    "warm": "warm-up",
    "distill": "distillation",
    "eval": "evaluation",
}
RELABEL_BLEND = 0.5
RELABEL_FINISHED_FILE = "finished.txt"
# A variant whose paired difference at the grace round is not above this stops there, for the
# hardware time of its second half is better spent on the next idea.
FUTILE_BELOW = 0.0


def gate_settings(
    reference: str | None, warm_reference: str | None = None
) -> dict[str, dict[str, str]]:
    """Overrides that make the warm-up and distillation compare themselves with the stages of the
    finished run `reference` (several, comma-separated, are averaged) and stop when they do not
    prove themselves. The warm-up can use other references, for runs whose reference warm-ups
    left no tests."""
    if reference is None:
        return {}
    references = {"warm": warm_reference or reference, "distill": reference}
    return {
        key: {
            "--gate-reference": ",".join(
                str(RUNS_DIR / f"{name}-{key}") for name in references[key].split(",")
            ),
            "--gate-grace": str(grace),
            "--gate-cap": str(cap),
            "--gate-futile-below": str(FUTILE_BELOW),
        }
        for key, (grace, cap) in GATE_ROUNDS.items()
    }


def build_stages(
    name: str,
    seed: int,
    settings: dict[str, dict[str, str]] | None = None,
    reference: str | None = None,
    warm_reference: str | None = None,
    relabel: bool = False,
    upstream: str | None = None,
) -> list[Stage]:
    """The stages of the run `name`; pure, so the whole recipe can be read and tested.

    With `relabel` the imitation runs twice: a plain imitation, then the search scores of that
    network for every recorded board (the relabel stage), then the imitation again on a blend of
    the expert's move and those scores. The later stages start from the second network.

    The imitation and warm-up are named after `upstream` when given, so runs can share them.
    `settings` are experiment overrides per stage key; a run that uses them is a variant, and a
    variant is adopted only by moving its values into the constants above.
    """
    dataset = default_dataset(DEFAULT_COLUMNS)
    shared = upstream or name
    imitation = MODELS_DIR / f"{shared}-imitation.pt"
    warm_up_run = f"{shared}-warm"
    distill_run = f"{name}-distill"
    warm_up_best = RUNS_DIR / warm_up_run / BEST_FILE
    pausing = ("--pause-file", str(pause_path(name)))
    plain = MODELS_DIR / f"{name}-imitation-plain.pt"
    relabelled = RUNS_DIR / f"{name}-relabel"
    imitation_arguments = (
        *IMITATION_ARGUMENTS,
        "--seed",
        str(seed),
        "--output",
        str(imitation),
        *pausing,
    )
    if relabel:
        first_imitation = Stage(
            "imitation (plain)",
            "suika_learner.imitation",
            (*IMITATION_ARGUMENTS, "--seed", str(seed), "--output", str(plain), *pausing),
            plain,
        )
        relabelling = Stage(
            "relabel",
            "suika_learner.relabel_expert",
            ("--model", str(plain), "--output", str(relabelled)),
            relabelled / RELABEL_FINISHED_FILE,
        )
        imitation_arguments = (
            *imitation_arguments,
            "--search-targets",
            str(relabelled),
            "--search-blend",
            str(RELABEL_BLEND),
        )
        imitation_stages = [first_imitation, relabelling]
    else:
        imitation_stages = []
    stages = [
        Stage("expert data", "suika_learner.expert_data", DATASET_ARGUMENTS, dataset),
        *imitation_stages,
        Stage("imitation", "suika_learner.imitation", imitation_arguments, imitation),
        Stage(
            "warm-up",
            "suika_learner.afterstate",
            (
                "--run",
                warm_up_run,
                "--init",
                str(imitation),
                "--seed",
                str(seed),
                *WARM_UP_ARGUMENTS,
                *pausing,
            ),
            RUNS_DIR / warm_up_run / FINISHED_FILE,
        ),
        Stage(
            "distillation",
            "suika_learner.afterstate",
            (
                "--run",
                distill_run,
                "--init",
                str(warm_up_best),
                "--seed",
                str(seed),
                *DISTILL_ARGUMENTS,
                *pausing,
            ),
            RUNS_DIR / distill_run / FINISHED_FILE,
        ),
    ]
    merged = {key: dict(values) for key, values in gate_settings(reference, warm_reference).items()}
    for key, values in (settings or {}).items():
        merged.setdefault(key, {}).update(values)
    return apply_settings(stages, merged)


def apply_settings(stages: list[Stage], settings: dict[str, dict[str, str]]) -> list[Stage]:
    """Applies per-stage-key overrides to the imitation, warm-up and distillation stages."""
    keys = {"imitation": "imitation", "warm-up": "warm", "distillation": "distill"}
    updated = []
    for stage in stages:
        overrides = settings.get(keys.get(stage.name, ""))
        if overrides:
            stage = replace(stage, arguments=with_overrides(stage.arguments, overrides))
        updated.append(stage)
    return updated


def final_model(name: str) -> Path:
    return RUNS_DIR / f"{name}-distill" / BEST_FILE


def evaluation_arguments(model: Path, output: Path, eval_set: str) -> tuple[str, ...]:
    """The arguments every held-out evaluation of the comparison shares."""
    return (
        "--model",
        str(model),
        "--output",
        str(output),
        "--first-seed",
        str(EVAL_FIRST_SEEDS[eval_set]),
        *EVALUATION_ARGUMENTS,
    )


def evaluation_stage(
    name: str, eval_set: str, variant: str | None, overrides: dict[str, str]
) -> Stage:
    """The held-out evaluation of the run's final network, `variant` removing a search part."""
    suffix = f"-{variant}" if variant else ""
    output = RESULTS_DIR / f"{name}-{eval_set}{suffix}.jsonl"
    arguments = evaluation_arguments(final_model(name), output, eval_set)
    arguments = with_overrides(arguments, overrides)
    if variant:
        arguments = (*arguments, *SEARCH_VARIANTS[variant])
    return Stage("evaluation", "suika_learner.evaluate", arguments, output)


def recipe_stages(
    recipe: Recipe,
    seed: int,
    eval_set: str = "dev",
    variant: str | None = None,
    smoke: bool = False,
) -> list[Stage]:
    """Every stage of a named recipe, from the expert data to its evaluation."""
    prefix = SMOKE_PREFIX if smoke else ""
    name = prefix + recipe.run_name(seed)
    upstream = prefix + recipe.upstream_name(seed)
    tiny = SMOKE_SETTINGS if smoke else {}
    settings = {
        # The recipe's imitation wins over the smoke settings: no imitation stays untrained.
        "imitation": {**tiny.get("imitation", {}), **recipe.imitation},
        "warm": {**recipe.warm, **tiny.get("warm", {})},
        "distill": {**recipe.distill, **tiny.get("distill", {})},
    }
    stages = []
    for stage in build_stages(name, seed, settings, upstream=upstream):
        if stage.name == "imitation":
            kept = tuple(
                argument
                for argument in stage.arguments
                if argument not in recipe.dropped_imitation_switches
            )
            stage = replace(stage, arguments=(*kept, *recipe.added_imitation_switches))
        if stage.name in ("imitation", "warm-up"):
            stage = replace(stage, lock=RUNS_DIR / f"{upstream}.lock")
        if stage.name == "expert data":
            stage = replace(stage, lock=RUNS_DIR / "expert-data.lock")
        stages.append(stage)
    return [*stages, evaluation_stage(name, eval_set, variant, tiny.get("eval", {}))]
