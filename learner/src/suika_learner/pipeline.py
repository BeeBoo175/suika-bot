"""Rebuilds the playing model from the recorded expert games, start to finish, with one command.

Five stages run in order, each in its own process and each skipped when its output already exists,
so a stopped run resumes at the first missing stage:
  1. expert data: the recorded top games turned into (board, column) examples;
  2. imitation: a 256-wide network copies the experts;
  3. warm-up: afterstate TD learning with one-drop search from the imitation network;
  4. distillation: two-drop search targets distilled into the network;
  5. exact self-play: the same distillation with planning from the exact falling-fruit state.
The result is the network at `.cache/runs/<name>-exact/ckpt-r0060.pt`; play it with exact planning,
two-drop 8x4 search and risk aversion 0.3 (see the strength plan).
Usage: cd learner; uv run suika-pipeline --name rebuild-001
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from suika_learner.afterstate import FINISHED_FILE
from suika_learner.env_pool import REPO_ROOT
from suika_learner.expert_data import DEFAULT_COLUMNS, default_dataset
from suika_learner.log import Log
from suika_learner.practice import BEST_FILE

SOURCE = "pipeline"
DEFAULT_SEED = 4
RUNS_DIR = REPO_ROOT / ".cache" / "runs"
MODELS_DIR = REPO_ROOT / ".cache" / "models"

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
DISTILL_ARGUMENTS = (
    "--rounds",
    "200",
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
    "10",
    "--eval-seeds",
    "128",
    "--patience",
    "4",
    "--min-gain",
    "3",
)
# Exact self-play: distillation again, but searched from the exact world; a fixed number of rounds
# with no early stop, because the noisy in-run tests would pick a lucky checkpoint.
EXACT_ROUNDS = 60
EXACT_OVERRIDES = {
    "--rounds": str(EXACT_ROUNDS),
    "--eval-every": "20",
    "--patience": "1000",
}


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


EXACT_ARGUMENTS = (
    *with_overrides(DISTILL_ARGUMENTS, EXACT_OVERRIDES),
    "--exact-planning",
    "--save-every",
    str(EXACT_ROUNDS),
)


@dataclass(frozen=True)
class Stage:
    """One process of the pipeline: its module, its arguments and the file proving it ended."""

    name: str
    module: str
    arguments: tuple[str, ...]
    output: Path

    def command(self) -> list[str]:
        return [sys.executable, "-m", self.module, *self.arguments]


STAGE_KEYS = ("imitation", "warm", "distill", "exact")


def build_stages(
    name: str, seed: int, settings: dict[str, dict[str, str]] | None = None
) -> list[Stage]:
    """The five stages of the run `name`; pure, so the whole recipe can be read and tested.

    `settings` are experiment overrides per stage key; a run that uses them is a variant, and a
    variant is adopted only by moving its values into the constants above.
    """
    dataset = default_dataset(DEFAULT_COLUMNS)
    imitation = MODELS_DIR / f"{name}-imitation.pt"
    warm_up_run = f"{name}-warm"
    distill_run = f"{name}-distill"
    warm_up_best = RUNS_DIR / warm_up_run / BEST_FILE
    exact_run = f"{name}-exact"
    stages = [
        Stage("expert data", "suika_learner.expert_data", (), dataset),
        Stage(
            "imitation",
            "suika_learner.imitation",
            (*IMITATION_ARGUMENTS, "--seed", str(seed), "--output", str(imitation)),
            imitation,
        ),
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
            ),
            RUNS_DIR / distill_run / FINISHED_FILE,
        ),
        Stage(
            "exact self-play",
            "suika_learner.afterstate",
            (
                "--run",
                exact_run,
                "--init",
                str(RUNS_DIR / distill_run / BEST_FILE),
                "--seed",
                str(seed),
                *EXACT_ARGUMENTS,
            ),
            RUNS_DIR / exact_run / FINISHED_FILE,
        ),
    ]
    return apply_settings(stages, settings or {})


def apply_settings(stages: list[Stage], settings: dict[str, dict[str, str]]) -> list[Stage]:
    """Applies per-stage-key overrides to the four trainable stages after the expert data."""
    updated = [stages[0]]
    for key, stage in zip(STAGE_KEYS, stages[1:], strict=True):
        overrides = settings.get(key)
        if overrides:
            stage = replace(stage, arguments=with_overrides(stage.arguments, overrides))
        updated.append(stage)
    return updated


def final_model(name: str) -> Path:
    return RUNS_DIR / f"{name}-exact" / f"ckpt-r{EXACT_ROUNDS:04d}.pt"


def run_stages(stages: list[Stage], log: Log, dry_run: bool) -> None:
    """Runs each stage whose output is missing; a failing stage stops the pipeline."""
    for number, stage in enumerate(stages, start=1):
        label = f"stage {number}/{len(stages)} {stage.name}"
        if stage.output.exists():
            log.info(SOURCE, f"{label}: {stage.output} exists, skipped")
            continue
        log.info(SOURCE, f"{label}: {' '.join(stage.command())}")
        if dry_run:
            continue
        result = subprocess.run(stage.command(), check=False)
        if result.returncode != 0 or not stage.output.exists():
            raise SystemExit(
                f"{label} failed (exit {result.returncode}); fix it and rerun to resume here"
            )
        log.info(SOURCE, f"{label}: wrote {stage.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--name", required=True, help="prefix of every file and run of this rebuild"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="STAGE:--FLAG=VALUE",
        help="experiment override of one stage flag, repeatable (stages: "
        + ", ".join(STAGE_KEYS)
        + ")",
    )
    parser.add_argument(
        "--until",
        choices=("imitation", "warm", "distill", "exact"),
        default="exact",
        help="stop after this stage, for experiments that only change an earlier stage",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    args = parser.parse_args()
    log = Log(RUNS_DIR / f"{args.name}-pipeline.log")
    stages = build_stages(args.name, args.seed, parse_settings(args.set))
    last = {"imitation": 2, "warm": 3, "distill": 4, "exact": 5}[args.until]
    run_stages(stages[:last], log, args.dry_run)
    log.info(
        SOURCE, f"done after the {args.until} stage; the final model is {final_model(args.name)}"
    )


if __name__ == "__main__":
    main()
