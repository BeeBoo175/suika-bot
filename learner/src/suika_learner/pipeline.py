"""Rebuilds the playing model from the recorded expert games, start to finish, with one command.

Four stages run in order, each in its own process and each skipped when its output already exists,
so a stopped run resumes at the first missing stage:
  1. expert data: the recorded top games turned into (board, column) examples;
  2. imitation: a 256-wide network copies the experts;
  3. warm-up: afterstate TD learning with one-drop search from the imitation network;
  4. distillation: two-drop search targets distilled into the network.
The result is the network at `.cache/runs/<name>-distill/best.pt`; play it with exact planning,
two-drop 8x4 search and risk aversion 0.3 (see the strength plan).
Usage: cd learner; uv run suika-pipeline --name rebuild-001
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from suika_learner.afterstate import FINISHED_FILE
from suika_learner.env_pool import REPO_ROOT
from suika_learner.expert_data import DEFAULT_COLUMNS, default_dataset
from suika_learner.gates import VERDICT_FILE
from suika_learner.log import Log
from suika_learner.practice import BEST_FILE
from suika_learner.run_state import PAUSED_EXIT_CODE

SOURCE = "pipeline"
# Exit status of a variant that stopped itself because it did not prove it beats its reference.
REJECTED_EXIT_CODE = 3
DEFAULT_SEED = 4
RUNS_DIR = REPO_ROOT / ".cache" / "runs"
MODELS_DIR = REPO_ROOT / ".cache" / "models"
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

    def command(self) -> list[str]:
        return [sys.executable, "-m", self.module, *self.arguments]


def pause_path(name: str) -> Path:
    """The file whose existence asks every stage of the run `name` to save its state and stop."""
    return RUNS_DIR / f"{name}.pause"


# Rounds of grace and of proof per stage: a variant is judged against its reference between them.
GATE_ROUNDS = {"warm": (15, 30), "distill": (30, 60)}
STAGE_KEYS = ("imitation", "warm", "distill")
STAGE_NAMES = {"imitation": "imitation", "warm": "warm-up", "distill": "distillation"}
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
) -> list[Stage]:
    """The stages of the run `name`; pure, so the whole recipe can be read and tested.

    With `relabel` the imitation runs twice: a plain imitation, then the search scores of that
    network for every recorded board (the relabel stage), then the imitation again on a blend of
    the expert's move and those scores. The later stages start from the second network.

    `settings` are experiment overrides per stage key; a run that uses them is a variant, and a
    variant is adopted only by moving its values into the constants above.
    """
    dataset = default_dataset(DEFAULT_COLUMNS)
    imitation = MODELS_DIR / f"{name}-imitation.pt"
    warm_up_run = f"{name}-warm"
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


def rejection(stage: Stage) -> str | None:
    """Why the stage's run stopped itself as unproven or failed, or None when it did not."""
    verdict_file = stage.output.parent / VERDICT_FILE
    if not verdict_file.exists():
        return None
    verdict = json.loads(verdict_file.read_text(encoding="utf-8"))
    if verdict["action"] not in ("worse", "futile", "noise"):
        return None
    return f"{verdict['action']} at round {verdict['round']}: {verdict['reason']}"


def run_stages(stages: list[Stage], log: Log, dry_run: bool, pause_file: Path) -> None:
    """Runs each stage whose output is missing; a failing stage stops the pipeline.

    A pause asked for through `pause_file`, or a stage that saved its state and stopped, ends the
    pipeline with the paused exit status; the same command later resumes at that stage.
    """
    for number, stage in enumerate(stages, start=1):
        label = f"stage {number}/{len(stages)} {stage.name}"
        if stage.output.exists():
            log.info(SOURCE, f"{label}: {stage.output} exists, skipped")
            _stop_if_rejected(stage, label, log)
            continue
        if pause_file.exists() and not dry_run:
            log.info(SOURCE, f"paused before {label}; run the same command to resume")
            raise SystemExit(PAUSED_EXIT_CODE)
        log.info(SOURCE, f"{label}: {' '.join(stage.command())}")
        if dry_run:
            continue
        result = subprocess.run(stage.command(), check=False)
        if result.returncode == PAUSED_EXIT_CODE:
            log.info(SOURCE, f"paused during {label}; run the same command to resume")
            raise SystemExit(PAUSED_EXIT_CODE)
        if result.returncode != 0 or not stage.output.exists():
            raise SystemExit(
                f"{label} failed (exit {result.returncode}); fix it and rerun to resume here"
            )
        log.info(SOURCE, f"{label}: wrote {stage.output}")
        _stop_if_rejected(stage, label, log)


def _stop_if_rejected(stage: Stage, label: str, log: Log) -> None:
    reason = rejection(stage)
    if reason is None:
        return
    log.info(SOURCE, f"{label} rejected, nothing after it runs: {reason}")
    raise SystemExit(REJECTED_EXIT_CODE)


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
        choices=STAGE_KEYS,
        default="distill",
        help="stop after this stage, for experiments that only change an earlier stage",
    )
    parser.add_argument(
        "--reference",
        help="name of a finished pipeline run to prove this one against; the warm-up and "
        "distillation stop themselves when clearly worse or not clearly better by the cap round",
    )
    parser.add_argument(
        "--warm-reference",
        help="finished runs the warm-up is proved against instead of --reference, when the "
        "reference runs' warm-ups recorded no tests",
    )
    parser.add_argument(
        "--relabel",
        action="store_true",
        help="imitate twice: plain, then on a blend of the expert's move and the search scores "
        "that the plain network gives every recorded board",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    parser.add_argument(
        "--pause",
        action="store_true",
        help="ask the running pipeline of this name to save its state and stop, then exit",
    )
    args = parser.parse_args()
    pause_file = pause_path(args.name)
    if args.pause:
        pause_file.parent.mkdir(parents=True, exist_ok=True)
        pause_file.touch()
        print(f"pause requested; rerun without --pause to resume ({pause_file})")
        return
    pause_file.unlink(missing_ok=True)
    log = Log(RUNS_DIR / f"{args.name}-pipeline.log")
    stages = build_stages(
        args.name,
        args.seed,
        parse_settings(args.set),
        args.reference,
        args.warm_reference,
        args.relabel,
    )
    names = [stage.name for stage in stages]
    last = names.index(STAGE_NAMES[args.until]) + 1
    run_stages(stages[:last], log, args.dry_run, pause_file)
    log.info(
        SOURCE, f"done after the {args.until} stage; the final model is {final_model(args.name)}"
    )


if __name__ == "__main__":
    main()
