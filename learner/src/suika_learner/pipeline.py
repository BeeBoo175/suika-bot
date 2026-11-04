"""Rebuilds the playing model from the recorded expert games, start to finish, with one command.

Four stages run in order, each in its own process and each skipped when its output already exists,
so a stopped run resumes at the first missing stage:
  1. expert data: the recorded top games turned into (board, column) examples;
  2. imitation: a 256-wide network copies the experts;
  3. warm-up: afterstate TD learning with one-drop search from the imitation network;
  4. distillation: two-drop search targets distilled into the network.
The result is the network at `.cache/runs/<name>-distill/best.pt`; play it with exact planning,
two-drop 8x4 search and risk aversion 0.3 (see the strength plan).

`--recipe` builds one of the named comparison models (recipes.py) and ends with a fifth stage that
evaluates it into `.cache/replay/<run>-<set>.jsonl`; recipes of one seed share the imitation and
warm-up.
A recipe needs the Rust physics extension, built once: bash ops/cloud/build_rust.sh
Usage: cd learner; uv run suika-pipeline --recipe avg-r200-g4 --seed 0
       cd learner; uv run suika-pipeline --name rebuild-001
"""

from __future__ import annotations

import argparse
import json
import subprocess
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from suika_learner.env_pool import rust_backend_built
from suika_learner.file_lock import file_lock
from suika_learner.gates import VERDICT_FILE
from suika_learner.log import Log
from suika_learner.pipeline_stages import (
    DEFAULT_SEED,
    EVAL_FIRST_SEEDS,
    RUNS_DIR,
    STAGE_KEYS,
    STAGE_NAMES,
    Stage,
    build_stages,
    final_model,
    parse_settings,
    pause_path,
    recipe_stages,
)
from suika_learner.recipes import RECIPES, SEARCH_VARIANTS, SMOKE_PREFIX
from suika_learner.run_state import PAUSED_EXIT_CODE

SOURCE = "pipeline"
# Exit status of a variant that stopped itself because it did not prove it beats its reference.
REJECTED_EXIT_CODE = 3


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
        with _held(stage, label, log, dry_run):
            _run_stage(stage, label, log, dry_run, pause_file)


def _held(stage: Stage, label: str, log: Log, dry_run: bool) -> AbstractContextManager:
    if stage.lock is None or dry_run:
        return nullcontext()
    return file_lock(
        stage.lock, lambda: log.info(SOURCE, f"{label}: waiting for the run that is building it")
    )


def _run_stage(stage: Stage, label: str, log: Log, dry_run: bool, pause_file: Path) -> None:
    if stage.output.exists():
        log.info(SOURCE, f"{label}: {stage.output} exists, skipped")
        _stop_if_rejected(stage, label, log)
        return
    if pause_file.exists() and not dry_run:
        log.info(SOURCE, f"paused before {label}; run the same command to resume")
        raise SystemExit(PAUSED_EXIT_CODE)
    log.info(SOURCE, f"{label}: {' '.join(stage.command())}")
    if dry_run:
        return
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


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", help="prefix of every file and run of this rebuild")
    parser.add_argument("--recipe", choices=RECIPES, help="build this named comparison model")
    parser.add_argument(
        "--eval-set",
        choices=EVAL_FIRST_SEEDS,
        default="dev",
        help="held-out games of a recipe's evaluation; final only confirms a finished choice",
    )
    parser.add_argument(
        "--search-variant",
        choices=SEARCH_VARIANTS,
        help="evaluate a recipe with one part of the play-time search removed",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run a recipe with tiny settings, under names starting with smoke-",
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
        choices=(*STAGE_KEYS, "eval"),
        help="stop after this stage; the default is the last one (distill, or eval of a recipe)",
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
    args = parser.parse_args(arguments)
    if args.recipe is None:
        if args.name is None:
            parser.error("give --name or --recipe")
        if args.smoke or args.search_variant or args.eval_set != "dev" or args.until == "eval":
            parser.error("--smoke, --eval-set, --search-variant and --until eval need --recipe")
    elif args.name or args.set or args.reference or args.warm_reference or args.relabel:
        parser.error(
            "a recipe fixes the name and every setting: drop --name, --set, --reference, "
            "--warm-reference and --relabel"
        )
    if args.recipe:
        prefix = SMOKE_PREFIX if args.smoke else ""
        args.name = prefix + RECIPES[args.recipe].run_name(args.seed)
    args.until = args.until or ("eval" if args.recipe else "distill")
    return args


def main() -> None:
    args = parse_arguments()
    pause_file = pause_path(args.name)
    if args.pause:
        pause_file.parent.mkdir(parents=True, exist_ok=True)
        pause_file.touch()
        print(f"pause requested; rerun without --pause to resume ({pause_file})")
        return
    pause_file.unlink(missing_ok=True)
    if args.recipe and not args.dry_run and not rust_backend_built():
        # Found now rather than at the evaluation, after hours of training.
        raise SystemExit(
            "the evaluation needs the Rust physics extension: run bash ops/cloud/build_rust.sh"
        )
    log = Log(RUNS_DIR / f"{args.name}-pipeline.log")
    if args.recipe:
        stages = recipe_stages(
            RECIPES[args.recipe], args.seed, args.eval_set, args.search_variant, args.smoke
        )
    else:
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
