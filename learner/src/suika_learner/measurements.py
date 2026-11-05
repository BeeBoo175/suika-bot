"""The measurements taken on finished recipe runs, and the box queue lines of every comparison step.

- search: the evaluation again with one part of the play-time search removed;
- checkpoints: the saved weights at each quarter of the distillation, for the learning curves;
- boards: value error, calibration and policy agreement on the fixed board set;
- references: the imitation and warm-up networks, a hand-built value and random play.
Each output that already exists is skipped, so a stopped measurement resumes.
Usage: cd learner; uv run suika-measure checkpoints --recipe avg-r200-g4 --seed 0
       cd learner; uv run suika-measure queue ablations   (prints box queue lines)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from suika_learner.expert_data import DEFAULT_COLUMNS, default_dataset
from suika_learner.log import Log
from suika_learner.pipeline import run_stages
from suika_learner.pipeline_stages import (
    EVAL_FIRST_SEEDS,
    RESULTS_DIR,
    RUNS_DIR,
    Stage,
    evaluation_arguments,
    evaluation_stage,
    final_model,
    pause_path,
    recipe_stages,
    with_overrides,
)
from suika_learner.recipes import (
    ABLATIONS,
    COMPARISON_RECIPES,
    EXTENSION_RECIPES,
    MAIN_RECIPES,
    RECIPES,
    REFERENCE_RECIPE,
    SEARCH_VARIANTS,
    SEEDS,
    SMOKE_PREFIX,
    SMOKE_SETTINGS,
    Recipe,
)

SOURCE = "measure"
KINDS = ("search", "checkpoints", "boards", "references")
CHECKPOINT_QUARTERS = (1, 2, 3, 4)
# Half the games of a full evaluation: a learning curve needs its shape, not its last point.
CHECKPOINT_GAMES = "256"
HEURISTIC_FILE = RESULTS_DIR.parent / "models" / "heuristic-value.json"
SMOKE_BOARD_SET = ("--boards", "4", "--games", "2", "--workers", "2")
SMOKE_QUALITY = ("--horizon", "5", "--workers", "2")
PYTHON = "learner/.venv/bin/python"
QUEUE_STAGES = {
    "ablations": (REFERENCE_RECIPE, *ABLATIONS),
    "main": MAIN_RECIPES,
    "extension": EXTENSION_RECIPES,
}


def checkpoint_rounds(rounds: int) -> list[int]:
    """The rounds at each quarter of a run of `rounds`."""
    return sorted({max(1, rounds * quarter // 4) for quarter in CHECKPOINT_QUARTERS})


def _rounds_of(recipe: Recipe, smoke: bool) -> int:
    distill = {**recipe.distill, **(SMOKE_SETTINGS["distill"] if smoke else {})}
    return int(distill["--rounds"])


def _evaluate(name: str, model: Path, output: Path, eval_set: str, extra: dict) -> Stage:
    arguments = evaluation_arguments(model, output, eval_set)
    return Stage(name, "suika_learner.evaluate", with_overrides(arguments, extra), output)


def measurement_stages(
    kind: str, recipe: Recipe, seed: int, eval_set: str = "dev", smoke: bool = False
) -> list[Stage]:
    """The stages of one kind of measurement on the finished run of `recipe` and `seed`."""
    prefix = SMOKE_PREFIX if smoke else ""
    name = prefix + recipe.run_name(seed)
    tiny = SMOKE_SETTINGS["eval"] if smoke else {}
    if kind == "search":
        return [evaluation_stage(name, eval_set, variant, tiny) for variant in SEARCH_VARIANTS]
    if kind == "checkpoints":
        stages = []
        for round_number in checkpoint_rounds(_rounds_of(recipe, smoke)):
            model = RUNS_DIR / f"{name}-distill" / f"ckpt-r{round_number:04d}.pt"
            output = RESULTS_DIR / f"{name}-{eval_set}-r{round_number:04d}.jsonl"
            extra = {"--games": CHECKPOINT_GAMES, **tiny}
            stages.append(_evaluate(f"round {round_number}", model, output, eval_set, extra))
        return stages
    if kind == "boards":
        output = RESULTS_DIR / f"{name}-boards.json"
        board_set = RESULTS_DIR / f"{prefix}heldout-boards.json"
        arguments = (
            "--model",
            str(final_model(name)),
            "--boards",
            str(board_set),
            "--output",
            str(output),
            *(SMOKE_QUALITY if smoke else ()),
        )
        return [
            heuristic_stage(),
            board_set_stage(board_set, smoke),
            Stage("boards", "suika_learner.board_quality", arguments, output),
        ]
    if kind == "references":
        return reference_stages(recipe, seed, eval_set, smoke)
    raise ValueError(f"unknown measurement {kind!r}")


def heuristic_stage() -> Stage:
    return Stage(
        "hand-built value",
        "suika_learner.heuristic_value",
        ("--output", str(HEURISTIC_FILE)),
        HEURISTIC_FILE,
        lock=RUNS_DIR / "heuristic-value.lock",
    )


def board_set_stage(output: Path, smoke: bool) -> Stage:
    """The held-out boards every network of the comparison is measured on, built once."""
    arguments = ("--value", str(HEURISTIC_FILE), "--output", str(output))
    arguments += SMOKE_BOARD_SET if smoke else ()
    return Stage(
        "board set",
        "suika_learner.board_set",
        arguments,
        output,
        lock=RUNS_DIR / "board-set.lock",
    )


def reference_stages(recipe: Recipe, seed: int, eval_set: str, smoke: bool) -> list[Stage]:
    """The players a seed's recipes are placed against, built from its shared stages."""
    prefix = SMOKE_PREFIX if smoke else ""
    tiny = SMOKE_SETTINGS["eval"] if smoke else {}
    imitation, warm_up = recipe_stages(recipe, seed, smoke=smoke)[1:3]
    imitation_model = imitation.output
    warm_model = warm_up.output.with_name("best.pt")
    players = [
        ("imitation", imitation_model, ()),
        ("warm-up", warm_model, ()),
        ("hand-value", warm_model, ("--board-value", str(HEURISTIC_FILE))),
    ]
    # Random play does not depend on a training seed.
    if seed == SEEDS[0]:
        players.append(("random", warm_model, ("--random",)))
    stages = [heuristic_stage()]
    for player, model, switches in players:
        output = RESULTS_DIR / f"{prefix}ref-{player}-s{seed}-{eval_set}.jsonl"
        stage = _evaluate(player, model, output, eval_set, tiny)
        stages.append(Stage(stage.name, stage.module, (*stage.arguments, *switches), stage.output))
    return stages


def _command(module: str, recipe: Recipe, seed: int, suffix: str = "") -> str:
    return f"{PYTHON} -m suika_learner.{module} --recipe {recipe.name} --seed {seed}{suffix}"


def queue_lines(step: str, recipe_names: list[str] | None = None) -> list[str]:
    """One box queue line per run of a step, seed by seed.

    `ablations`, `main` and `extension` train and evaluate each run, then measure its checkpoints
    and boards (and, with the reference recipe, the reference players), so a stopped line resumes
    where it was.
    `final` evaluates finished runs on the reserved games; `search` and the other measurement
    kinds measure finished runs. Those take every recipe unless `recipe_names` narrows them.
    """
    if step in QUEUE_STAGES:
        recipes = QUEUE_STAGES[step]
    elif step == "references":
        recipes = (REFERENCE_RECIPE,)
    else:
        recipes = COMPARISON_RECIPES
    if recipe_names:
        recipes = tuple(RECIPES[name] for name in recipe_names)
    lines = []
    for seed in SEEDS:
        for recipe in recipes:
            if step in QUEUE_STAGES:
                kinds = ["checkpoints", "boards"]
                kinds += ["references"] if recipe is REFERENCE_RECIPE else []
                parts = [_command("pipeline", recipe, seed)]
                parts += [_command(f"measurements {kind}", recipe, seed) for kind in kinds]
                lines.append(" && ".join(parts))
            elif step == "final":
                lines.append(_command("pipeline", recipe, seed, " --eval-set final"))
            else:
                lines.append(_command(f"measurements {step}", recipe, seed))
    return lines


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=(*KINDS, "queue"))
    parser.add_argument(
        "step",
        nargs="?",
        choices=(*QUEUE_STAGES, "final", *KINDS),
        help="with queue: the comparison step to print",
    )
    parser.add_argument("--recipe", choices=RECIPES, action="append", default=[])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--eval-set", choices=EVAL_FIRST_SEEDS, default="dev")
    parser.add_argument("--smoke", action="store_true", help="measure a smoke run, tiny settings")
    parsed = parser.parse_args(arguments)
    if parsed.kind == "queue" and parsed.step is None:
        parser.error("queue needs the step to print")
    if parsed.kind != "queue" and (parsed.step or len(parsed.recipe) != 1 or parsed.seed is None):
        parser.error("a measurement needs one --recipe and a --seed")
    return parsed


def main() -> None:
    args = parse_arguments()
    if args.kind == "queue":
        print("\n".join(queue_lines(args.step, args.recipe)))
        return
    recipe = RECIPES[args.recipe[0]]
    stages = measurement_stages(args.kind, recipe, args.seed, args.eval_set, args.smoke)
    prefix = SMOKE_PREFIX if args.smoke else ""
    name = prefix + recipe.run_name(args.seed)
    log = Log(RUNS_DIR / f"{name}-measure.log")
    needs_value = args.kind in ("boards", "references")
    if needs_value and not default_dataset(DEFAULT_COLUMNS).exists():
        raise SystemExit("the hand-built value needs the expert dataset: run suika-expert-data")
    pause_file = pause_path(name)
    pause_file.unlink(missing_ok=True)
    run_stages(stages, log, False, pause_file)
    log.info(SOURCE, f"{args.kind} measured for {name}")


if __name__ == "__main__":
    main()
