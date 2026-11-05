from pathlib import Path

import pytest

from suika_learner.file_lock import file_lock
from suika_learner.measurements import queue_lines
from suika_learner.pipeline import parse_arguments
from suika_learner.pipeline_stages import recipe_stages
from suika_learner.recipes import ABLATIONS, EXTENSION_RECIPES, RECIPES, SEARCH_VARIANTS


def value_after(arguments: tuple[str, ...], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def without_pause_file(arguments: tuple[str, ...]) -> tuple[str, ...]:
    if "--pause-file" not in arguments:
        return arguments
    flag = arguments.index("--pause-file")
    return arguments[:flag] + arguments[flag + 2 :]


def test_recipes_of_a_seed_share_the_imitation_and_warm_up():
    reference = recipe_stages(RECIPES["avg-r200-g4"], 1)
    longer = recipe_stages(RECIPES["avg-r400-g8"], 1)

    # Only the file that asks a run to pause differs, and a resume may change it.
    for ours, theirs in zip(reference[:3], longer[:3], strict=True):
        assert without_pause_file(ours.arguments) == without_pause_file(theirs.arguments)
        assert (ours.output, ours.lock) == (theirs.output, theirs.lock)
    assert reference[2].output.parent.name == "up-s1-warm"
    assert longer[3].output.parent.name == "avg-r400-g8-s1-distill"
    assert value_after(longer[3].arguments, "--init") == value_after(
        reference[3].arguments, "--init"
    )


def test_each_ablation_builds_its_own_shared_stages():
    upstreams = {recipe.upstream_name(0) for recipe in RECIPES.values()}

    assert upstreams == {"up-s0", *(f"up-{a.upstream_variant}-s0" for a in ABLATIONS)}


def test_the_recipes_differ_only_in_the_settings_their_names_say():
    distill = {name: recipe_stages(recipe, 0)[3].arguments for name, recipe in RECIPES.items()}

    for name, rounds, games in (("avg-r200-g4", "200", "4"), ("avg-r400-g8", "400", "8")):
        assert value_after(distill[name], "--rounds") == rounds
        assert value_after(distill[name], "--games") == games
        assert value_after(distill[name], "--average-decay") == "0.9"
    assert value_after(distill["base-r200-g4"], "--average-decay") == "0.0"
    assert value_after(distill["base-r200-g4"], "--lr-final-fraction") == "1.0"


def test_the_sixteen_game_recipes_extend_the_comparison_without_joining_it():
    lines = queue_lines("extension")
    reference = recipe_stages(RECIPES["avg-r200-g4"], 0)
    shortest, longest = (recipe_stages(recipe, 0) for recipe in EXTENSION_RECIPES)

    assert len(lines) == len(set(lines)) == 6
    assert all("g16" in line for line in lines)
    assert not any("g16" in line for line in queue_lines("final") + queue_lines("search"))
    assert value_after(shortest[3].arguments, "--games") == "16"
    assert value_after(shortest[3].arguments, "--rounds") == "200"
    assert value_after(longest[3].arguments, "--rounds") == "400"
    assert value_after(longest[3].arguments, "--average-decay") == "0.9"
    assert shortest[2].output == reference[2].output


@pytest.mark.parametrize(
    ("ablation", "absent", "present"),
    [
        ("no-pairwise", ("--pairwise", "--edge-values"), ("--column-attn",)),
        ("no-column-attn", ("--column-attn",), ("--rich-columns", "--pairwise")),
        ("no-raycast", (), ("--no-raycast", "--pairwise", "--column-attn")),
    ],
)
def test_a_network_ablation_changes_only_its_switches(
    ablation: str, absent: tuple[str, ...], present: tuple[str, ...]
):
    imitation = recipe_stages(RECIPES[f"avg-r200-g4-{ablation}"], 0)[1].arguments

    assert not set(absent) & set(imitation)
    assert set(present) <= set(imitation)


@pytest.mark.parametrize("smoke", [False, True])
def test_without_imitation_nothing_is_learnt_from_experts_before_the_warm_up(smoke: bool):
    stages = recipe_stages(RECIPES["avg-r200-g4-no-imitation"], 0, smoke=smoke)

    assert value_after(stages[1].arguments, "--epochs") == "0"
    assert value_after(stages[2].arguments, "--kl-weight") == "0"


def test_a_recipe_ends_with_the_evaluation_of_its_own_final_network():
    evaluation = recipe_stages(RECIPES["avg-r200-g4"], 2)[-1]

    assert value_after(evaluation.arguments, "--model").endswith("best.pt")
    assert "avg-r200-g4-s2-distill" in value_after(evaluation.arguments, "--model")
    assert evaluation.output.name == "avg-r200-g4-s2-dev.jsonl"
    assert value_after(evaluation.arguments, "--first-seed") == "300000"
    assert value_after(evaluation.arguments, "--max-drops") == "15000"


def test_a_search_variant_of_the_final_set_writes_its_own_file():
    stages = recipe_stages(RECIPES["avg-r200-g4"], 0, eval_set="final", variant="no-risk")
    evaluation = stages[-1]

    assert evaluation.output.name == "avg-r200-g4-s0-final-no-risk.jsonl"
    assert value_after(evaluation.arguments, "--first-seed") == "310000"
    assert evaluation.arguments[-2:] == SEARCH_VARIANTS["no-risk"]


def test_a_smoke_run_never_touches_the_files_of_a_real_run():
    real = {stage.output for stage in recipe_stages(RECIPES["avg-r200-g4"], 0)[1:]}
    smoke = {stage.output for stage in recipe_stages(RECIPES["avg-r200-g4"], 0, smoke=True)[1:]}

    assert not real & smoke


def test_a_recipe_refuses_settings_that_would_change_it():
    with pytest.raises(SystemExit):
        parse_arguments(["--recipe", "avg-r200-g4", "--set", "distill:--rounds=1"])
    with pytest.raises(SystemExit):
        parse_arguments(["--name", "x", "--smoke"])


def test_a_recipe_names_its_run_and_runs_through_the_evaluation():
    args = parse_arguments(["--recipe", "avg-r200-g8", "--seed", "2"])

    assert (args.name, args.until) == ("avg-r200-g8-s2", "eval")


def test_the_queue_covers_every_recipe_and_seed_once():
    lines = queue_lines("ablations") + queue_lines("main")

    assert len(lines) == len(set(lines)) == 27


def test_a_lock_held_elsewhere_is_waited_for(tmp_path: Path):
    path = tmp_path / "stage.lock"
    waited: list[bool] = []

    class ReleasedError(Exception):
        pass

    def stop_waiting():
        waited.append(True)
        raise ReleasedError

    with file_lock(path):
        with pytest.raises(ReleasedError):
            with file_lock(path, stop_waiting):
                pass
    with file_lock(path, stop_waiting):
        pass

    assert waited == [True]
