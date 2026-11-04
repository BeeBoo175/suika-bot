import numpy as np
import pytest

from suika_learner.board_quality import drop_rewards, policy_agreement, value_accuracy
from suika_learner.board_set import pick_boards
from suika_learner.measurements import (
    checkpoint_rounds,
    measurement_stages,
    parse_arguments,
    queue_lines,
)
from suika_learner.recipes import RECIPES, SEARCH_VARIANTS
from suika_learner.report_measurements import stage_hours, training_amounts
from suika_learner.report_metrics import holm_adjusted, performance_profile
from suika_learner.rollout import RewardConfig
from suika_learner.validity import longest_shared_start, recorded_sequences, replay_summary


def value_after(arguments: tuple[str, ...], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def test_checkpoints_are_taken_at_each_quarter_of_a_run():
    assert checkpoint_rounds(200) == [50, 100, 150, 200]
    assert checkpoint_rounds(2) == [1, 2]


def test_checkpoint_evaluations_play_the_saved_weights_on_fewer_games():
    stages = measurement_stages("checkpoints", RECIPES["avg-r400-g4"], 1)

    assert [stage.output.name for stage in stages][0] == "avg-r400-g4-s1-dev-r0100.jsonl"
    assert value_after(stages[-1].arguments, "--model").endswith("ckpt-r0400.pt")
    assert value_after(stages[-1].arguments, "--games") == "256"


def test_the_search_measurement_removes_each_part_once():
    stages = measurement_stages("search", RECIPES["avg-r200-g4"], 0, eval_set="final")

    assert len(stages) == len(SEARCH_VARIANTS)
    assert len({stage.output for stage in stages}) == len(stages)
    assert all("-final-" in stage.output.name for stage in stages)


def test_references_come_from_the_shared_stages_and_random_play_runs_once():
    first = measurement_stages("references", RECIPES["avg-r200-g4"], 0)
    second = measurement_stages("references", RECIPES["avg-r200-g4"], 1)

    assert [stage.name for stage in first] == [
        "hand-built value",
        "imitation",
        "warm-up",
        "hand-value",
        "random",
    ]
    assert [stage.name for stage in second][-1] == "hand-value"
    assert value_after(first[1].arguments, "--model").endswith("up-s0-imitation.pt")
    assert "--board-value" in first[3].arguments


def test_every_queue_step_names_each_recipe_and_seed_once():
    assert len(queue_lines("ablations")) + len(queue_lines("main")) == 27
    assert len(queue_lines("final")) == len(queue_lines("boards")) == 27
    assert len(queue_lines("references")) == 3
    assert len(queue_lines("search", ["avg-r400-g4"])) == 3
    assert queue_lines("final")[0].endswith("--seed 0 --eval-set final")


def test_a_training_line_also_measures_what_it_trained():
    reference, ablation = queue_lines("ablations")[:2]

    steps = reference.split(" && ")
    assert [step.split("suika_learner.")[1].split(" --")[0] for step in steps] == [
        "pipeline",
        "measurements checkpoints",
        "measurements boards",
        "measurements references",
    ]
    assert "references" not in ablation


def test_every_network_is_measured_on_one_held_out_board_set_built_once():
    first = measurement_stages("boards", RECIPES["avg-r200-g4"], 0)
    second = measurement_stages("boards", RECIPES["avg-r400-g8"], 2)

    assert first[:2] == second[:2]
    assert first[1].lock is not None
    assert value_after(first[2].arguments, "--boards") == str(first[1].output)


def test_a_measurement_needs_one_recipe_and_a_seed():
    with pytest.raises(SystemExit):
        parse_arguments(["boards", "--seed", "0"])
    with pytest.raises(SystemExit):
        parse_arguments(["queue"])


def test_a_death_costs_the_penalty_and_a_drop_alive_earns_its_merges():
    reward = RewardConfig(discount=0.9, score_weight=0.5, death_penalty=2.0, reward_scale=1.0)

    earned = drop_rewards(np.array([4.0, 4.0]), np.array([1, 1]), np.array([False, True]), reward)

    assert earned.tolist() == [3.0, -2.0]


def test_a_perfect_value_has_no_error_and_a_shifted_one_shows_its_bias():
    realised = np.linspace(0.0, 1.0, 40)

    perfect = value_accuracy(realised, realised)
    shifted = value_accuracy(realised + 0.5, realised)

    assert perfect["mean absolute error"] == 0 and perfect["r squared"] == 1
    assert shifted["bias"] == pytest.approx(0.5)
    assert shifted["calibration error"] == pytest.approx(0.5)
    assert sum(group["boards"] for group in perfect["calibration"]) == 40


def test_agreement_counts_the_search_column_among_the_policys_choices():
    logits = np.array([[4.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]])

    agreement = policy_agreement(logits, np.array([0, 2]))

    assert list(agreement.values()) == [0.5, 1.0]


def test_training_amounts_grow_with_rounds_and_games():
    short = training_amounts(RECIPES["avg-r200-g4"])
    long = training_amounts(RECIPES["avg-r400-g8"])

    assert short == {
        "self-play drops": 40 * 6 * 23 * 96 + 200 * 4 * 23 * 96,
        "learner updates": 40 * 120 + 200 * 240,
    }
    assert long["self-play drops"] > short["self-play drops"]


def test_hours_add_up_over_a_pause_and_match_paths_from_another_machine():
    log = "\n".join(
        [
            "2026-01-01T00:00:00Z [pipeline] INFO stage 4/5 distillation: py -m suika --run a",
            "2026-01-01T01:00:00Z [pipeline] INFO paused during stage 4/5 distillation; run",
            "2026-01-01T05:00:00Z [pipeline] INFO stage 4/5 distillation: py -m suika --run a",
            "2026-01-01T05:30:00Z [pipeline] INFO stage 4/5 distillation: wrote /box/r/a/f.txt",
            "2026-01-01T06:00:00Z [pipeline] INFO stage 5/5 evaluation: x exists, skipped",
        ]
    )

    assert stage_hours([log]) == {"a/f.txt": pytest.approx(1.5)}


def test_a_test_seed_dealing_a_recorded_sequence_is_found():
    seeded = np.array([[1, 2, 3, 4], [2, 2, 2, 2]])

    assert longest_shared_start(seeded, [[1, 2, 3, 9, 9]]) == 3
    assert longest_shared_start(seeded, [[2, 2, 2, 2, 5]]) == 4


def test_the_recorded_sequences_are_read_from_a_replay_file():
    import gzip
    import struct

    drops = b"".join(struct.pack("<IBf", tick, fruit, 0.1) for tick, fruit in ((1, 3), (2, 5)))
    replay = struct.pack("<II", 1, 1) + b"1" + struct.pack("<I", 2) + drops

    assert recorded_sequences(gzip.compress(replay)) == [[3, 5]]


def test_correcting_for_several_comparisons_raises_each_p_value_in_order():
    adjusted = holm_adjusted([0.01, 0.04, 0.03, 0.9])

    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.9])


def test_a_profile_gives_the_share_of_games_reaching_each_score():
    profile = performance_profile(np.array([[10, 20], [30, 40]]), np.array([0, 25, 50]))

    assert profile.tolist() == [1.0, 0.5, 0.0]


def test_held_out_boards_are_picked_the_same_way_every_time():
    rows = np.arange(40).reshape(20, 2)

    assert np.array_equal(pick_boards(rows, 5, 3), pick_boards(rows, 5, 3))
    with pytest.raises(ValueError):
        pick_boards(rows, 21, 3)


def test_a_board_that_outlives_its_recording_fails_the_engine_check():
    ended = {"drops": 5, "dropsPlayed": 5, "secondsToDeath": 1.0, "score": 10}
    alive = {**ended, "secondsToDeath": None}

    assert replay_summary([ended])["passed"]
    assert not replay_summary([ended, alive])["passed"]
    assert not replay_summary([{**ended, "dropsPlayed": 3}])["passed"]
