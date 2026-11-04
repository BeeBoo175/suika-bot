import subprocess
from pathlib import Path

import pytest

from suika_learner import pipeline
from suika_learner.afterstate import FINISHED_FILE
from suika_learner.log import Log
from suika_learner.pipeline import run_stages
from suika_learner.pipeline_stages import Stage, build_stages, final_model, parse_settings
from suika_learner.run_state import PAUSED_EXIT_CODE


def value_after(arguments: tuple[str, ...], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def test_each_stage_starts_from_the_model_the_previous_stage_wrote():
    _, imitation, warm_up, distillation = build_stages("rebuild-test", 4)

    assert value_after(imitation.arguments, "--output") == str(imitation.output)
    assert value_after(warm_up.arguments, "--init") == str(imitation.output)
    assert value_after(distillation.arguments, "--init") == str(warm_up.output.with_name("best.pt"))
    assert distillation.output.parent.name == "rebuild-test-distill"
    assert final_model("rebuild-test") == distillation.output.with_name("best.pt")


def test_an_afterstate_stage_is_finished_only_by_its_end_marker_not_by_best_pt():
    _, _, warm_up, distillation = build_stages("rebuild-test", 4)

    assert warm_up.output.name == FINISHED_FILE
    assert distillation.output.name == FINISHED_FILE


def test_the_seed_reaches_every_training_stage():
    _, imitation, warm_up, distillation = build_stages("rebuild-test", 7)

    for stage in (imitation, warm_up, distillation):
        assert value_after(stage.arguments, "--seed") == "7"


def test_distillation_searches_two_drops_ahead_and_the_warm_up_does_not():
    _, _, warm_up, distillation = build_stages("rebuild-test", 4)

    assert "--search-ply2-k" not in warm_up.arguments
    assert int(value_after(distillation.arguments, "--search-ply2-k")) > 0


def test_stages_with_an_existing_output_are_skipped(tmp_path: Path, monkeypatch):
    finished = tmp_path / "model.pt"
    finished.write_bytes(b"weights")
    stage = Stage("imitation", "suika_learner.imitation", (), finished)
    calls: list[list[str]] = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **_: calls.append(command))

    run_stages([stage], Log(echo=False), dry_run=False, pause_file=tmp_path / "p")

    assert calls == []


def test_a_dry_run_runs_nothing(tmp_path: Path, monkeypatch):
    stage = Stage("imitation", "suika_learner.imitation", (), tmp_path / "model.pt")
    calls: list[list[str]] = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **_: calls.append(command))

    run_stages([stage], Log(echo=False), dry_run=True, pause_file=tmp_path / "p")

    assert calls == []


def test_a_failing_stage_stops_the_pipeline_before_the_next_one(tmp_path: Path, monkeypatch):
    first = Stage("first", "suika_learner.imitation", (), tmp_path / "first.pt")
    second = Stage("second", "suika_learner.afterstate", (), tmp_path / "second.pt")
    calls: list[list[str]] = []

    def fail(command, **_):
        calls.append(command)
        return subprocess.CompletedProcess(command, returncode=1)

    monkeypatch.setattr(pipeline.subprocess, "run", fail)

    with pytest.raises(SystemExit, match="first failed"):
        run_stages([first, second], Log(echo=False), dry_run=False, pause_file=tmp_path / "p")

    assert len(calls) == 1


def test_a_stage_that_exits_cleanly_but_leaves_no_output_is_an_error(tmp_path: Path, monkeypatch):
    stage = Stage("imitation", "suika_learner.imitation", (), tmp_path / "model.pt")
    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda command, **_: subprocess.CompletedProcess(command, returncode=0),
    )

    with pytest.raises(SystemExit, match="imitation failed"):
        run_stages([stage], Log(echo=False), dry_run=False, pause_file=tmp_path / "p")


def test_a_setting_changes_only_the_named_stage_and_flag():
    plain = build_stages("rebuild-test", 4)
    variant = build_stages("rebuild-test", 4, parse_settings(["distill:--n-step=120"]))

    assert value_after(variant[3].arguments, "--n-step") == "120"
    assert value_after(plain[3].arguments, "--n-step") == "30"
    assert variant[:3] == plain[:3]


def test_a_setting_for_a_flag_the_stage_lacks_adds_it():
    variant = build_stages("rebuild-test", 4, parse_settings(["warm:--search-ply2-k=2"]))

    assert value_after(variant[2].arguments, "--search-ply2-k") == "2"


def test_a_malformed_setting_is_rejected():
    with pytest.raises(SystemExit, match="bad --set"):
        parse_settings(["distillation:--n-step=1"])


def test_a_stage_that_paused_pauses_the_pipeline_without_running_the_next_one(
    tmp_path: Path, monkeypatch
):
    first = Stage("first", "suika_learner.afterstate", (), tmp_path / "first.pt")
    second = Stage("second", "suika_learner.afterstate", (), tmp_path / "second.pt")
    calls: list[list[str]] = []

    def pause(command, **_):
        calls.append(command)
        return subprocess.CompletedProcess(command, returncode=PAUSED_EXIT_CODE)

    monkeypatch.setattr(pipeline.subprocess, "run", pause)

    with pytest.raises(SystemExit) as paused:
        run_stages([first, second], Log(echo=False), dry_run=False, pause_file=tmp_path / "p")

    assert paused.value.code == PAUSED_EXIT_CODE
    assert len(calls) == 1


def test_a_pause_asked_for_between_stages_stops_before_the_next_stage(tmp_path: Path, monkeypatch):
    stage = Stage("first", "suika_learner.afterstate", (), tmp_path / "first.pt")
    pause_file = tmp_path / "run.pause"
    pause_file.touch()
    calls: list[list[str]] = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **_: calls.append(command))

    with pytest.raises(SystemExit) as paused:
        run_stages([stage], Log(echo=False), dry_run=False, pause_file=pause_file)

    assert paused.value.code == PAUSED_EXIT_CODE
    assert calls == []


def test_every_trainable_stage_is_given_the_pause_file_of_the_run():
    _, imitation, warm_up, distillation = build_stages("rebuild-test", 4)

    for stage in (imitation, warm_up, distillation):
        assert value_after(stage.arguments, "--pause-file") == str(
            pipeline.pause_path("rebuild-test")
        )


def test_a_reference_gates_the_warm_up_and_the_distillation_against_the_same_stage_of_it():
    _, imitation, warm_up, distillation = build_stages("rebuild-test", 4, reference="rebuild-002")

    assert "--gate-reference" not in imitation.arguments
    for stage, suffix in ((warm_up, "warm"), (distillation, "distill")):
        assert value_after(stage.arguments, "--gate-reference").endswith(f"rebuild-002-{suffix}")
        assert int(value_after(stage.arguments, "--gate-grace")) < int(
            value_after(stage.arguments, "--gate-cap")
        )


def test_without_a_reference_no_stage_gates_itself():
    for stage in build_stages("rebuild-test", 4):
        assert "--gate-reference" not in stage.arguments


def test_an_explicit_setting_wins_over_the_gate_default():
    stages = build_stages(
        "rebuild-test", 4, parse_settings(["distill:--gate-cap=90"]), reference="rebuild-002"
    )

    assert value_after(stages[3].arguments, "--gate-cap") == "90"


def test_a_stage_whose_run_was_rejected_stops_the_pipeline_before_the_next_stage(
    tmp_path: Path, monkeypatch
):
    run_dir = tmp_path / "variant-distill"
    run_dir.mkdir()
    (run_dir / "verdict.json").write_text(
        '{"action": "noise", "reason": "not distinguishable", "round": 60}', encoding="utf-8"
    )
    rejected = Stage("distillation", "suika_learner.afterstate", (), run_dir / "finished.txt")
    (run_dir / "finished.txt").write_text("gate noise", encoding="utf-8")
    later = Stage("later", "suika_learner.afterstate", (), tmp_path / "later.txt")
    calls: list[list[str]] = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **_: calls.append(command))

    with pytest.raises(SystemExit) as stopped:
        run_stages([rejected, later], Log(echo=False), dry_run=False, pause_file=tmp_path / "p")

    assert stopped.value.code == pipeline.REJECTED_EXIT_CODE
    assert calls == []


@pytest.mark.parametrize("action", ["worse", "futile", "noise"])
def test_every_stopping_verdict_is_a_rejection(tmp_path: Path, action: str):
    run_dir = tmp_path / "variant-distill"
    run_dir.mkdir()
    (run_dir / "verdict.json").write_text(
        f'{{"action": "{action}", "reason": "stopped", "round": 30}}', encoding="utf-8"
    )

    assert pipeline.rejection(Stage("d", "m", (), run_dir / "finished.txt")) is not None


def test_a_promoted_run_is_not_a_rejection(tmp_path: Path):
    run_dir = tmp_path / "variant-distill"
    run_dir.mkdir()
    (run_dir / "verdict.json").write_text(
        '{"action": "promote", "reason": "clearly better", "round": 40}', encoding="utf-8"
    )

    assert pipeline.rejection(Stage("d", "m", (), run_dir / "finished.txt")) is None


def test_the_warm_up_can_be_proved_against_other_runs_than_the_distillation():
    stages = build_stages("variant", 0, reference="ref-a,ref-b", warm_reference="warm-x")

    warm_reference = value_after(stages[2].arguments, "--gate-reference")
    distill_reference = value_after(stages[3].arguments, "--gate-reference")
    assert warm_reference.endswith("warm-x-warm")
    assert distill_reference.count("-distill") == 2


def test_the_relabelled_pipeline_imitates_twice_with_the_search_scores_in_between():
    stages = build_stages("variant", 3, relabel=True)

    assert [stage.name for stage in stages] == [
        "expert data",
        "imitation (plain)",
        "relabel",
        "imitation",
        "warm-up",
        "distillation",
    ]
    plain, relabelling, blended, warm_up = stages[1], stages[2], stages[3], stages[4]
    assert value_after(relabelling.arguments, "--model") == str(plain.output)
    assert value_after(blended.arguments, "--search-targets") == value_after(
        relabelling.arguments, "--output"
    )
    assert value_after(blended.arguments, "--search-blend") == "0.5"
    assert value_after(warm_up.arguments, "--init") == str(blended.output)


def test_the_default_pipeline_has_no_relabelling_and_settings_reach_the_blended_imitation():
    plain_run = build_stages("variant", 3)
    relabelled = build_stages("variant", 3, parse_settings(["imitation:--epochs=7"]), relabel=True)

    assert [stage.name for stage in plain_run] == [
        "expert data",
        "imitation",
        "warm-up",
        "distillation",
    ]
    assert value_after(relabelled[3].arguments, "--epochs") == "7"
    assert value_after(relabelled[1].arguments, "--epochs") == "10"


def test_distillation_defaults_to_the_long_decayed_averaged_recipe():
    _, _, _, distillation = build_stages("rebuild-test", 4)

    assert value_after(distillation.arguments, "--rounds") == "400"
    assert value_after(distillation.arguments, "--lr-final-fraction") == "0.1"
    assert value_after(distillation.arguments, "--average-decay") == "0.8"
    assert value_after(distillation.arguments, "--keep-weights") == "final"


def test_the_data_per_round_does_not_depend_on_the_machine():
    expert_data, _, warm_up, distillation = build_stages("rebuild-test", 4)

    assert value_after(expert_data.arguments, "--workers") == "22"
    assert value_after(warm_up.arguments, "--workers") == "23"
    assert value_after(distillation.arguments, "--workers") == "23"
