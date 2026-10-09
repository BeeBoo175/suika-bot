import subprocess
from pathlib import Path

import pytest

from suika_learner import pipeline
from suika_learner.afterstate import FINISHED_FILE
from suika_learner.log import Log
from suika_learner.pipeline import Stage, build_stages, final_model, parse_settings, run_stages


def value_after(arguments: tuple[str, ...], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def test_each_stage_starts_from_the_model_the_previous_stage_wrote():
    _, imitation, warm_up, distillation, exact = build_stages("rebuild-test", 4)

    assert value_after(imitation.arguments, "--output") == str(imitation.output)
    assert value_after(warm_up.arguments, "--init") == str(imitation.output)
    assert value_after(distillation.arguments, "--init") == str(warm_up.output.with_name("best.pt"))
    assert distillation.output.parent.name == "rebuild-test-distill"
    assert value_after(exact.arguments, "--init") == str(distillation.output.with_name("best.pt"))
    assert final_model("rebuild-test") == exact.output.with_name("ckpt-r0060.pt")


def test_an_afterstate_stage_is_finished_only_by_its_end_marker_not_by_best_pt():
    _, _, warm_up, distillation, exact = build_stages("rebuild-test", 4)

    assert warm_up.output.name == FINISHED_FILE
    assert distillation.output.name == FINISHED_FILE
    assert exact.output.name == FINISHED_FILE


def test_the_seed_reaches_every_training_stage():
    _, imitation, warm_up, distillation, exact = build_stages("rebuild-test", 7)

    for stage in (imitation, warm_up, distillation, exact):
        assert value_after(stage.arguments, "--seed") == "7"


def test_distillation_searches_two_drops_ahead_and_the_warm_up_does_not():
    _, _, warm_up, distillation, exact = build_stages("rebuild-test", 4)

    assert "--search-ply2-k" not in warm_up.arguments
    assert int(value_after(distillation.arguments, "--search-ply2-k")) > 0


def test_stages_with_an_existing_output_are_skipped(tmp_path: Path, monkeypatch):
    finished = tmp_path / "model.pt"
    finished.write_bytes(b"weights")
    stage = Stage("imitation", "suika_learner.imitation", (), finished)
    calls: list[list[str]] = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **_: calls.append(command))

    run_stages([stage], Log(echo=False), dry_run=False)

    assert calls == []


def test_a_dry_run_runs_nothing(tmp_path: Path, monkeypatch):
    stage = Stage("imitation", "suika_learner.imitation", (), tmp_path / "model.pt")
    calls: list[list[str]] = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **_: calls.append(command))

    run_stages([stage], Log(echo=False), dry_run=True)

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
        run_stages([first, second], Log(echo=False), dry_run=False)

    assert len(calls) == 1


def test_a_stage_that_exits_cleanly_but_leaves_no_output_is_an_error(tmp_path: Path, monkeypatch):
    stage = Stage("imitation", "suika_learner.imitation", (), tmp_path / "model.pt")
    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda command, **_: subprocess.CompletedProcess(command, returncode=0),
    )

    with pytest.raises(SystemExit, match="imitation failed"):
        run_stages([stage], Log(echo=False), dry_run=False)


def test_exact_self_play_plans_from_the_exact_world_and_saves_its_last_round_without_early_stop():
    *_, exact = build_stages("rebuild-test", 4)

    assert "--exact-planning" in exact.arguments
    assert value_after(exact.arguments, "--save-every") == value_after(exact.arguments, "--rounds")
    assert int(value_after(exact.arguments, "--patience")) >= 1000


def test_a_setting_changes_only_the_named_stage_and_flag():
    plain = build_stages("rebuild-test", 4)
    variant = build_stages("rebuild-test", 4, parse_settings(["distill:--n-step=120"]))

    assert value_after(variant[3].arguments, "--n-step") == "120"
    assert value_after(plain[3].arguments, "--n-step") == "30"
    assert variant[:3] == plain[:3]
    assert variant[4] == plain[4]


def test_a_setting_for_a_flag_the_stage_lacks_adds_it():
    variant = build_stages("rebuild-test", 4, parse_settings(["warm:--search-ply2-k=2"]))

    assert value_after(variant[2].arguments, "--search-ply2-k") == "2"


def test_a_malformed_setting_is_rejected():
    with pytest.raises(SystemExit, match="bad --set"):
        parse_settings(["distillation:--n-step=1"])
