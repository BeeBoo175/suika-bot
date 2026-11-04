import json
from pathlib import Path

import pytest

from suika_learner import evaluate
from suika_learner.evaluate import (
    parse_arguments,
    part_commands,
    part_ranges,
    run_parts,
    write_games,
)
from suika_learner.play_check import GameRecord


def test_the_defaults_are_the_dev_evaluation():
    args = parse_arguments(["--model", "best.pt", "--output", "games.jsonl"])

    assert (args.first_seed, args.games, args.max_drops) == (300_000, 512, 2_000)
    assert (args.top_k, args.ply2_k, args.exact_planning, args.risk_aversion) == (8, 4, True, 0.3)


def test_an_empty_evaluation_is_rejected():
    with pytest.raises(SystemExit):
        parse_arguments(["--model", "best.pt", "--output", "games.jsonl", "--games", "0"])


def test_every_game_becomes_one_line_and_no_part_file_remains(tmp_path: Path):
    records = [GameRecord(seed=300_000, drops=10, score=50.0, capped=False)]
    output = tmp_path / "nested" / "games.jsonl"

    write_games(records, output)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows == [records[0].as_row()]
    assert list(output.parent.iterdir()) == [output]


def test_the_halves_share_the_seeds_without_gap_or_overlap():
    assert part_ranges(300_000, 512, 2) == [(300_000, 256), (300_256, 256)]
    assert part_ranges(0, 5, 3) == [(0, 2), (2, 2), (4, 1)]


def test_each_half_plays_with_the_settings_of_the_whole():
    args = parse_arguments(
        ["--model", "best.pt", "--output", "run-dev.jsonl", "--halves", "2", "--workers", "16"]
        + ["--no-exact-planning", "--prior-weight", "0", "--max-drops", "15000"]
    )

    commands = part_commands(args)

    assert [output.name for output, _ in commands] == ["run-dev-a.jsonl", "run-dev-b.jsonl"]
    for output, command in commands:
        part = parse_arguments(command[3:])
        assert (part.output, part.halves, part.games) == (output, 1, 256)
        for setting in ("workers", "exact_planning", "prior_weight", "max_drops", "top_k"):
            assert getattr(part, setting) == getattr(args, setting)


def test_a_failed_half_leaves_no_joined_file(tmp_path: Path, monkeypatch):
    output = tmp_path / "run.jsonl"
    args = parse_arguments(["--model", "best.pt", "--output", str(output), "--halves", "2"])

    class FailedProcess:
        def __init__(self, command: list[str]):
            self.command = command

        def wait(self) -> int:
            return 1

    monkeypatch.setattr(evaluate.subprocess, "Popen", FailedProcess)

    with pytest.raises(SystemExit, match="part failed"):
        run_parts(args)

    assert not output.exists()


@pytest.mark.parametrize("flags", [["--random"], ["--board-value", "value.json"]])
def test_each_half_is_given_the_reference_player(flags: list[str]):
    args = parse_arguments(["--model", "m.pt", "--output", "r.jsonl", "--halves", "2", *flags])

    for _, command in part_commands(args):
        part = parse_arguments(command[3:])
        assert (part.random, part.board_value) == (args.random, args.board_value)
