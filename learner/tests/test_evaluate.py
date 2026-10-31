import json
from pathlib import Path

import pytest

from suika_learner.evaluate import parse_arguments, write_games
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
