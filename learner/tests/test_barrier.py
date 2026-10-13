import numpy as np
import pytest

from suika_learner.barrier import one_watermelon_starts, second_watermelon_rate, write_records
from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.play_check import WATERMELON_TYPE, GameRecord
from suika_learner.starts import MIN_START_DROP

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def boards_with_watermelons(counts: list[int], first_drop: int) -> ExpertData:
    """One late board per entry of `counts`, holding that many watermelons."""
    observations = np.zeros((len(counts), LAYOUT.observation_size), dtype=np.float32)
    for row, melons in enumerate(counts):
        for slot in range(melons):
            observations[row, slot * LAYOUT.fruit_fields : slot * LAYOUT.fruit_fields + 3] = (
                WATERMELON_TYPE,
                0.1 + slot,
                0.4,
            )
        observations[row, melons * LAYOUT.fruit_fields] = 3
    return ExpertData(
        observations=observations,
        columns=np.zeros(len(counts), dtype=np.int64),
        games=np.zeros(len(counts), dtype=np.int64),
        drops=np.full(len(counts), first_drop, dtype=np.int64),
        layout=LAYOUT,
        mirror_axis_x=0.1479,
        game_names=["only"],
    )


def melons_in(start: dict) -> int:
    return sum(fruit["type"] == WATERMELON_TYPE for fruit in start["board"])


def test_starts_hold_exactly_one_watermelon():
    data = boards_with_watermelons([0, 1, 2, 1, 3, 1], MIN_START_DROP)

    starts = one_watermelon_starts(data, 3, seed=1)

    assert [melons_in(start) for start in starts] == [1, 1, 1]


def test_boards_too_early_in_their_game_are_not_starts():
    data = boards_with_watermelons([1, 1, 1], MIN_START_DROP - 1)

    with pytest.raises(ValueError, match="only 0 recorded boards"):
        one_watermelon_starts(data, 1, seed=1)


def test_the_same_seed_picks_the_same_boards():
    data = boards_with_watermelons([1] * 20, MIN_START_DROP)

    assert one_watermelon_starts(data, 5, seed=3) == one_watermelon_starts(data, 5, seed=3)


def test_asking_for_more_boards_than_exist_is_an_error():
    data = boards_with_watermelons([1, 1], MIN_START_DROP)

    with pytest.raises(ValueError, match="only 2 recorded boards"):
        one_watermelon_starts(data, 3, seed=1)


def test_the_rate_counts_games_that_built_another_watermelon():
    records = [
        GameRecord(1, 100, 4000.0, False, watermelons=0),
        GameRecord(2, 200, 6000.0, False, watermelons=1),
        GameRecord(3, 300, 9000.0, False, watermelons=2),
        GameRecord(4, 90, 3500.0, False, watermelons=0),
    ]

    assert second_watermelon_rate(records) == 0.5


def test_records_are_written_one_json_line_per_game(tmp_path):
    records = [GameRecord(7, 120, 4500.0, False, watermelons=1)]
    output = tmp_path / "out.jsonl"

    write_records(records, output)

    assert output.read_text(encoding="utf-8") == (
        '{"seed": 7, "drops": 120, "score": 4500.0, "died": true, "watermelons": 1}\n'
    )
