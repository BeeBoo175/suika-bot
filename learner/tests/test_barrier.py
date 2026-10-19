import json

import numpy as np
import pytest

from suika_learner.barrier import one_watermelon_starts, second_watermelon_rate, write_records
from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.play_check import GameRecord
from suika_learner.starts import MIN_START_DROP, WATERMELON_TYPE, NearDeathRing, StartSampler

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

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["seed"] == 7
    assert rows[0]["drops"] == 120
    assert rows[0]["score"] == 4500.0
    assert rows[0]["died"] is True
    assert rows[0]["watermelons"] == 1
    assert rows[0]["pairMerges"] == 0


def mixed_boards() -> ExpertData:
    """Late boards with 0, 1 and 2 watermelons, so a one-watermelon draw is recognisable."""
    return boards_with_watermelons([0, 1, 2] * 10, MIN_START_DROP)


def test_the_one_watermelon_share_draws_only_one_watermelon_boards():
    sampler = StartSampler(mixed_boards(), 0.0, np.random.default_rng(1), melon_share=1.0)

    starts = sampler.sample(40)

    assert all(start is not None and melons_in(start) == 1 for start in starts)


def test_the_shares_split_the_starts_between_the_kinds():
    sampler = StartSampler(mixed_boards(), 0.25, np.random.default_rng(2), melon_share=0.25)

    starts = sampler.sample(4000)

    empty = sum(start is None for start in starts) / len(starts)
    one_melon = sum(start is not None and melons_in(start) == 1 for start in starts) / len(starts)
    assert 0.45 < empty < 0.55
    assert one_melon > 0.25


def test_a_zero_one_watermelon_share_leaves_the_other_draws_unchanged():
    data = mixed_boards()
    plain = StartSampler(data, 0.5, np.random.default_rng(3)).sample(50)
    with_share_zero = StartSampler(data, 0.5, np.random.default_rng(3), melon_share=0.0).sample(50)

    assert plain == with_share_zero


def test_shares_that_add_up_to_more_than_one_are_rejected():
    with pytest.raises(ValueError, match="at most 1"):
        StartSampler(mixed_boards(), 0.6, np.random.default_rng(1), melon_share=0.6)


def test_asking_for_one_watermelon_starts_when_none_are_recorded_is_an_error():
    data = boards_with_watermelons([0, 2, 3], MIN_START_DROP)

    with pytest.raises(ValueError, match="exactly one watermelon"):
        StartSampler(data, 0.0, np.random.default_rng(1), melon_share=0.5)


def own_melon_sampler(ring: NearDeathRing, min_ready: int, share: float = 1.0) -> StartSampler:
    data = boards_with_watermelons([0, 1] * 10, MIN_START_DROP)
    return StartSampler(
        data,
        0.0,
        np.random.default_rng(1),
        own_melon_ring=ring,
        own_melon_share=share,
        own_melon_min_ready=min_ready,
    )


def test_own_melon_starts_come_from_the_ring_once_it_is_ready():
    ring = NearDeathRing(10, LAYOUT.observation_size)
    boards = np.zeros((4, LAYOUT.observation_size), dtype=np.float32)
    boards[:, 0:3] = [WATERMELON_TYPE, 150.0, 300.0]
    ring.add(boards)

    assert own_melon_sampler(ring, min_ready=5).sample(3) == [None, None, None]
    assert all(start is not None for start in own_melon_sampler(ring, min_ready=4).sample(3))


def test_start_shares_including_the_own_melon_share_cannot_exceed_one():
    data = boards_with_watermelons([0, 1] * 10, MIN_START_DROP)

    with pytest.raises(ValueError, match="add up"):
        StartSampler(data, 0.6, np.random.default_rng(1), own_melon_share=0.6)
