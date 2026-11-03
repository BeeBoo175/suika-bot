import numpy as np
import pytest
import torch

from suika_learner import play_check
from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import ExpertData, ObservationLayout, mirrored
from suika_learner.imitation import column_policy_loss, split_games
from suika_learner.log import Log
from suika_learner.model import (
    NetworkConfig,
    PolicyValueNet,
    load_network,
    network_config,
    save_network,
)
from suika_learner.play_check import (
    GameRecord,
    compare,
    count_watermelons,
    describe,
    greedy_policy,
    paired_interval,
    paired_p10_interval,
    play,
    random_policy,
    score_verdict,
)

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)
AXIS = 0.1479


def observation(fruits: list[tuple[int, float, float]], held: int = 1, next_fruit: int = 2):
    row = np.zeros(LAYOUT.observation_size, dtype=np.float32)
    for slot, (kind, x, y) in enumerate(fruits):
        row[slot * 3 : slot * 3 + 3] = (kind, x, y)
    tail = LAYOUT.max_fruits * LAYOUT.fruit_fields
    row[tail : tail + 2] = (held, next_fruit)
    row[tail + 2 :] = 2
    return row


def test_network_scores_every_column_even_for_an_empty_container():
    network = PolicyValueNet(LAYOUT)
    rows = torch.from_numpy(np.stack([observation([]), observation([(3, 0.1, 0.39)])]))
    logits, value = network(rows)
    assert logits.shape == (2, LAYOUT.columns)
    assert value.shape == (2,)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()


def test_saved_network_reloads_with_the_same_answers(tmp_path):
    network = PolicyValueNet(LAYOUT).eval()
    rows = torch.from_numpy(np.stack([observation([(5, 0.2, 0.36)])]))
    path = tmp_path / "net.pt"
    save_network(network, path)
    reloaded = load_network(path, torch.device("cpu"))
    torch.testing.assert_close(reloaded(rows)[0], network(rows)[0])


def test_pairwise_network_handles_empty_and_populated_boards_and_reloads(tmp_path):
    torch.manual_seed(0)
    config = NetworkConfig(width=32, layers=2, heads=4, hidden=64, pairwise=True)
    network = PolicyValueNet(LAYOUT, config).eval()
    rows = torch.from_numpy(
        np.stack(
            [
                observation([]),
                observation([(6, 0.05, 0.35), (6, 0.24, 0.35), (2, 0.05, 0.39)]),
            ]
        )
    )
    logits, values = network(rows)
    assert logits.shape == (2, LAYOUT.columns)
    assert values.shape == (2,)
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()
    path = tmp_path / "pairwise.pt"
    save_network(network, path)
    reloaded = load_network(path, torch.device("cpu"))
    assert reloaded.config.pairwise is True
    torch.testing.assert_close(reloaded(rows)[0], logits)
    torch.testing.assert_close(reloaded(rows)[1], values)


def test_pairwise_edge_values_and_soft_column_loss_work_end_to_end(tmp_path):
    torch.manual_seed(0)
    config = NetworkConfig(
        width=32, layers=2, heads=4, hidden=64, pairwise=True, edge_values=True, dropout=0.1
    )
    network = PolicyValueNet(LAYOUT, config).eval()
    rows = torch.from_numpy(
        np.stack([observation([(6, 0.05, 0.35), (6, 0.24, 0.35), (2, 0.05, 0.39)])])
    )
    logits, values = network(rows)
    soft_loss = column_policy_loss(logits, torch.tensor([3]), label_sigma=0.75)
    assert torch.isfinite(soft_loss).all() and soft_loss.item() > 0.0
    path = tmp_path / "pairwise-v2.pt"
    save_network(network, path)
    reloaded = load_network(path, torch.device("cpu"))
    assert reloaded.config.edge_values is True
    assert reloaded.config.dropout == pytest.approx(0.1)
    torch.testing.assert_close(reloaded(rows)[0], logits)
    torch.testing.assert_close(reloaded(rows)[1], values)


def test_column_aligned_head_distinguishes_fruit_positions_across_columns():
    torch.manual_seed(0)
    network = PolicyValueNet(LAYOUT).eval()
    left_board = observation([(3, 0.05, 0.38)], held=3, next_fruit=2)
    right_board = observation([(3, 0.24, 0.38)], held=3, next_fruit=2)
    rows = torch.from_numpy(np.stack([left_board, right_board]))
    logits, values = network(rows)
    assert not torch.allclose(logits[0], logits[1])
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()


def test_column_interaction_head_runs_and_reloads(tmp_path):
    torch.manual_seed(0)
    config = NetworkConfig(
        width=32,
        layers=2,
        heads=4,
        hidden=64,
        pairwise=True,
        edge_values=True,
        dropout=0.1,
        column_attn=True,
    )
    network = PolicyValueNet(LAYOUT, config).eval()
    rows = torch.from_numpy(
        np.stack(
            [
                observation([]),
                observation([(6, 0.05, 0.35), (2, 0.14, 0.39)], held=4, next_fruit=5),
            ]
        )
    )
    logits, values = network(rows)
    assert logits.shape == (2, LAYOUT.columns)
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()
    path = tmp_path / "pairwise-v3.pt"
    save_network(network, path)
    reloaded = load_network(path, torch.device("cpu"))
    assert reloaded.config.column_attn is True
    torch.testing.assert_close(reloaded(rows)[0], logits)


def test_queue_in_encoder_and_mirror_tta_produce_symmetric_choices():
    torch.manual_seed(0)
    config = NetworkConfig(
        width=32,
        layers=2,
        heads=4,
        hidden=64,
        pairwise=True,
        edge_values=True,
        column_attn=True,
        queue_in_encoder=True,
    )
    network = PolicyValueNet(LAYOUT, config).eval()
    board = np.stack([observation([(4, 0.06, 0.37), (6, 0.21, 0.35)], held=3, next_fruit=5)])
    flipped, _ = mirrored(board, np.array([0]), LAYOUT, AXIS)
    tta = greedy_policy([network, network], torch.device("cpu"), mirror_tta=True)
    col = int(tta(board)[0])
    flipped_col = int(tta(flipped)[0])
    assert flipped_col == LAYOUT.columns - 1 - col


def test_mirroring_flips_occupied_fruit_and_columns_only():
    rows = np.stack([observation([(4, 0.05, 0.37)])])
    flipped, columns = mirrored(rows, np.array([1]), LAYOUT, AXIS)
    assert flipped[0, 1] == pytest.approx(2 * AXIS - 0.05)
    assert flipped[0, 4] == 0  # an empty slot keeps x = 0
    assert columns.tolist() == [LAYOUT.columns - 2]


def test_held_out_examples_come_from_whole_games_only():
    games = np.repeat(np.arange(20), 5)
    data = ExpertData(
        observations=np.zeros((100, LAYOUT.observation_size), dtype=np.float32),
        columns=np.zeros(100, dtype=np.int64),
        games=games,
        drops=np.tile(np.arange(5), 20),
        layout=LAYOUT,
        mirror_axis_x=AXIS,
        game_names=[str(game) for game in range(20)],
    )
    train, held = split_games(data, seed=1)
    assert set(games[train]).isdisjoint(set(games[held]))
    assert len(set(games[held])) == 4


def test_paired_interval_brackets_a_clear_difference():
    low, high = paired_interval(np.full(50, 7.0) + np.random.default_rng(0).normal(0, 1, 50))
    assert 6 < low < 7 < high < 8


def test_paired_p10_interval_brackets_a_tail_shift():
    base = np.linspace(2000.0, 4000.0, 100)
    better = base + 300.0
    diff, low, high = paired_p10_interval(better, base, seed=0)
    assert diff == pytest.approx(300.0)
    assert 299.0 <= low <= 300.0 <= high <= 301.0


def test_count_watermelons_reads_only_type_eleven_slots():
    batch = np.stack(
        [
            observation([]),
            observation([(10, 0.10, 0.35), (9, 0.20, 0.35)]),
            observation([(11, 0.14, 0.34), (4, 0.08, 0.39)]),
            observation([(11, 0.09, 0.34), (10, 0.15, 0.35), (11, 0.21, 0.34)]),
        ]
    )
    counts = count_watermelons(batch, LAYOUT)
    assert counts.tolist() == [0, 0, 1, 2]


def test_describe_reports_tail_scores_and_watermelon_thresholds():
    records = [
        GameRecord(seed=1, drops=200, score=2100.0, capped=False, watermelons=0),
        GameRecord(seed=2, drops=310, score=3200.0, capped=False, watermelons=1),
        GameRecord(seed=3, drops=520, score=5800.0, capped=False, watermelons=2),
    ]
    summary = describe("player", records, wall_seconds=10.3)
    assert "max 520" in summary
    assert "p10 2320" in summary
    assert "max 5800" in summary
    assert ">=3k 2/3" in summary
    assert ">=5.5k 1/3" in summary
    assert "melons >=1 2/3" in summary
    assert ">=2 1/3" in summary
    assert "wall 10.3s" in summary


def test_compare_reports_score_interval_and_verdict():
    player = [GameRecord(seed=i, drops=300 + i, score=3500.0 + i, capped=False) for i in range(20)]
    baseline = [
        GameRecord(seed=i, drops=250 + i, score=3000.0 + i, capped=False) for i in range(20)
    ]
    report = compare(player, baseline)
    assert "score per game: mean +500" in report
    assert "score check: PASS" in report
    assert "drops check: PASS" in report
    assert score_verdict(10.0, 200.0) == "PASS"
    assert score_verdict(-50.0, 80.0) == "FAIL"
    assert score_verdict(-20.0, 150.0) == "UNCLEAR"


def test_play_records_one_game_per_seed_on_real_workers():
    with EnvPool(workers=1, games_per_worker=3, columns=8, log=Log()) as pool:
        records = play(pool, random_policy(8, 0), [1, 2, 3, 4, 5], max_drops=15, log=Log())
    assert [record.seed for record in records] == [1, 2, 3, 4, 5]
    assert all(0 < record.drops <= 15 for record in records)


def test_board_summary_reads_tier_count_and_extent_per_game():
    boards = np.zeros((2, LAYOUT.observation_size), dtype=np.float32)
    boards[0, 0:3] = [3, 100.0, 40.0]
    boards[0, 3:6] = [7, 120.0, 90.0]

    tier, fruits, lowest, highest = play_check._board_summary(boards, LAYOUT)

    assert tier.tolist() == [7, 0]
    assert fruits.tolist() == [2, 0]
    assert lowest.tolist() == [40.0, 0.0]
    assert highest.tolist() == [90.0, 0.0]


def test_play_records_where_each_game_ended():
    with EnvPool(workers=1, games_per_worker=2, columns=8, log=Log(echo=False)) as pool:
        records = play_check.play(
            pool,
            lambda observations: np.zeros(len(observations), dtype=np.int64),
            [1, 2],
            40,
            Log(echo=False),
        )

    for record in records:
        row = record.as_row()
        assert row["drops"] > 0
        assert row["maxTier"] >= 1
        assert row["finalFruits"] >= 1
        assert row["finalMaxY"] >= row["finalMinY"]
        assert row["pairMerges"] == 0


def test_jitter_moves_fruit_by_pixels_not_world_units_and_leaves_empty_slots_and_types():
    from suika_learner.imitation import PIXELS_PER_WORLD_UNIT, jitter_fruit_positions

    boards = torch.zeros((200, LAYOUT.observation_size))
    boards[:, 0:3] = torch.tensor([4.0, 0.1, 0.3])
    generator = torch.Generator().manual_seed(0)

    jittered = jitter_fruit_positions(boards, LAYOUT, 3.0, generator)

    assert torch.equal(jittered[:, 0], boards[:, 0])
    assert torch.equal(jittered[:, 3:], boards[:, 3:])
    shift_in_pixels = ((jittered[:, 1] - 0.1) * PIXELS_PER_WORLD_UNIT).std().item()
    assert 2.0 < shift_in_pixels < 4.0
    assert not torch.equal(jittered[:, 2], boards[:, 2])


def test_the_settings_of_an_absent_outcome_head_are_ignored():
    saved = {"width": 32, "layers": 1, "outcome_head": False, "outcome_weight": 0.0}

    assert network_config(saved) == NetworkConfig(width=32, layers=1)


def test_a_checkpoint_with_an_outcome_head_is_refused():
    with pytest.raises(ValueError, match="outcome head"):
        network_config({"outcome_head": True, "outcome_weight": 1.0})


def test_the_column_inputs_follow_the_column_head_unless_chosen_apart():
    assert NetworkConfig(column_attn=True).rich_columns is True
    assert NetworkConfig().rich_columns is False
    assert NetworkConfig(rich_columns=True).column_attn is False
    assert network_config({"column_attn": True}) == NetworkConfig(column_attn=True)


def test_a_plain_column_head_can_read_the_wide_inputs():
    config = NetworkConfig(width=32, layers=1, heads=4, hidden=64, rich_columns=True)
    network = PolicyValueNet(LAYOUT, config).eval()

    logits, _ = network(torch.from_numpy(np.stack([observation([(3, 0.1, 0.39)])])))

    assert logits.shape == (1, LAYOUT.columns)


@pytest.mark.parametrize("column_attn", [False, True])
def test_without_the_raycast_the_column_head_sees_only_each_position(column_attn: bool):
    config = NetworkConfig(
        width=32, layers=1, heads=4, hidden=64, column_attn=column_attn, raycast=False
    )
    network = PolicyValueNet(LAYOUT, config).eval()
    seen: list[torch.Tensor] = []
    network.column_head.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    rows = np.stack([observation([(6, 0.05, 0.35), (2, 0.14, 0.39)], held=4)])

    network(torch.from_numpy(rows))

    per_column = seen[0][0, :, config.hidden :]
    positions = torch.linspace(0.0, 1.0, LAYOUT.columns)
    position_slot = 2 * config.width + 8
    torch.testing.assert_close(per_column[:, position_slot], positions)
    per_column[:, position_slot] = 0
    assert not per_column.any()
