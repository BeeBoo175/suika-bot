import numpy as np
import pytest
import torch

from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import ExpertData, ObservationLayout, mirrored
from suika_learner.imitation import column_policy_loss, split_games
from suika_learner.log import Log
from suika_learner.model import NetworkConfig, PolicyValueNet, load_network, save_network
from suika_learner.play_check import (
    GameRecord,
    describe,
    greedy_policy,
    paired_interval,
    play,
    random_policy,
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


def test_describe_reports_tail_scores_and_watermelon_thresholds():
    records = [
        GameRecord(seed=1, drops=200, score=2100.0, capped=False),
        GameRecord(seed=2, drops=310, score=3200.0, capped=False),
        GameRecord(seed=3, drops=520, score=5800.0, capped=False),
    ]
    summary = describe("player", records)
    assert "max 520" in summary
    assert "max 5800" in summary
    assert ">=3k 2/3" in summary
    assert ">=5.5k 1/3" in summary


def test_play_records_one_game_per_seed_on_real_workers():
    with EnvPool(workers=1, games_per_worker=3, columns=8, log=Log()) as pool:
        records = play(pool, random_policy(8, 0), [1, 2, 3, 4, 5], max_drops=15, log=Log())
    assert [record.seed for record in records] == [1, 2, 3, 4, 5]
    assert all(0 < record.drops <= 15 for record in records)
