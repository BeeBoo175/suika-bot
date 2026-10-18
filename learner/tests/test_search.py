"""Tests for non-destructive EnvPool probing and 1-ply Policy+Value search."""

import numpy as np
import torch

from suika_learner import search
from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import ObservationLayout
from suika_learner.log import Log
from suika_learner.model import PolicyValueNet
from suika_learner.search import SearchConfig, _bag_expected_values, search_policy
from suika_learner.transitions import mirrored_rows

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def test_env_pool_probe_is_non_destructive():
    with EnvPool(workers=1, games_per_worker=2, columns=8, log=Log(echo=False)) as pool:
        obs0 = pool.reset([0, 1], [42, 43])
        probed = pool.probe(np.array([[0, 4, 7], [1, 3, 6]], dtype=np.int64))
        assert probed.observations.shape == (2, 3, LAYOUT.observation_size)
        assert probed.score_gain.shape == (2, 3)
        assert probed.died.shape == (2, 3)
        assert probed.fruit_count.shape == (2, 3)
        assert np.all(probed.fruit_count == 1)
        assert not np.any(probed.died)

        # Stepping after probing must produce drops == 1 (probe did not advance game state).
        stepped = pool.step(np.array([0, 1], dtype=np.int64))
        assert np.all(stepped.drops == 1)
        assert stepped.observations.shape == obs0.shape


def test_chunked_value_evaluation_gives_the_same_expected_values(monkeypatch):
    torch.manual_seed(1)
    network = PolicyValueNet(LAYOUT).eval()
    rng = np.random.default_rng(3)
    boards = np.zeros((6, 4, LAYOUT.observation_size), dtype=np.float32)
    tail = LAYOUT.max_fruits * LAYOUT.fruit_fields
    boards[..., 0:30:3] = rng.integers(1, 6, size=(6, 4, 10))
    boards[..., 1:30:3] = rng.uniform(0.05, 0.25, size=(6, 4, 10))
    boards[..., 2:30:3] = rng.uniform(0.2, 0.4, size=(6, 4, 10))
    boards[..., tail + 2 : tail + 2 + LAYOUT.bag_types] = rng.integers(0, 3, size=(6, 4, 5))
    cpu = torch.device("cpu")

    whole = _bag_expected_values(network, boards, cpu, use_bf16=False)
    monkeypatch.setattr(search, "VALUE_CHUNK_ROWS", 7)
    chunked = _bag_expected_values(network, boards, cpu, use_bf16=False)

    np.testing.assert_allclose(chunked, whole, rtol=1e-5, atol=1e-6)


class _NextFruitValue:
    """A stand-in network whose value is the type of the fruit dealt next."""

    layout = LAYOUT

    def forward_value(self, rows: torch.Tensor) -> torch.Tensor:
        return rows[:, LAYOUT.max_fruits * LAYOUT.fruit_fields + 1]


def test_risk_aversion_mixes_in_the_worst_fruit_the_bag_can_deal():
    tail = LAYOUT.max_fruits * LAYOUT.fruit_fields
    board = np.zeros((1, LAYOUT.observation_size), dtype=np.float32)
    board[0, tail + 2 : tail + 2 + LAYOUT.bag_types] = [1, 0, 2, 0, 1]
    cpu = torch.device("cpu")
    network = _NextFruitValue()

    plain = _bag_expected_values(network, board, cpu, use_bf16=False)
    cautious = _bag_expected_values(network, board, cpu, use_bf16=False, risk_aversion=0.5)
    worst_only = _bag_expected_values(network, board, cpu, use_bf16=False, risk_aversion=1.0)

    np.testing.assert_allclose(plain, [3.0])
    np.testing.assert_allclose(cautious, [2.0])
    np.testing.assert_allclose(worst_only, [1.0])


def test_search_policy_chooses_valid_columns():
    torch.manual_seed(0)
    network = PolicyValueNet(LAYOUT).eval()
    with EnvPool(workers=1, games_per_worker=2, columns=8, log=Log(echo=False)) as pool:
        obs = pool.reset([0, 1], [101, 102])
        policy = search_policy(pool, network, torch.device("cpu"), SearchConfig(top_k=4))
        actions = policy(obs)
        assert actions.shape == (2,)
        assert np.all((actions >= 0) & (actions < 8))


def test_two_ply_probe_and_search_policy_are_non_destructive():
    torch.manual_seed(0)
    network = PolicyValueNet(LAYOUT).eval()
    with EnvPool(workers=1, games_per_worker=2, columns=8, log=Log(echo=False)) as pool:
        obs = pool.reset([0, 1], [201, 202])
        probed2 = pool.probe2(
            np.array([[0, 4], [1, 5]], dtype=np.int64),
            np.array([[[1, 2], [3, 4]], [[2, 3], [4, 5]]], dtype=np.int64),
        )
        assert probed2.observations.shape == (2, 2, 2, LAYOUT.observation_size)
        assert not np.any(probed2.died)

        policy2 = search_policy(
            pool, network, torch.device("cpu"), SearchConfig(top_k=3, ply2_top_k=2)
        )
        actions = policy2(obs)
        assert actions.shape == (2,)
        assert np.all((actions >= 0) & (actions < 8))

        # Game state was never mutated by either probe2 or search_policy.
        stepped = pool.step(actions)
        assert np.all(stepped.drops == 1)


class _LeftHeavyValue:
    """A stand-in network that likes fruit on the left: its value is the board's mean x position."""

    layout = LAYOUT

    def forward_value(self, rows: torch.Tensor) -> torch.Tensor:
        slots = rows[:, : LAYOUT.max_fruits * LAYOUT.fruit_fields].reshape(
            len(rows), LAYOUT.max_fruits, LAYOUT.fruit_fields
        )
        return -slots[:, :, 1].sum(dim=1)


def test_mirror_values_give_a_board_and_its_mirror_image_the_same_value():
    tail = LAYOUT.max_fruits * LAYOUT.fruit_fields
    board = np.zeros((1, LAYOUT.observation_size), dtype=np.float32)
    board[0, 0:6] = [3, 0.1, 0.2, 2, 0.15, 0.3]
    board[0, tail + 2 : tail + 2 + LAYOUT.bag_types] = [1, 1, 0, 0, 0]
    mirrored = mirrored_rows(board, LAYOUT.max_fruits, LAYOUT.fruit_fields)
    cpu = torch.device("cpu")
    network = _LeftHeavyValue()

    plain = [_bag_expected_values(network, rows, cpu, use_bf16=False) for rows in (board, mirrored)]
    symmetric = [
        _bag_expected_values(network, rows, cpu, use_bf16=False, mirror_values=True)
        for rows in (board, mirrored)
    ]

    assert plain[0][0] != plain[1][0]
    np.testing.assert_allclose(symmetric[0], symmetric[1], rtol=1e-6)


def test_value_stages_start_as_the_single_head_and_then_diverge_by_watermelons():
    from suika_learner.model import WATERMELON_TYPE, with_value_stages

    torch.manual_seed(2)
    single = PolicyValueNet(LAYOUT).eval()
    staged = with_value_stages(single, 3)
    boards = np.zeros((3, LAYOUT.observation_size), dtype=np.float32)
    boards[:, 0:6:3] = 4
    boards[:, 1:6:3] = 0.12
    boards[:, 2:6:3] = 0.3
    boards[1, 6:9] = [WATERMELON_TYPE, 0.2, 0.3]
    boards[2, 6:9] = [WATERMELON_TYPE, 0.2, 0.3]
    boards[2, 9:12] = [WATERMELON_TYPE, 0.1, 0.3]
    rows = torch.from_numpy(boards)

    with torch.no_grad():
        np.testing.assert_allclose(
            staged.forward_value(rows).numpy(), single.forward_value(rows).numpy(), atol=1e-6
        )
        staged.stage_value.bias.fill_(1.0)
        shifted = staged.forward_value(rows).numpy() - single.forward_value(rows).numpy()

    np.testing.assert_allclose(shifted, [0.0, 1.0, 2.0], atol=1e-5)


def test_melon_head_leaves_play_unchanged_and_predicts_a_logit_per_row():
    from suika_learner.model import with_melon_head

    torch.manual_seed(4)
    plain = PolicyValueNet(LAYOUT).eval()
    headed = with_melon_head(plain)
    rows = torch.zeros((2, LAYOUT.observation_size))
    rows[:, 0:3] = torch.tensor([4.0, 0.12, 0.3])

    with torch.no_grad():
        plain_logits, plain_values = plain(rows)
        logits, values, melon = headed.forward_with_melon(rows)

    np.testing.assert_allclose(logits.numpy(), plain_logits.numpy(), atol=1e-6)
    np.testing.assert_allclose(values.numpy(), plain_values.numpy(), atol=1e-6)
    assert melon.shape == (2,)
