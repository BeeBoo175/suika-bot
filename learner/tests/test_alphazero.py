"""Tests for AlphaZero Expert Iteration returns, mirroring, distillation, and arena gating."""

import numpy as np
import pytest
import torch

from suika_learner.alphazero import (
    MIRROR_AXIS_X,
    DistillConfig,
    compute_discounted_returns,
    compute_lambda_returns,
    distill_network,
    mirror_batch,
    should_promote,
)
from suika_learner.expert_data import ObservationLayout
from suika_learner.model import PolicyValueNet
from suika_learner.rollout import RewardConfig

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def test_discounted_returns_apply_death_penalty_and_discount():
    reward = RewardConfig(discount=0.5, score_weight=0.0, death_penalty=2.0, reward_scale=0.1)
    # 2 surviving steps (r = 0.1 each), then fatal 3rd step (r = -0.2).
    returns = compute_discounted_returns(
        [0.0, 0.0, 0.0], [1, 2, 3], died_at_end=True, reward=reward
    )
    assert returns[2] == pytest.approx(-0.2)
    assert returns[1] == pytest.approx(0.1 + 0.5 * (-0.2))
    assert returns[0] == pytest.approx(0.1 + 0.5 * returns[1])


def test_lambda_returns_bootstrap_from_critic_and_match_mc_at_one():
    reward = RewardConfig(discount=0.5, score_weight=0.0, death_penalty=2.0, reward_scale=0.1)
    mc = compute_discounted_returns([0.0, 0.0, 0.0], [1, 2, 3], died_at_end=True, reward=reward)
    vals = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    td1 = compute_lambda_returns(
        [0.0, 0.0, 0.0], [1, 2, 3], vals, died_at_end=True, reward=reward, td_lambda=1.0
    )
    np.testing.assert_allclose(td1, mc, atol=1e-6)
    td0 = compute_lambda_returns(
        [0.0, 0.0, 0.0], [1, 2, 3], vals, died_at_end=True, reward=reward, td_lambda=0.0
    )
    # At lambda=0: step 1 bootstraps from V[2]=1.0 instead of the fatal return -0.2.
    assert td0[1] == pytest.approx(0.1 + 0.5 * 1.0)
    assert td0[2] == pytest.approx(-0.2)


def test_mirror_batch_flips_fruit_x_and_reverses_policy_columns():
    obs = np.zeros((1, LAYOUT.observation_size), dtype=np.float32)
    obs[0, 0:3] = (3.0, MIRROR_AXIS_X - 0.05, 0.35)
    probs = np.zeros((1, LAYOUT.columns), dtype=np.float32)
    probs[0, 1] = 0.8
    probs[0, 2] = 0.2
    m_obs, m_probs = mirror_batch(obs, probs, LAYOUT.max_fruits, LAYOUT.fruit_fields)
    assert m_obs[0, 1] == pytest.approx(MIRROR_AXIS_X + 0.05)
    assert m_obs[0, 4] == 0.0  # empty slot stays 0
    assert m_probs[0, LAYOUT.columns - 2] == pytest.approx(0.8)
    assert m_probs[0, LAYOUT.columns - 3] == pytest.approx(0.2)


def test_distill_network_fits_policy_targets_and_returns():
    torch.manual_seed(0)
    champion = PolicyValueNet(LAYOUT)
    n = 128
    obs = np.zeros((n, LAYOUT.observation_size), dtype=np.float32)
    obs[:, 0:3] = (1.0, 0.08, 0.38)
    obs[:, 192] = 1.0
    obs[:, 193] = 2.0
    probs = np.zeros((n, LAYOUT.columns), dtype=np.float32)
    probs[:, 3] = 0.9
    probs[:, 4] = 0.1
    returns = np.full(n, 1.5, dtype=np.float32)

    candidate, stats = distill_network(
        champion,
        obs,
        probs,
        returns,
        torch.device("cpu"),
        DistillConfig(epochs=6, batch_size=32, learning_rate=1e-3),
    )
    assert stats["valPolicyAcc"] >= 0.9
    assert stats["valValueMse"] < 0.2
    assert isinstance(candidate, PolicyValueNet)


def test_arena_gate_promotes_clear_gain_and_rejects_noise():
    champ = np.full(64, 240.0)
    better = np.full(64, 255.0)
    promoted, mean_diff, low, _ = should_promote(better, champ, min_gain=2.0)
    assert promoted
    assert mean_diff == pytest.approx(15.0)
    assert low > 0.0

    noisy = champ + np.tile([-10.0, 10.0], 32)
    promoted_noisy, _, _, _ = should_promote(noisy, champ, min_gain=2.0)
    assert not promoted_noisy
