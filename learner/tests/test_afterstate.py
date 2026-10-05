"""Tests for off-policy multi-step Afterstate IQL-TD learning and grandmaster transitions."""

import copy

import numpy as np
import pytest
import torch

from suika_learner.afterstate import TdConfig, expectile_loss, td_update_steps
from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.model import PolicyValueNet
from suika_learner.rollout import RewardConfig
from suika_learner.transitions import TransitionBuffer, extract_grandmaster_transitions

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def _dummy_expert_data() -> ExpertData:
    # 2 games: game 0 has 3 drops (Cherry+Cherry -> Strawberry on drop 0), game 1 has 2 drops.
    obs = np.zeros((5, LAYOUT.observation_size), dtype=np.float32)
    tail = LAYOUT.max_fruits * LAYOUT.fruit_fields
    obs[0, 0:3] = (1.0, 0.15, 0.38)
    obs[0, tail] = 1.0
    obs[1, 0:3] = (2.0, 0.15, 0.38)
    obs[1, tail] = 1.0
    obs[2, 0:3] = (2.0, 0.15, 0.38)
    obs[2, tail] = 1.0
    obs[3, 0:3] = (1.0, 0.10, 0.38)
    obs[3, tail] = 1.0
    obs[4, 0:3] = (1.0, 0.10, 0.38)
    obs[4, tail] = 1.0
    return ExpertData(
        observations=obs,
        columns=np.array([2, 3, 4, 1, 5], dtype=np.int64),
        games=np.array([0, 0, 0, 1, 1], dtype=np.int64),
        drops=np.array([0, 1, 2, 0, 1], dtype=np.int64),
        layout=LAYOUT,
        mirror_axis_x=0.1479,
        game_names=["g0", "g1"],
    )


def test_extract_grandmaster_transitions_computes_exact_nstep_returns():
    reward = RewardConfig(discount=0.5, score_weight=0.1, death_penalty=2.0, reward_scale=0.01)
    # 1-step check
    b1 = extract_grandmaster_transitions(_dummy_expert_data(), reward, n_step=1)
    assert b1.gamma_n.tolist() == pytest.approx([0.5, 0.5, 0.0, 0.5, 0.0])
    assert b1.returns_n[0] == pytest.approx(0.011)
    assert b1.returns_n[2] == pytest.approx(-0.02)

    # 2-step check: drop 0 gets r0 + 0.5*r1 and gamma_n = 0.25; drop 1 terminates within 2 steps.
    b2 = extract_grandmaster_transitions(_dummy_expert_data(), reward, n_step=2)
    assert b2.gamma_n[0] == pytest.approx(0.25)
    assert b2.returns_n[0] == pytest.approx(0.011 + 0.5 * 0.01)
    assert b2.gamma_n[1] == pytest.approx(0.0)
    assert b2.returns_n[1] == pytest.approx(0.01 + 0.5 * (-0.02))


def test_expectile_loss_weights_positive_surprises_more():
    pos = expectile_loss(torch.tensor([1.0]), expectile=0.7)
    neg = expectile_loss(torch.tensor([-1.0]), expectile=0.7)
    assert pos.item() == pytest.approx(0.7)
    assert neg.item() == pytest.approx(0.3)


def test_transition_buffer_wraps_and_td_update_moves_target_via_polyak():
    torch.manual_seed(0)
    batch = extract_grandmaster_transitions(_dummy_expert_data(), n_step=2)
    gm_buf = TransitionBuffer(10, LAYOUT.observation_size)
    gm_buf.add(batch)
    sp_buf = TransitionBuffer(4, LAYOUT.observation_size)
    sp_buf.add(batch)
    assert sp_buf.size == 4

    online = PolicyValueNet(LAYOUT)
    target = copy.deepcopy(online)
    anchor = copy.deepcopy(online)
    before = [p.clone() for p in target.parameters()]
    opt = torch.optim.AdamW(online.parameters(), lr=1e-3)
    stats = td_update_steps(
        online,
        target,
        anchor,
        opt,
        gm_buf,
        sp_buf,
        torch.device("cpu"),
        TdConfig(batch_size=8, updates_per_round=3, polyak_tau=0.1),
        np.random.default_rng(0),
    )
    assert np.isfinite(stats["valueLoss"])
    assert any(not torch.allclose(b, a) for b, a in zip(before, target.parameters(), strict=True))
