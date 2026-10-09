"""Tests for off-policy multi-step Afterstate IQL-TD learning and grandmaster transitions."""

import copy

import numpy as np
import pytest
import torch

from suika_learner.afterstate import TdConfig, expectile_loss, td_update_steps
from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.model import PolicyValueNet
from suika_learner.rollout import RewardConfig
from suika_learner.starts import NearDeathRing, StartSampler
from suika_learner.transitions import (
    MIRROR_AXIS_X,
    TransitionBatch,
    TransitionBuffer,
    build_nstep_episode,
    extract_grandmaster_transitions,
    mirror_transitions,
)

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


def test_transition_buffer_stores_search_policy_targets_and_masks_gm_rows():
    gm_batch = extract_grandmaster_transitions(_dummy_expert_data(), n_step=2)
    gm_buf = TransitionBuffer(10, LAYOUT.observation_size, LAYOUT.columns)
    gm_buf.add(gm_batch)
    gm_sample = gm_buf.sample(4, np.random.default_rng(0))
    assert gm_sample.policy_targets is not None
    assert gm_sample.has_policy_target is not None
    assert np.all(gm_sample.policy_targets == 0.0)
    assert not np.any(gm_sample.has_policy_target)

    probs = np.zeros((3, LAYOUT.columns), dtype=np.float32)
    probs[0, 1] = 0.7
    probs[0, 6] = 0.3
    probs[1, 2] = 1.0
    probs[2, 5] = 1.0
    sp_batch = build_nstep_episode(
        gm_batch.obs[:3],
        gm_batch.next_obs[:3],
        np.ones(3, dtype=np.float32),
        np.array([False, False, True]),
        n_step=2,
        discount=0.99,
        policy_targets_seq=probs,
    )
    sp_buf = TransitionBuffer(4, LAYOUT.observation_size, LAYOUT.columns)
    sp_buf.add(sp_batch)
    assert sp_buf.size == 3
    sp_sample = sp_buf.sample(6, np.random.default_rng(1))
    assert sp_sample.policy_targets is not None
    assert sp_sample.has_policy_target is not None
    assert np.all(sp_sample.has_policy_target)
    assert np.allclose(sp_sample.policy_targets.sum(axis=1), 1.0)


def test_mirror_transitions_flips_board_x_and_policy_target_columns():
    obs = np.zeros((20, LAYOUT.observation_size), dtype=np.float32)
    obs[:, 0] = 3.0
    obs[:, 1] = 0.05
    obs[:, 2] = 0.35
    targets = np.zeros((20, LAYOUT.columns), dtype=np.float32)
    targets[:, 1] = 0.75
    targets[:, 2] = 0.25
    batch = TransitionBatch(
        obs=obs,
        next_obs=obs.copy(),
        returns_n=np.ones(20, dtype=np.float32),
        gamma_n=np.full(20, 0.99, dtype=np.float32),
        policy_targets=targets,
        has_policy_target=np.ones(20, dtype=bool),
    )
    mirrored = mirror_transitions(
        batch, LAYOUT.max_fruits, LAYOUT.fruit_fields, np.random.default_rng(0)
    )
    assert mirrored.policy_targets is not None
    expected_x = 2.0 * MIRROR_AXIS_X - 0.05
    flipped_rows = np.isclose(mirrored.obs[:, 1], expected_x)
    assert flipped_rows.any() and (~flipped_rows).any()
    assert np.allclose(mirrored.policy_targets[flipped_rows, LAYOUT.columns - 2], 0.75)
    assert np.allclose(mirrored.policy_targets[flipped_rows, LAYOUT.columns - 3], 0.25)
    assert np.allclose(mirrored.policy_targets[~flipped_rows, 1], 0.75)


def test_td_update_policy_loss_is_zero_on_grandmaster_rows_and_positive_on_self_play():
    torch.manual_seed(0)
    gm_batch = extract_grandmaster_transitions(_dummy_expert_data(), n_step=2)
    gm_buf = TransitionBuffer(10, LAYOUT.observation_size, LAYOUT.columns)
    gm_buf.add(gm_batch)
    empty_sp_buf = TransitionBuffer(10, LAYOUT.observation_size, LAYOUT.columns)

    online = PolicyValueNet(LAYOUT)
    target = copy.deepcopy(online)
    anchor = copy.deepcopy(online)
    opt = torch.optim.AdamW(online.parameters(), lr=1e-3)
    gm_only = td_update_steps(
        online,
        target,
        anchor,
        opt,
        gm_buf,
        empty_sp_buf,
        torch.device("cpu"),
        TdConfig(batch_size=8, updates_per_round=2, gm_share=1.0, policy_weight=1.0),
        np.random.default_rng(0),
    )
    assert gm_only["policyLoss"] == pytest.approx(0.0)

    probs = np.zeros((len(gm_batch.returns_n), LAYOUT.columns), dtype=np.float32)
    probs[:, 3] = 1.0
    sp_batch = TransitionBatch(
        obs=gm_batch.obs,
        next_obs=gm_batch.next_obs,
        returns_n=gm_batch.returns_n,
        gamma_n=gm_batch.gamma_n,
        policy_targets=probs,
        has_policy_target=np.ones(len(gm_batch.returns_n), dtype=bool),
    )
    sp_buf = TransitionBuffer(10, LAYOUT.observation_size, LAYOUT.columns)
    sp_buf.add(sp_batch)
    mixed = td_update_steps(
        online,
        target,
        anchor,
        opt,
        gm_buf,
        sp_buf,
        torch.device("cpu"),
        TdConfig(batch_size=8, updates_per_round=2, gm_share=0.5, policy_weight=1.0),
        np.random.default_rng(0),
    )
    assert mixed["policyLoss"] > 0.0


def test_near_death_ring_wraps_and_gates_start_sampler():
    ring = NearDeathRing(capacity=4, obs_size=LAYOUT.observation_size)
    rows = np.zeros((6, LAYOUT.observation_size), dtype=np.float32)
    for i in range(6):
        rows[i, 0:3] = (float(i + 1), 0.14, 0.35)
    ring.add(rows[:3])
    assert ring.size == 3
    ring.add(rows[3:])
    assert ring.size == 4

    data = _dummy_expert_data()
    # Ring has 4 rows, min_ready=5 -> sampler must not draw from ring yet.
    sampler_not_ready = StartSampler(
        data,
        late_share=0.0,
        rng=np.random.default_rng(0),
        near_death_share=1.0,
        near_death_ring=ring,
        near_death_min_ready=5,
    )
    assert all(start is None for start in sampler_not_ready.sample(10))

    # Once ready (min_ready=4), sampler draws valid boards from the ring.
    sampler_ready = StartSampler(
        data,
        late_share=0.0,
        rng=np.random.default_rng(0),
        near_death_share=1.0,
        near_death_ring=ring,
        near_death_min_ready=4,
    )
    drawn = sampler_ready.sample(10)
    assert all(start is not None and len(start["board"]) == 1 for start in drawn)
