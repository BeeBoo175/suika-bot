import numpy as np
import pytest
import torch

from suika_learner.env_pool import EnvPool
from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.live_view import LiveView
from suika_learner.log import Log
from suika_learner.model import PolicyValueNet
from suika_learner.ppo import PpoConfig, anchor_weight, explained_variance, update
from suika_learner.rollout import Collector, RewardConfig, Rollout, advantages
from suika_learner.starts import MIN_START_DROP, StartSampler, board_from_row

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def expert_rows(count: int) -> ExpertData:
    observations = np.zeros((count, LAYOUT.observation_size), dtype=np.float32)
    observations[:, :3] = (3, 0.12, 0.39)
    return ExpertData(
        observations=observations,
        columns=np.zeros(count, dtype=np.int64),
        games=np.zeros(count, dtype=np.int64),
        drops=np.arange(count, dtype=np.int64),
        layout=LAYOUT,
        mirror_axis_x=0.1479,
        game_names=["only"],
    )


def test_advantages_stop_at_a_death_and_bootstrap_otherwise():
    reward = RewardConfig(discount=0.5, gae_lambda=1.0)
    rollout = Rollout(
        observations=torch.zeros(2, 2, 1),
        actions=torch.zeros(2, 2, dtype=torch.long),
        log_probs=torch.zeros(2, 2),
        values=torch.zeros(2, 2),
        rewards=torch.ones(2, 2),
        dones=torch.tensor([[True, False], [False, False]]),
        last_values=torch.tensor([10.0, 10.0]),
    )
    advantage, returns = advantages(rollout, reward)
    # Game 0 died after its first drop: that drop is worth its own reward only.
    assert advantage[0, 0].item() == pytest.approx(1.0)
    # Game 1 never ended: 1 + 0.5 * (1 + 0.5 * 10).
    assert advantage[0, 1].item() == pytest.approx(4.0)
    torch.testing.assert_close(returns, advantage + rollout.values)


def test_expert_pull_fades_linearly_to_zero():
    config = PpoConfig(anchor_weight=2.0, anchor_rounds=100)
    assert anchor_weight(config, 0) == pytest.approx(2.0)
    assert anchor_weight(config, 50) == pytest.approx(1.0)
    assert anchor_weight(config, 150) == 0.0


def test_explained_variance_is_one_for_perfect_predictions_and_zero_for_the_mean():
    target = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(target, target) == pytest.approx(1.0)
    assert explained_variance(torch.full((4,), 2.5), target) == pytest.approx(0.0)


def test_starts_mix_empty_containers_and_late_recorded_boards():
    data = expert_rows(MIN_START_DROP + 20)
    sampler = StartSampler(data, late_share=0.5, rng=np.random.default_rng(0))
    starts = sampler.sample(200)
    late = [start for start in starts if start is not None]
    assert 60 < len(late) < 140
    assert late[0]["board"] == [{"type": 3, "x": pytest.approx(0.12), "y": pytest.approx(0.39)}]
    assert board_from_row(np.zeros(LAYOUT.observation_size), 64, 3) == []


def test_warm_up_teaches_the_critic_without_moving_the_policy_far_from_the_expert():
    torch.manual_seed(0)
    network = PolicyValueNet(LAYOUT)
    anchor = PolicyValueNet(LAYOUT)
    anchor.load_state_dict(network.state_dict())
    with EnvPool(workers=1, games_per_worker=4, columns=8, log=Log(echo=False)) as pool:
        sampler = StartSampler(expert_rows(MIN_START_DROP + 1), 0.0, np.random.default_rng(0))
        collector = Collector(pool, network, sampler, RewardConfig(), torch.device("cpu"), seed=1)
        rollout = collector.collect(8)
    advantage, returns = advantages(rollout, RewardConfig())
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    config = PpoConfig(minibatch=16, value_warmup_rounds=5)
    stats = update(network, optimizer, anchor, rollout, advantage, returns, config, round_number=0)
    assert not stats["learnsPolicy"]
    assert stats["anchor"] < 0.05
    assert rollout.observations.shape == (8, 4, LAYOUT.observation_size)


def test_post_warmup_update_reports_and_uses_decayed_anchor_pull():
    torch.manual_seed(0)
    network = PolicyValueNet(LAYOUT)
    anchor = PolicyValueNet(LAYOUT)
    anchor.load_state_dict(network.state_dict())
    with EnvPool(workers=1, games_per_worker=2, columns=8, log=Log(echo=False)) as pool:
        sampler = StartSampler(expert_rows(MIN_START_DROP + 1), 0.0, np.random.default_rng(0))
        collector = Collector(pool, network, sampler, RewardConfig(), torch.device("cpu"), seed=1)
        rollout = collector.collect(4)
    advantage, returns = advantages(rollout, RewardConfig())
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    config = PpoConfig(
        minibatch=8,
        value_warmup_rounds=5,
        anchor_rounds=10,
        min_anchor_weight=0.15,
        warmup_anchor_weight=1.0,
    )
    stats = update(
        network, optimizer, anchor, rollout, advantage, returns, config, round_number=20
    )
    assert stats["learnsPolicy"]
    assert stats["anchorWeight"] == pytest.approx(0.15)


def test_live_view_streams_rollout_frames_and_telemetry(tmp_path):
    torch.manual_seed(0)
    network = PolicyValueNet(LAYOUT).eval()
    rollout = Rollout(
        observations=torch.zeros(10, 2, LAYOUT.observation_size),
        actions=torch.zeros(10, 2, dtype=torch.long),
        log_probs=torch.zeros(10, 2),
        values=torch.ones(10, 2),
        rewards=torch.full((10, 2), 0.01),
        dones=torch.zeros(10, 2, dtype=torch.bool),
        last_values=torch.ones(2),
    )
    view = LiveView(tmp_path, "unit-run", mirror_spectator=False)
    stats = {
        "explainedVariance": 0.75,
        "entropy": 2.0,
        "anchorWeight": 0.5,
        "anchor": 0.02,
        "value": 0.01,
    }
    view.record_round(1, 2.0, 60.0, 1_000_000.0, 120.0, stats, rollout, network, RewardConfig())
    state_file = tmp_path / "live_state.js"
    assert state_file.exists()
    content = state_file.read_text(encoding="utf-8")
    assert "LIVE Worker #1" in content
    assert '"round": 1' in content
