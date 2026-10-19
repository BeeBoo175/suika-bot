"""Tests for the per-stage network comparison on expert boards."""

import numpy as np
import pytest
import torch

from suika_learner import model_metrics
from suika_learner.expert_data import ExpertData, ObservationLayout
from suika_learner.model import WATERMELON_TYPE, PolicyValueNet

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def expert_boards(watermelons: list[int]) -> ExpertData:
    rng = np.random.default_rng(0)
    boards = np.zeros((len(watermelons), LAYOUT.observation_size), dtype=np.float32)
    for row, count in enumerate(watermelons):
        for slot in range(4):
            boards[row, slot * 3 : slot * 3 + 3] = [2, rng.uniform(60, 300), rng.uniform(100, 400)]
        for slot in range(count):
            boards[row, (10 + slot) * 3] = WATERMELON_TYPE
    return ExpertData(
        observations=boards,
        columns=rng.integers(0, LAYOUT.columns, len(watermelons)),
        games=np.zeros(len(watermelons), dtype=np.int64),
        drops=np.arange(len(watermelons), dtype=np.int64),
        layout=LAYOUT,
        mirror_axis_x=180.0,
        game_names=["synthetic"],
    )


def test_stage_counts_watermelons_up_to_two():
    data = expert_boards([0, 1, 2, 3])

    stages = model_metrics.stage_of_rows(data.observations, data)

    assert stages.tolist() == [0, 1, 2, 2]


def test_policy_scores_reward_the_expert_column():
    log_probs = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]]))

    scores = model_metrics.policy_scores(log_probs, np.array([0, 0]))

    assert scores["top1"] == 0.5
    assert scores["top3"] == 1.0
    assert scores["cross_entropy"] > 0.0


def test_identical_networks_agree_and_different_ones_do_not():
    same = np.stack([np.arange(10.0), np.arange(10.0)])
    opposite = np.stack([np.arange(10.0), -np.arange(10.0)])

    assert model_metrics.mean_pairwise_correlation(same) == pytest.approx(1.0)
    assert model_metrics.mean_pairwise_correlation(opposite) == pytest.approx(-1.0)


def test_report_covers_every_stage_present_and_disagreement_is_zero_for_one_network():
    torch.manual_seed(0)
    networks = [PolicyValueNet(LAYOUT), PolicyValueNet(LAYOUT)]
    data = expert_boards([0, 0, 1, 1, 2, 2, 0, 1])

    report = model_metrics.build_report(networks, data, rows=100, device=torch.device("cpu"))
    single = model_metrics.build_report(networks[:1], data, rows=100, device=torch.device("cpu"))

    assert {"all", *model_metrics.STAGES} <= set(report)
    assert report["all"]["rows"] == 8
    assert report["all"]["value_member_std"] > 0.0
    assert single["all"]["value_member_std"] == 0.0
