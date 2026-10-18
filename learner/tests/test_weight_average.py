"""Tests for the weight average and the learning-rate decay of a run."""

import pytest
import torch

from suika_learner.weight_average import blend_into, scheduled_learning_rate


class _Holder(torch.nn.Module):
    def __init__(self, weight: float, counter: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((3,), weight))
        self.register_buffer("counter", torch.tensor(counter))


def test_blend_moves_the_average_a_share_toward_the_online_weights():
    average = _Holder(0.0, 0)
    online = _Holder(10.0, 7)

    blend_into(average, online, decay=0.8)

    assert torch.allclose(average.weight, torch.full((3,), 2.0))
    assert average.counter.item() == 7
    assert torch.allclose(online.weight, torch.full((3,), 10.0))


def test_zero_decay_copies_the_online_weights():
    average = _Holder(1.0, 0)
    online = _Holder(5.0, 0)

    blend_into(average, online, decay=0.0)

    assert torch.allclose(average.weight, online.weight)


def test_learning_rate_decays_from_the_base_to_the_final_fraction():
    rates = [scheduled_learning_rate(1.0, 0.1, round_number, 5) for round_number in range(1, 6)]

    assert rates[0] == pytest.approx(1.0)
    assert rates[-1] == pytest.approx(0.1)
    assert rates == sorted(rates, reverse=True)


def test_a_final_fraction_of_one_keeps_the_rate_constant():
    rates = [scheduled_learning_rate(3e-5, 1.0, round_number, 60) for round_number in range(1, 61)]

    assert rates == [pytest.approx(3e-5)] * 60


def test_a_single_round_run_uses_the_base_rate():
    assert scheduled_learning_rate(2.0, 0.1, 1, 1) == 2.0
