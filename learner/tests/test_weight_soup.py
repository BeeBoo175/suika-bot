"""Tests for averaging the weights of networks that share a starting point."""

import pytest
import torch

from suika_learner.expert_data import ObservationLayout
from suika_learner.model import NetworkConfig, PolicyValueNet, load_network, save_network
from suika_learner.weight_soup import average_checkpoints

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def saved_network(tmp_path, name: str, seed: int, melon_head: bool = False):
    torch.manual_seed(seed)
    path = tmp_path / f"{name}.pt"
    save_network(PolicyValueNet(LAYOUT, NetworkConfig(melon_head=melon_head)), path)
    return path


def test_equal_shares_give_the_arithmetic_mean_of_every_float_tensor(tmp_path):
    first = saved_network(tmp_path, "a", 0)
    second = saved_network(tmp_path, "b", 1)

    soup = average_checkpoints([first, second])

    saved = [torch.load(path, weights_only=True)["state"] for path in (first, second)]
    for name, tensor in soup["state"].items():
        if tensor.is_floating_point():
            assert torch.allclose(tensor, (saved[0][name] + saved[1][name]) / 2, atol=1e-6)
        else:
            assert torch.equal(tensor, saved[0][name])


def test_unequal_shares_lean_toward_the_heavier_network(tmp_path):
    first = saved_network(tmp_path, "a", 0)
    second = saved_network(tmp_path, "b", 1)

    soup = average_checkpoints([first, second], weights=[3.0, 1.0])

    saved = [torch.load(path, weights_only=True)["state"] for path in (first, second)]
    name = next(key for key, value in saved[0].items() if value.is_floating_point())
    assert torch.allclose(
        soup["state"][name], 0.75 * saved[0][name] + 0.25 * saved[1][name], atol=1e-6
    )
    assert soup["extra"]["shares"] == pytest.approx([0.75, 0.25])


def test_the_soup_loads_as_a_playable_network(tmp_path):
    soup = average_checkpoints([saved_network(tmp_path, "a", 0), saved_network(tmp_path, "b", 1)])
    path = tmp_path / "soup.pt"
    torch.save(soup, path)

    network = load_network(path, torch.device("cpu"))

    logits, value = network(torch.zeros((1, LAYOUT.observation_size)))
    assert logits.shape == (1, LAYOUT.columns)
    assert torch.isfinite(value).all()


def test_networks_with_different_configs_are_refused(tmp_path):
    first = saved_network(tmp_path, "a", 0)
    other = saved_network(tmp_path, "b", 1, melon_head=True)

    with pytest.raises(ValueError, match="different layout or config"):
        average_checkpoints([first, other])


def test_one_network_or_bad_shares_are_refused(tmp_path):
    first = saved_network(tmp_path, "a", 0)
    second = saved_network(tmp_path, "b", 1)

    with pytest.raises(ValueError, match="at least 2"):
        average_checkpoints([first])
    with pytest.raises(ValueError, match="one positive share"):
        average_checkpoints([first, second], weights=[1.0])
    with pytest.raises(ValueError, match="one positive share"):
        average_checkpoints([first, second], weights=[1.0, 0.0])


def test_a_file_written_before_newer_config_keys_existed_still_joins_the_soup(tmp_path):
    first = saved_network(tmp_path, "a", 0)
    second = saved_network(tmp_path, "b", 1)
    saved = torch.load(second, weights_only=True)
    del saved["config"]["melon_head"]
    torch.save(saved, second)

    soup = average_checkpoints([first, second])

    assert soup["config"] == torch.load(first, weights_only=True)["config"]
