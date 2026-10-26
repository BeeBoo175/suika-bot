"""Tests for averaging several networks, all the time or only after the first watermelon."""

import numpy as np
import pytest
import torch

from suika_learner.ensemble_net import EnsembleNet, LateEnsembleNet, load_teacher
from suika_learner.expert_data import ObservationLayout
from suika_learner.model import WATERMELON_TYPE, PolicyValueNet, save_network

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
)


def two_boards() -> torch.Tensor:
    boards = np.zeros((2, LAYOUT.observation_size), dtype=np.float32)
    boards[:, 0:3] = [3.0, 0.1, 0.3]
    boards[1, 3:6] = [WATERMELON_TYPE, 0.2, 0.3]
    return torch.from_numpy(boards)


def networks() -> list[PolicyValueNet]:
    torch.manual_seed(0)
    return [PolicyValueNet(LAYOUT).eval() for _ in range(3)]


def test_the_late_ensemble_is_a_single_network_before_the_first_watermelon():
    members = networks()
    rows = two_boards()

    with torch.no_grad():
        late_values = LateEnsembleNet(members).forward_value(rows)
        single = members[0].forward_value(rows)
        full = EnsembleNet(members).forward_value(rows)

    assert torch.allclose(late_values[0], single[0])
    assert torch.allclose(late_values[1], full[1], atol=1e-5)
    assert not torch.allclose(single[1], full[1])


def test_the_late_ensemble_averages_the_policies_only_on_boards_with_a_watermelon():
    members = networks()
    rows = two_boards()

    with torch.no_grad():
        late_logits, late_values = LateEnsembleNet(members)(rows)
        full_logits, full_values = EnsembleNet(members)(rows)
        single_logits = torch.log_softmax(members[0](rows)[0].float(), dim=-1)

    assert torch.allclose(late_logits[0], single_logits[0], atol=1e-5)
    assert torch.allclose(late_logits[1], full_logits[1], atol=1e-5)
    assert torch.allclose(late_values[1], full_values[1], atol=1e-5)


def test_the_late_ensemble_works_under_mixed_precision():
    members = networks()
    rows = two_boards()

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        values = LateEnsembleNet(members).forward_value(rows)
        logits, policy_values = LateEnsembleNet(members)(rows)

    assert values.shape == (2,)
    assert logits.shape == (2, LAYOUT.columns)
    assert policy_values.shape == (2,)


def test_no_teacher_files_means_no_teacher():
    assert load_teacher(None, torch.device("cpu"), LAYOUT) is None


def test_a_teacher_averages_the_named_networks_and_rejects_a_different_layout(tmp_path):
    members = networks()
    files = []
    for number, member in enumerate(members[:2]):
        path = tmp_path / f"member{number}.pt"
        save_network(member, path)
        files.append(str(path))

    teacher = load_teacher(",".join(files), torch.device("cpu"), LAYOUT)

    assert teacher is not None
    assert len(teacher.networks) == 2
    other = ObservationLayout(
        observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=16
    )
    with pytest.raises(ValueError, match="different observation layout"):
        load_teacher(",".join(files), torch.device("cpu"), other)
