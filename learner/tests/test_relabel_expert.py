"""Tests for relabelling recorded expert boards with search scores."""

import numpy as np
import pytest
import torch

from suika_learner.imitation import blended_targets, soft_policy_loss
from suika_learner.relabel_expert import (
    SHARD_ROWS,
    first_two_fruit,
    load_search_targets,
    seeds_by_first_two_fruit,
    shard_path,
)


def test_the_seed_table_lists_only_seeds_that_start_with_the_pair():
    table = seeds_by_first_two_fruit(2000)

    for pair, seeds in table.items():
        assert all(first_two_fruit(int(seed)) == pair for seed in seeds[:20])
    assert len(table) > 10


def test_the_python_fruit_queue_matches_the_engine():
    from suika_learner.env_pool import EnvPool
    from suika_learner.log import Log

    seeds = [3, 17, 1234, 99999]
    with EnvPool(workers=1, games_per_worker=4, columns=8, log=Log(echo=False)) as pool:
        observations = pool.reset([0, 1, 2, 3], seeds)

    tail = 64 * 3
    seen = [(int(row[tail]), int(row[tail + 1])) for row in observations]
    assert seen == [first_two_fruit(seed) for seed in seeds]


def test_blended_targets_keep_the_expert_move_where_search_has_no_scores():
    expert = torch.tensor([2, 0])
    search = torch.tensor([[0.0, 0.0, 0.2, 0.8], [0.0, 0.0, 0.0, 0.0]])

    mixed = blended_targets(expert, search, 0.5)

    assert mixed[0].tolist() == pytest.approx([0.0, 0.0, 0.5 + 0.1, 0.4])
    assert mixed[1].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert mixed.sum(dim=-1).tolist() == pytest.approx([1.0, 1.0])


def test_soft_policy_loss_is_lowest_when_the_logits_match_the_target():
    target = torch.tensor([[0.7, 0.2, 0.1]])
    matching = torch.log(target)
    other = torch.log(torch.tensor([[0.1, 0.2, 0.7]]))

    assert soft_policy_loss(matching, target).item() < soft_policy_loss(other, target).item()


def test_saved_shards_load_in_dataset_order_and_a_missing_shard_is_reported(tmp_path):
    rows = SHARD_ROWS + 5
    np.save(shard_path(tmp_path, 0), np.ones((SHARD_ROWS, 4), dtype=np.float16))

    with pytest.raises(FileNotFoundError, match="missing"):
        load_search_targets(tmp_path, rows, 4)

    np.save(shard_path(tmp_path, 1), np.full((5, 4), 2.0, dtype=np.float16))
    loaded = load_search_targets(tmp_path, rows, 4)

    assert loaded[0].tolist() == [1.0] * 4
    assert loaded[SHARD_ROWS].tolist() == [2.0] * 4
