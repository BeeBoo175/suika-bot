from datetime import UTC, datetime

import numpy as np
import pytest

from suika_learner.env_pool import EnvPool, EnvWorkerError
from suika_learner.log import Log, format_line
from suika_learner.throughput import measure, summary

COLUMNS = 8


@pytest.fixture(scope="module")
def pool():
    with EnvPool(workers=2, games_per_worker=2, columns=COLUMNS, log=Log()) as running:
        yield running


def test_log_lines_carry_time_source_and_level():
    now = datetime(2026, 11, 19, 5, 1, 18, tzinfo=UTC)
    assert (
        format_line("worker-3", "WARN", "slow", now) == "2026-11-19T05:01:18Z [worker-3] WARN slow"
    )


def test_workers_announce_the_observation_layout(pool):
    assert pool.size == 4
    assert pool.layout.columns == COLUMNS
    expected = pool.layout.max_fruits * pool.layout.fruit_fields + 2 + pool.layout.bag_types
    assert pool.layout.observation_size == expected


def test_reset_and_step_cover_games_on_every_worker(pool):
    observations = pool.reset([0, 1, 2, 3], [5, 6, 7, 8])
    assert observations.shape == (4, pool.layout.observation_size)
    batch = pool.step(np.zeros(4, dtype=np.int64))
    assert batch.observations.shape == (4, pool.layout.observation_size)
    assert batch.drops.tolist() == [1, 1, 1, 1]


def test_same_seed_and_columns_play_the_same_game(pool):
    pool.reset([0, 3], [42, 42])
    for column in [1, 5, 2, 7, 0]:
        batch = pool.step(np.full(4, column))
    np.testing.assert_array_equal(batch.observations[0], batch.observations[3])


def test_a_bad_column_reaches_no_worker(pool):
    pool.reset([0, 1, 2, 3], [1, 2, 3, 4])
    with pytest.raises(ValueError, match="columns"):
        pool.step(np.array([COLUMNS, 0, 0, 0]))
    assert pool.step(np.zeros(4, dtype=np.int64)).drops.tolist() == [1, 1, 1, 1]


def test_a_worker_rejection_names_the_worker_and_leaves_the_pipes_in_step():
    with EnvPool(workers=2, games_per_worker=2, columns=COLUMNS, log=Log(), backend="node") as node:
        starts = [{"replay": "missing-replay.bin", "drop": 10}, None]
        with pytest.raises(EnvWorkerError, match="worker-0.*missing-replay"):
            node.reset([0, 2], [1, 2], starts)
        node.reset([0, 1, 2, 3], [1, 2, 3, 4])
        assert node.step(np.zeros(4, dtype=np.int64)).drops.tolist() == [1, 1, 1, 1]


def test_rust_pool_matches_node_pool_on_reset_step_probe_and_probe2():
    with (
        EnvPool(workers=2, games_per_worker=2, columns=COLUMNS, log=Log(), backend="rust") as rust,
        EnvPool(workers=2, games_per_worker=2, columns=COLUMNS, log=Log(), backend="node") as node,
    ):
        assert rust.backend == "rust"
        assert node.backend == "node"
        r_obs = rust.reset([0, 1, 2, 3], [101, 202, 303, 404])
        n_obs = node.reset([0, 1, 2, 3], [101, 202, 303, 404])
        np.testing.assert_allclose(r_obs, n_obs, atol=1e-6)

        for col in [1, 5, 3, 6, 2, 4]:
            cols = np.full(4, col, dtype=np.int64)
            rb = rust.step(cols)
            nb = node.step(cols)
            np.testing.assert_allclose(rb.observations, nb.observations, atol=1e-5)
            np.testing.assert_array_equal(rb.score_gain, nb.score_gain)
            np.testing.assert_array_equal(rb.died, nb.died)
            np.testing.assert_array_equal(rb.drops, nb.drops)

        cands = np.array([[0, 3, 7], [1, 4, 6], [2, 5, 7], [0, 2, 4]], dtype=np.int64)
        rp = rust.probe(cands)
        np_ = node.probe(cands)
        np.testing.assert_allclose(rp.observations, np_.observations, atol=1e-5)
        np.testing.assert_array_equal(rp.score_gain, np_.score_gain)
        np.testing.assert_array_equal(rp.died, np_.died)

        col1 = np.array([[0, 3], [1, 4], [2, 5], [0, 2]], dtype=np.int64)
        col2 = np.array(
            [
                [[1, 6], [2, 7]],
                [[0, 5], [3, 6]],
                [[1, 4], [0, 7]],
                [[3, 5], [1, 6]],
            ],
            dtype=np.int64,
        )
        rp2 = rust.probe2(col1, col2)
        np2 = node.probe2(col1, col2)
        np.testing.assert_allclose(rp2.observations, np2.observations, atol=1e-5)
        np.testing.assert_array_equal(rp2.score_gain, np2.score_gain)
        np.testing.assert_array_equal(rp2.died, np2.died)


def test_throughput_check_restarts_finished_games_and_reports_a_rate(pool):
    result = measure(pool, seconds=3, log=Log())
    assert result.drops > 0
    assert result.drops_per_hour > 0
    assert "drops/h" in summary(result)


def test_a_start_board_lost_on_settling_is_replaced_so_every_game_can_step(pool):
    lost = {"board": [{"type": 11, "x": 0.15, "y": 0.0}]}
    before = pool.replaced_starts
    pool.reset([0, 1, 2, 3], [1, 2, 3, 4], [lost, None, lost, None], replace_start=lambda: lost)
    assert pool.replaced_starts > before
    assert pool.step(np.zeros(4, dtype=np.int64)).drops.tolist() == [1, 1, 1, 1]
