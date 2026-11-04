from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from suika_learner.run_state import (
    CHUNK_DIR,
    STATE_FILE,
    ChunkStore,
    RunPersistence,
    StateMismatchError,
    check_settings,
    chunks_to_keep,
    clear_state,
    load_snapshot,
    training_settings,
)
from suika_learner.starts import NearDeathRing
from suika_learner.transitions import TransitionBatch, TransitionBuffer

OBS_SIZE = 6
COLUMNS = 4
CAPACITY = 10


def batch(first_value: float, count: int) -> TransitionBatch:
    values = first_value + np.arange(count, dtype=np.float32)
    return TransitionBatch(
        obs=np.tile(values[:, None], (1, OBS_SIZE)),
        next_obs=np.tile(values[:, None] + 0.5, (1, OBS_SIZE)),
        returns_n=values,
        gamma_n=np.ones(count, dtype=np.float32),
        policy_targets=np.tile(values[:, None], (1, COLUMNS)),
        has_policy_target=np.ones(count, dtype=bool),
    )


def persistence(run_dir: Path, settings: dict | None = None) -> RunPersistence:
    online = nn.Linear(3, 2)
    return RunPersistence(
        run_dir,
        settings or {"lr": "0.1"},
        online,
        nn.Linear(3, 2),
        torch.optim.AdamW(online.parameters(), lr=0.1),
        TransitionBuffer(CAPACITY, OBS_SIZE, COLUMNS),
        {"rng": np.random.default_rng(1)},
        None,
    )


def fill(run: RunPersistence, rounds: int, rows_per_round: int = 4) -> None:
    for round_number in range(1, rounds + 1):
        added = batch(round_number * 100.0, rows_per_round)
        run.buffer.add(added)
        run.record_round(round_number, added)


def test_a_chunk_round_trips_every_field(tmp_path: Path):
    store = ChunkStore(tmp_path)
    original = batch(5.0, 3)

    store.write(7, original)
    loaded = store.read(7)

    for name in ("obs", "next_obs", "returns_n", "gamma_n", "policy_targets", "has_policy_target"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(original, name))


def test_only_the_newest_chunks_that_fill_the_buffer_are_kept():
    chunk_log = [(1, 4), (2, 4), (3, 4), (4, 4)]

    assert chunks_to_keep(chunk_log, capacity=10) == [2, 3, 4]
    assert chunks_to_keep(chunk_log, capacity=100) == [1, 2, 3, 4]


def test_saving_drops_chunks_the_buffer_has_overwritten(tmp_path: Path):
    run = persistence(tmp_path)
    fill(run, rounds=6)

    run.save(6, {"best_mean": 1.0})

    stored = sorted(file.name for file in (tmp_path / CHUNK_DIR).iterdir())
    assert stored == ["round-00004.npz", "round-00005.npz", "round-00006.npz"]


def test_a_resumed_run_has_the_same_buffer_rows_counters_and_weights(tmp_path: Path):
    first = persistence(tmp_path)
    fill(first, rounds=6)
    first.save(6, {"next_seed": 99.0, "no_gain": 2.0, "best_mean": 321.5})
    expected_next_draw = np.random.default_rng()
    expected_next_draw.bit_generator.state = first.generators["rng"].bit_generator.state

    second = persistence(tmp_path)
    restored = second.restore()

    assert restored == (6, {"next_seed": 99.0, "no_gain": 2.0, "best_mean": 321.5})
    assert second.buffer.size == CAPACITY
    assert sorted(second.buffer.returns_n[: second.buffer.size].tolist()) == sorted(
        first.buffer.returns_n[: first.buffer.size].tolist()
    )
    for ours, theirs in zip(second.online.parameters(), first.online.parameters(), strict=True):
        assert torch.equal(ours, theirs)
    assert second.generators["rng"].random() == expected_next_draw.random()


def test_a_resumed_buffer_overwrites_its_oldest_row_first(tmp_path: Path):
    first = persistence(tmp_path)
    fill(first, rounds=6)
    first.save(6, {})
    second = persistence(tmp_path)
    second.restore()
    newest = batch(900.0, 2)

    first.buffer.add(newest)
    second.buffer.add(newest)

    assert sorted(second.buffer.returns_n.tolist()) == sorted(first.buffer.returns_n.tolist())


def test_a_resumed_run_keeps_its_weight_average(tmp_path: Path):
    first = persistence(tmp_path)
    first.averaged = nn.Linear(3, 2)
    first.save(1, {})
    second = persistence(tmp_path)
    second.averaged = nn.Linear(3, 2)

    second.restore()

    assert torch.equal(second.averaged.weight, first.averaged.weight)
    assert not torch.equal(second.averaged.weight, second.online.weight)


def test_a_snapshot_without_an_average_starts_it_from_the_live_weights(tmp_path: Path):
    first = persistence(tmp_path)
    first.save(1, {})
    second = persistence(tmp_path)
    second.averaged = nn.Linear(3, 2)

    second.restore()

    assert torch.equal(second.averaged.weight, first.online.weight)


def test_the_snapshot_before_the_latest_is_used_when_the_latest_is_unreadable(tmp_path: Path):
    run = persistence(tmp_path)
    fill(run, rounds=2)
    run.save(2, {"best_mean": 1.0})
    run.save(3, {"best_mean": 2.0})
    (tmp_path / STATE_FILE).write_bytes(b"half written")

    snapshot = load_snapshot(tmp_path)

    assert snapshot is not None and snapshot.round == 2


def test_a_run_without_state_has_nothing_to_restore(tmp_path: Path):
    assert persistence(tmp_path).restore() is None


def test_a_resume_with_different_training_settings_is_refused(tmp_path: Path):
    run = persistence(tmp_path, {"n_step": "30"})
    fill(run, rounds=1)
    run.save(1, {})

    with pytest.raises(StateMismatchError, match="n_step: 30 -> 120"):
        persistence(tmp_path, {"n_step": "120"}).restore()


def test_settings_that_do_not_change_training_may_differ():
    first = training_settings({"n_step": 30, "rounds": 40, "workers": 8, "save_every": 0})
    second = training_settings({"n_step": 30, "rounds": 60, "workers": 22, "save_every": 10})

    check_settings(first, second, Path("run"))


def test_the_board_ring_survives_a_resume(tmp_path: Path):
    ring = NearDeathRing(5, OBS_SIZE)
    ring.add(np.arange(12, dtype=np.float32).reshape(2, OBS_SIZE))
    restored = NearDeathRing(5, OBS_SIZE)

    restored.restore(ring.snapshot())

    assert restored.size == 2
    np.testing.assert_array_equal(
        restored.sample_row(np.random.default_rng(0)), ring.sample_row(np.random.default_rng(0))
    )


def test_clearing_the_state_leaves_no_snapshots_or_chunks(tmp_path: Path):
    run = persistence(tmp_path)
    fill(run, rounds=2)
    run.save(2, {})

    clear_state(tmp_path)

    assert list(tmp_path.iterdir()) == []


def tiny_expert_data():
    from suika_learner.expert_data import ExpertData, ObservationLayout

    layout = ObservationLayout(
        observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=8
    )
    rng = np.random.default_rng(0)
    observations = np.zeros((64, layout.observation_size), dtype=np.float32)
    observations[:, :3] = (3, 0.12, 0.39)
    return ExpertData(
        observations=observations,
        columns=rng.integers(0, 8, size=64).astype(np.int64),
        games=np.repeat(np.arange(8), 8).astype(np.int64),
        drops=np.tile(np.arange(8), 8).astype(np.int64),
        layout=layout,
        mirror_axis_x=0.1479,
        game_names=[str(index) for index in range(8)],
    )


def test_imitation_pauses_after_an_epoch_and_resumes_to_the_same_weights(tmp_path: Path):
    from suika_learner.imitation import train
    from suika_learner.log import Log
    from suika_learner.model import NetworkConfig
    from suika_learner.run_state import RunPausedError

    data = tiny_expert_data()
    config = NetworkConfig(width=16, layers=1, heads=2, hidden=32)
    common = {"config": config, "held_out_share": 0.0, "log": Log(echo=False), "seed": 3}
    uninterrupted, _ = train(data, 4, 32, 1e-3, **common)
    checkpoint = tmp_path / "model.pt.resume.pt"
    pauses = iter([False, True])

    with pytest.raises(RunPausedError):
        train(
            data,
            4,
            32,
            1e-3,
            checkpoint_path=checkpoint,
            settings={"x": "1"},
            pause_requested=lambda: next(pauses, False),
            **common,
        )
    resumed, _ = train(data, 4, 32, 1e-3, checkpoint_path=checkpoint, settings={"x": "1"}, **common)

    for ours, theirs in zip(resumed.parameters(), uninterrupted.parameters(), strict=True):
        assert torch.allclose(ours.cpu(), theirs.cpu(), atol=1e-5)


def test_a_snapshot_from_before_a_setting_existed_resumes_with_its_default():
    older = {"n_step": "30"}
    current = {"n_step": "30", "own_melon_share": "0.0"}

    check_settings(older, current, Path("run"))

    with pytest.raises(StateMismatchError, match="own_melon_share"):
        check_settings(older, {**current, "own_melon_share": "0.3"}, Path("run"))


def test_a_snapshot_from_before_keep_weights_existed_resumes_only_with_the_best_default():
    older = {"n_step": "30"}
    current = {"n_step": "30", "keep_weights": "best"}

    check_settings(older, current, Path("run"))

    with pytest.raises(StateMismatchError, match="keep_weights"):
        check_settings(older, {**current, "keep_weights": "final"}, Path("run"))


def test_a_snapshot_from_before_teacher_models_existed_resumes_only_without_a_teacher():
    older = {"n_step": "30"}
    current = {"n_step": "30", "teacher_models": "None"}

    check_settings(older, current, Path("run"))

    with pytest.raises(StateMismatchError, match="teacher_models"):
        check_settings(older, {**current, "teacher_models": "a.pt"}, Path("run"))


def test_a_checkpoint_creates_its_folder_on_a_fresh_machine(tmp_path):
    from suika_learner.run_state import read_checkpoint, write_checkpoint

    path = tmp_path / "models" / "model.pt.resume.pt"

    write_checkpoint(path, {"epoch": 1})

    assert read_checkpoint(path) == {"epoch": 1}
