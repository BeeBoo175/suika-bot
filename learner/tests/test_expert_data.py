import gzip
import struct
from pathlib import Path

import pytest

from suika_learner.expert_data import BUNDLED_REPLAYS, replace_directory, replay_files


def test_the_repository_brings_the_recorded_games_without_player_ids():
    files = replay_files(BUNDLED_REPLAYS)

    assert len(files) == 200
    for path in files:
        raw = gzip.decompress(path.read_bytes())
        boards, first_id_length = struct.unpack_from("<II", raw)
        assert boards in (1, 2)
        assert raw[8 : 8 + first_id_length] == b"1"


def test_replays_are_found_in_subfolders_in_a_fixed_order(tmp_path: Path):
    for name in ("b/1.bin", "a/2.bin", "a/1.bin", "a/note.txt"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"x")

    found = [path.relative_to(tmp_path).as_posix() for path in replay_files(tmp_path)]

    assert found == ["a/1.bin", "a/2.bin", "b/1.bin"]


def test_a_folder_without_replays_is_refused(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        replay_files(tmp_path)


def test_a_rebuilt_dataset_keeps_no_old_shard(tmp_path: Path):
    old, new = tmp_path / "dataset", tmp_path / "dataset.part"
    (old / "shard-1").mkdir(parents=True)
    (new / "shard-0").mkdir(parents=True)

    replace_directory(new, old)

    assert [entry.name for entry in old.iterdir()] == ["shard-0"]
    assert not new.exists()


def test_a_folder_that_is_not_a_dataset_is_never_removed(tmp_path: Path):
    target, new = tmp_path / "notes", tmp_path / "notes.part"
    target.mkdir()
    new.mkdir()
    (target / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="more than dataset shards"):
        replace_directory(new, target)

    assert (target / "keep.txt").exists()
