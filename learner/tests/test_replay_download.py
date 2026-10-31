import gzip
import hashlib
import struct
from pathlib import Path

import pytest

from suika_learner.log import Log
from suika_learner.replay_download import (
    MANIFEST,
    Wanted,
    download,
    game_id_of,
    read_manifest,
)


def replay(boards: int) -> bytes:
    return gzip.compress(struct.pack("<I", boards) + b"drops")


@pytest.mark.parametrize(
    "argument",
    [
        "99bab144",
        "https://suika.world/game/99bab144",
        "https://suika.world/game/99bab144/replay",
        "https://replays.suika.world/99bab144",
    ],
)
def test_ids_and_links_name_the_same_game(argument: str):
    assert game_id_of(argument) == "99bab144"


@pytest.mark.parametrize("argument", ["../etc", "https://example.com/game/99bab144", ""])
def test_anything_else_is_rejected(argument: str):
    with pytest.raises(ValueError):
        game_id_of(argument)


def test_the_checked_in_list_names_every_recorded_game():
    games = read_manifest(MANIFEST)

    assert len(games) == 200
    assert all(game.checksum and game.path for game in games)


def test_solo_and_co_op_games_go_to_their_folders(tmp_path: Path):
    files = {"solo1234": replay(1), "COOP1234": replay(2)}

    failed = download(
        [Wanted(name) for name in files],
        tmp_path,
        Log(echo=False),
        fetch=lambda url: files[url.rsplit("/", 1)[1]],
    )

    assert failed == []
    assert (tmp_path / ".cache/inputs/replays/solo1234.bin").read_bytes() == files["solo1234"]
    assert (tmp_path / ".cache/inputs/replays-coop/COOP1234.bin").read_bytes() == files["COOP1234"]


def test_a_wrong_file_is_reported_and_not_saved(tmp_path: Path):
    wanted = Wanted("99bab144", Path(".cache/inputs/replays/99bab144.bin"), "0" * 64)

    failed = download([wanted], tmp_path, Log(echo=False), fetch=lambda url: replay(1))

    assert failed == ["99bab144"]
    assert not (tmp_path / wanted.path).exists()


def test_an_intact_copy_is_not_fetched_again(tmp_path: Path):
    data = replay(1)
    path = Path(".cache/inputs/replays/99bab144.bin")
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_bytes(data)

    def refuse(url: str) -> bytes:
        raise AssertionError(url)

    wanted = Wanted("99bab144", path, hashlib.sha256(data).hexdigest())
    assert download([wanted], tmp_path, Log(echo=False), fetch=refuse) == []
