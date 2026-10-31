import gzip
import hashlib
import struct
from pathlib import Path

import pytest

from suika_learner.log import Log
from suika_learner.replay_download import (
    GAME_IDS,
    MANIFEST,
    Wanted,
    download,
    game_id_of,
    game_ids_in,
    newer_games,
    read_game_ids,
    read_manifest,
    split_leaderboard,
    unlisted_files,
)

SOLO_ID = "99bab144-3d65-9300-ab37-a0b360e8bae5"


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


@pytest.mark.parametrize("argument", [SOLO_ID, f"https://suika.world/game/{SOLO_ID}/replay"])
def test_a_solo_game_id_is_a_uuid(argument: str):
    assert game_id_of(argument) == SOLO_ID


def test_the_checked_in_lists_cover_the_recorded_games():
    games = read_manifest(MANIFEST, read_game_ids(GAME_IDS))

    assert len(games) == 200
    assert all(game.checksum and game.path for game in games)
    known = [game for game in games if game.game_id]
    assert len(known) == 190
    assert all(game.path.stem.split("-")[0] == game.game_id.split("-")[0] for game in known)


def test_a_solo_download_is_named_by_the_first_part_of_its_id(tmp_path: Path):
    download([Wanted(SOLO_ID)], tmp_path, Log(echo=False), fetch=lambda url: replay(1))

    assert (tmp_path / ".cache/inputs/extra/replays/99bab144.bin").is_file()


def test_a_listed_file_without_a_full_id_is_reported(tmp_path: Path):
    wanted = Wanted(None, Path(".cache/inputs/replays/a8428297.bin"), "0" * 64)

    def refuse(url: str) -> bytes:
        raise AssertionError(url)

    assert download([wanted], tmp_path, Log(echo=False), fetch=refuse) == ["a8428297"]


def test_solo_and_co_op_games_go_to_their_folders(tmp_path: Path):
    files = {"solo1234": replay(1), "COOP1234": replay(2)}

    failed = download(
        [Wanted(name) for name in files],
        tmp_path,
        Log(echo=False),
        fetch=lambda url: files[url.rsplit("/", 1)[1]],
    )

    assert failed == []
    assert (tmp_path / ".cache/inputs/extra/replays/solo1234.bin").read_bytes() == files["solo1234"]
    assert (tmp_path / ".cache/inputs/extra/replays-coop/COOP1234.bin").read_bytes() == files[
        "COOP1234"
    ]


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


def test_a_saved_leaderboard_page_yields_each_game_once():
    page = f"""
    <h1>LEADERBOARD SINGLEPLAYER</h1>
    <a href="/game/{SOLO_ID}/replay">View</a> <a href="/game/{SOLO_ID}">again</a>
    <a href="https://suika.world/game/RJSHKI0XO3/replay">co-op</a>
    8f834bab-51f5-46bb-8551-1b98c8f66523
33437 KRFETUFG66
"""

    assert game_ids_in(page) == [
        SOLO_ID,
        "RJSHKI0XO3",
        "8f834bab-51f5-46bb-8551-1b98c8f66523",
        "KRFETUFG66",
    ]


def test_a_source_without_any_game_is_rejected(tmp_path: Path):
    source = tmp_path / "page.html"
    source.write_text("<h1>Log in</h1>", encoding="utf-8")

    with pytest.raises(ValueError, match="no game id"):
        newer_games([], [source])


def test_a_game_the_dataset_already_holds_is_not_added_twice(tmp_path: Path):
    path = tmp_path / ".cache/inputs/replays/99bab144-top.bin"
    path.parent.mkdir(parents=True)
    path.write_bytes(replay(1))

    def refuse(url: str) -> bytes:
        raise AssertionError(url)

    assert download([Wanted(SOLO_ID)], tmp_path, Log(echo=False), fetch=refuse) == []


def test_files_outside_the_pinned_list_are_found(tmp_path: Path):
    folder = tmp_path / ".cache/inputs/replays"
    folder.mkdir(parents=True)
    (folder / "listed00.bin").write_bytes(b"a")
    (folder / "added000.bin").write_bytes(b"b")
    pinned = [Wanted(None, Path(".cache/inputs/replays/listed00.bin"), "0" * 64)]

    assert unlisted_files(pinned, tmp_path) == [folder / "added000.bin"]


def test_leaderboard_games_fill_pinned_files_and_the_rest_are_newer():
    known = Path(".cache/inputs/replays/aaaa0000.bin")
    unknown = Path(".cache/inputs/replays/99bab144-top.bin")
    gone = Path(".cache/inputs/replays/bbbb0000.bin")
    pinned = [
        Wanted("aaaa0000", known, "1" * 64),
        Wanted(None, unknown, "2" * 64),
        Wanted("bbbb0000", gone, "3" * 64),
    ]

    listed, newer, gained = split_leaderboard(["aaaa0000", SOLO_ID, "NEWGAME123"], pinned)

    assert listed == [Wanted("aaaa0000", known, "1" * 64), Wanted(SOLO_ID, unknown, "2" * 64)]
    assert newer == [Wanted("NEWGAME123")]
    assert gained == [SOLO_ID]
