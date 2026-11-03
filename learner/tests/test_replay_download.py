import gzip
import struct
from pathlib import Path

import pytest

from suika_learner.log import Log
from suika_learner.replay_download import (
    download,
    game_id_of,
    game_ids_in,
    named_games,
    parse_arguments,
)

SOLO_ID = "11111111-2222-4333-8444-555555555555"


def replay(boards: int) -> bytes:
    return gzip.compress(struct.pack("<I", boards) + b"drops")


@pytest.mark.parametrize(
    "argument",
    [
        "11111111",
        "https://suika.world/game/11111111",
        "https://suika.world/game/11111111/replay",
        "https://replays.suika.world/11111111",
    ],
)
def test_ids_and_links_name_the_same_game(argument: str):
    assert game_id_of(argument) == "11111111"


@pytest.mark.parametrize("argument", ["../etc", "https://example.com/game/11111111", ""])
def test_anything_else_is_rejected(argument: str):
    with pytest.raises(ValueError):
        game_id_of(argument)


@pytest.mark.parametrize("argument", [SOLO_ID, f"https://suika.world/game/{SOLO_ID}/replay"])
def test_a_solo_game_id_is_a_uuid(argument: str):
    assert game_id_of(argument) == SOLO_ID


def test_a_saved_leaderboard_page_yields_each_game_once():
    page = f"""
    <h1>LEADERBOARD SINGLEPLAYER</h1>
    <a href="/game/{SOLO_ID}/replay">View</a> <a href="/game/{SOLO_ID}">again</a>
    <a href="https://suika.world/game/AAAA1111BB/replay">co-op</a>
    66666666-7777-4888-9999-000000000000
33437 CCCC2222DD
"""

    assert game_ids_in(page) == [
        SOLO_ID,
        "AAAA1111BB",
        "66666666-7777-4888-9999-000000000000",
        "CCCC2222DD",
    ]


def test_a_source_without_any_game_is_rejected(tmp_path: Path):
    source = tmp_path / "page.html"
    source.write_text("<h1>Log in</h1>", encoding="utf-8")

    with pytest.raises(ValueError, match="no game id"):
        named_games([], [source])


def test_running_without_any_source_of_games_is_refused():
    with pytest.raises(SystemExit):
        parse_arguments([])


def test_games_are_saved_under_their_ids(tmp_path: Path):
    files = {SOLO_ID: replay(1), "COOP1234": replay(2)}

    failed = download(
        list(files), tmp_path, Log(echo=False), fetch=lambda url: files[url.rsplit("/", 1)[1]]
    )

    assert failed == []
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == {
        f"{game_id}.bin": data for game_id, data in files.items()
    }


def test_an_answer_that_is_no_replay_is_reported_and_not_saved(tmp_path: Path):
    failed = download(["COOP1234"], tmp_path, Log(echo=False), fetch=lambda url: b"<html>")

    assert failed == ["COOP1234"]
    assert list(tmp_path.iterdir()) == []


def test_a_game_already_there_is_not_fetched_again(tmp_path: Path):
    (tmp_path / "COOP1234.bin").write_bytes(replay(2))

    def refuse(url: str) -> bytes:
        raise AssertionError(url)

    assert download(["COOP1234"], tmp_path, Log(echo=False), fetch=refuse) == []
