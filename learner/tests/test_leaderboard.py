import json

import pytest

from suika_learner.leaderboard import LeaderboardError, ids_in_answer, leaderboard_ids

SOLO_ID = "99bab144-3d65-9300-ab37-a0b360e8bae5"


def answer(data: str) -> str:
    return json.dumps([{"result": {"data": data}}])


def test_ids_are_read_from_the_data_text_once_each_in_order():
    data = (
        f'{{data:[{{score:9,lobby_code:"{SOLO_ID}",user:{{username:"a"}}}},'
        f'{{score:8,lobby_code:"RJSHKI0XO3"}},{{score:7,lobby_code:"{SOLO_ID}"}}]}}'
    )

    assert ids_in_answer(answer(data)) == [SOLO_ID, "RJSHKI0XO3"]


def test_plain_json_entries_are_read_too():
    body = json.dumps([{"result": {"data": [{"lobby_code": "RJSHKI0XO3", "score": 1}]}}])

    assert ids_in_answer(body) == ["RJSHKI0XO3"]


def test_an_unknown_format_is_reported():
    with pytest.raises(LeaderboardError, match="format"):
        ids_in_answer(answer("{data:[]}"))


def test_the_ids_of_both_boards_are_joined():
    boards = [answer(f'{{lobby_code:"{SOLO_ID}"}}'), answer('{lobby_code:"RJSHKI0XO3"}')]

    found = leaderboard_ids(lambda: json.dumps({"answers": boards}))

    assert found == [SOLO_ID, "RJSHKI0XO3"]


@pytest.mark.parametrize("output", ["", "{}", "[1]"])
def test_a_window_that_delivers_nothing_is_reported(output: str):
    with pytest.raises(LeaderboardError, match="no leaderboards"):
        leaderboard_ids(lambda: output)
