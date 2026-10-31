import json

import pytest

from suika_learner.leaderboard import (
    LeaderboardError,
    checked_cookie,
    ids_in_answer,
    leaderboard_ids,
)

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


def test_a_signed_out_answer_says_so():
    signed_out = json.dumps(
        [{"error": '{message:"Not Logged In",code:-32001,data:{code:"UNAUTHORIZED"}}'}]
    )

    with pytest.raises(LeaderboardError, match="signed-in"):
        ids_in_answer(signed_out)


def test_an_unknown_format_is_reported():
    with pytest.raises(LeaderboardError, match="format"):
        ids_in_answer(answer("{data:[]}"))


def test_both_boards_are_asked_with_the_session_cookie():
    asked = []

    def ask(url: str, cookie: str) -> str:
        asked.append((url.split("leaderboards.")[1].split("?")[0], cookie))
        game = "RJSHKI0XO3" if "coop" in url else SOLO_ID
        return answer(f'{{lobby_code:"{game}"}}')

    assert leaderboard_ids("  session=abc \n", ask) == [SOLO_ID, "RJSHKI0XO3"]
    assert asked == [("get_singleplayer", "session=abc"), ("get_coop", "session=abc")]


@pytest.mark.parametrize("cookie", ["", "a=1\r\nHost: elsewhere", "a=é"])
def test_a_cookie_that_cannot_be_one_header_is_refused(cookie: str):
    with pytest.raises(LeaderboardError, match="cookie"):
        checked_cookie(cookie)
