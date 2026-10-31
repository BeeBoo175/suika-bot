"""Reads the game ids of the current suika.world leaderboards.

The leaderboards answer only a signed-in session, so the caller passes the session cookie of their
own browser. It is sent to suika.world alone, never followed across a redirect and never logged.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

BOARDS = ("get_singleplayer", "get_coop")
# The query the site itself sends: a batch of one call without an argument.
QUERY = urllib.parse.urlencode({"batch": "1", "input": json.dumps({"0": "-1"})})
BOARD_URL = "https://suika.world/api/trpc/leaderboards.{board}?" + QUERY
USER_AGENT = "suika-replay-download"
TIMEOUT_SECONDS = 30
MAX_ANSWER_BYTES = 5_000_000
# An entry names its game in `lobby_code`, written as a JavaScript or a JSON object key.
LOBBY_CODE = re.compile(r'lobby_code"?\s*:\s*"([A-Za-z0-9-]{4,36})"')
NOT_SIGNED_IN = "UNAUTHORIZED"
SIGN_IN_HINT = "the leaderboard needs a signed-in session: the cookie is missing or has expired"

Ask = Callable[[str, str], str]


class LeaderboardError(RuntimeError):
    """The leaderboard could not be read."""


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs) -> None:
        return None


def checked_cookie(cookie: str) -> str:
    """The cookie header value, refused when empty or unable to be a single header line."""
    value = cookie.strip()
    if not value or not value.isprintable() or not value.isascii():
        raise LeaderboardError(
            "set SUIKA_COOKIE to your session cookie, as one line of printable text"
        )
    return value


def ask_site(url: str, cookie: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Cookie": cookie})
    opener = urllib.request.build_opener(_RefuseRedirects())
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            return response.read(MAX_ANSWER_BYTES).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        if error.code == 401:
            raise LeaderboardError(SIGN_IN_HINT) from None
        raise LeaderboardError(f"the leaderboard answered with status {error.code}") from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise LeaderboardError(f"the leaderboard could not be reached: {error}") from None


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.items() for part in item for text in _strings(part)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def ids_in_answer(answer: str) -> list[str]:
    """The game ids of one leaderboard answer, once each, best entry first.

    The site wraps its data as text inside JSON, so every string of the answer is searched as well
    as the answer itself.
    """
    try:
        texts = _strings(json.loads(answer))
    except json.JSONDecodeError:
        texts = []
    found = [match for text in [answer, *texts] for match in LOBBY_CODE.findall(text)]
    if found:
        return list(dict.fromkeys(found))
    if any(NOT_SIGNED_IN in text for text in [answer, *texts]):
        raise LeaderboardError(SIGN_IN_HINT)
    raise LeaderboardError(
        "no game id in the leaderboard answer; its format may have changed "
        "(save the leaderboard page and pass it with --from instead)"
    )


def leaderboard_ids(cookie: str, ask: Ask = ask_site) -> list[str]:
    """The ids of every game on the solo and the co-op leaderboard."""
    session = checked_cookie(cookie)
    found = [
        game_id
        for board in BOARDS
        for game_id in ids_in_answer(ask(BOARD_URL.format(board=board), session))
    ]
    return list(dict.fromkeys(found))
