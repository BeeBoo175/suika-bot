"""Reads the game ids of the current suika.world leaderboards.

The leaderboards answer only a signed-in session. A browser window with an empty temporary profile
is opened (`packages/sim/scripts/leaderboard-window.ts`), the person signs in there, and the page
asks the leaderboards itself: no password, cookie or token reaches this program.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable

from suika_learner.env_pool import REPO_ROOT, SERVER_SCRIPT, VITE_NODE

WINDOW_SCRIPT = SERVER_SCRIPT.parent / "leaderboard-window.ts"
# An entry names its game in `lobby_code`, written as a JavaScript or a JSON object key.
LOBBY_CODE = re.compile(r'lobby_code"?\s*:\s*"([A-Za-z0-9-]{4,36})"')

ReadBoards = Callable[[], str]


class LeaderboardError(RuntimeError):
    """The leaderboards could not be read."""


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
    if not found:
        raise LeaderboardError(
            "no game id in the leaderboard answer; its format may have changed "
            "(save the leaderboard page and pass it with --from instead)"
        )
    return list(dict.fromkeys(found))


def read_through_window() -> str:
    """Runs the sign-in window; its progress lines reach the terminal as they come."""
    command = ["node", str(VITE_NODE), str(WINDOW_SCRIPT)]
    result = subprocess.run(
        command, cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True, encoding="utf-8", check=False
    )
    if result.returncode != 0:
        raise LeaderboardError("the sign-in window did not deliver the leaderboards")
    return result.stdout


def leaderboard_ids(read_boards: ReadBoards = read_through_window) -> list[str]:
    """The ids of every game on the solo and the co-op leaderboard."""
    try:
        answers = json.loads(read_boards())["answers"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise LeaderboardError("the sign-in window returned no leaderboards") from error
    found = [game_id for answer in answers for game_id in ids_in_answer(answer)]
    return list(dict.fromkeys(found))
