"""Downloads newer recorded games from suika.world.

The pipeline needs nothing downloaded: the repository comes with the recorded games it was built
on. This fetches other games, to train on what the site holds now.

- The current leaderboards need an account: `--bookmark` makes a page offering a bookmark which,
  clicked on your signed-in suika.world tab, saves their games' links to a file for `--from`.
- Game ids, game links and `--from` files work without an account, as a replay itself is public.

The files keep the ids of their players, so do not publish them. To train on them:
`uv run suika-expert-data --replays ../.cache/inputs/leaderboard`, then run the pipeline.
Usage: cd learner; uv run suika-replays --bookmark
"""

from __future__ import annotations

import argparse
import gzip
import re
import struct
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from suika_learner.env_pool import REPO_ROOT
from suika_learner.leaderboard_bookmark import write_bookmark_page
from suika_learner.log import Log

SOURCE = "replays"
REPLAY_URL = "https://replays.suika.world/{game_id}"
DOWNLOADS = REPO_ROOT / ".cache" / "inputs" / "leaderboard"
UUID_PATTERN = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
# A lobby code, or the UUID of a solo game.
ID_PATTERN = rf"(?:{UUID_PATTERN}|[A-Za-z0-9]{{4,32}})"
GAME_ID = re.compile(ID_PATTERN)
GAME_LINK = re.compile(rf"suika\.world/(?:game/|play/)?({ID_PATTERN})(?:/replay)?/?(?:\?.*)?$")
# Ids inside any text: links as a saved page writes them, bare solo ids, and lines holding a lobby
# code with an optional score before it. A bare word elsewhere is never taken for a code.
TEXT_ID = re.compile(
    rf"/game/(?P<linked>{ID_PATTERN})"
    rf"|(?<![0-9A-Za-z-])(?P<solo>{UUID_PATTERN})(?![0-9A-Za-z-])"
    r"|^[ \t]*(?:\d+[ \t]+)?(?P<code>[A-Z0-9]{10})[ \t\r]*$",
    re.MULTILINE,
)
USER_AGENT = "suika-replay-download"
TIMEOUT_SECONDS = 30
PAUSE_SECONDS = 0.5
MAX_REPLAY_BYTES = 1_000_000

Fetch = Callable[[str], bytes]


def game_id_of(argument: str) -> str:
    """The game id of an id or a suika.world game link."""
    if GAME_ID.fullmatch(argument):
        return argument
    link = GAME_LINK.search(argument)
    if link:
        return link.group(1)
    raise ValueError(f"not a game id or suika.world game link: {argument!r}")


def game_ids_in(text: str) -> list[str]:
    """Every game id found in `text`, once each, in order of appearance."""
    found = [match[match.lastgroup] for match in TEXT_ID.finditer(text)]
    return list(dict.fromkeys(found))


def check_replay(replay: bytes) -> None:
    """Refuses an answer that is not a replay with at least one board."""
    try:
        raw = gzip.decompress(replay)
        (boards,) = struct.unpack_from("<I", raw)
    except (OSError, EOFError, struct.error) as error:
        raise ValueError("not a replay file") from error
    if boards < 1:
        raise ValueError("the replay holds no board")


def fetch_replay(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        data = response.read(MAX_REPLAY_BYTES + 1)
    if len(data) > MAX_REPLAY_BYTES:
        raise ValueError("the file is far larger than any replay")
    return data


def save_replay(game_id: str, folder: Path, fetch: Fetch) -> bool:
    """Fetches one game into `folder`; False when it is already there."""
    output = folder / f"{game_id}.bin"
    if output.is_file():
        return False
    data = fetch(REPLAY_URL.format(game_id=game_id))
    check_replay(data)
    folder.mkdir(parents=True, exist_ok=True)
    unfinished = output.with_name(f"{output.name}.part")
    unfinished.write_bytes(data)
    unfinished.replace(output)
    return True


def download(
    game_ids: list[str],
    folder: Path,
    log: Log,
    fetch: Fetch = fetch_replay,
    pause: float = 0.0,
) -> list[str]:
    """Fetches every game, carrying on after a failure; returns the ids that failed."""
    failed = []
    saved = 0
    for game_id in game_ids:
        try:
            if save_replay(game_id, folder, fetch):
                saved += 1
                time.sleep(pause)
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            log.info(SOURCE, f"{game_id} failed: {error}")
            failed.append(game_id)
    present = len(game_ids) - saved - len(failed)
    log.info(SOURCE, f"{saved} downloaded, {present} already there, {len(failed)} failed")
    return failed


def named_games(arguments: list[str], sources: list[Path]) -> list[str]:
    """The ids named on the command line and in the `--from` files, once each."""
    ids = [game_id_of(argument) for argument in arguments]
    for source in sources:
        found = game_ids_in(source.read_text(encoding="utf-8", errors="replace"))
        if not found:
            raise ValueError(f"no game id found in {source}")
        ids.extend(found)
    return list(dict.fromkeys(ids))


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("games", nargs="*", help="game ids or links")
    parser.add_argument(
        "--bookmark",
        action="store_true",
        help="make the page offering the bookmark that saves the current leaderboards",
    )
    parser.add_argument(
        "--from",
        dest="sources",
        type=Path,
        action="append",
        default=[],
        help="a saved page or text file holding game links or ids, repeatable",
    )
    parser.add_argument("--output", type=Path, default=DOWNLOADS, help="folder for the replays")
    parsed = parser.parse_args(arguments)
    if not (parsed.games or parsed.sources or parsed.bookmark):
        parser.error(
            "name games, pass --from or use --bookmark; the recorded games the pipeline uses are "
            "already in the repository"
        )
    return parsed


def main() -> None:
    args = parse_arguments()
    log = Log()
    if args.bookmark:
        page = write_bookmark_page()
        log.info(SOURCE, f"open {page} in your browser and follow its steps")
    if not (args.games or args.sources):
        return
    try:
        game_ids = named_games(args.games, args.sources)
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}") from None
    failed = download(game_ids, args.output, log, pause=PAUSE_SECONDS)
    log.info(
        SOURCE,
        f"to train on them: suika-expert-data --replays {args.output}, then run the pipeline",
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
