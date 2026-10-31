"""Downloads recorded suika.world games, the input of the pipeline's expert data stage.

The games belong to their players and are not part of the repository. By default the games named
in `learner/expert-replays.sha256` are fetched and checked against it; game ids or game links
given on the command line are fetched instead. Links come from the site's leaderboard and history
pages, which need an account, while a replay itself is public.
Usage: cd learner; uv run suika-replays [game id or link ...]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import re
import struct
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from suika_learner.env_pool import REPO_ROOT
from suika_learner.expert_data import REPLAY_DIRECTORIES
from suika_learner.log import Log

SOURCE = "replays"
REPLAY_URL = "https://replays.suika.world/{game_id}"
MANIFEST = REPO_ROOT / "learner" / "expert-replays.sha256"
SOLO_DIRECTORY, COOP_DIRECTORY = REPLAY_DIRECTORIES
GAME_ID = re.compile(r"[A-Za-z0-9]{4,32}")
GAME_LINK = re.compile(r"suika\.world/(?:game/|play/)?([A-Za-z0-9]{4,32})(?:/replay)?/?(?:\?.*)?$")
# A file name may carry a local note after the id, as in `<id>-top.bin`.
NAME_SUFFIX = "-"
USER_AGENT = "suika-replay-download"
TIMEOUT_SECONDS = 30
PAUSE_SECONDS = 0.5
MAX_REPLAY_BYTES = 1_000_000

Fetch = Callable[[str], bytes]


@dataclass(frozen=True)
class Wanted:
    game_id: str
    # Where the manifest keeps the file and what it must contain; None for a game it does not list.
    path: Path | None = None
    checksum: str | None = None


def game_id_of(argument: str) -> str:
    """The game id of an id or a suika.world game link."""
    if GAME_ID.fullmatch(argument):
        return argument
    link = GAME_LINK.search(argument)
    if link:
        return link.group(1)
    raise ValueError(f"not a game id or suika.world game link: {argument!r}")


def read_manifest(path: Path) -> list[Wanted]:
    """The games of a `sha256sum` list whose paths lie in the replay folders."""
    wanted = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        checksum, _, name = line.partition("  ")
        relative = PurePosixPath(name.strip())
        if Path(relative.parent) not in REPLAY_DIRECTORIES or relative.suffix != ".bin":
            raise ValueError(f"unexpected path in {path.name}: {name!r}")
        game_id = game_id_of(relative.stem.split(NAME_SUFFIX)[0])
        wanted.append(Wanted(game_id, Path(relative), checksum))
    return wanted


def board_count(replay: bytes) -> int:
    """How many boards a replay holds: one for a solo game, more for a co-op game."""
    try:
        raw = gzip.decompress(replay)
        (count,) = struct.unpack_from("<I", raw)
    except (OSError, EOFError, struct.error) as error:
        raise ValueError("not a replay file") from error
    if count < 1:
        raise ValueError("the replay holds no board")
    return count


def fetch_replay(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        data = response.read(MAX_REPLAY_BYTES + 1)
    if len(data) > MAX_REPLAY_BYTES:
        raise ValueError("the file is far larger than any replay")
    return data


def save_replay(wanted: Wanted, root: Path, fetch: Fetch) -> bool:
    """Fetches one game into its replay folder; False when an intact copy is already there."""
    if wanted.path is not None and _matches(root / wanted.path, wanted.checksum):
        return False
    data = fetch(REPLAY_URL.format(game_id=wanted.game_id))
    boards = board_count(data)
    if wanted.checksum is not None and hashlib.sha256(data).hexdigest() != wanted.checksum:
        raise ValueError("the downloaded file does not match the listed checksum")
    folder = SOLO_DIRECTORY if boards == 1 else COOP_DIRECTORY
    output = root / (wanted.path or folder / f"{wanted.game_id}.bin")
    output.parent.mkdir(parents=True, exist_ok=True)
    unfinished = output.with_name(f"{output.name}.part")
    unfinished.write_bytes(data)
    unfinished.replace(output)
    return True


def _matches(path: Path, checksum: str | None) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum


def download(
    games: list[Wanted], root: Path, log: Log, fetch: Fetch = fetch_replay, pause: float = 0.0
) -> list[str]:
    """Fetches every game, carrying on after a failure; returns the ids that failed."""
    failed = []
    saved = 0
    for wanted in games:
        try:
            if save_replay(wanted, root, fetch):
                saved += 1
                time.sleep(pause)
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            log.info(SOURCE, f"{wanted.game_id} failed: {error}")
            failed.append(wanted.game_id)
    present = len(games) - saved - len(failed)
    log.info(SOURCE, f"{saved} downloaded, {present} already there, {len(failed)} failed")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("games", nargs="*", help="game ids or links (default: the checksum list)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    try:
        if args.games:
            games = [Wanted(game_id_of(argument)) for argument in args.games]
        else:
            games = read_manifest(args.manifest)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if download(games, REPO_ROOT, Log(), pause=PAUSE_SECONDS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
