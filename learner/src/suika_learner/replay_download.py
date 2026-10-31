"""Downloads recorded suika.world games, the input of the pipeline's expert data stage.

The games belong to their players and are not part of the repository.

- `--leaderboard` reads the games on the current leaderboards and fetches all of them. It needs
  your own signed-in session: put the browser's cookie header for suika.world in the environment
  variable `SUIKA_COOKIE`. Games of the pinned set go to their pinned files (this also finds ids
  the id list lacks); the others are newer games, below.
- With no arguments the pinned set is fetched: the files named in `learner/expert-replays.sha256`,
  checked against it, using the full game ids in `learner/expert-replay-ids.txt` (a solo file
  carries only the first part of its id). A replay is fetched by id, so the set stays the same
  however the leaderboard changes.
- Newer games are given as ids, game links, or `--from` files such as a saved leaderboard page
  (the page needs an account, a replay itself is public). They go to `.cache/inputs/extra`, away
  from the pinned set, because the pipeline trains on every file in its replay folders;
  `--add-to-dataset` puts them there on purpose.

Usage: cd learner; uv run suika-replays [--leaderboard] [game id or link ...] [--from <file>]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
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
from suika_learner.leaderboard import LeaderboardError, leaderboard_ids
from suika_learner.log import Log

SOURCE = "replays"
REPLAY_URL = "https://replays.suika.world/{game_id}"
MANIFEST = REPO_ROOT / "learner" / "expert-replays.sha256"
GAME_IDS = REPO_ROOT / "learner" / "expert-replay-ids.txt"
EXTRA_DIRECTORIES = (
    Path(".cache/inputs/extra/replays"),
    Path(".cache/inputs/extra/replays-coop"),
)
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
# A file is named by the part of its id before the first hyphen, sometimes followed by a local
# note, as in `<id>-top.bin`.
NAME_SEPARATOR = "-"
USER_AGENT = "suika-replay-download"
TIMEOUT_SECONDS = 30
PAUSE_SECONDS = 0.5
MAX_REPLAY_BYTES = 1_000_000
COOKIE_VARIABLE = "SUIKA_COOKIE"

Fetch = Callable[[str], bytes]
# The folders for solo and for co-op games.
Folders = tuple[Path, Path]


@dataclass(frozen=True)
class Wanted:
    # None for a listed file whose full game id is not recorded.
    game_id: str | None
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


def game_ids_in(text: str) -> list[str]:
    """Every game id found in `text`, once each, in order of appearance."""
    found = [match[match.lastgroup] for match in TEXT_ID.finditer(text)]
    return list(dict.fromkeys(found))


def file_stem(game_id: str) -> str:
    return game_id.split(NAME_SEPARATOR)[0]


def read_game_ids(path: Path) -> dict[str, str]:
    """The listed full game ids by the name their file carries."""
    ids = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            game_id = game_id_of(line.strip())
            ids[file_stem(game_id)] = game_id
    return ids


def read_manifest(path: Path, ids: dict[str, str]) -> list[Wanted]:
    """The files of a `sha256sum` list whose paths lie in the replay folders."""
    wanted = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        checksum, _, name = line.partition("  ")
        relative = PurePosixPath(name.strip())
        if Path(relative.parent) not in REPLAY_DIRECTORIES or relative.suffix != ".bin":
            raise ValueError(f"unexpected path in {path.name}: {name!r}")
        wanted.append(Wanted(ids.get(file_stem(relative.stem)), Path(relative), checksum))
    return wanted


def unlisted_files(games: list[Wanted], root: Path) -> list[Path]:
    """Files in the dataset's folders that the pinned list does not name."""
    listed = {root / game.path for game in games if game.path is not None}
    found = [path for folder in REPLAY_DIRECTORIES for path in (root / folder).glob("*.bin")]
    return sorted(set(found) - listed)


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


def save_replay(wanted: Wanted, root: Path, fetch: Fetch, folders: Folders) -> bool:
    """Fetches one game; False when it is already there.

    A listed game goes to its listed path. A newer one goes to the folder of `folders` that fits
    its boards, unless the dataset or that destination already holds a file of its name.
    """
    if wanted.path is not None and _matches(root / wanted.path, wanted.checksum):
        return False
    if wanted.path is None and _is_present(wanted.game_id, root, folders):
        return False
    if wanted.game_id is None:
        raise ValueError(f"no full game id is listed for {wanted.path}")
    data = fetch(REPLAY_URL.format(game_id=wanted.game_id))
    boards = board_count(data)
    if wanted.checksum is not None and hashlib.sha256(data).hexdigest() != wanted.checksum:
        raise ValueError("the downloaded file does not match the listed checksum")
    folder = folders[0] if boards == 1 else folders[1]
    output = root / (wanted.path or folder / f"{file_stem(wanted.game_id)}.bin")
    output.parent.mkdir(parents=True, exist_ok=True)
    unfinished = output.with_name(f"{output.name}.part")
    unfinished.write_bytes(data)
    unfinished.replace(output)
    return True


def _matches(path: Path, checksum: str | None) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum


def _is_present(game_id: str, root: Path, folders: Folders) -> bool:
    stem = file_stem(game_id)
    return any(
        file_stem(path.stem) == stem
        for folder in {*REPLAY_DIRECTORIES, *folders}
        for path in (root / folder).glob(f"{stem}*.bin")
    )


def download(
    games: list[Wanted],
    root: Path,
    log: Log,
    fetch: Fetch = fetch_replay,
    pause: float = 0.0,
    folders: Folders = EXTRA_DIRECTORIES,
) -> list[str]:
    """Fetches every game, carrying on after a failure; returns the ids that failed."""
    failed = []
    saved = 0
    for wanted in games:
        try:
            if save_replay(wanted, root, fetch, folders):
                saved += 1
                time.sleep(pause)
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            label = wanted.game_id or wanted.path.stem
            log.info(SOURCE, f"{label} failed: {error}")
            failed.append(label)
    present = len(games) - saved - len(failed)
    log.info(SOURCE, f"{saved} downloaded, {present} already there, {len(failed)} failed")
    return failed


def newer_games(arguments: list[str], sources: list[Path]) -> list[Wanted]:
    """The games named on the command line and in the `--from` files, once each."""
    ids = [game_id_of(argument) for argument in arguments]
    for source in sources:
        found = game_ids_in(source.read_text(encoding="utf-8", errors="replace"))
        if not found:
            raise ValueError(f"no game id found in {source}")
        ids.extend(found)
    return [Wanted(game_id) for game_id in dict.fromkeys(ids)]


def split_leaderboard(
    found: list[str], pinned: list[Wanted]
) -> tuple[list[Wanted], list[Wanted], list[str]]:
    """The leaderboard's games as pinned files and newer games, and the ids the pinned list gained.

    A pinned file whose id was not recorded is matched to a leaderboard game by its name.
    """
    by_stem = {file_stem(game_id): game_id for game_id in found}
    listed, gained, taken = [], [], set()
    for game in pinned:
        stem = file_stem(game.path.stem)
        if stem not in by_stem:
            continue
        taken.add(stem)
        if game.game_id is None:
            gained.append(by_stem[stem])
        listed.append(Wanted(game.game_id or by_stem[stem], game.path, game.checksum))
    newer = [Wanted(game_id) for stem, game_id in by_stem.items() if stem not in taken]
    return listed, newer, gained


def fetch_leaderboard(args: argparse.Namespace, log: Log, folders: Folders) -> list[str]:
    """Downloads every game of the current leaderboards; returns the ids that failed."""
    found = leaderboard_ids(os.environ.get(COOKIE_VARIABLE, ""))
    pinned = read_manifest(args.manifest, read_game_ids(args.ids))
    listed, newer, gained = split_leaderboard(found, pinned)
    log.info(
        SOURCE,
        f"{len(found)} games on the leaderboards: {len(listed)} in the pinned set, "
        f"{len(newer)} newer",
    )
    for game_id in gained:
        log.info(SOURCE, f"id missing from {args.ids.name}, add this line: {game_id}")
    failed = download(listed, REPO_ROOT, log, pause=PAUSE_SECONDS)
    return failed + download(newer, REPO_ROOT, log, pause=PAUSE_SECONDS, folders=folders)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("games", nargs="*", help="game ids or links of newer games")
    parser.add_argument(
        "--from",
        dest="sources",
        type=Path,
        action="append",
        default=[],
        help="a saved page or text file holding game links or ids, repeatable",
    )
    parser.add_argument(
        "--leaderboard",
        action="store_true",
        help=f"fetch the games on the current leaderboards, signed in by ${COOKIE_VARIABLE}",
    )
    parser.add_argument(
        "--add-to-dataset",
        action="store_true",
        help="save newer games where the pipeline reads them, which changes the training data",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--ids", type=Path, default=GAME_IDS, help="full ids of listed files")
    args = parser.parse_args()
    log = Log()
    newer = bool(args.games or args.sources)
    if args.add_to_dataset and not (newer or args.leaderboard):
        parser.error("--add-to-dataset needs --leaderboard, ids, links or --from")
    if args.leaderboard and newer:
        parser.error("--leaderboard takes no ids, links or --from")
    folders = REPLAY_DIRECTORIES if args.add_to_dataset else EXTRA_DIRECTORIES
    if args.leaderboard:
        try:
            failed = fetch_leaderboard(args, log, folders)
        except (OSError, ValueError, LeaderboardError) as error:
            parser.error(str(error))
        raise SystemExit(1 if failed else 0)
    try:
        if newer:
            games = newer_games(args.games, args.sources)
        else:
            games = read_manifest(args.manifest, read_game_ids(args.ids))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    failed = download(games, REPO_ROOT, log, pause=PAUSE_SECONDS, folders=folders)
    if not newer:
        extra = unlisted_files(games, REPO_ROOT)
        if extra:
            log.info(
                SOURCE,
                f"{len(extra)} files in the replay folders are not in the pinned list, so the "
                f"dataset differs from it: {', '.join(path.name for path in extra[:10])}",
            )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
