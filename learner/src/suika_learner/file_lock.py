"""A lock between processes on one machine, so two runs never build the same files at once."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

if os.name == "nt":
    import msvcrt
else:
    import fcntl

POLL_SECONDS = 5.0


def _try_lock(handle: IO[bytes]) -> bool:
    try:
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle: IO[bytes]) -> None:
    if os.name == "nt":
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def file_lock(path: Path, on_wait=lambda: None, poll: float = POLL_SECONDS) -> Iterator[None]:
    """Holds `path` locked, waiting for another holder first (`on_wait` is told once).

    The system releases the lock when its process ends, so a killed run never leaves it taken.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if not _try_lock(handle):
            on_wait()
            while not _try_lock(handle):
                time.sleep(poll)
        try:
            yield
        finally:
            _unlock(handle)
