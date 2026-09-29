"""The one line format of every learner log: `2026-11-19T05:01:18Z [source] LEVEL message`.

The source names who is speaking: the run itself, or `worker-3` for what a Node worker wrote to its
error stream. Lines go to stdout and, when a file is given, are appended there too, so a cloud run
leaves a log that survives the machine.
"""

from __future__ import annotations

import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

INFO = "INFO"
WARN = "WARN"
ERROR = "ERROR"


def format_line(source: str, level: str, message: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{stamp} [{source}] {level} {message}"


class Log:
    """Writes stamped lines from any thread; one instance per run."""

    def __init__(self, path: Path | None = None, echo: bool = True):
        """`echo` False keeps lines off stdout; with no path either, the log is silent."""
        self.path = path
        self.echo = echo
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, source: str, level: str, message: str) -> None:
        line = format_line(source, level, message)
        with self._lock:
            if self.echo:
                print(line, file=sys.stdout, flush=True)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as file:
                    file.write(line + "\n")

    def info(self, source: str, message: str) -> None:
        self.write(source, INFO, message)

    def warn(self, source: str, message: str) -> None:
        self.write(source, WARN, message)

    def error(self, source: str, message: str) -> None:
        self.write(source, ERROR, message)
