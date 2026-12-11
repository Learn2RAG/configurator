"""
safe_streams.py

Description:
Wraps sys.stdout / sys.stderr so that writing to a console that has gone away
(e.g. the SSH session that started a long-running scheduler was closed, which
makes writes to the old TTY fail with ``OSError: [Errno 5] Input/output error``)
no longer crashes the application. After the first failed write the stream
silently switches to os.devnull; log files are unaffected.
"""
import os
import sys
from typing import Any, Iterable, TextIO


class SafeStream:
    """Text stream proxy that falls back to os.devnull on OSError/ValueError."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._broken = False

    def _fallback(self) -> None:
        if not self._broken:
            self._broken = True
            self._stream = open(os.devnull, "w", encoding="utf-8")

    def write(self, s: str) -> int:
        try:
            return self._stream.write(s)
        except (OSError, ValueError):
            self._fallback()
            return len(s)

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except (OSError, ValueError):
            self._fallback()

    def isatty(self) -> bool:
        if self._broken:
            return False
        try:
            return self._stream.isatty()
        except (OSError, ValueError):
            return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def install_safe_std_streams() -> None:
    """Replace sys.stdout and sys.stderr with SafeStream proxies (idempotent)."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None and not isinstance(stream, SafeStream):
            setattr(sys, name, SafeStream(stream))
