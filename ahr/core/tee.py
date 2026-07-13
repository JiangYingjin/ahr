"""Output tee — duplicates stdout to a log file."""
from __future__ import annotations

import sys
from pathlib import Path


class Tee:
    """Duplicates stdout writes to both terminal and a log file."""

    def __init__(self, path: Path, append: bool = False):
        self._orig = sys.stdout
        self._f = open(path, "a" if append else "w", encoding="utf-8")

    def write(self, text: str):
        self._orig.write(text)
        self._orig.flush()
        self._f.write(text)
        self._f.flush()

    def flush(self):
        self._orig.flush()
        self._f.flush()

    def close(self):
        self._f.close()


__all__ = ["Tee"]
