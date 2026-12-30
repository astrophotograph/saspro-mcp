"""The workspace: the one directory remote clients put files in and take them from.

A client names a file by its path inside the workspace ("m33/in.fit"). Names never start
with a slash, never climb out with "..", and never begin a part with a dot: dot names are
the server's own (a job's intermediates, an upload in flight).
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path, PurePosixPath

from pydantic import BaseModel

from .paths import PathRefused

SWEEP_EVERY_SECONDS = 3600.0


class FileInfo(BaseModel):
    name: str
    bytes: int
    modified: float


class Workspace:
    def __init__(self, root: Path, max_age_hours: float) -> None:
        self.root = root.expanduser().resolve()
        self.max_age_seconds = max_age_hours * 3600.0

    def path(self, name: str) -> Path:
        """The file a client's name stands for, refused when the name is not a plain
        relative one or lands outside the workspace (through a link, say)."""
        if not name or "\\" in name or "\x00" in name:
            raise PathRefused(f"not a workspace file name: {name!r}")
        pure = PurePosixPath(name)
        if pure.is_absolute() or any(p in ("", ".", "..") or p.startswith(".") for p in pure.parts):
            raise PathRefused(
                f"not a workspace file name: {name!r} (a relative path, no '..', "
                "no part starting with a dot)"
            )
        p = (self.root / Path(*pure.parts)).resolve()
        if not p.is_relative_to(self.root) or p == self.root:
            raise PathRefused(f"outside the workspace: {name!r}")
        return p

    def name(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def files(self) -> list[FileInfo]:
        """Every client-visible file, by name."""
        found: list[FileInfo] = []
        for p in sorted(self.root.rglob("*")):
            rel = p.relative_to(self.root)
            if any(part.startswith(".") for part in rel.parts) or not p.is_file():
                continue
            st = p.stat()
            found.append(FileInfo(name=rel.as_posix(), bytes=st.st_size, modified=st.st_mtime))
        return found

    def sweep(self, now: float | None = None) -> int:
        """Remove files not touched for max_age (dot files too: they are leftovers by
        then), and the folders that leaves empty. Returns how many files went."""
        cutoff = (time.time() if now is None else now) - self.max_age_seconds
        removed = 0
        for p in sorted(self.root.rglob("*"), reverse=True):  # children before parents
            with contextlib.suppress(OSError):
                if p.is_symlink() or p.is_file():
                    if p.lstat().st_mtime < cutoff:
                        p.unlink()
                        removed += 1
                elif p.is_dir() and not any(p.iterdir()) and p.stat().st_mtime < cutoff:
                    p.rmdir()
        return removed


class Sweeper:
    """Runs the sweep when a request comes in and the last one is an hour old: no timer
    of its own, so nothing to start or stop."""

    def __init__(self) -> None:
        self._last = 0.0

    def due(self, workspace: Workspace) -> int:
        now = time.monotonic()
        if self._last and now - self._last < SWEEP_EVERY_SECONDS:
            return 0
        self._last = now
        return workspace.sweep()
