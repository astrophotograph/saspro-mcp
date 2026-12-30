"""Path checks: every image path a tool takes goes through here."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path


class PathRefused(ValueError):
    """A path is outside the allowed roots, or would clobber something."""


@dataclass(frozen=True)
class Where:
    """Where paths may be. `roots` empty means anywhere. `base`, when set, is the
    workspace: a path that is not absolute is a name inside it."""

    roots: list[Path] = field(default_factory=list)
    base: Path | None = None


def _where(where: Where | Sequence[Path]) -> Where:
    return where if isinstance(where, Where) else Where(roots=list(where))


def _inside(p: Path, folder: Path) -> bool:
    return p.is_relative_to(folder.expanduser().resolve())


def resolve(path: str, where: Where | Sequence[Path]) -> Path:
    """The absolute path, refused when roots are set and it is outside all of them.

    Symlinks are resolved first, so a link inside a root cannot point out of it.
    """
    w = _where(where)
    p = Path(path).expanduser()
    if not p.is_absolute():
        if w.base is None:
            raise PathRefused(f"path must be absolute: {path}")
        p = w.base / p
    p = p.resolve()
    if w.roots and not any(_inside(p, r) for r in w.roots):
        allowed = ", ".join(str(r) for r in w.roots)
        raise PathRefused(f"{p} is outside the allowed directories ({allowed})")
    return p


def resolve_input(path: str, where: Where | Sequence[Path]) -> Path:
    p = resolve(path, where)
    if not p.is_file():
        raise PathRefused(f"input does not exist: {p}")
    return p


def _make_parent(p: Path, where: Where | Sequence[Path]) -> bool:
    """Inside the workspace a missing folder is made, since a remote client has no other
    way to make one. Elsewhere it is the caller's to make."""
    base = _where(where).base
    if base is None or not _inside(p, base):
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    return True


def resolve_output(path: str, where: Where | Sequence[Path], source: Path, overwrite: bool) -> Path:
    """An output path: never the input itself, and an existing file only with overwrite."""
    p = resolve(path, where)
    if p == source:
        raise PathRefused("output must not be the input file: originals are never overwritten")
    if p.exists() and not overwrite:
        raise PathRefused(f"output already exists (pass overwrite=true to replace it): {p}")
    if not p.parent.is_dir() and not _make_parent(p, where):
        raise PathRefused(f"output directory does not exist: {p.parent}")
    return p


def resolve_existing(path: str, where: Where | Sequence[Path]) -> Path:
    """A file or folder that exists (frames are given as either)."""
    p = resolve(path, where)
    if not p.exists():
        raise PathRefused(f"does not exist: {p}")
    return p


def resolve_output_dir(path: str, where: Where | Sequence[Path], inputs: list[Path]) -> Path:
    """A folder to write into: made if its parent exists, and never one of the inputs."""
    p = resolve(path, where)
    if p.exists() and not p.is_dir():
        raise PathRefused(f"output must be a folder, and this is a file: {p}")
    if any(p == i or i.is_relative_to(p) for i in inputs):
        raise PathRefused("output folder must not be, or contain, an input: keep stacks apart")
    if not p.exists() and not p.parent.is_dir() and not _make_parent(p, where):
        raise PathRefused(f"output folder's parent does not exist: {p.parent}")
    return p
