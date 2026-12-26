"""Path checks: every image path a tool takes goes through here."""

from __future__ import annotations

from pathlib import Path


class PathRefused(ValueError):
    """A path is outside the allowed roots, or would clobber something."""


def resolve(path: str, roots: list[Path]) -> Path:
    """The absolute path, refused when roots are set and it is outside all of them.

    Symlinks are resolved first, so a link inside a root cannot point out of it.
    """
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise PathRefused(f"path must be absolute: {path}")
    p = p.resolve()
    if roots and not any(p.is_relative_to(r.expanduser().resolve()) for r in roots):
        allowed = ", ".join(str(r) for r in roots)
        raise PathRefused(f"{p} is outside the allowed directories ({allowed})")
    return p


def resolve_input(path: str, roots: list[Path]) -> Path:
    p = resolve(path, roots)
    if not p.is_file():
        raise PathRefused(f"input does not exist: {p}")
    return p


def resolve_output(path: str, roots: list[Path], source: Path, overwrite: bool) -> Path:
    """An output path: never the input itself, and an existing file only with overwrite."""
    p = resolve(path, roots)
    if p == source:
        raise PathRefused("output must not be the input file: originals are never overwritten")
    if p.exists() and not overwrite:
        raise PathRefused(f"output already exists (pass overwrite=true to replace it): {p}")
    if not p.parent.is_dir():
        raise PathRefused(f"output directory does not exist: {p.parent}")
    return p


def resolve_existing(path: str, roots: list[Path]) -> Path:
    """A file or folder that exists (frames are given as either)."""
    p = resolve(path, roots)
    if not p.exists():
        raise PathRefused(f"does not exist: {p}")
    return p


def resolve_output_dir(path: str, roots: list[Path], inputs: list[Path]) -> Path:
    """A folder to write into: made if its parent exists, and never one of the inputs."""
    p = resolve(path, roots)
    if p.exists() and not p.is_dir():
        raise PathRefused(f"output must be a folder, and this is a file: {p}")
    if any(p == i or i.is_relative_to(p) for i in inputs):
        raise PathRefused("output folder must not be, or contain, an input: keep stacks apart")
    if not p.exists() and not p.parent.is_dir():
        raise PathRefused(f"output folder's parent does not exist: {p.parent}")
    return p
