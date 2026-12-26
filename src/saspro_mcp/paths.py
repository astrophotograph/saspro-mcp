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
