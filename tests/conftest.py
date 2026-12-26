from __future__ import annotations

from pathlib import Path

import pytest

from saspro_mcp import server

FAKE = Path(__file__).parent / "fake_saspro.py"


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A root directory with one input file, and the server pointed at the fake SASpro."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "in.fits").write_text("input")
    monkeypatch.setattr(server.settings, "bin", str(FAKE))
    monkeypatch.setattr(server.settings, "roots", [root])
    return root
