from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from saspro_mcp import imaging, paths, recipes, server
from saspro_mcp.config import Settings
from saspro_mcp.models import Step
from saspro_mcp.runner import parse_tool_list

pytestmark = pytest.mark.asyncio


async def test_list_tools_parses_wrapped_summaries_and_aliases(work: Path) -> None:
    tools = await server.list_tools()
    assert [t.id for t in tools] == ["abe", "clahe", "stat_stretch"]
    assert tools[0].summary.endswith("smooth background gradient.")
    assert tools[0].aliases == ["automatic_background_extraction", "background_extraction"]
    assert tools[1].aliases == []


async def test_pipeline_runs_and_reports(work: Path) -> None:
    out = work / "out.tif"
    steps = [Step(command_id="abe", preset={"degree": 2}), Step(command_id="stat_stretch")]
    r = await server.run_pipeline(str(work / "in.fits"), str(out), steps)
    assert r.ok and r.output == str(out) and r.shape == [10, 20, 3] and r.seconds == 0.5
    assert out.read_text() == "result"


async def test_failed_step_reports_saspro_error_and_writes_nothing(work: Path) -> None:
    out = work / "out.tif"
    r = await server.run_pipeline(str(work / "in.fits"), str(out), [Step(command_id="explode")])
    assert not r.ok and r.error == "Explode: it exploded" and "FAILED" in (r.log_tail or "")
    assert not out.exists()


async def test_output_may_not_be_the_input(work: Path) -> None:
    src = work / "in.fits"
    r = await server.run_tool("abe", str(src), str(src), overwrite=True)
    assert not r.ok and "must not be the input" in (r.error or "")
    assert src.read_text() == "input"


async def test_existing_output_needs_overwrite(work: Path) -> None:
    out = work / "out.tif"
    out.write_text("old")
    r = await server.run_tool("abe", str(work / "in.fits"), str(out))
    assert not r.ok and "already exists" in (r.error or "") and out.read_text() == "old"
    r = await server.run_tool("abe", str(work / "in.fits"), str(out), overwrite=True)
    assert r.ok and out.read_text() == "result"


async def test_paths_outside_roots_are_refused(work: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret.fits"
    outside.write_text("x")
    r = await server.run_tool("abe", str(outside), str(work / "o.tif"))
    assert not r.ok and "outside the allowed" in (r.error or "")
    r = await server.run_tool("abe", str(work / "in.fits"), str(tmp_path / "o.tif"))
    assert not r.ok and "outside the allowed" in (r.error or "")
    link = work / "link.fits"
    link.symlink_to(outside)
    with pytest.raises(paths.PathRefused):
        paths.resolve_input(str(link), [work])
    with pytest.raises(paths.PathRefused):
        paths.resolve("relative.fits", [work])


async def test_recipe_runs_and_needs_camera(work: Path) -> None:
    r = await server.run_recipe("osc_broadband", str(work / "in.fits"), str(work / "o.tif"))
    assert not r.ok and "osc_camera" in (r.error or "")
    r = await server.run_recipe(
        "osc_broadband", str(work / "in.fits"), str(work / "o.tif"), osc_camera="Cam"
    )
    assert r.ok and [s.command_id for s in r.steps] == [
        "abe", "spcc", "background_neutral", "stat_stretch"
    ]  # fmt: skip
    assert r.steps[-1].preset["linked"] is True


async def test_every_colour_recipe_stretches_linked() -> None:
    for recipe in (recipes.osc_broadband("Cam"), recipes.osc_quick()):
        stretch = next(s for s in recipe.steps if s.command_id == "stat_stretch")
        assert stretch.preset.get("linked") is True, recipe.name
        assert "remove_green" not in [s.command_id for s in recipe.steps]


async def test_solve_success_and_failure_keeps_existing_output(work: Path) -> None:
    out = work / "solved.fits"
    r = await server.plate_solve(str(work / "in.fits"), str(out))
    assert r.ok and r.n_stars == 83 and r.output == str(out) and out.read_text() == "solved"
    (work / "bad.fits").write_text("x")
    out.write_text("precious")
    r = await server.plate_solve(str(work / "bad.fits"), str(out), overwrite=True)
    assert not r.ok and r.error == "no solution" and out.read_text() == "precious"
    assert [p.name for p in work.iterdir() if "solving" in p.name] == []


async def test_missing_binary_is_an_error_not_a_crash(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.settings, "bin", "/nonexistent/saspro")
    r = await server.run_tool("abe", str(work / "in.fits"), str(work / "o.tif"))
    assert not r.ok and "not found" in (r.error or "")


async def test_tool_help_rejects_option_injection(work: Path) -> None:
    assert "usage" in await server.tool_help("abe")
    with pytest.raises(ValueError):
        await server.tool_help("--steps=x")


async def test_image_info_and_preview(work: Path) -> None:
    rng = np.random.default_rng(0)
    img = (rng.random((40, 60, 3), dtype=np.float32) * 0.02).astype(np.float32)
    tifffile.imwrite(work / "lin.tif", img)
    i = server.image_info(str(work / "lin.tif"))
    assert (i.width, i.height, i.channels) == (60, 40, 3) and i.looks_linear
    assert i.plate_solved is None and 0.005 < i.stats[0].median < 0.015
    raw = imaging.preview_jpeg(work / "lin.tif", 128, None)
    dark = imaging.preview_jpeg(work / "lin.tif", 128, False)
    assert raw[:2] == b"\xff\xd8" and raw != dark
    import io

    from PIL import Image

    assert np.asarray(Image.open(io.BytesIO(raw))).mean() > 20  # stretched: not black
    assert np.asarray(Image.open(io.BytesIO(dark))).mean() < 5


async def test_fits_info_reads_header_and_channel_order(work: Path) -> None:
    from astropy.io import fits

    data = np.zeros((3, 8, 12), dtype=np.float32)
    data[2] = 0.5
    hdu = fits.PrimaryHDU(data)
    hdu.header["OBJECT"] = "M 98"
    hdu.header["CRVAL1"] = 183.4
    hdu.header["CD1_1"] = 1e-4
    hdu.writeto(work / "c.fits")
    i = server.image_info(str(work / "c.fits"))
    assert (i.width, i.height, i.channels) == (12, 8, 3)
    assert i.stats[2].median == 0.5 and i.plate_solved and i.header["OBJECT"] == "M 98"


async def test_network_transport_requires_roots() -> None:
    with pytest.raises(ValueError):
        Settings(transport="streamable-http", roots=[]).check()
    Settings(transport="streamable-http", roots=[Path("/tmp")]).check()
    Settings().check()


async def test_roots_env_is_colon_separated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SASPRO_MCP_ROOTS", "/a:/b")
    assert Settings().roots == [Path("/a"), Path("/b")]


async def test_parse_tool_list_empty() -> None:
    assert parse_tool_list("") == []
