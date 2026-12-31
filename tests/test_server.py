from __future__ import annotations

import json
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


async def test_recipe_without_gradient_removal_swaps_abe_for_pedestal(work: Path) -> None:
    r = await server.run_recipe(
        "osc_quick", str(work / "in.fits"), str(work / "o.tif"), gradient_removal=False
    )
    ids = [s.command_id for s in r.steps]
    assert r.ok and ids[0] == "pedestal" and "abe" not in ids


async def test_gradient_choice_sets_what_abe_fits(work: Path) -> None:
    async def abe(**choice: object) -> dict[str, object] | None:
        r = await server.run_recipe(
            "osc_quick", str(work / "in.fits"), str(work / "o.tif"), overwrite=True, **choice
        )  # type: ignore[arg-type]
        assert r.ok
        return next((s.preset for s in r.steps if s.command_id == "abe"), None)

    assert await abe() == {"degree": 2}
    assert await abe(gradient="full") == {"degree": 2}
    assert await abe(gradient="plane") == {"degree": 1, "rbf": False}
    assert await abe(gradient="off") is None
    # the newer choice wins over the older switch, either way round
    assert await abe(gradient="plane", gradient_removal=False) == {"degree": 1, "rbf": False}
    assert await abe(gradient="off", gradient_removal=True) is None
    # asking for one image's recipe leaves the next one's alone
    assert await abe() == {"degree": 2}


async def test_sanity_warnings_flag_broken_outputs(work: Path) -> None:
    good = np.full((8, 8, 3), 0.2, dtype=np.float32)
    tifffile.imwrite(work / "good.tif", good, photometric="rgb")
    assert imaging.sanity_warnings(work / "good.tif") == []
    huge = good * 1700  # what a runaway gradient removal leaves
    tifffile.imwrite(work / "huge.tif", huge, photometric="rgb")
    assert any("outside 0..1" in w for w in imaging.sanity_warnings(work / "huge.tif"))
    red = good.copy()
    red[..., 0], red[..., 1] = 1.0, 0.0
    tifffile.imwrite(work / "red.tif", red, photometric="rgb")
    warned = imaging.sanity_warnings(work / "red.tif")
    assert any("R is white" in w for w in warned) and any("G is black" in w for w in warned)
    assert imaging.sanity_warnings(work / "in.fits")[0].startswith("could not read")


async def test_pipeline_result_carries_warnings(work: Path) -> None:
    # the fake writes text, not an image: the server must say it could not check it
    r = await server.run_tool("abe", str(work / "in.fits"), str(work / "o.tif"))
    assert r.ok and r.warnings and "could not read" in r.warnings[0]


async def test_stack_plan_and_job_lifecycle(work: Path) -> None:
    lights = work / "lights"
    lights.mkdir()
    plan = await server.stack_plan([str(lights)])
    assert plan["groups"][0]["frames"] == 3 and plan["argv"][0] == "quickstack"
    job = await server.start_stack([str(lights)], str(work / "stacks"))
    assert job.state in ("running", "succeeded")
    done = await server.get_job(job.id, wait_seconds=20)
    assert done.state == "succeeded" and done.outputs == [str(work / "stacks" / "QS_M1.fit")]
    assert "stacking" in done.log_tail and done.result and done.result["ok"]
    assert [j.id for j in server.list_jobs()][-1] == job.id


async def test_full_stack_passes_options_and_quick_refuses_them(work: Path) -> None:
    lights = work / "lights"
    lights.mkdir()
    (work / "bias.fit").write_text("b")
    job = await server.start_stack(
        [str(lights)], str(work / "st"), mode="full", bias=str(work / "bias.fit"),
        drizzle=2, rejection="winsorized", recommended_settings=True,
    )  # fmt: skip
    done = await server.get_job(job.id, wait_seconds=20)
    assert done.state == "succeeded" and done.outputs == [str(work / "st" / "QS_M1.fit")]
    argv = done.result["argv"]
    assert argv[0] == "stack" and "--recommended" in argv
    assert argv[argv.index("--drizzle") + 1] == "2"
    assert argv[argv.index("--rejection") + 1] == "winsorized"
    with pytest.raises(ValueError):
        await server.start_stack([str(lights)], str(work / "st2"), drizzle=2)
    with pytest.raises(ValueError):
        await server.start_stack([str(lights)], str(work / "st2"), bias=str(work / "bias.fit"))


async def test_failed_job_reports_error(work: Path) -> None:
    broken = work / "broken"
    broken.mkdir()
    job = await server.start_stack([str(broken)], str(work / "stacks"))
    done = await server.get_job(job.id, wait_seconds=20)
    assert done.state == "failed" and done.error == "ERROR: no frames could be aligned"
    assert done.outputs == []


async def test_cancel_stops_a_running_job(work: Path) -> None:
    slow = work / "slow"
    slow.mkdir()
    job = await server.start_stack([str(slow)], str(work / "stacks"))
    assert (await server.get_job(job.id, wait_seconds=0.5)).state == "running"
    done = await server.cancel_job(job.id)
    assert done.state == "cancelled" and done.seconds < 30
    with pytest.raises(ValueError):
        await server.get_job("nope", wait_seconds=0)


async def test_stack_paths_are_checked(work: Path, tmp_path: Path) -> None:
    lights = work / "lights"
    lights.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    with pytest.raises(paths.PathRefused):
        await server.start_stack([str(outside)], str(work / "stacks"))
    with pytest.raises(paths.PathRefused):
        await server.start_stack([str(lights)], str(outside / "stacks"))
    with pytest.raises(paths.PathRefused):  # stacks must not land among the frames' parents
        await server.start_stack([str(lights)], str(work))
    with pytest.raises(paths.PathRefused):
        await server.start_stack([str(lights)], str(lights))
    with pytest.raises(ValueError):
        await server.start_stack([], str(work / "stacks"))


async def test_cosmic_clarity_job_writes_output_only_on_success(work: Path) -> None:
    out = work / "dn.fits"
    job = await server.start_cosmic_clarity(
        "denoise", str(work / "in.fits"), str(out), denoise_luma=0.6, denoise_lite=True, gpu=False
    )
    done = await server.get_job(job.id, wait_seconds=20)
    assert done.state == "succeeded" and done.outputs == [str(out)] and done.progress == 100
    argv = out.read_text().split()
    assert argv[:2] == ["cc", "denoise"] and "--denoise-lite" in argv and "--no-gpu" in argv
    assert argv[argv.index("--denoise-luma") + 1] == "0.6"
    assert "Saved FITS image" in done.log_tail and "PROGRESS" not in done.log_tail
    assert [p.name for p in work.iterdir() if p.name.startswith(".")] == []

    (work / "bad.fits").write_text("x")
    out.write_text("keep me")
    job = await server.start_cosmic_clarity(
        "both", str(work / "bad.fits"), str(out), overwrite=True
    )
    failed = await server.get_job(job.id, wait_seconds=20)
    assert failed.state == "failed" and failed.error == "ERROR: model file missing"
    assert failed.outputs == [] and out.read_text() == "keep me"


async def test_cosmic_clarity_checks_options_and_paths(work: Path) -> None:
    src = str(work / "in.fits")
    with pytest.raises(ValueError):
        await server.start_cosmic_clarity("sharpen", src, str(work / "o.fits"), denoise_luma=0.5)
    with pytest.raises(ValueError):
        await server.start_cosmic_clarity("denoise", src, str(work / "o.fits"), stellar_amount=0.5)
    with pytest.raises(paths.PathRefused):
        await server.start_cosmic_clarity("denoise", src, src)
    (work / "there.fits").write_text("x")
    with pytest.raises(paths.PathRefused):
        await server.start_cosmic_clarity("denoise", src, str(work / "there.fits"))


async def test_cancelled_cosmic_clarity_leaves_no_scratch_file(work: Path) -> None:
    (work / "slow.fits").write_text("x")
    job = await server.start_cosmic_clarity(
        "sharpen", str(work / "slow.fits"), str(work / "o.fits")
    )
    running = await server.get_job(job.id, wait_seconds=1)
    assert running.state == "running" and running.progress == 100
    done = await server.cancel_job(job.id)
    assert done.state == "cancelled" and not (work / "o.fits").exists()
    assert [p.name for p in work.iterdir() if p.name.startswith(".")] == []


async def test_refusals_reach_the_client_with_their_message(work: Path) -> None:
    """Through the MCP layer, as a client calls it: the reason must not be hidden."""
    from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

    for name, args, expect in (
        ("image_info", {"path": "/etc/hostname"}, "outside"),
        ("get_job", {"job_id": "nope", "wait_seconds": 0}, "no such job"),
        ("start_stack", {"inputs": [], "output_dir": str(work / "s")}, "at least one frame"),
    ):
        with pytest.raises(ToolError) as caught:
            await server.mcp.call_tool(name, args)
        assert not isinstance(caught.value, UnexpectedToolError)
        assert expect in str(caught.value)
    tools = {t.name: t for t in await server.mcp.list_tools()}
    assert len(tools) == 17 and "path" in tools["image_info"].input_schema["properties"]


def _runs(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


async def test_process_job_chains_recipe_and_cosmic_clarity(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = work.parent / "runs.log"
    monkeypatch.setenv("FAKE_SASPRO_LOG", str(log))
    out = work / "done.tif"
    job = await server.start_process("osc_quick", str(work / "in.fits"), str(out), gpu=False)
    done = await server.get_job(job.id, wait_seconds=20)
    assert done.state == "succeeded" and done.outputs == [str(out)] and done.stage is None
    runs = _runs(log)
    assert [r[:2] for r in runs] == [
        ["process", "pipeline"], ["cc", "sharpen"], ["process", "pipeline"], ["cc", "denoise"],
    ]  # fmt: skip
    ids = [[s["command_id"] for s in json.loads(r[r.index("--steps") + 1])] for r in runs[::2]]
    assert ids == [["abe", "background_neutral", "white_balance"], ["stat_stretch"]]
    # each step reads what the one before wrote, from the input to the output's scratch name
    assert runs[0][runs[0].index("-i") + 1] == str(work / "in.fits")
    for before, after in zip(runs, runs[1:], strict=False):
        assert after[after.index("-i") + 1] == before[before.index("-o") + 1]
    assert "--no-gpu" in runs[1] and "--no-gpu" in runs[3]
    assert sorted(p.name for p in work.iterdir()) == ["done.tif", "in.fits"]
    assert "--- 4/4 denoise" in done.log_tail

    log.unlink()
    job = await server.start_process(
        "mono_stretch", str(work / "in.fits"), str(work / "m.tif"), sharpen=False, denoise=False,
        gradient_removal=False,
    )  # fmt: skip
    assert (await server.get_job(job.id, wait_seconds=20)).state == "succeeded"
    assert [r[:2] for r in _runs(log)] == [["process", "pipeline"]] * 2


async def test_process_job_without_the_stretch_returns_linear_data(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = work.parent / "runs.log"
    monkeypatch.setenv("FAKE_SASPRO_LOG", str(log))
    out = work / "lin.fit"
    job = await server.start_process(
        "osc_quick", str(work / "in.fits"), str(out), stretch=False, denoise=False
    )
    done = await server.get_job(job.id, wait_seconds=20)
    assert done.state == "succeeded" and done.outputs == [str(out)]
    runs = _runs(log)
    assert [r[:2] for r in runs] == [["process", "pipeline"], ["cc", "sharpen"]]
    steps = [s["command_id"] for s in json.loads(runs[0][runs[0].index("--steps") + 1])]
    assert steps == ["abe", "background_neutral", "white_balance"]  # no stat_stretch
    assert sorted(p.name for p in work.iterdir()) == ["in.fits", "lin.fit"]

    monkeypatch.setattr(
        server.recipes, "get",
        lambda *a, **k: recipes.Recipe(name="x", description="", steps=[
            Step(command_id="stat_stretch")]),
    )  # fmt: skip
    with pytest.raises(ValueError, match="nothing to do"):
        await server.start_process(
            "mono_stretch", str(work / "in.fits"), str(work / "n.fit"),
            sharpen=False, stretch=False, denoise=False,
        )  # fmt: skip


async def test_process_job_stops_at_a_failed_step_and_leaves_nothing(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = work.parent / "runs.log"
    monkeypatch.setenv("FAKE_SASPRO_LOG", str(log))
    monkeypatch.setattr(server, "STRETCHES", ("stat_stretch", "explode"))
    monkeypatch.setattr(
        server.recipes, "get",
        lambda *a, **k: recipes.Recipe(name="x", description="", steps=[
            Step(command_id="abe"), Step(command_id="explode")]),
    )  # fmt: skip
    out = work / "done.tif"
    out.write_text("keep me")
    job = await server.start_process("osc_quick", str(work / "in.fits"), str(out), overwrite=True)
    done = await server.get_job(job.id, wait_seconds=20)
    assert done.state == "failed" and done.stage == "3/4 stretch"
    assert done.error == "stretch: FAILED: Explode: it exploded"
    assert len(_runs(log)) == 3 and done.outputs == []
    assert out.read_text() == "keep me"
    assert sorted(p.name for p in work.iterdir()) == ["done.tif", "in.fits"]
