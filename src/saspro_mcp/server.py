"""The MCP server: Seti Astro Suite Pro's headless tools, for an agent.

Every tool that writes takes an explicit output path, never overwrites its input, and
replaces an existing file only when asked. SASpro itself is a separate program run as a
subprocess (SASPRO_MCP_BIN); this server holds no image-processing code of its own.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Image
from pydantic import Field

from . import imaging, paths, recipes
from .config import Settings
from .models import ImageInfo, Recipe, RunResult, SolveResult, Step, ToolInfo
from .runner import Completed, parse_tool_list, run

settings = Settings()

mcp = MCPServer(
    "saspro",
    instructions=(
        "Seti Astro Suite Pro, headless: astrophotography processing on image files "
        "(FITS, XISF, TIFF, PNG, JPEG). Paths are absolute, on the server's filesystem. "
        "Typical use: image_info to see what a file is, then run_recipe (list_recipes "
        "names the tested ones) or run_pipeline with your own steps, then preview to look "
        "at the result. list_tools and tool_help describe each tool and its preset keys. "
        "Calibrate colour and remove gradients while the image is linear, stretch last, "
        "and stretch colour images with linked=true or the calibration is undone. "
        "Outputs never replace the input."
    ),
)

InputPath = Annotated[str, Field(description="Absolute path of the image to read.")]
OutputPath = Annotated[
    str,
    Field(
        description="Absolute path to write. The extension picks the format "
        "(.fits, .xisf, .tif, .png, .jpg)."
    ),
]
Overwrite = Annotated[bool, Field(description="Replace the output file if it already exists.")]
BitDepth = Annotated[
    Literal["8", "16", "32u", "32f"] | None,
    Field(description="Output sample format. Default: 32f where the format holds it, else 8."),
]


def _run_result(done: Completed, source: str, steps: list[Step]) -> RunResult:
    data = done.json() or {}
    if done.ok and data.get("ok", True):
        return RunResult(
            ok=True,
            input=source,
            output=data.get("output"),
            steps=steps,
            shape=data.get("shape"),
            bit_depth=data.get("bit_depth"),
            seconds=data.get("seconds"),
        )
    return RunResult(
        ok=False,
        input=source,
        steps=steps,
        error=str(data.get("error") or done.error()),
        log_tail=done.log_tail(),
    )


async def _pipeline(
    input: str, output: str, steps: list[Step], overwrite: bool, bit_depth: str | None
) -> RunResult:
    try:
        if not steps:
            raise ValueError("a pipeline needs at least one step")
        src = paths.resolve_input(input, settings.roots)
        dst = paths.resolve_output(output, settings.roots, src, overwrite)
    except ValueError as e:
        return RunResult(ok=False, input=input, steps=steps, error=str(e))
    args = ["process", "pipeline", "-i", str(src), "-o", str(dst), "--json"]
    args += ["--steps", json.dumps([s.model_dump() for s in steps])]
    if overwrite:
        args.append("--overwrite")
    if bit_depth:
        args += ["--bit-depth", bit_depth]
    return _run_result(await run(settings, args), str(src), steps)


@mcp.tool()
async def list_tools() -> list[ToolInfo]:
    """The processing tools SASpro can run headlessly, with a one-line summary of each."""
    done = await run(settings, ["process", "list"])
    if not done.ok:
        raise RuntimeError(done.error())
    return parse_tool_list(done.stdout)


@mcp.tool()
async def tool_help(
    tool: Annotated[str, Field(description="Tool id or alias from list_tools.")],
) -> str:
    """One tool's options, defaults, ranges and examples. The name in [brackets] after each
    option is its preset key, which is what run_tool and pipeline steps take."""
    if not tool.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"not a tool name: {tool!r}")
    done = await run(settings, ["process", tool, "--help"])
    if not done.ok:
        raise RuntimeError(done.error())
    return done.stdout


@mcp.tool()
async def spcc_curves() -> str:
    """The white references, colour cameras, sensors and filters SPCC and SSSC know on this
    machine: the exact names their osc_camera, sensor and *_filter preset keys take."""
    done = await run(settings, ["process", "spcc", "--list-curves"])
    if not done.ok:
        raise RuntimeError(done.error())
    return done.stdout


@mcp.tool()
async def run_tool(
    tool: Annotated[str, Field(description="Tool id or alias from list_tools.")],
    input: InputPath,
    output: OutputPath,
    preset: Annotated[
        dict[str, Any] | None, Field(description="Options by preset key; see tool_help.")
    ] = None,
    overwrite: Overwrite = False,
    bit_depth: BitDepth = None,
) -> RunResult:
    """Run one tool on one image and write the result to a new file."""
    step = Step(command_id=tool, preset=preset or {})
    return await _pipeline(input, output, [step], overwrite, bit_depth)


@mcp.tool()
async def run_pipeline(
    input: InputPath,
    output: OutputPath,
    steps: Annotated[list[Step], Field(description="The tools to run, in order.")],
    overwrite: Overwrite = False,
    bit_depth: BitDepth = None,
) -> RunResult:
    """Run several tools in order on one image, in memory, and write only the final result.
    It stops at the first step that fails and writes nothing."""
    return await _pipeline(input, output, steps, overwrite, bit_depth)


@mcp.tool()
def list_recipes() -> list[Recipe]:
    """Tested step sequences for common cases, with the reasons for their order. Use one as
    it is with run_recipe, or copy its steps into run_pipeline and change them."""
    return recipes.all_recipes()


@mcp.tool()
async def run_recipe(
    recipe: Annotated[
        Literal["osc_broadband", "osc_quick", "mono_stretch"],
        Field(description="A recipe name from list_recipes."),
    ],
    input: InputPath,
    output: OutputPath,
    osc_camera: Annotated[
        str | None,
        Field(description="osc_broadband only: the camera, as spcc_curves spells it."),
    ] = None,
    lp_filter: Annotated[
        str,
        Field(description="osc_broadband only: light-pollution filter curve, or 'none'."),
    ] = "none",
    overwrite: Overwrite = False,
    bit_depth: BitDepth = None,
) -> RunResult:
    """Run one of the tested recipes on an image."""
    try:
        chosen = recipes.get(recipe, osc_camera, lp_filter)
    except ValueError as e:
        return RunResult(ok=False, input=input, error=str(e))
    return await _pipeline(input, output, chosen.steps, overwrite, bit_depth)


@mcp.tool()
async def plate_solve(
    input: InputPath,
    output: OutputPath,
    overwrite: Overwrite = False,
) -> SolveResult:
    """Plate-solve an image and write a copy with the solution (WCS) in its header. Uses the
    position in the header as a seed when there is one, and solves blind otherwise."""
    try:
        src = paths.resolve_input(input, settings.roots)
        dst = paths.resolve_output(output, settings.roots, src, overwrite)
    except ValueError as e:
        return SolveResult(ok=False, input=input, error=str(e))
    # Solve into a scratch name beside the output and move it into place only on success,
    # so a failed solve leaves an existing output file as it was.
    scratch = dst.with_name(f".{dst.stem}.solving{dst.suffix}")
    scratch.unlink(missing_ok=True)
    done = await run(settings, ["solve", "-i", str(src), "-o", str(scratch), "--json"])
    data = done.json() or {}
    if done.ok and data.get("ok") and scratch.is_file():
        scratch.replace(dst)
        known = {k: data[k] for k in SolveResult.model_fields if k in data}
        return SolveResult(**{**known, "ok": True, "input": str(src), "output": str(dst)})
    scratch.unlink(missing_ok=True)
    return SolveResult(
        ok=False,
        input=str(src),
        error=str(data.get("error") or done.error()),
        log_tail=done.log_tail(),
    )


@mcp.tool()
def image_info(path: InputPath) -> ImageInfo:
    """What an image file is: size, channels, per-channel statistics, whether it looks
    linear (unstretched), and for FITS the acquisition keywords and whether it is solved."""
    return imaging.info(paths.resolve_input(path, settings.roots))


@mcp.tool()
def preview(
    path: InputPath,
    max_size: Annotated[int, Field(ge=128, le=2048, description="Long side, in pixels.")] = 1024,
    stretch: Annotated[
        bool | None,
        Field(
            description="Stretch for display. Default: only when the image looks linear. "
            "The file is not changed."
        ),
    ] = None,
) -> Image:
    """A small JPEG of an image, to look at. A linear image is stretched for display so it
    is not black; that display stretch is not SASpro's and is not saved anywhere."""
    src = paths.resolve_input(path, settings.roots)
    return Image(data=imaging.preview_jpeg(src, max_size, stretch), format="jpeg")


def main() -> None:
    settings.check()
    if settings.transport == "stdio":
        mcp.run()
    else:
        mcp.run(transport="streamable-http", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
