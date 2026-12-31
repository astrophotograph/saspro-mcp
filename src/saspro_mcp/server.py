"""The MCP server: Seti Astro Suite Pro's headless tools, for an agent.

Every tool that writes takes an explicit output path, never overwrites its input, and
replaces an existing file only when asked. SASpro itself is a separate program run as a
subprocess (SASPRO_MCP_BIN); this server holds no image-processing code of its own.
"""

from __future__ import annotations

import functools
import inspect
import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from . import http, imaging, paths, recipes
from .config import Settings
from .jobs import Job, JobManager, Stage
from .models import ImageInfo, Recipe, RunResult, SolveResult, Step, ToolInfo
from .runner import Completed, parse_tool_list, run

settings = Settings()
jobs = JobManager(settings)

mcp = MCPServer(
    "saspro",
    instructions=(
        "Seti Astro Suite Pro, headless: astrophotography processing on image files "
        "(FITS, XISF, TIFF, PNG, JPEG). Paths are on the server's filesystem: absolute, "
        "or on a server with a workspace a name inside it (files get there by HTTP PUT "
        "to /files/<name> and come back by GET). "
        "Typical use: image_info to see what a file is, then run_recipe (list_recipes "
        "names the tested ones) or run_pipeline with your own steps, then preview to look "
        "at the result. list_tools and tool_help describe each tool and its preset keys. "
        "Calibrate colour and remove gradients while the image is linear, stretch last, "
        "and stretch colour images with linked=true or the calibration is undone. "
        "Outputs never replace the input. A result with warnings is probably wrong: "
        "look at a preview. Stacking raw frames is a background job: stack_plan shows "
        "what would be stacked, start_stack starts it, get_job waits for it. "
        "start_cosmic_clarity (AI sharpen / denoise) is a background job too: sharpen "
        "the linear image after colour calibration, and denoise after the stretch (a "
        "stretch brings back most of the noise a linear denoise removed). start_process "
        "does the whole of that in one job: recipe, sharpen, stretch, denoise."
    ),
)


# Every tool by name, as written: what /tools/<name> calls over HTTP.
TOOLS: dict[str, Callable[..., Any]] = {}


def tool[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Register fn as an MCP tool. The SDK shows a client the message of a ToolError only
    and hides every other exception as a crash, so the failures these tools raise on
    purpose (a refused path, a bad option, SASpro's own error) are passed on as ToolError.
    The function itself is returned unchanged, raising what it raises."""

    def as_tool_error(e: Exception) -> ToolError:
        return ToolError(str(e) or type(e).__name__)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def wrapped(*args: P.args, **kwargs: P.kwargs) -> Any:
            try:
                return await fn(*args, **kwargs)
            except (ValueError, RuntimeError, OSError) as e:
                raise as_tool_error(e) from e

    else:

        @functools.wraps(fn)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> Any:
            try:
                return fn(*args, **kwargs)
            except (ValueError, RuntimeError, OSError) as e:
                raise as_tool_error(e) from e

    mcp.tool()(wrapped)
    TOOLS[fn.__name__] = fn
    return fn


InputPath = Annotated[
    str, Field(description="Path of the image to read: absolute, or a workspace name.")
]
OutputPath = Annotated[
    str,
    Field(
        description="Path to write: absolute, or a workspace name. The extension picks "
        "the format (.fits, .xisf, .tif, .png, .jpg)."
    ),
]
Overwrite = Annotated[bool, Field(description="Replace the output file if it already exists.")]
GradientChoice = Annotated[
    recipes.Gradient | None,
    Field(
        description="How much gradient removal (abe) takes out. 'full': its default model, "
        "which flattens the sky best and also takes faint extended nebulosity with it. "
        "'plane': a tilted plane only, for a light-pollution slope; keeps about twice as "
        "much faint nebulosity. 'off': none. Default: 'full', or 'off' when "
        "gradient_removal is false."
    ),
]


def _gradient(gradient: recipes.Gradient | None, gradient_removal: bool) -> recipes.Gradient:
    """The newer `gradient` wins; without it the older on/off switch decides."""
    return gradient or ("full" if gradient_removal else "off")


BitDepth = Annotated[
    Literal["8", "16", "32u", "32f"] | None,
    Field(description="Output sample format. Default: 32f where the format holds it, else 8."),
]


def _run_result(done: Completed, source: str, steps: list[Step]) -> RunResult:
    data = done.json() or {}
    if done.ok and data.get("ok", True):
        output = data.get("output")
        return RunResult(
            ok=True,
            input=source,
            output=output,
            warnings=imaging.sanity_warnings(Path(output)) if output else [],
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
        src = paths.resolve_input(input, settings.where)
        dst = paths.resolve_output(output, settings.where, src, overwrite)
    except ValueError as e:
        return RunResult(ok=False, input=input, steps=steps, error=str(e))
    args = ["process", "pipeline", "-i", str(src), "-o", str(dst), "--json"]
    args += ["--steps", json.dumps([s.model_dump() for s in steps])]
    if overwrite:
        args.append("--overwrite")
    if bit_depth:
        args += ["--bit-depth", bit_depth]
    return _run_result(await run(settings, args), str(src), steps)


@tool
async def list_tools() -> list[ToolInfo]:
    """The processing tools SASpro can run headlessly, with a one-line summary of each."""
    done = await run(settings, ["process", "list"])
    if not done.ok:
        raise RuntimeError(done.error())
    return parse_tool_list(done.stdout)


@tool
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


@tool
async def spcc_curves() -> str:
    """The white references, colour cameras, sensors and filters SPCC and SSSC know on this
    machine: the exact names their osc_camera, sensor and *_filter preset keys take."""
    done = await run(settings, ["process", "spcc", "--list-curves"])
    if not done.ok:
        raise RuntimeError(done.error())
    return done.stdout


@tool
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


@tool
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


@tool
def list_recipes() -> list[Recipe]:
    """Tested step sequences for common cases, with the reasons for their order. Use one as
    it is with run_recipe, or copy its steps into run_pipeline and change them."""
    return recipes.all_recipes()


@tool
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
    gradient_removal: Annotated[
        bool,
        Field(
            description="Remove gradients first (abe). Turn off when a bright nebula fills "
            "the frame and the result comes back with warnings."
        ),
    ] = True,
    gradient: GradientChoice = None,
    overwrite: Overwrite = False,
    bit_depth: BitDepth = None,
) -> RunResult:
    """Run one of the tested recipes on an image."""
    try:
        chosen = recipes.get(recipe, osc_camera, lp_filter, _gradient(gradient, gradient_removal))
    except ValueError as e:
        return RunResult(ok=False, input=input, error=str(e))
    return await _pipeline(input, output, chosen.steps, overwrite, bit_depth)


@tool
async def plate_solve(
    input: InputPath,
    output: OutputPath,
    overwrite: Overwrite = False,
) -> SolveResult:
    """Plate-solve an image and write a copy with the solution (WCS) in its header. Uses the
    position in the header as a seed when there is one, and solves blind otherwise."""
    try:
        src = paths.resolve_input(input, settings.where)
        dst = paths.resolve_output(output, settings.where, src, overwrite)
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


@tool
def image_info(path: InputPath) -> ImageInfo:
    """What an image file is: size, channels, per-channel statistics, whether it looks
    linear (unstretched), and for FITS the acquisition keywords and whether it is solved."""
    return imaging.info(paths.resolve_input(path, settings.where))


@tool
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
    src = paths.resolve_input(path, settings.where)
    return Image(data=imaging.preview_jpeg(src, max_size, stretch), format="jpeg")


Frames = Annotated[
    list[str],
    Field(
        description="Paths (absolute, or workspace names) of frame files, or of folders "
        "searched with subfolders."
    ),
]
StackMode = Annotated[
    Literal["quick", "full"],
    Field(
        description="quick: Quick Stack, one pass, minutes, a first look. full: the Stacking "
        "Suite pipeline (masters, calibration, registration, rejection, integration), slower "
        "and better."
    ),
]


def _stack_args(
    mode: str, inputs: list[str], darks: list[str], flats: list[str], bias: str | None
) -> tuple[list[str], list[Path]]:
    """The command and frame arguments both stacking commands share, paths checked."""
    if not inputs:
        raise ValueError("give at least one frame file or folder")
    lights = [paths.resolve_existing(p, settings.where) for p in inputs]
    args = ["quickstack" if mode == "quick" else "stack", "-i", *map(str, lights)]
    used = list(lights)
    for flag, group in (("--darks", darks), ("--flats", flats)):
        if group:
            found = [paths.resolve_existing(p, settings.where) for p in group]
            args += [flag, *map(str, found)]
            used += found
    if bias:
        if mode == "quick":
            raise ValueError("Quick Stack does not use bias frames; use mode='full'")
        found_bias = paths.resolve_input(bias, settings.where)
        args += ["--bias", str(found_bias)]
        used.append(found_bias)
    return args, used


@tool
async def stack_plan(
    inputs: Frames,
    mode: StackMode = "quick",
    darks: Annotated[list[str] | None, Field(description="Dark frames or masters.")] = None,
    flats: Annotated[list[str] | None, Field(description="Flat frames or masters.")] = None,
    bias: Annotated[str | None, Field(description="Master bias file (full mode).")] = None,
) -> dict[str, Any]:
    """What stacking these frames would make, without stacking: the groups (target, filter,
    exposure, size), how many frames each has, and the calibration each would get. Fast."""
    args, _ = _stack_args(mode, inputs, darks or [], flats or [], bias)
    done = await run(settings, [*args, "--list", "--json"])
    data = done.json()
    if not done.ok or data is None:
        raise RuntimeError(done.error())
    return data


@tool
async def start_stack(
    inputs: Frames,
    output_dir: Annotated[
        str,
        Field(
            description="A folder for the stacks (absolute, or a workspace name); made if missing."
        ),
    ],
    mode: StackMode = "quick",
    darks: Annotated[list[str] | None, Field(description="Dark frames or masters.")] = None,
    flats: Annotated[list[str] | None, Field(description="Flat frames or masters.")] = None,
    bias: Annotated[str | None, Field(description="Master bias file (full mode).")] = None,
    drizzle: Annotated[
        Literal[1, 2, 3] | None, Field(description="Full mode: drizzle scale. Default: settings.")
    ] = None,
    rejection: Annotated[
        str | None,
        Field(description="Full mode: rejection algorithm name, e.g. 'winsorized'."),
    ] = None,
    recommended_settings: Annotated[
        bool,
        Field(
            description="Full mode: start from SASpro's recommended stacking settings "
            "instead of the ones saved on this machine."
        ),
    ] = False,
) -> Job:
    """Start stacking raw frames in the background and return the job at once. Poll it with
    get_job. One stack is written per target / filter / exposure group; existing files are
    not replaced (Quick Stack writes NAME_2, NAME_3; the full pipeline reuses its folder)."""
    args, used = _stack_args(mode, inputs, darks or [], flats or [], bias)
    out = paths.resolve_output_dir(output_dir, settings.where, used)
    args += ["-o", str(out), "--json"]
    if mode == "quick":
        if drizzle or rejection or recommended_settings:
            raise ValueError("drizzle, rejection and recommended_settings need mode='full'")
    else:
        if drizzle:
            args += ["--drizzle", str(drizzle)]
        if rejection:
            args += ["--rejection", rejection]
        if recommended_settings:
            args.append("--recommended")
    kind = "quickstack" if mode == "quick" else "stack"
    return await jobs.start(kind, [Stage(kind, args)])


@tool
async def start_cosmic_clarity(
    operation: Annotated[
        Literal["denoise", "sharpen", "both"],
        Field(description="denoise, sharpen, or both (sharpen first, then denoise)."),
    ],
    input: InputPath,
    output: OutputPath,
    denoise_luma: Annotated[
        float | None, Field(ge=0, le=1, description="Luminance denoise strength.")
    ] = None,
    denoise_color: Annotated[
        float | None, Field(ge=0, le=1, description="Colour denoise strength.")
    ] = None,
    denoise_lite: Annotated[
        bool, Field(description="Use the smaller, faster denoise model.")
    ] = False,
    stellar_amount: Annotated[
        float | None, Field(ge=0, le=1, description="Star sharpening strength.")
    ] = None,
    nonstellar_amount: Annotated[
        float | None, Field(ge=0, le=1, description="Non-stellar sharpening strength.")
    ] = None,
    sharpening_mode: Annotated[
        Literal["Both", "Stellar Only", "Non-Stellar Only"] | None,
        Field(description="What to sharpen. Default: both."),
    ] = None,
    gpu: Annotated[
        bool | None, Field(description="Use the GPU. Default: yes when SASpro finds one.")
    ] = None,
    overwrite: Overwrite = False,
) -> Job:
    """Start Cosmic Clarity (AI4) on one image in the background and return the job at once.
    Poll it with get_job, which reports percent done. Linear and stretched images both work
    (linear data is stretched for the model and unstretched after). On a CPU a 6-megapixel
    colour image takes about 6 minutes to denoise and 2 to sharpen; a GPU is much faster.
    Options left out use SASpro's defaults. The output appears only if the run succeeds.
    Order that tested best: sharpen while linear, stretch, then denoise the stretched image.
    Denoising before the stretch halved the linear noise but the stretch brought it back."""
    denoise_set = denoise_luma is not None or denoise_color is not None or denoise_lite
    sharpen_set = (
        stellar_amount is not None or nonstellar_amount is not None or sharpening_mode is not None
    )
    if operation == "sharpen" and denoise_set:
        raise ValueError("denoise options need operation 'denoise' or 'both'")
    if operation == "denoise" and sharpen_set:
        raise ValueError("sharpen options need operation 'sharpen' or 'both'")
    src = paths.resolve_input(input, settings.where)
    dst = paths.resolve_output(output, settings.where, src, overwrite)
    scratch = dst.with_name(f".{dst.stem}.cc-{uuid.uuid4().hex[:8]}{dst.suffix}")
    args = ["cc", operation, "-i", str(src), "-o", str(scratch)]
    for flag, value in (
        ("--denoise-luma", denoise_luma),
        ("--denoise-color", denoise_color),
        ("--stellar-amount", stellar_amount),
        ("--nonstellar-amount", nonstellar_amount),
        ("--sharpening-mode", sharpening_mode),
    ):
        if value is not None:
            args += [flag, str(value)]
    if denoise_lite:
        args.append("--denoise-lite")
    if gpu is not None:
        args.append("--gpu" if gpu else "--no-gpu")
    stage = Stage(operation, args, json_result=False, writes=scratch)
    return await jobs.start(f"cc_{operation}", [stage], move=(scratch, dst))


STRETCHES = ("stat_stretch", "star_stretch")


@tool
async def start_process(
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
    gradient_removal: Annotated[
        bool,
        Field(
            description="Remove gradients first (abe). Turn off when a bright nebula fills "
            "the frame and the result comes back with warnings."
        ),
    ] = True,
    gradient: GradientChoice = None,
    sharpen: Annotated[bool, Field(description="Cosmic Clarity sharpen, while linear.")] = True,
    stretch: Annotated[
        bool,
        Field(
            description="Run the recipe's stretch. Turn off to get the calibrated (and "
            "sharpened) image back still linear, to stretch elsewhere: give the output a "
            ".fit or .xisf name, and turn denoise off as well unless you want it denoised "
            "while linear."
        ),
    ] = True,
    denoise: Annotated[
        bool, Field(description="Cosmic Clarity denoise, after the stretch.")
    ] = True,
    denoise_luma: Annotated[
        float | None, Field(ge=0, le=1, description="Luminance denoise strength.")
    ] = None,
    gpu: Annotated[
        bool | None, Field(description="Use the GPU. Default: yes when SASpro finds one.")
    ] = None,
    overwrite: Overwrite = False,
) -> Job:
    """A linear stack to a finished image in one background job: the recipe's linear steps
    (gradient, colour), Cosmic Clarity sharpen, the recipe's stretch, Cosmic Clarity denoise.
    That order tested best. Returns the job at once; poll it with get_job, which names the
    step in hand. It stops at the first step that fails, and the output appears only if all
    succeed. With both AI steps on a CPU, expect roughly 90 s per megapixel for colour."""
    chosen = recipes.get(recipe, osc_camera, lp_filter, _gradient(gradient, gradient_removal))
    cut = next(
        (i for i, s in enumerate(chosen.steps) if s.command_id in STRETCHES), len(chosen.steps)
    )
    linear, stretch_steps = chosen.steps[:cut], chosen.steps[cut:] if stretch else []
    src = paths.resolve_input(input, settings.where)
    dst = paths.resolve_output(output, settings.where, src, overwrite)
    tag = uuid.uuid4().hex[:8]

    def between(step: str) -> Path:  # intermediates sit beside the output, hidden, as FITS
        return dst.with_name(f".{dst.stem}.{tag}.{step}.fits")

    final = dst.with_name(f".{dst.stem}.{tag}.final{dst.suffix}")
    cc_common = [] if gpu is None else ["--gpu" if gpu else "--no-gpu"]
    plan: list[tuple[str, str, list[Step] | list[str]]] = []
    if linear:
        plan.append(("calibrate", "pipeline", linear))
    if sharpen:
        plan.append(("sharpen", "cc", cc_common))
    if stretch_steps:
        plan.append(("stretch", "pipeline", stretch_steps))
    if denoise:
        luma = [] if denoise_luma is None else ["--denoise-luma", str(denoise_luma)]
        plan.append(("denoise", "cc", [*luma, *cc_common]))
    if not plan:
        raise ValueError("nothing to do: this recipe has no linear steps and every stage is off")
    stages: list[Stage] = []
    made: list[Path] = []
    here = src
    for n, (name, how, what) in enumerate(plan):
        there = final if n + 1 == len(plan) else between(name)
        if how == "pipeline":
            steps_json = json.dumps([s.model_dump() for s in what])  # type: ignore[union-attr]
            args = ["process", "pipeline", "-i", str(here), "-o", str(there), "--json"]
            args += ["--steps", steps_json, "--overwrite"]
        else:
            args = ["cc", name, "-i", str(here), "-o", str(there), *what]  # type: ignore[list-item]
        stages.append(Stage(name, args, json_result=how == "pipeline", writes=there))
        made.append(there)
        here = there
    return await jobs.start("process", stages, move=(final, dst), cleanup=made[:-1])


@tool
async def get_job(
    job_id: str,
    wait_seconds: Annotated[
        float,
        Field(ge=0, le=55, description="Wait up to this long for the job to finish."),
    ] = 30,
) -> Job:
    """A job's state, its log so far, and when it is done its result and output files.
    Returns as soon as the job finishes, or after wait_seconds if it is still running."""
    return await jobs.get(job_id, wait_seconds)


@tool
async def cancel_job(job_id: str) -> Job:
    """Stop a running job. SASpro is asked to stop after the frame in hand, then killed if
    it has not. Files it already wrote stay."""
    return await jobs.cancel(job_id)


@tool
def list_jobs() -> list[Job]:
    """Every job since this server started, running or finished."""
    return jobs.list()


http.register(mcp, settings, TOOLS)


def main() -> None:
    settings.check()
    if settings.transport == "stdio":
        mcp.run()
        return
    import uvicorn

    if settings.workspace is not None:
        from .workspace import Workspace

        Workspace(settings.workspace, settings.workspace_max_age_hours).sweep()
    uvicorn.run(http.build_app(mcp, settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
