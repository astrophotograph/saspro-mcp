"""Shapes the tools take and return."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Step(BaseModel):
    """One pipeline step: a tool and its preset."""

    command_id: str = Field(description="Tool id or alias, as list_tools gives it, e.g. 'abe'.")
    preset: dict[str, Any] = Field(
        default_factory=dict,
        description="The tool's options by preset key (the names in [brackets] in tool_help).",
    )


class ToolInfo(BaseModel):
    id: str
    summary: str
    aliases: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    """The outcome of a process, pipeline or recipe run."""

    ok: bool
    input: str
    output: str | None = None
    steps: list[Step] = Field(default_factory=list)
    shape: list[int] | None = None
    bit_depth: str | None = None
    seconds: float | None = None
    error: str | None = Field(default=None, description="Why it failed, from SASpro.")
    log_tail: str | None = Field(
        default=None, description="The end of SASpro's log; filled in on failure."
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Signs the output is wrong although the run succeeded (values outside "
        "0..1, a channel that is all black or all white). Look at a preview before using it.",
    )


class SolveResult(BaseModel):
    ok: bool
    input: str
    output: str | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    scale_arcsec_px: float | None = None
    fov_w_deg: float | None = None
    fov_h_deg: float | None = None
    rotation_deg: float | None = None
    rms_arcsec: float | None = None
    n_stars: int | None = None
    error: str | None = None
    log_tail: str | None = None


class ChannelStats(BaseModel):
    min: float
    max: float
    median: float
    mean: float


class ImageInfo(BaseModel):
    path: str
    width: int
    height: int
    channels: int
    dtype: str
    stats: list[ChannelStats] = Field(description="One entry per channel, R, G, B for colour.")
    looks_linear: bool = Field(
        description="True when the median is low enough that the image is probably unstretched."
    )
    plate_solved: bool | None = Field(
        default=None, description="FITS only: whether the header carries a WCS."
    )
    header: dict[str, Any] = Field(
        default_factory=dict, description="FITS only: the acquisition keywords worth knowing."
    )


class Recipe(BaseModel):
    name: str
    description: str
    steps: list[Step]
    notes: list[str] = Field(default_factory=list)
