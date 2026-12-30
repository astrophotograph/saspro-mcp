"""Long SASpro runs (stacking, Cosmic Clarity) as background jobs: start, poll, cancel.

A job is one or more setiastrosuitepro subprocesses run in order (its stages); it stops at
the first that fails. Each stage's stdout and stderr go to files in a private temp folder,
so a poll can show the log so far.
Jobs live in this server process: a restart forgets them (the subprocesses are killed).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from . import imaging
from .config import Settings

LOG_TAIL_CHARS = 3000
CANCEL_GRACE_SECONDS = 20.0

State = Literal["running", "succeeded", "failed", "cancelled"]


class Job(BaseModel):
    id: str
    kind: str = Field(description="What is running, e.g. 'quickstack' or 'stack'.")
    state: State
    seconds: float = Field(description="How long it has run, or ran.")
    outputs: list[str] = Field(default_factory=list, description="Files written, when done.")
    result: dict[str, Any] | None = Field(
        default=None, description="SASpro's own JSON result, when it printed one."
    )
    error: str | None = None
    stage: str | None = Field(
        default=None, description="For a job of several steps: the one in hand, e.g. '2/4 sharpen'."
    )
    progress: int | None = Field(
        default=None,
        description="Percent done of the step in hand, when it reports it (Cosmic Clarity).",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Signs that a written image is wrong (NaN, out-of-range, a flat channel).",
    )
    log_tail: str = Field(default="", description="The end of the progress log so far.")


@dataclass
class Stage:
    """One subprocess of a job."""

    name: str
    args: list[str]
    # Does stdout carry a --json result (stack, process), or progress lines (cc)?
    json_result: bool = True
    # A file the stage must have written for it to count as done.
    writes: Path | None = None


@dataclass
class _Running:
    id: str
    kind: str
    stages: list[Stage]
    folder: Path
    started: float
    current: int = 0
    proc: asyncio.subprocess.Process | None = None
    code: int | None = None
    ended: float | None = None
    cancelled: bool = False
    failure: str | None = None
    # (scratch, final): the last stage writes scratch; it becomes final only on success.
    move: tuple[Path, Path] | None = None
    # Files to delete when the job ends, however it ends.
    cleanup: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    done: asyncio.Event = field(default_factory=asyncio.Event)


class JobManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._jobs: dict[str, _Running] = {}

    async def start(
        self,
        kind: str,
        stages: list[Stage],
        move: tuple[Path, Path] | None = None,
        cleanup: list[Path] | None = None,
    ) -> Job:
        limit = self._settings.max_running_jobs
        running = sum(1 for j in self._jobs.values() if not j.done.is_set())
        if limit and running >= limit:
            raise RuntimeError(
                f"busy: {running} job{'s' if running != 1 else ''} running and this server "
                f"runs {limit} at a time; poll get_job and start this one when it is done"
            )
        folder = Path(tempfile.mkdtemp(prefix="saspro-mcp-job-"))
        job = _Running(id=uuid.uuid4().hex[:10], kind=kind, stages=stages, folder=folder,
                       started=time.monotonic(), move=move, cleanup=cleanup or [])  # fmt: skip
        await self._spawn(job)  # the first stage starts here, so a missing binary is raised
        self._jobs[job.id] = job
        asyncio.get_running_loop().create_task(self._watch(job))
        return self._view(job)

    async def _spawn(self, job: _Running) -> None:
        env = dict(os.environ)
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
        n = job.current
        with (
            (job.folder / f"stdout{n}").open("wb") as out,
            (job.folder / f"stderr{n}").open("wb") as err,
        ):
            try:
                job.proc = await asyncio.create_subprocess_exec(
                    self._settings.bin,
                    *job.stages[n].args,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    env=env,
                    start_new_session=True,  # its workers go down with it on cancel
                )
            except FileNotFoundError as e:
                raise RuntimeError(f"SASpro executable not found: {self._settings.bin}") from e

    async def _run_stages(self, job: _Running) -> None:
        while True:
            assert job.proc is not None
            job.code = await job.proc.wait()
            stage = job.stages[job.current]
            if job.cancelled or job.code != 0:
                return
            if stage.json_result and not (_json_object(self._out(job)) or {}).get("ok", True):
                job.code = 1
                return
            if stage.writes and not stage.writes.is_file():
                job.code, job.failure = 1, "SASpro exited cleanly but wrote no output file"
                return
            if job.current + 1 == len(job.stages):
                return
            job.current += 1
            await self._spawn(job)

    async def _watch(self, job: _Running) -> None:
        try:
            await asyncio.wait_for(self._run_stages(job), self._settings.job_timeout_seconds)
        except TimeoutError:
            job.cancelled = True
            if job.proc is not None:
                _signal_group(job.proc, signal.SIGKILL)
                await job.proc.wait()
        except Exception as e:  # a later stage could not be started
            job.code, job.failure = 1, str(e)
        if job.move:
            scratch, final = job.move
            if job.code == 0 and not job.cancelled and scratch.is_file():
                scratch.replace(final)
                with contextlib.suppress(Exception):
                    job.warnings = await asyncio.to_thread(imaging.sanity_warnings, final)
            else:
                scratch.unlink(missing_ok=True)
        for path in job.cleanup:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        job.ended = time.monotonic()
        job.done.set()

    async def get(self, job_id: str, wait_seconds: float) -> Job:
        job = self._find(job_id)
        if wait_seconds > 0 and not job.done.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(job.done.wait(), wait_seconds)
        return self._view(job)

    async def cancel(self, job_id: str) -> Job:
        """Ask the run to stop (Ctrl+C: SASpro finishes the frame in hand), then kill it."""
        job = self._find(job_id)
        if not job.done.is_set():
            job.cancelled = True
            if job.proc is not None:
                _signal_group(job.proc, signal.SIGINT)
            try:
                await asyncio.wait_for(job.done.wait(), CANCEL_GRACE_SECONDS)
            except TimeoutError:
                if job.proc is not None:
                    _signal_group(job.proc, signal.SIGKILL)
                await job.done.wait()
        return self._view(job)

    def list(self) -> list[Job]:
        return [self._view(j) for j in self._jobs.values()]

    def _find(self, job_id: str) -> _Running:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise ValueError(f"no such job: {job_id} (jobs do not survive a restart)") from None

    def _out(self, job: _Running) -> str:
        return _read(job.folder / f"stdout{job.current}")

    def _log(self, job: _Running) -> str:
        """Every stage's log so far. A cc stage's stdout is progress lines plus a few plain
        ones; a JSON stage's stdout is its result and stays out of the log."""
        parts: list[str] = []
        many = len(job.stages) > 1
        for n in range(job.current + 1):
            stage = job.stages[n]
            if many:
                parts.append(f"--- {n + 1}/{len(job.stages)} {stage.name}")
            if not stage.json_result:
                out = _read(job.folder / f"stdout{n}")
                parts += [ln for ln in re.split(r"[\r\n]+", out) if ln and "PROGRESS:" not in ln]
            parts.append(_read(job.folder / f"stderr{n}").strip())
        return "\n".join(p for p in parts if p)

    def _view(self, job: _Running) -> Job:
        log = self._log(job)
        seconds = round((job.ended or time.monotonic()) - job.started, 1)
        stage = job.stages[job.current]
        label = f"{job.current + 1}/{len(job.stages)} {stage.name}" if len(job.stages) > 1 else None
        progress = None
        if not stage.json_result:
            marks = re.findall(r"PROGRESS:\s*(\d+)%", self._out(job))
            progress = int(marks[-1]) if marks else None
        if not job.done.is_set():
            return Job(id=job.id, kind=job.kind, state="running", seconds=seconds, stage=label,
                       progress=progress, log_tail=log[-LOG_TAIL_CHARS:])  # fmt: skip
        result = _json_object(self._out(job)) if stage.json_result else None
        state: State = (
            "cancelled" if job.cancelled else ("succeeded" if job.code == 0 else "failed")
        )
        error = None
        if state == "failed":
            err = _read(job.folder / f"stderr{job.current}")
            lines = [ln.strip() for ln in err.splitlines() if ln.strip()]
            marked = [ln for ln in lines if ln.startswith(("ERROR:", "FAILED:"))]
            error = (marked or lines or [f"exit code {job.code}"])[-1]
            reported = (result or {}).get("errors")
            if isinstance(reported, list) and reported:
                error = "; ".join(str(e) for e in reported)[:1000]  # SASpro's own account
            elif isinstance((result or {}).get("error"), str):
                error = result["error"]
            if job.failure:
                error = job.failure
            if label:
                error = f"{stage.name}: {error}"
        outputs = _outputs(result)
        if job.move:
            outputs = [str(job.move[1])] if state == "succeeded" else []
        return Job(id=job.id, kind=job.kind, state=state, seconds=seconds,
                   stage=label if state != "succeeded" else None,
                   outputs=outputs, result=result, error=error, progress=progress,
                   warnings=job.warnings, log_tail=log[-LOG_TAIL_CHARS:])  # fmt: skip


def _signal_group(proc: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, sig)


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    if start < 0:
        return None
    try:
        value = json.loads(text[start:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _outputs(result: dict[str, Any] | None) -> list[str]:
    """Every "output" path in SASpro's result, wherever it sits (per group, per stack)."""
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("output", "outputs", "stacks"):  # quickstack, and the full pipeline
                    for item in value if isinstance(value, list) else [value]:
                        if isinstance(item, str) and item not in found:
                            found.append(item)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(result)
    return found
