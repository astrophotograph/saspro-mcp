"""Long SASpro runs (stacking) as background jobs: start one, poll it, cancel it.

A job is one setiastrosuitepro subprocess. Its stdout (the --json result) and stderr (the
progress log) go to files in a private temp folder, so a poll can show the log so far.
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
    progress: int | None = Field(
        default=None, description="Percent done, for jobs that report it (Cosmic Clarity)."
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Signs that a written image is wrong (NaN, out-of-range, a flat channel).",
    )
    log_tail: str = Field(default="", description="The end of the progress log so far.")


@dataclass
class _Running:
    id: str
    kind: str
    proc: asyncio.subprocess.Process
    folder: Path
    started: float
    ended: float | None = None
    cancelled: bool = False
    # (scratch, final): the run writes scratch; it becomes final only if the run succeeds.
    move: tuple[Path, Path] | None = None
    warnings: list[str] = field(default_factory=list)
    done: asyncio.Event = field(default_factory=asyncio.Event)


class JobManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._jobs: dict[str, _Running] = {}

    async def start(self, kind: str, args: list[str], move: tuple[Path, Path] | None = None) -> Job:
        folder = Path(tempfile.mkdtemp(prefix="saspro-mcp-job-"))
        env = dict(os.environ)
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
        with (folder / "stdout").open("wb") as out, (folder / "stderr").open("wb") as err:
            try:
                proc = await asyncio.create_subprocess_exec(
                    self._settings.bin,
                    *args,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    env=env,
                    start_new_session=True,  # its workers go down with it on cancel
                )
            except FileNotFoundError as e:
                raise RuntimeError(f"SASpro executable not found: {self._settings.bin}") from e
        job = _Running(id=uuid.uuid4().hex[:10], kind=kind, proc=proc, folder=folder,
                       started=time.monotonic(), move=move)  # fmt: skip
        self._jobs[job.id] = job
        asyncio.get_running_loop().create_task(self._watch(job))
        return self._view(job)

    async def _watch(self, job: _Running) -> None:
        try:
            await asyncio.wait_for(job.proc.wait(), self._settings.job_timeout_seconds)
        except TimeoutError:
            job.cancelled = True
            _signal_group(job.proc, signal.SIGKILL)
            await job.proc.wait()
        if job.move:
            scratch, final = job.move
            if job.proc.returncode == 0 and not job.cancelled and scratch.is_file():
                scratch.replace(final)
                with contextlib.suppress(Exception):
                    job.warnings = await asyncio.to_thread(imaging.sanity_warnings, final)
            else:
                scratch.unlink(missing_ok=True)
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
            _signal_group(job.proc, signal.SIGINT)
            try:
                await asyncio.wait_for(job.done.wait(), CANCEL_GRACE_SECONDS)
            except TimeoutError:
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

    def _view(self, job: _Running) -> Job:
        log = _read(job.folder / "stderr")
        out = _read(job.folder / "stdout")
        progress = None
        if job.move:  # Cosmic Clarity: no JSON; progress lines on stdout, \r-separated
            marks = re.findall(r"PROGRESS:\s*(\d+)%", out)
            progress = int(marks[-1]) if marks else None
            plain = [ln for ln in re.split(r"[\r\n]+", out) if ln and "PROGRESS:" not in ln]
            log = "\n".join([*plain, log]).strip()
        seconds = round((job.ended or time.monotonic()) - job.started, 1)
        if not job.done.is_set():
            return Job(id=job.id, kind=job.kind, state="running", seconds=seconds,
                       progress=progress, log_tail=log[-LOG_TAIL_CHARS:])  # fmt: skip
        result = None if job.move else _json_object(out)
        code = job.proc.returncode
        ok = code == 0 and bool((result or {}).get("ok", True))
        state: State = "cancelled" if job.cancelled else ("succeeded" if ok else "failed")
        error = None
        if state == "failed":
            lines = [ln.strip() for ln in log.splitlines() if ln.strip()]
            marked = [ln for ln in lines if ln.startswith(("ERROR:", "FAILED:"))]
            error = (marked or lines or [f"exit code {code}"])[-1]
            reported = (result or {}).get("errors")
            if isinstance(reported, list) and reported:
                error = "; ".join(str(e) for e in reported)[:1000]  # SASpro's own account
        outputs = _outputs(result)
        if job.move and state == "succeeded":
            if job.move[1].is_file():
                outputs = [str(job.move[1])]
            else:
                state, error = "failed", "SASpro exited cleanly but wrote no output file"
        return Job(id=job.id, kind=job.kind, state=state, seconds=seconds,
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
