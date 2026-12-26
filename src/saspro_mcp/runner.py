"""Run setiastrosuitepro's command line and read back what it says."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .models import ToolInfo

LOG_TAIL_CHARS = 2000


@dataclass(frozen=True)
class Completed:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def json(self) -> dict[str, Any] | None:
        """stdout as a JSON object: SASpro's --json prints exactly one, or nothing on error."""
        start = self.stdout.find("{")
        if start < 0:
            return None
        try:
            value = json.loads(self.stdout[start:])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    def error(self) -> str:
        """The last ERROR/FAILED line SASpro printed, else the last line of output."""
        text = (self.stderr + "\n" + self.stdout).strip()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if ln.startswith(("ERROR:", "FAILED:")):
                return ln.split(":", 1)[1].strip()
        return lines[-1] if lines else f"exit code {self.returncode}"

    def log_tail(self) -> str:
        return (self.stderr + "\n" + self.stdout).strip()[-LOG_TAIL_CHARS:]


async def run(settings: Settings, args: list[str]) -> Completed:
    """Run `setiastrosuitepro ARGS` with no display, killing it at the timeout."""
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        proc = await asyncio.create_subprocess_exec(
            settings.bin,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
    except FileNotFoundError:
        return Completed(127, "", f"ERROR: SASpro executable not found: {settings.bin}")
    try:
        out, err = await asyncio.wait_for(proc.communicate(), settings.timeout_seconds)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return Completed(124, "", f"ERROR: timed out after {settings.timeout_seconds:.0f}s")
    return Completed(
        proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")
    )


_TOOL_LINE = re.compile(r"^  (\S+)\s{2,}(\S.*)$")


def parse_tool_list(text: str) -> list[ToolInfo]:
    """Parse `process list`: an id at two spaces, then wrapped summary and alias lines."""
    tools: list[ToolInfo] = []
    summary: list[str] = []
    aliases: list[str] = []
    name: str | None = None
    in_aliases = False

    def flush() -> None:
        if name is not None:
            names = [a.strip() for a in " ".join(aliases).split(",") if a.strip()]
            tools.append(ToolInfo(id=name, summary=" ".join(summary), aliases=names))

    for line in text.splitlines():
        m = _TOOL_LINE.match(line)
        if m:
            flush()
            name, summary, aliases, in_aliases = m.group(1), [m.group(2).strip()], [], False
        elif name is not None and line.startswith("   ") and line.strip():
            part = line.strip()
            if part.startswith("aliases:"):
                in_aliases = True
                part = part.removeprefix("aliases:").strip()
            (aliases if in_aliases else summary).append(part)
        elif name is not None and not line.startswith(" ") and line.strip():
            break  # the "Also: ... pipeline" footer
    flush()
    return tools
