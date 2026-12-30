"""Settings, read from SASPRO_MCP_* environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from .paths import Where

LOOPBACK = ("127.0.0.1", "localhost", "::1")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SASPRO_MCP_")

    bin: str = Field(
        default="setiastrosuitepro",
        description="The setiastrosuitepro executable: a name on PATH or a full path.",
    )
    roots: Annotated[list[Path], NoDecode] = Field(
        default_factory=list,
        description="Directories image paths must sit inside (':'-separated). "
        "Empty means anywhere, which is only accepted on stdio.",
    )
    workspace: Path | None = Field(
        default=None,
        description="A directory clients upload to and download from over HTTP (/files). "
        "It is one of the roots, and a path that is not absolute is a name inside it.",
    )
    workspace_max_age_hours: float = Field(
        default=168.0, gt=0, description="Workspace files older than this are removed."
    )
    max_upload_bytes: int = Field(
        default=4 * 1024**3, gt=0, description="Largest file /files accepts."
    )
    token: str | None = Field(
        default=None, description="The bearer token HTTP clients must send. Prefer token_file."
    )
    token_file: Path | None = Field(
        default=None, description="A file holding the bearer token (its first line)."
    )
    max_running_jobs: int = Field(
        default=0, ge=0, description="Background jobs allowed at once; 0 means no limit."
    )
    timeout_seconds: float = Field(default=1800.0, gt=0)
    job_timeout_seconds: float = Field(
        default=43200.0, gt=0, description="Upper limit for one stacking job."
    )
    transport: Literal["stdio", "streamable-http"] = "stdio"
    host: str = "127.0.0.1"
    port: int = 8765

    @field_validator("roots", mode="before")
    @classmethod
    def _split_roots(cls, value: object) -> object:
        if isinstance(value, str):
            return [Path(p).expanduser() for p in value.split(":") if p]
        return value

    @property
    def where(self) -> Where:
        """Where image paths may be: the roots, with the workspace among them."""
        if self.workspace is None:
            return Where(roots=list(self.roots))
        workspace = self.workspace.expanduser()
        return Where(roots=[*self.roots, workspace], base=workspace)

    def bearer(self) -> str | None:
        """The token HTTP clients must present, or None when none is configured."""
        if self.token_file is not None:
            lines = self.token_file.expanduser().read_text().splitlines()
            token = lines[0].strip() if lines else ""
            if not token:
                raise ValueError(f"SASPRO_MCP_TOKEN_FILE is empty: {self.token_file}")
            return token
        return self.token or None

    def check(self) -> None:
        """Refuse a network server that could read and write anywhere, or that anyone on
        the network could use."""
        if self.transport == "stdio":
            return
        if not self.where.roots:
            raise ValueError(
                "SASPRO_MCP_ROOTS or SASPRO_MCP_WORKSPACE must name a directory when the "
                f"transport is {self.transport}: a network server must not have the whole "
                "filesystem."
            )
        if self.workspace is not None and not self.workspace.expanduser().is_dir():
            raise ValueError(f"SASPRO_MCP_WORKSPACE is not a directory: {self.workspace}")
        if self.bearer() is None and self.host not in LOOPBACK:
            raise ValueError(
                "SASPRO_MCP_TOKEN_FILE (or SASPRO_MCP_TOKEN) must be set when the server "
                f"listens on {self.host}: only a loopback address may run without a token."
            )
