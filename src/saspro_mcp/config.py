"""Settings, read from SASPRO_MCP_* environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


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

    def check(self) -> None:
        """Refuse a network transport that could read and write anywhere."""
        if self.transport != "stdio" and not self.roots:
            raise ValueError(
                "SASPRO_MCP_ROOTS must name at least one directory when the transport is "
                f"{self.transport}: a network server must not have the whole filesystem."
            )
