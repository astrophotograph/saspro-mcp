"""What a network server adds beside the MCP endpoint.

- A bearer token on every request (MCP, files and tools alike); only /healthz is open.
- /files: the workspace, so a client on another machine can hand an image over and take
  the result back. Images are tens to hundreds of megabytes: they travel here as plain
  HTTP bodies, never inside a tool call.
- /tools/<name>: any tool called with a JSON object of its arguments, answered with its
  result as JSON. The same functions the MCP endpoint serves, for a client that has curl
  or an HTTP library and no MCP client.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import inspect
import json
import uuid
from collections.abc import Callable
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Image
from pydantic import ValidationError, validate_call
from pydantic_core import to_jsonable_python
from starlette.datastructures import Headers
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from .config import Settings
from .paths import PathRefused
from .workspace import Sweeper, Workspace

OPEN_PATHS = ("/healthz",)
MAX_TOOL_BODY_BYTES = 1024 * 1024


class BearerAuth:
    """Lets a request through only with `Authorization: Bearer <token>`. With no token
    configured (a loopback server) everything passes."""

    def __init__(self, app: ASGIApp, token: str | None) -> None:
        self.app = app
        self.token = token.encode() if token else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or self.token is None:
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":  # nothing here speaks websocket
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["path"] in OPEN_PATHS or self._allowed(scope):
            await self.app(scope, receive, send)
            return
        refusal = JSONResponse(
            {"error": "missing or wrong bearer token"},
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await refusal(scope, receive, send)

    def _allowed(self, scope: Scope) -> bool:
        scheme, _, given = Headers(scope=scope).get("authorization", "").partition(" ")
        assert self.token is not None
        return scheme.lower() == "bearer" and hmac.compare_digest(
            given.strip().encode(), self.token
        )


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


class _TooLarge(Exception):
    pass


def register(mcp: MCPServer, settings: Settings, tools: dict[str, Callable[..., Any]]) -> None:
    """Add the routes to the MCP server's HTTP app. `settings` is read on each request."""
    sweeper = Sweeper()
    validated: dict[str, Callable[..., Any]] = {}

    def workspace() -> Workspace | None:
        if settings.workspace is None:
            return None
        ws = Workspace(settings.workspace, settings.workspace_max_age_hours)
        sweeper.due(ws)
        return ws

    no_workspace = "this server has no workspace (SASPRO_MCP_WORKSPACE is not set)"

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(request: Request) -> Response:
        return JSONResponse({"ok": True})

    @mcp.custom_route("/files", methods=["GET"])
    async def list_files(request: Request) -> Response:
        ws = workspace()
        if ws is None:
            return _error(404, no_workspace)
        files = await asyncio.to_thread(ws.files)
        return JSONResponse({"workspace": str(ws.root), "files": to_jsonable_python(files)})

    @mcp.custom_route("/files/{name:path}", methods=["GET", "PUT", "DELETE"])
    async def file(request: Request) -> Response:
        ws = workspace()
        if ws is None:
            return _error(404, no_workspace)
        name = request.path_params["name"]
        try:
            path = ws.path(name)
        except PathRefused as e:
            return _error(400, str(e))
        if request.method == "PUT":
            return await _upload(request, ws, name)
        if not path.is_file():
            return _error(404, f"no such file: {name}")
        if request.method == "DELETE":
            path.unlink()
            return Response(status_code=204)
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    async def _upload(request: Request, ws: Workspace, name: str) -> Response:
        dst = ws.path(name)
        if dst.is_dir():
            return _error(409, f"that name is a folder: {name}")
        limit = settings.max_upload_bytes
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            return _error(413, f"larger than this server accepts ({limit} bytes)")
        expected = request.headers.get("x-content-sha256", "").strip().lower()
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Written beside its final name and moved into place only when whole and checked,
        # so a broken upload never leaves half a file under the name a tool would read.
        scratch = dst.with_name(f".{dst.name}.upload-{uuid.uuid4().hex[:8]}")
        digest, size = hashlib.sha256(), 0
        existed = dst.exists()
        try:
            with scratch.open("wb") as out:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise _TooLarge
                    digest.update(chunk)
                    out.write(chunk)
            if expected and expected != digest.hexdigest():
                return _error(
                    422,
                    "X-Content-SHA256 does not match what arrived "
                    f"({digest.hexdigest()}, {size} bytes)",
                )
            scratch.replace(dst)
        except _TooLarge:
            return _error(413, f"larger than this server accepts ({limit} bytes)")
        except ClientDisconnect:
            return Response(status_code=400)
        finally:
            scratch.unlink(missing_ok=True)
        body = {"name": ws.name(dst), "bytes": size, "sha256": digest.hexdigest()}
        return JSONResponse(body, status_code=200 if existed else 201)

    @mcp.custom_route("/tools", methods=["GET"])
    async def tool_names(request: Request) -> Response:
        listed = {n: (inspect.getdoc(fn) or "").split("\n\n")[0] for n, fn in tools.items()}
        return JSONResponse({"tools": listed})

    @mcp.custom_route("/tools/{name}", methods=["POST"])
    async def call_tool(request: Request) -> Response:
        name = request.path_params["name"]
        fn = tools.get(name)
        if fn is None:
            return _error(404, f"no such tool: {name} (GET /tools lists them)")
        workspace()  # a tool call is a request too: keep the sweep going
        raw = await request.body()
        if len(raw) > MAX_TOOL_BODY_BYTES:
            return _error(413, "tool arguments are a small JSON object; files go to /files")
        try:
            args = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as e:
            return _error(400, f"body is not JSON: {e}")
        if not isinstance(args, dict):
            return _error(400, "body must be a JSON object of the tool's arguments")
        checked = validated.setdefault(name, validate_call(fn))
        try:
            if inspect.iscoroutinefunction(fn):
                result = await checked(**args)
            else:  # image_info and preview read whole images: keep them off the event loop
                result = await asyncio.to_thread(lambda: checked(**args))
        except ValidationError as e:
            problems = [
                {"argument": ".".join(map(str, err["loc"])), "problem": err["msg"]}
                for err in e.errors(include_url=False, include_context=False)
            ]
            return JSONResponse({"error": "bad arguments", "details": problems}, status_code=422)
        except (ValueError, RuntimeError, OSError) as e:
            return _error(400, str(e) or type(e).__name__)
        if isinstance(result, Image):
            content = result.to_image_content()
            return Response(base64.b64decode(content.data), media_type=content.mime_type)
        return JSONResponse(to_jsonable_python(result))


def build_app(mcp: MCPServer, settings: Settings) -> ASGIApp:
    """The HTTP app: the MCP endpoint at /mcp plus the routes above, all behind the token."""
    return BearerAuth(mcp.streamable_http_app(host=settings.host), settings.bearer())
