"""The network side: token, workspace files, plain tool calls. No SASpro needed."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from saspro_mcp import http, paths, server
from saspro_mcp.config import Settings
from saspro_mcp.workspace import Workspace

pytestmark = pytest.mark.asyncio

TOKEN = "s3cret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
FAKE = Path(__file__).parent / "fake_saspro.py"


@pytest.fixture
def space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A server with a workspace as its only root, a token, and the fake SASpro."""
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(server.settings, "bin", str(FAKE))
    monkeypatch.setattr(server.settings, "roots", [])
    monkeypatch.setattr(server.settings, "workspace", root)
    monkeypatch.setattr(server.settings, "token", TOKEN)
    return root


@pytest_asyncio.fixture
async def client(space: Path) -> AsyncIterator[httpx.AsyncClient]:
    app = http.build_app(server.mcp, server.settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://saspro") as c:
        yield c


async def test_every_endpoint_needs_the_token(client: httpx.AsyncClient, space: Path) -> None:
    (space / "a.fits").write_text("x")
    for method, url in [
        ("GET", "/files"),
        ("GET", "/files/a.fits"),
        ("PUT", "/files/b.fits"),
        ("DELETE", "/files/a.fits"),
        ("GET", "/tools"),
        ("POST", "/tools/list_jobs"),
        ("POST", "/mcp"),
        ("GET", "/mcp"),
        ("GET", "/anything-else"),
    ]:
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}):
            r = await client.request(method, url, headers=headers, content=b"x")
            assert r.status_code == 401, (method, url, headers)
            assert r.headers["www-authenticate"] == "Bearer"
    assert (space / "a.fits").read_text() == "x" and not (space / "b.fits").exists()
    assert (await client.get("/healthz")).json() == {"ok": True}
    assert (await client.get("/files", headers=AUTH)).status_code == 200


async def test_a_loopback_server_may_run_without_a_token(
    space: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.settings, "token", None)
    app = http.build_app(server.mcp, server.settings)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        assert (await c.get("/files")).status_code == 200


async def test_settings_refuse_an_open_network_server(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(ValueError, match="TOKEN"):
        Settings(transport="streamable-http", workspace=ws, host="0.0.0.0").check()
    Settings(transport="streamable-http", workspace=ws, host="0.0.0.0", token="t").check()
    Settings(transport="streamable-http", workspace=ws, host="127.0.0.1").check()
    with pytest.raises(ValueError, match="not a directory"):
        Settings(transport="streamable-http", workspace=tmp_path / "missing", token="t").check()
    token_file = tmp_path / "token"
    token_file.write_text("from-file\n")
    assert Settings(token_file=token_file, token="ignored").bearer() == "from-file"
    token_file.write_text("")
    with pytest.raises(ValueError, match="empty"):
        Settings(token_file=token_file).bearer()


async def test_upload_download_delete(client: httpx.AsyncClient, space: Path) -> None:
    data = os.urandom(300_000)
    sha = hashlib.sha256(data).hexdigest()
    r = await client.put("/files/m33/in.fit", content=data, headers=AUTH)
    assert r.status_code == 201
    assert r.json() == {"name": "m33/in.fit", "bytes": len(data), "sha256": sha}
    assert (space / "m33" / "in.fit").read_bytes() == data

    r = await client.put(
        "/files/m33/in.fit", content=b"new", headers={**AUTH, "X-Content-SHA256": sha}
    )
    assert r.status_code == 422 and "does not match" in r.json()["error"]
    assert (space / "m33" / "in.fit").read_bytes() == data  # the old file is untouched
    assert [p.name for p in (space / "m33").iterdir()] == ["in.fit"]  # and nothing is left over

    r = await client.put("/files/m33/in.fit", content=b"new", headers=AUTH)
    assert r.status_code == 200 and (space / "m33" / "in.fit").read_bytes() == b"new"

    listing = (await client.get("/files", headers=AUTH)).json()
    assert listing["workspace"] == str(space.resolve())
    assert [(f["name"], f["bytes"]) for f in listing["files"]] == [("m33/in.fit", 3)]

    r = await client.get("/files/m33/in.fit", headers=AUTH)
    assert r.status_code == 200 and r.content == b"new"
    assert (await client.get("/files/m33/nope.fit", headers=AUTH)).status_code == 404
    assert (await client.delete("/files/m33/in.fit", headers=AUTH)).status_code == 204
    assert (await client.delete("/files/m33/in.fit", headers=AUTH)).status_code == 404
    assert (await client.put("/files/m33", content=b"x", headers=AUTH)).status_code == 409


async def test_upload_larger_than_the_limit_is_refused(
    client: httpx.AsyncClient, space: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.settings, "max_upload_bytes", 1000)
    r = await client.put("/files/big.fit", content=b"x" * 1001, headers=AUTH)
    assert r.status_code == 413

    async def chunks() -> AsyncIterator[bytes]:  # no Content-Length: caught while streaming
        for _ in range(3):
            yield b"x" * 500

    r = await client.put("/files/big.fit", content=chunks(), headers=AUTH)
    assert r.status_code == 413
    assert list(space.iterdir()) == []


@pytest.mark.parametrize(
    "name",
    [
        "../outside.fit",
        "a/../../outside.fit",
        "%2e%2e/outside.fit",
        "/etc/passwd",
        ".hidden.fit",
        "a/.b/c.fit",
        "a\\b.fit",
    ],
)
async def test_names_that_leave_the_workspace_are_refused(
    client: httpx.AsyncClient, space: Path, name: str
) -> None:
    outside = space.parent / "outside.fit"
    outside.write_text("keep")
    for method in ("PUT", "GET", "DELETE"):
        # httpx would tidy "a/../.." away before sending; send the path as written.
        url = httpx.URL("http://saspro", raw_path=f"/files/{name}".encode())
        r = await client.request(method, url, content=b"x", headers=AUTH)
        assert r.status_code in (400, 404), (method, name, r.status_code)
    assert outside.read_text() == "keep"
    assert [p.name for p in space.parent.iterdir() if p.name != "workspace"] == ["outside.fit"]
    assert not any(space.rglob("*.fit"))


async def test_a_link_out_of_the_workspace_is_refused(
    client: httpx.AsyncClient, space: Path
) -> None:
    secret = space.parent / "secret.fit"
    secret.write_text("secret")
    (space / "link.fit").symlink_to(secret)
    (space / "dir").symlink_to(space.parent)
    assert (await client.get("/files/link.fit", headers=AUTH)).status_code == 400
    assert (await client.get("/files/dir/secret.fit", headers=AUTH)).status_code == 400
    r = await client.put("/files/dir/new.fit", content=b"x", headers=AUTH)
    assert r.status_code == 400 and not (space.parent / "new.fit").exists()
    r = await client.post(
        "/tools/run_tool",
        json={"tool": "abe", "input": "link.fit", "output": "o.tif"},
        headers=AUTH,
    )
    assert r.status_code == 200 and not r.json()["ok"] and "outside" in r.json()["error"]


async def test_tools_take_workspace_names(client: httpx.AsyncClient, space: Path) -> None:
    await client.put("/files/m33/in.fit", content=b"input", headers=AUTH)
    r = await client.post(
        "/tools/run_tool",
        json={"tool": "abe", "input": "m33/in.fit", "output": "m33/out/abe.tif"},
        headers=AUTH,
    )
    body = r.json()
    assert r.status_code == 200 and body["ok"], body
    assert body["output"] == str(space.resolve() / "m33" / "out" / "abe.tif")  # folder was made
    assert (await client.get("/files/m33/out/abe.tif", headers=AUTH)).content == b"result"

    # an absolute path inside the workspace works too, and one outside it does not
    r = await client.post(
        "/tools/run_tool",
        json={"tool": "abe", "input": body["output"], "output": "m33/again.tif"},
        headers=AUTH,
    )
    assert r.json()["ok"]
    r = await client.post(
        "/tools/run_tool",
        json={"tool": "abe", "input": "/etc/hostname", "output": "m33/x.tif"},
        headers=AUTH,
    )
    assert not r.json()["ok"] and "outside the allowed directories" in r.json()["error"]
    r = await client.post(
        "/tools/run_tool",
        json={"tool": "abe", "input": "m33/in.fit", "output": "../escaped.tif"},
        headers=AUTH,
    )
    assert not r.json()["ok"] and not (space.parent / "escaped.tif").exists()


async def test_a_job_over_http(client: httpx.AsyncClient, space: Path) -> None:
    await client.put("/files/in.fits", content=b"input", headers=AUTH)
    r = await client.post(
        "/tools/start_process",
        json={"recipe": "osc_quick", "input": "in.fits", "output": "done.tif"},
        headers=AUTH,
    )
    assert r.status_code == 200, r.text
    job = r.json()
    r = await client.post(
        "/tools/get_job", json={"job_id": job["id"], "wait_seconds": 20}, headers=AUTH
    )
    done = r.json()
    assert done["state"] == "succeeded", done
    assert done["outputs"] == [str(space.resolve() / "done.tif")]
    assert (await client.get("/files/done.tif", headers=AUTH)).status_code == 200
    names = [f["name"] for f in (await client.get("/files", headers=AUTH)).json()["files"]]
    assert names == ["done.tif", "in.fits"]  # the job's intermediates are gone


async def test_tool_calls_report_bad_requests(client: httpx.AsyncClient, space: Path) -> None:
    r = await client.post("/tools/nope", json={}, headers=AUTH)
    assert r.status_code == 404
    r = await client.post("/tools/get_job", json={"job_id": "x", "wait_seconds": 500}, headers=AUTH)
    assert r.status_code == 422
    assert r.json()["details"][0]["argument"] == "wait_seconds"
    r = await client.post("/tools/get_job", json={"job": "x"}, headers=AUTH)
    assert r.status_code == 422
    r = await client.post("/tools/get_job", json={"job_id": "nope"}, headers=AUTH)
    assert r.status_code == 400 and "nope" in r.json()["error"]
    r = await client.post("/tools/list_jobs", content=b"not json", headers=AUTH)
    assert r.status_code == 400
    r = await client.post("/tools/list_jobs", json=[1], headers=AUTH)
    assert r.status_code == 400
    r = await client.post("/tools/list_jobs", headers=AUTH)  # no body at all is no arguments
    assert r.status_code == 200 and isinstance(r.json(), list)
    tools = (await client.get("/tools", headers=AUTH)).json()["tools"]
    assert "start_process" in tools and tools["get_job"].startswith("A job's state")


async def test_only_so_many_jobs_at_once(
    client: httpx.AsyncClient, space: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.settings, "max_running_jobs", 1)
    (space / "slow.fits").write_text("x")
    (space / "in.fits").write_text("x")
    body = {"operation": "sharpen", "input": "slow.fits", "output": "a.fits"}
    first = (await client.post("/tools/start_cosmic_clarity", json=body, headers=AUTH)).json()
    r = await client.post(
        "/tools/start_cosmic_clarity",
        json={"operation": "sharpen", "input": "in.fits", "output": "b.fits"},
        headers=AUTH,
    )
    assert r.status_code == 400 and r.json()["error"].startswith("busy: 1 job running")
    await client.post("/tools/cancel_job", json={"job_id": first["id"]}, headers=AUTH)
    r = await client.post(
        "/tools/start_cosmic_clarity",
        json={"operation": "sharpen", "input": "in.fits", "output": "b.fits"},
        headers=AUTH,
    )
    assert r.status_code == 200
    done = await server.get_job(r.json()["id"], wait_seconds=20)
    assert done.state == "succeeded"


async def test_no_workspace_means_no_files_and_no_relative_names(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.settings, "workspace", None)
    app = http.build_app(server.mcp, server.settings)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        assert (await c.get("/files")).status_code == 404
        assert (await c.put("/files/a.fit", content=b"x")).status_code == 404
    with pytest.raises(paths.PathRefused, match="must be absolute"):
        paths.resolve("in.fits", server.settings.where)


async def test_sweep_removes_only_what_is_old(tmp_path: Path) -> None:
    ws = Workspace(tmp_path, max_age_hours=1)
    old, new, hidden = tmp_path / "old/a.fit", tmp_path / "new/b.fit", tmp_path / "old/.x.upload"
    for p in (old, new, hidden):
        p.parent.mkdir(exist_ok=True)
        p.write_text("x")
    long_ago = time.time() - 2 * 3600
    for p in (old, hidden, old.parent):
        os.utime(p, (long_ago, long_ago))
    assert ws.sweep() == 2
    assert not old.exists() and not hidden.exists() and new.exists()
    os.utime(old.parent, (long_ago, long_ago))
    ws.sweep()
    assert not old.parent.exists() and new.parent.exists()
