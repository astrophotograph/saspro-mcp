# saspro-mcp

An MCP server that lets an agent process astrophotography images with
[Seti Astro Suite Pro](https://github.com/setiastro/setiastrosuitepro), headlessly.

It holds no image-processing code. Each tool runs SASpro's own command line
(`setiastrosuitepro process | solve`) as a subprocess and returns its JSON result, so a
setting gives the same pixels here as in the app.

## Tools

| Tool | What it does |
|---|---|
| `list_tools` | SASpro's headless processing tools, one line each |
| `tool_help` | One tool's options, ranges and preset keys |
| `spcc_curves` | Camera, sensor and filter names SPCC accepts on this machine |
| `run_tool` | One tool on one image |
| `run_pipeline` | Several tools in order, one output |
| `list_recipes` / `run_recipe` | Tested step sequences (`osc_broadband`, `osc_quick`, `mono_stretch`) |
| `stack_plan` | What stacking a set of raw frames would make, without stacking |
| `start_stack` / `get_job` / `cancel_job` / `list_jobs` | Stack raw frames as a background job (`quick`: Quick Stack; `full`: the Stacking Suite pipeline, which needs SASpro's torch runtime, CPU or GPU) |
| `start_cosmic_clarity` | Cosmic Clarity (AI4) sharpen, denoise or both, as a background job with percent done; needs SASpro's torch runtime and its AI4 models |
| `start_process` | A linear stack to a finished image in one background job: a recipe's linear steps, Cosmic Clarity sharpen, the stretch, Cosmic Clarity denoise. With `stretch=false` (and `denoise=false`) the calibrated, sharpened image comes back still linear, for a caller that stretches it itself |
| `plate_solve` | Solve an image, write a copy with WCS |
| `image_info` | Size, per-channel statistics, linear or not, FITS keywords, solved or not |
| `preview` | A small JPEG to look at (display-stretched when the image is linear) |

Outputs never replace the input, and an existing output is replaced only with
`overwrite=true`.

## Setup

SASpro must be installed where the server runs, with its Gaia library if you want
plate solving or SPCC (XP spectral bands for SPCC, the astrometry tier for solving).

```sh
uv sync
SASPRO_MCP_BIN=/path/to/setiastrosuitepro uv run saspro-mcp        # stdio
```

| Variable | Default | Meaning |
|---|---|---|
| `SASPRO_MCP_BIN` | `setiastrosuitepro` | The SASpro executable |
| `SASPRO_MCP_ROOTS` | (none) | `:`-separated directories image paths must be inside |
| `SASPRO_MCP_TRANSPORT` | `stdio` | `stdio` or `streamable-http` |
| `SASPRO_MCP_HOST` / `SASPRO_MCP_PORT` | `127.0.0.1` / `8765` | For `streamable-http` |
| `SASPRO_MCP_WORKSPACE` | (none) | The directory `/files` serves; also a root |
| `SASPRO_MCP_TOKEN_FILE` | (none) | File holding the bearer token (first line) |
| `SASPRO_MCP_TOKEN` | (none) | The token itself; prefer the file |
| `SASPRO_MCP_MAX_UPLOAD_BYTES` | 4 GiB | Largest file `/files` accepts |
| `SASPRO_MCP_WORKSPACE_MAX_AGE_HOURS` | `168` | Workspace files older than this are removed |
| `SASPRO_MCP_MAX_RUNNING_JOBS` | `0` | Background jobs at once; 0 is no limit |
| `SASPRO_MCP_TIMEOUT_SECONDS` | `1800` | Per SASpro run |

## As a network service

With `SASPRO_MCP_TRANSPORT=streamable-http` the server is for clients on other machines:
SASpro and its GPU are on one host, the images somewhere else. It refuses to start
without a root or a workspace, and without a token unless it listens on loopback.

Every request needs `Authorization: Bearer <token>`; only `GET /healthz` is open. The
server speaks plain HTTP: put TLS in front of it (a reverse proxy) and listen on an
address only that proxy and your own network reach.

| Endpoint | What it does |
|---|---|
| `POST /mcp` | The MCP endpoint (streamable HTTP), for MCP clients |
| `PUT /files/<name>` | Upload into the workspace. Streams to disk; `201` new, `200` replaced. Answers `{name, bytes, sha256}`. Send `X-Content-SHA256` to have it checked (`422` on mismatch, nothing kept) |
| `GET /files/<name>` | Download |
| `DELETE /files/<name>` | Remove (`204`) |
| `GET /files` | `{workspace, files: [{name, bytes, modified}]}` |
| `GET /tools` | Tool names with their one-line summaries |
| `POST /tools/<name>` | Call a tool: the body is a JSON object of its arguments, the answer its result as JSON (`preview` answers a JPEG). `400 {"error"}` when the tool refuses, `422` with `details` for bad arguments |

A `<name>` is a path inside the workspace, such as `m33/in.fit`: no leading slash, no
`..`, no part starting with a dot. Tools take the same names wherever they take a path
(an absolute path inside the workspace works too), and make an output's folder if it is
missing. Results give absolute server paths; `GET /files` gives the workspace's own path
if you need to turn one back into a name. Files a week old are removed.

`/tools/<name>` is there so a script or a service can use the server without an MCP
client:

```sh
B=https://saspro.example.net; H="Authorization: Bearer $(cat token)"
curl -H "$H" -T stack.fit "$B/files/m33/in.fit"
curl -H "$H" -X POST "$B/tools/start_process" -d '{"recipe": "osc_broadband",
  "input": "m33/in.fit", "output": "m33/out.tif",
  "osc_camera": "ZWO Seestar S30 (UV/IR-cut filter)"}'          # -> {"id": "ab12…", …}
curl -H "$H" -X POST "$B/tools/get_job" -d '{"job_id": "ab12…", "wait_seconds": 55}'
curl -H "$H" -o out.tif "$B/files/m33/out.tif"
```

An MCP client connects to `$B/mcp` with the same header, for example
`claude mcp add --transport http saspro $B/mcp --header "Authorization: Bearer …"`.

`deploy/saspro-mcp.service` is a systemd user unit for it, with its settings in
`deploy/saspro-mcp.env.example`. Jobs live in the server process: a restart ends them.

## Recipes

The order was worked out on a real one-shot-colour galaxy stack:

- Stretch colour images with `linked: true`. The default unlinked stretch pulls every
  channel to the same median and undoes the colour calibration.
- After SPCC, Remove Green is unnecessary, and after a stretch it tints the sky.
- Background Neutralization after SPCC halves the leftover sky colour offset.
- Gradient removal (`abe`) blew up on a frame filled by a bright nebula (Seestar M42):
  `run_recipe(..., gradient="off")` (or the older `gradient_removal=false`) swaps it for
  `pedestal`. Results carry `warnings` when the output looks wrong (samples outside 0..1,
  a black or white channel).
- `abe`'s default model (a degree-2 polynomial plus a local surface) follows faint
  extended nebulosity as if it were sky and subtracts it: on three stacks (M 45, IC 2169,
  NGC 1499) 18 to 29 percent of the faint signal was left. `gradient="plane"` fits a
  tilted plane only (`{"degree": 1, "rbf": false}`): enough for a light-pollution slope,
  34 to 56 percent left. Without any removal: 58 to 81 percent. Dropping only the local
  surface did not help. `run_recipe` and `start_process` both take `gradient`.

## Cosmic Clarity

Measured on a 6-megapixel colour stack, CPU only (32 threads): sharpen about 100 s,
denoise about 370 s, both about 530 s. Sharpen the linear image after colour calibration.
Denoise after the stretch: denoising first halved the linear sky noise, but after
`stat_stretch` the result was only 5% quieter than no denoise at all, while denoising
the stretched image halved the final noise. The models (2.8 GB) come from SASpro's own
downloader (Preferences, AI Models, in the app). Cosmic Clarity 5 (`--ai-version AI5`)
needs a licence key and is not wrapped.

## Development

```sh
uv run pytest          # uses tests/fake_saspro.py, no SASpro needed
uv run ruff check . && uv run ruff format .
```

## License

AGPL-3.0-or-later. SASpro itself is GPL-3.0 and is run as a separate program.
