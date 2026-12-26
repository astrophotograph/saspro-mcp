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
| `start_process` | A linear stack to a finished image in one background job: a recipe's linear steps, Cosmic Clarity sharpen, the stretch, Cosmic Clarity denoise |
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
| `SASPRO_MCP_TIMEOUT_SECONDS` | `1800` | Per SASpro run |

With `streamable-http` the server refuses to start unless `SASPRO_MCP_ROOTS` is set. It
has no authentication of its own: put it behind the mesh and an authenticating proxy, and
do not bind it to a public address.

## Recipes

The order was worked out on a real one-shot-colour galaxy stack:

- Stretch colour images with `linked: true`. The default unlinked stretch pulls every
  channel to the same median and undoes the colour calibration.
- After SPCC, Remove Green is unnecessary, and after a stretch it tints the sky.
- Background Neutralization after SPCC halves the leftover sky colour offset.
- Gradient removal (`abe`) blew up on a frame filled by a bright nebula (Seestar M42):
  `run_recipe(..., gradient_removal=false)` swaps it for `pedestal`. Results carry
  `warnings` when the output looks wrong (samples outside 0..1, a black or white channel).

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
