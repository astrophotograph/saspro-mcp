#!/usr/bin/env python3
"""Stands in for setiastrosuitepro in tests: same arguments, same output shapes."""

import json
import os
import sys

LIST = """Tools (setiastrosuitepro process TOOL --help for each one's options):

  abe                     Automatic Background Extraction: fit and remove a
                          smooth background gradient.
                          aliases: automatic_background_extraction,
                          background_extraction
  clahe                   CLAHE: contrast-limited adaptive histogram
                          equalisation.
  stat_stretch            Statistical Stretch: stretch to a target background
                          median, with optional highlight compression.
                          aliases: statistical_stretch, statstretch, stretch

Also: setiastrosuitepro process pipeline --steps STEPS.json -i IN -o OUT
"""


def opt(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def main() -> int:
    a = sys.argv[1:]
    if os.environ.get("FAKE_SASPRO_LOG"):  # one line of argv per run, for tests of chains
        with open(os.environ["FAKE_SASPRO_LOG"], "a") as f:
            f.write(json.dumps(a) + "\n")
    if a[:2] == ["process", "list"]:
        print(LIST, end="")
        return 0
    if a[:2] == ["process", "pipeline"]:
        steps = json.loads(opt(a, "--steps"))
        print("some log line before the json")
        if any(s["command_id"] == "explode" for s in steps):
            print("   FAILED: Explode: it exploded", file=sys.stderr)
            return 1
        out = opt(a, "-o")
        with open(out, "w") as f:
            f.write("result")
        print(
            json.dumps(
                {
                    "input": opt(a, "-i"),
                    "output": out,
                    "ok": True,
                    "steps": steps,
                    "shape": [10, 20, 3],
                    "bit_depth": "32-bit floating point",
                    "seconds": 0.5,
                    "overwrite": "--overwrite" in a,
                },
                indent=2,
            )
        )
        return 0
    if a[:1] in (["quickstack"], ["stack"]):
        import time

        frames = a[
            a.index("-i") + 1 : next(i for i, x in enumerate(a) if x.startswith("-") and i > 1)
        ]
        if "--list" in a:
            print(
                json.dumps(
                    {
                        "groups": [{"target": "M 1", "frames": 3, "name": "QS_M1"}],
                        "inputs": frames,
                        "argv": a,
                    }
                )
            )
            return 0
        print("   stacking…", file=sys.stderr, flush=True)
        if any("slow" in f for f in frames):
            time.sleep(60)
        if any("broken" in f for f in frames):
            print("ERROR: no frames could be aligned", file=sys.stderr)
            return 1
        out_dir = opt(a, "-o")
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, "QS_M1.fit")
        with open(out, "w") as f:
            f.write("stack")
        if a[0] == "stack":  # the full pipeline names its files under "stacks"
            result = {"ok": True, "stacks": [out], "errors": [], "argv": a}
        else:
            result = {"ok": True, "groups": [{"ok": True, "output": out, "used": 3}], "argv": a}
        print(json.dumps(result))
        return 0
    if a[:1] == ["cc"]:
        import time

        print("PROGRESS: 10%\rPROGRESS: 100%", flush=True)
        if "slow" in opt(a, "-i"):
            time.sleep(60)
        if "bad" in opt(a, "-i"):
            print("ERROR: model file missing", file=sys.stderr)
            return 2
        with open(opt(a, "-o"), "w") as f:
            f.write(" ".join(a))
        print("Saved FITS image to: " + opt(a, "-o"))
        return 0
    if a[:1] == ["solve"]:
        if "bad" in opt(a, "-i"):
            print("ERROR: no solution", file=sys.stderr)
            return 1
        out = opt(a, "-o")
        with open(out, "w") as f:
            f.write("solved")
        print(
            json.dumps(
                {
                    "input": opt(a, "-i"),
                    "ok": True,
                    "ra_deg": 183.4,
                    "dec_deg": 14.9,
                    "scale_arcsec_px": 0.74,
                    "rms_arcsec": 0.27,
                    "n_stars": 83,
                    "parity": "normal",
                    "output": out,
                }
            )
        )
        return 0
    if a[:2] == ["process", "abe"] and "--help" in a:
        print("usage: abe [--degree INT]")
        return 0
    print(f"ERROR: unknown: {a}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
