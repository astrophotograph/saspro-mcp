"""Named pipelines that have been run on real data, so an agent has a known-good start.

Order matters more than the settings. What the first tests on an OSC galaxy stack showed:

* Stretch with linked=true after colour calibration. The default (unlinked) stretch pulls
  every channel's median to the same value and undoes the calibration (green galaxy).
* Remove Green after SPCC is not needed, and after a stretch it tints the sky blue/magenta.
* Background Neutralization after SPCC halves the leftover sky colour offset.
"""

from __future__ import annotations

from typing import Literal

from .models import Recipe, Step

LINKED_STRETCH = Step(command_id="stat_stretch", preset={"target_median": 0.22, "linked": True})


def osc_broadband(osc_camera: str, lp_filter: str = "none") -> Recipe:
    return Recipe(
        name="osc_broadband",
        description="One-shot-colour broadband stack, linear in, stretched out: gradient "
        "removal, SPCC colour calibration, neutral sky, linked stretch.",
        steps=[
            Step(command_id="abe", preset={"degree": 2}),
            Step(
                command_id="spcc",
                preset={
                    "osc_camera": osc_camera,
                    "lp_filter": lp_filter,
                    "lp_filter2": "none",
                    "white_reference": "G2V",
                    "neutralize": True,
                    "auto_sigma": True,
                },
            ),
            Step(command_id="background_neutral"),
            LINKED_STRETCH,
        ],
        notes=[
            "Needs the local Gaia library: SPCC plate-solves the image and reads star spectra.",
            "osc_camera must be a name from `spcc --list-curves` (see spcc_curves).",
            "With few stars in the field SPCC calibrates on a handful; treat colour as rough.",
        ],
    )


def osc_quick() -> Recipe:
    return Recipe(
        name="osc_quick",
        description="One-shot-colour stack with no star catalogue: gradient removal, neutral "
        "sky, star-based white balance, linked stretch. Works offline and unsolved.",
        steps=[
            Step(command_id="abe", preset={"degree": 2}),
            Step(command_id="background_neutral"),
            Step(command_id="white_balance", preset={"mode": "star"}),
            LINKED_STRETCH,
        ],
        notes=["Colour is approximate: white balance assumes the average star is white."],
    )


def mono_stretch() -> Recipe:
    return Recipe(
        name="mono_stretch",
        description="A mono (single filter) stack: gradient removal then stretch.",
        steps=[
            Step(command_id="abe", preset={"degree": 2}),
            Step(command_id="stat_stretch", preset={"target_median": 0.22}),
        ],
    )


ABE_NOTE = (
    "Gradient removal (abe) can blow up on a frame a bright nebula fills (seen on a Seestar "
    "M42 stack: samples in the hundreds). If the result carries warnings, run again with "
    "gradient='off'. Its default model also follows faint nebulosity and takes it out with "
    "the sky: gradient='plane' fits a tilted plane only and keeps about twice as much."
)

Gradient = Literal["full", "plane", "off"]

# What abe fits for each kind of gradient removal. "full" is its default: a degree-2
# polynomial plus a local surface, which follows faint extended nebulosity as if it were
# sky (measured on three stacks: 18 to 29 percent of the faint signal left). "plane" is a
# tilted plane, enough for a light-pollution slope, and left 34 to 56 percent.
ABE_PRESETS: dict[str, dict[str, object]] = {
    "full": {"degree": 2},
    "plane": {"degree": 1, "rbf": False},
}


def all_recipes(osc_camera: str = "<your camera>", lp_filter: str = "none") -> list[Recipe]:
    found = [osc_broadband(osc_camera, lp_filter), osc_quick(), mono_stretch()]
    for recipe in found:
        recipe.notes.append(ABE_NOTE)
    return found


def get(name: str, osc_camera: str | None, lp_filter: str, gradient: Gradient = "full") -> Recipe:
    if name == "osc_broadband":
        if not osc_camera:
            raise ValueError("osc_broadband needs osc_camera (a name from spcc_curves)")
        recipe = osc_broadband(osc_camera, lp_filter)
    elif name == "osc_quick":
        recipe = osc_quick()
    elif name == "mono_stretch":
        recipe = mono_stretch()
    else:
        raise ValueError(f"no such recipe: {name} (have: osc_broadband, osc_quick, mono_stretch)")
    if gradient == "off":
        # Without abe nothing takes the sky pedestal off, and the colour steps need it gone.
        kept = [s for s in recipe.steps if s.command_id != "abe"]
        recipe.steps = [Step(command_id="pedestal"), *kept]
    else:
        for step in recipe.steps:
            if step.command_id == "abe":
                step.preset = dict(ABE_PRESETS[gradient])
    return recipe
