"""What a selection overlay has to prove, as testable pure logic.

EVERY RULE HERE EXISTS BECAUSE IT FAILED. This module is the host-side
half of `blender_scripts/authoring/lord_z/ear_mask.py`: the Blender
module imports it, so the thing the unit suite exercises is the thing
that runs, rather than a second copy that drifts.

FOUR FAILURES, FOUR RULES:

  1. A `remove` run re-entered the FREEZE branch with no chosen patches,
     selected zero polygons, painted an empty red set, and wrote plain
     grey over `ear-left-selected.png`. Those files went into evidence
     under a name that said "selected". `branch_for` makes the mode ->
     branch mapping a value a test can assert.

  2. Nothing stopped an overlay overwriting another. `refuse_if_exists`
     does.

  3. The occlusion control rendered the mask faces ALONE against empty
     space and was compared with an overlay where the ear blade stands
     in front of most of the mask: 1,175 against 128, refused at 0.89
     drift. The control and the overlay must differ in BASE COLOUR and
     in nothing else, which `settings_for` states and a test compares.

  4. The red test excluded the red. The material is authored
     (0.96, 0.13, 0.11) LINEAR; the saved PNG carries sRGB
     (250, 101, 93) = (0.980, 0.396, 0.365). A threshold of g <= 0.35
     counted 128 pixels out of 57,302 actually present. Red is measured
     by DOMINANCE, which survives the transfer function, and every count
     carries a real measured pixel so the threshold can be checked
     against what was rendered.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

SCHEMA = "af-overlay-proof/1"

#: r must exceed BOTH g and b by this much. Dominance, not an absolute
#: bound: the authored linear red arrives as sRGB and no fixed channel
#: ceiling survives that.
RED_DOMINANCE = 0.15

#: How far the overlay's red may sit from the occluding control's.
COVERAGE_TOLERANCE = 0.06

#: How much of the mask the views must show BETWEEN them. The mask wraps
#: the rim of a thin blade, so no single camera sees it all.
MIN_UNION_VISIBLE_SHARE = 0.55

#: mode -> which branch of the stage runs. `remove` and `overlay` read
#: the FROZEN mask and can neither regenerate nor overwrite a selection.
MODES = ("explore", "freeze", "remove", "overlay")
_BRANCH = {"explore": "explore", "freeze": "freeze",
           "remove": "frozen-mask", "overlay": "frozen-mask"}


class OverlayError(ValueError):
    """Evidence that does not prove what its filename says."""


def branch_for(mode: str) -> str:
    """Which branch this mode runs. A value, so a test can assert it."""
    if mode not in MODES:
        raise OverlayError(f"{mode!r} is not a mode; the modes are "
                           f"{list(MODES)}")
    return _BRANCH[mode]


def may_write_a_selection(mode: str) -> bool:
    """Only FREEZE decides a selection. Everything else reads one."""
    return branch_for(mode) == "freeze"


def refuse_if_exists(path) -> Path:
    """An evidence file is written once, never over another."""
    path = Path(path)
    if path.exists():
        raise OverlayError(
            f"{path} already exists; an evidence image is written once and "
            f"never over a previous one, because a filename is the one "
            f"thing a reader cannot check")
    return path


#: The overlay and its control differ in ONE field. Everything else --
#: the head, the camera, the engine, the lighting, the resolution -- is
#: identical, and `settings_for` exists so a test can prove that rather
#: than a reader trusting it.
_SHARED = {
    "engine": "BLENDER_WORKBENCH",
    "light": "FLAT",
    "color_type": "MATERIAL",
    "show_shadows": False,
    "show_cavity": False,
    "world_color": (0.05, 0.05, 0.06),
    "subject_objects": "the whole head, occluding",
    "mask_colour": (0.96, 0.13, 0.11, 1.0),
}
_BASE = {
    "overlay": (0.62, 0.62, 0.66, 1.0),
    "control": (0.05, 0.05, 0.06, 1.0),
    "alone": (0.96, 0.13, 0.11, 1.0),
}


def settings_for(role: str) -> dict:
    """The render settings for one role. Roles differ only in base."""
    if role not in _BASE:
        raise OverlayError(f"{role!r} is not a render role; the roles are "
                           f"{sorted(_BASE)}")
    out = dict(_SHARED)
    out["base_colour"] = _BASE[role]
    if role == "alone":
        out["subject_objects"] = "the mask faces only, no occluder"
    return out


def settings_differ_only_in_base(left: str, right: str) -> list:
    """Every field in which two roles differ. Should be exactly one."""
    a, b = settings_for(left), settings_for(right)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def classify_red(rgba) -> np.ndarray:
    """Which pixels are red, by DOMINANCE. Works on any transfer curve."""
    pixels = np.asarray(rgba, dtype=np.float64).reshape(-1, 4)
    return ((pixels[:, 0] - pixels[:, 1] >= RED_DOMINANCE)
            & (pixels[:, 0] - pixels[:, 2] >= RED_DOMINANCE))


def red_report(rgba, *, width=0, height=0, path="") -> dict:
    """The measured red region, and a real pixel from it.

    The sample is not decoration: it is how a later reader checks the
    threshold against what was RENDERED instead of against what someone
    meant to render.
    """
    pixels = np.asarray(rgba, dtype=np.float64).reshape(-1, 4)
    red = classify_red(pixels)
    found = pixels[red]
    return {
        "path": str(path), "width": int(width), "height": int(height),
        "pixels": int(pixels.shape[0]),
        "red_pixels": int(red.sum()),
        "red_share": round(float(red.mean()) if pixels.size else 0.0, 8),
        "dominance": RED_DOMINANCE,
        "a_measured_red_pixel": ([round(float(v), 4) for v in found[0][:3]]
                                 if len(found) else None),
        "calibrated_from": "the saved PNG, read back after rendering",
    }


def coverage_refusals(side, facing, overlay, control) -> list:
    """Does this overlay's red correspond to the frozen mask, or not."""
    got, expected = overlay["red_pixels"], control["red_pixels"]
    if got <= 0:
        return [f"{side}/{facing}: the overlay contains ZERO red pixels. A "
                f"filename containing 'selected' is not evidence"]
    if expected <= 0:
        return [f"{side}/{facing}: the occluding control shows no red, so "
                f"there is nothing to compare the overlay to"]
    drift = abs(got - expected) / expected
    if drift > COVERAGE_TOLERANCE:
        return [f"{side}/{facing}: the overlay shows {got} red pixels and "
                f"the same view of the mask shows {expected}; {drift:.3f} "
                f"apart, above {COVERAGE_TOLERANCE}"]
    return []


def union_refusals(side, visible, unoccluded) -> list:
    if unoccluded <= 0:
        return [f"{side}: nothing was measured to be visible at all"]
    share = visible / unoccluded
    if share < MIN_UNION_VISIBLE_SHARE:
        return [f"{side}: the views together show {share:.3f} of the mask, "
                f"below {MIN_UNION_VISIBLE_SHARE}. Most of what was frozen "
                f"is not in any picture"]
    return []


def evidence_name(stem, *, side, facing, role, operation_id) -> str:
    """A filename nobody can confuse with another run's.

    `ear-left-selected.png` was overwritten by a later run and nothing
    about the name said which run wrote it. The operation id is in the
    name now.
    """
    return f"{stem}-{side}-{facing}-{role}-{operation_id}.png"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
