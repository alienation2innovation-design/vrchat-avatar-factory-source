"""The committed files a whole-body camera can be grounded against.

NOTHING IN THIS PACKAGE MAY CARRY A NUMBER OF ITS OWN.

That is the whole discipline of the lane. `board_render.verify_recipe()`
grounds every limb-camera rule against a committed Z2-R frame, and a
rule with no frame to ground against is unfalsifiable. Z2-R built
thirteen LIMB cameras and no whole-body one, so a body view has no frame
to point at — but it does not follow that a body camera cannot be
grounded. It follows that it must be grounded against DIFFERENT committed
files, and that this module has to name them and hash them rather than
transcribe their contents.

THE THREE SOURCES, and what each one is the only source of.

1.  `contracts/reference/zyvrax-limb-render-recipe.json`
    The Blender job Z2-R ran, with its own `contract_digest` and
    `recipe_digest`. It is the ONLY committed file in this repository
    that carries

        subject.bounds_m     the approved original's whole-body
                             bounding box, in metres, in the render's
                             own world frame
        subject.frame        "BLENDER world space, Z up, -Y forward"
        subject.convention   "+X is the CHARACTER'S LEFT"

    A whole-body orthographic frame is a size and a direction. Those
    three fields are where both come from.

2.  `factory/visualqa/data/z2r-camera-plan.json`
    The thirteen frames themselves, via `factory.visualqa.cameraplan`.
    Used for the equalities a body rule must match BYTE FOR BYTE —
    `shoulder_coronal_l`'s world +Z up and world +Y forward — and for
    the recon landmarks that let the direction conventions in (1) be
    falsified rather than believed.

3.  `factory/rc1g/data/pixel_targets.json`
    The only committed statement of what the sheet's three-quarter view
    is worth: `authority.restriction_reason`, carrying the yaw
    `+80.000 deg AT_BOUND` against a free anchor optimum of
    `-24.35 deg`. The 3/4 column's whole answer turns on those two
    numbers, so they are READ, not quoted.

WHY THE ENCODING IS NAMED EVERYWHERE

`json.load(open(p))` and a byte-level read give two different digests
for one file on Windows, because the default encoding is not UTF-8 and
the decode is lossy for anything above ASCII. This repository has
already paid for that once. Every read below opens in BINARY and decodes
explicitly, so a digest computed here is a digest of the file rather
than of one platform's idea of the file.

WHY NO PATH IS SPELLED IN A PYTHON STRING BEYOND ITS REPO-RELATIVE FORM

The subject `.blend` this recipe was written against lives in a
generation vendor's output directory, and `factory/**/*.py` may never
name that vendor — a docstring is enough to trip the repo-wide scan.
Artefact paths belong in the committed DATA a module loads. So the
subject path is read out of source (1) at runtime and is never written
down here.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SOURCES_VERSION = "af-bodycam-sources-0.1.0"

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]

#: Repo-relative, always. Resolved against THIS checkout, so a worktree
#: grounds against its own committed copies and never against another
#: tree's. All three are tracked files; none of them is under `builds/`,
#: which is gitignored and does not come with a worktree.
RENDER_RECIPE_RELATIVE = "contracts/reference/zyvrax-limb-render-recipe.json"
PIXEL_TARGETS_RELATIVE = "factory/rc1g/data/pixel_targets.json"
CAMERA_PLAN_RELATIVE = "factory/visualqa/data/z2r-camera-plan.json"

SOURCE_RELATIVE_PATHS: tuple[str, ...] = (
    RENDER_RECIPE_RELATIVE,
    PIXEL_TARGETS_RELATIVE,
    CAMERA_PLAN_RELATIVE,
)

#: The two numbers the three-quarter answer turns on, extracted from the
#: committed restriction string rather than transcribed. If the string is
#: ever reworded past these patterns the extraction FAILS rather than
#: silently returning the last value somebody typed into a comment.
_TQ_YAW_RE = re.compile(
    r"yaw is ([+-]?\d+(?:\.\d+)?) deg AT_BOUND", re.IGNORECASE)
_TQ_FREE_RE = re.compile(
    r"free anchor optimum of ([+-]?\d+(?:\.\d+)?) deg", re.IGNORECASE)


class BodyCamSourceError(Exception):
    """A committed file a body camera must be grounded against is
    missing, unreadable, or no longer says what it is read for."""


__all__ = [
    "SOURCES_VERSION", "REPO_ROOT", "SOURCE_RELATIVE_PATHS",
    "RENDER_RECIPE_RELATIVE", "PIXEL_TARGETS_RELATIVE",
    "CAMERA_PLAN_RELATIVE", "BodyCamSourceError",
    "source_path", "read_json", "digest_of", "source_digests",
    "render_recipe", "subject_block", "subject_bounds",
    "declared_ortho_scales", "three_quarter_restriction",
]

_CACHE: dict = {}


# ---------------------------------------------------------------------
# reading, with the encoding named
# ---------------------------------------------------------------------

def source_path(relative: str, repo_root=None) -> Path:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / relative
    if not path.is_file():
        raise BodyCamSourceError(
            f"{relative} is not a file under {root}. A body camera "
            "grounded against a file that is not there would be a "
            "recipe grounded against nothing, which is the exact "
            "failure this package exists to refuse.")
    return path


def read_json(relative: str, repo_root=None) -> dict:
    """Load a committed source. Binary read, explicit UTF-8 decode."""
    key = (relative, str(repo_root))
    if key in _CACHE:
        return _CACHE[key]
    raw = source_path(relative, repo_root).read_bytes()
    body = json.loads(raw.decode("utf-8"))
    _CACHE[key] = body
    return body


def digest_of(relative: str, repo_root=None) -> str:
    """sha256 of the file's RAW BYTES.

    Not of a re-serialised parse. A digest that depends on how the
    caller opened the file cannot pin anything, and two lanes in this
    repository have already got two different digests for one file that
    way.
    """
    return hashlib.sha256(
        source_path(relative, repo_root).read_bytes()).hexdigest()


def source_digests(repo_root=None) -> dict:
    return {rel: digest_of(rel, repo_root) for rel in SOURCE_RELATIVE_PATHS}


# ---------------------------------------------------------------------
# source 1 — the render recipe contract
# ---------------------------------------------------------------------

def render_recipe(repo_root=None) -> dict:
    return read_json(RENDER_RECIPE_RELATIVE, repo_root)


def subject_block(repo_root=None) -> dict:
    body = render_recipe(repo_root).get("subject")
    if not isinstance(body, dict):
        raise BodyCamSourceError(
            f"{RENDER_RECIPE_RELATIVE} has no `subject` block, so the "
            "approved original's own bounds, world frame and side "
            "convention cannot be read. Every direction and every size "
            "in a body recipe reduces to those three fields.")
    return body


def subject_bounds(repo_root=None) -> dict:
    """The approved original's whole-body bounding box, in metres.

    THE ONE COMMITTED WHOLE-BODY MEASUREMENT IN THE REPOSITORY. Z2-R's
    recon block carries arms and hands and nothing else; this is the
    only place a body's own extent is written down.

    Checked for internal consistency on the way out: `x`, `y` and `z`
    must be `max - min`, to a tolerance derived from the file's own
    six-decimal storage. A bounds block whose sizes disagree with its
    corners is not a measurement.
    """
    bounds = subject_block(repo_root).get("bounds_m")
    if not isinstance(bounds, dict):
        raise BodyCamSourceError(
            f"{RENDER_RECIPE_RELATIVE}: subject.bounds_m is absent. "
            "There is then NO committed whole-body extent in this "
            "repository and no body ortho scale can be grounded.")
    for key in ("min", "max", "x", "y", "z"):
        if key not in bounds:
            raise BodyCamSourceError(
                f"subject.bounds_m has no {key!r}")
    lo, hi = bounds["min"], bounds["max"]
    for i, axis in enumerate("xyz"):
        size = float(hi[i]) - float(lo[i])
        # The file stores six decimals; half an ulp on each of two
        # corners is 1e-6. Anything looser would be asserting the
        # file's formatting, anything tighter would fail on it.
        if abs(size - float(bounds[axis])) > 2e-6:
            raise BodyCamSourceError(
                f"subject.bounds_m.{axis} is {bounds[axis]} but "
                f"max-min is {size:.6f}. A bounds block whose sizes "
                "disagree with its own corners has been edited by hand "
                "and may not be used to frame anything.")
    return {
        "min": [float(c) for c in lo],
        "max": [float(c) for c in hi],
        "size": [float(bounds["x"]), float(bounds["y"]),
                 float(bounds["z"])],
        "centre": [(float(lo[i]) + float(hi[i])) / 2.0 for i in range(3)],
        "source": RENDER_RECIPE_RELATIVE,
        "field": "subject.bounds_m",
        "pose": subject_block(repo_root).get("pose"),
        "frame": subject_block(repo_root).get("frame"),
        "convention": subject_block(repo_root).get("convention"),
    }


def declared_ortho_scales(repo_root=None) -> dict:
    """Each Z2-R view's `ortho_scale` AS THE CONTRACT STATES IT — the
    prose, not the number.

    Read because the contract makes a universal claim about itself:

        "EVERY `ortho_scale` in VIEWS is a multiple of one of these
         recon spans, so nothing is framed on a number this recipe
         guessed."

    `recipe.assert_ortho_scale_provenance()` tests that claim, and it
    does not hold. The two views whose cameras are WORLD-ALIGNED are
    exactly the two that carry a bare declared metre figure instead —
    which matters here, because the world-aligned view is the only one
    a body camera has anything to inherit from.
    """
    out = {}
    for view in render_recipe(repo_root).get("views", []):
        if "id" in view:
            out[view["id"]] = {
                "ortho_scale_prose": view.get("ortho_scale"),
                "resolution": view.get("resolution"),
                "camera_prose": view.get("camera"),
                "up_prose": view.get("up"),
            }
    if not out:
        raise BodyCamSourceError(
            f"{RENDER_RECIPE_RELATIVE} declares no views")
    return out


# ---------------------------------------------------------------------
# source 3 — what the sheet's three-quarter view is worth
# ---------------------------------------------------------------------

def three_quarter_restriction(repo_root=None) -> dict:
    """The committed restriction on the drawn three-quarter view, with
    its two yaw numbers READ OUT of the committed string.

    This is the whole of the 3/4 column's authority question. The sheet
    view is granted nothing for any region, and the reason is a camera
    fit that hit its own prior's bound: the yaw is `+80.000 deg
    AT_BOUND` while the free anchor optimum is `-24.35 deg`. Two
    committed numbers that disagree by more than a hundred degrees AND
    in sign are not a measurement of a yaw; they are a record that the
    yaw was never measured.
    """
    body = read_json(PIXEL_TARGETS_RELATIVE, repo_root)
    authority = body.get("authority")
    if not isinstance(authority, dict):
        raise BodyCamSourceError(
            f"{PIXEL_TARGETS_RELATIVE} has no `authority` block")
    reason = authority.get("restriction_reason")
    if not isinstance(reason, str):
        raise BodyCamSourceError(
            f"{PIXEL_TARGETS_RELATIVE}: authority.restriction_reason is "
            "absent, so the drawn three-quarter view's yaw evidence "
            "cannot be read and the 3/4 column's answer would be an "
            "assertion.")
    yaw = _TQ_YAW_RE.search(reason)
    free = _TQ_FREE_RE.search(reason)
    if not (yaw and free):
        raise BodyCamSourceError(
            "authority.restriction_reason no longer states the fitted "
            "yaw and the free anchor optimum in the form this module "
            "reads them. It is quoted here rather than parsed loosely, "
            "because a default would be this lane inventing a camera "
            f"angle for artwork it has never fitted. Text: {reason!r}")
    return {
        "source": PIXEL_TARGETS_RELATIVE,
        "field": "authority.restriction_reason",
        "restricted_views": list(authority.get("restricted_views", [])),
        "granted_regions": list(
            authority.get("grant", {}).get("sheet_three_quarter", [])),
        "fitted_yaw_deg": float(yaw.group(1)),
        "fitted_yaw_state": "AT_BOUND",
        "free_anchor_optimum_deg": float(free.group(1)),
        "disagreement_deg": abs(float(yaw.group(1)) - float(free.group(1))),
        "reason": reason,
    }
