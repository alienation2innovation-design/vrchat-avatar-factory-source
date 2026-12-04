"""AF-RC1G FROZEN PIXEL-GROUNDING INTERFACE.

The smallest common vocabulary the reference-grounding workers share.
Frozen before any of them starts, so landmark, silhouette, camera,
pixel-target and comparator work can proceed against one definition of
what a "view", a "coordinate" and a "confidence" are.

It deliberately does NOT prescribe the desired head. It says how
evidence is addressed and recorded; what the evidence says is
measured, not authored here.

Everything in `factory.rc1.contracts` still applies — `Region`,
`Confidence`, `Basis`, `RightsMode`, `digest`, the image/world
firewall. This adds only what pixel grounding needs.

THE FOUR RULES THIS ADDS

  1. A COORDINATE IS MEANINGLESS WITHOUT ITS VIEW. Every image-space
     number names a `ViewId`, and every view carries the exact sheet
     crop it was read in. Normalised coordinates are relative to that
     CROP, not to the sheet, so a landmark stays valid if the sheet is
     ever re-laid-out and is directly comparable to a render of the
     same framing.
  2. SIDES ARE ANATOMICAL, NEVER "LEFT OF THE PICTURE". A landmark's
     `.L`/`.R` is the CHARACTER's own left/right, matching the
     project's existing `+X = character left` convention. In a frontal
     view the character's left appears on the VIEWER's right; getting
     this backwards silently mirrors every correction, so the
     convention is stated, encoded, and tested.
  3. VISIBILITY IS SEPARATE FROM CONFIDENCE. A landmark can be
     confidently OCCLUDED. "I cannot see it" and "I can see it but am
     unsure where it is" are different facts and are recorded
     separately; neither may be silently upgraded to a value.
  4. REFERENCE-DERIVED AND ANATOMY-PRIOR ARE NEVER CONFLATED. Every
     target carries its `Origin`. A controller must be able to ask
     "did this come from the concept sheet, or from a band somebody
     authored?" and get an answer.
"""

from __future__ import annotations

import re
from enum import Enum

from factory.rc1.contracts import (
    Confidence,
    RC1Error,
    Region,
    ViewRole,
    digest,
)

RC1G_CONTRACT_VERSION = "af-rc1g-contract-0.1.0"


class RC1GError(RC1Error):
    """An AF-RC1G contract violation."""


class ViewError(RC1GError):
    """A view was addressed incorrectly."""


class AnnotationError(RC1GError):
    """A landmark or mask record is inconsistent."""


# ---------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------


class ViewId(str, Enum):
    """The reference views AF-RC1G measures.

    Each is a named crop of the tracked PRIMARY concept sheet. They are
    calibrated INDEPENDENTLY: the sheet is AI-generated art and its
    painted views are not guaranteed to share one physical camera.
    """

    #: turnaround figure 1 — orthographic-looking frontal
    SHEET_FRONT = "sheet_front"
    #: turnaround figure 2 — the character's left profile, facing the
    #: viewer's right. The only view that shows chin projection and
    #: front-to-back skull depth.
    SHEET_PROFILE = "sheet_profile"
    #: turnaround figure 4 — three-quarter, head turned toward the
    #: viewer's left. Only the character's right eye is clearly shown.
    SHEET_THREE_QUARTER = "sheet_three_quarter"
    #: the HEAD & SHOULDER CLOSE-UP panel — near-frontal, by far the
    #: highest resolution, and therefore the primary landmark source.
    #: It is NOT the same camera as SHEET_FRONT and is never assumed
    #: to be.
    SHEET_CLOSEUP = "sheet_closeup"


VIEW_ORDER: tuple[ViewId, ...] = (
    ViewId.SHEET_FRONT,
    ViewId.SHEET_CLOSEUP,
    ViewId.SHEET_THREE_QUARTER,
    ViewId.SHEET_PROFILE,
)

#: Which broad viewpoint each view is, and whether both sides of the
#: face are visible in it. A one-sided view cannot supply a mirrored
#: landmark pair, and must not be asked to.
VIEW_ROLE: dict = {
    ViewId.SHEET_FRONT: ViewRole.FRONT,
    ViewId.SHEET_CLOSEUP: ViewRole.FRONT,
    ViewId.SHEET_THREE_QUARTER: ViewRole.THREE_QUARTER,
    ViewId.SHEET_PROFILE: ViewRole.PROFILE,
}

BILATERAL_VIEWS = frozenset({ViewId.SHEET_FRONT, ViewId.SHEET_CLOSEUP})


class Side(str, Enum):
    """ANATOMICAL side — the character's own, not the picture's."""

    LEFT = "L"
    RIGHT = "R"
    CENTRE = "C"


def viewer_side_of(side: Side, view: ViewId) -> str:
    """Where an anatomical side APPEARS in a frontal view.

    The character faces the viewer, so its left is on the viewer's
    right. Encoded because getting it backwards mirrors every
    correction, and a mirrored correction still 'improves' a symmetric
    metric.
    """
    if VIEW_ROLE[view] is not ViewRole.FRONT:
        return "not-well-defined-in-this-view"
    if side is Side.CENTRE:
        return "centre"
    return "viewer-right" if side is Side.LEFT else "viewer-left"


# ---------------------------------------------------------------------
# Crops and normalised coordinates
# ---------------------------------------------------------------------


def crop(x0: int, y0: int, x1: int, y1: int) -> dict:
    """A half-open sheet-pixel rectangle [x0, x1) x [y0, y1)."""
    if x1 <= x0 or y1 <= y0:
        raise ViewError(f"empty crop ({x0},{y0})-({x1},{y1})")
    if min(x0, y0) < 0:
        raise ViewError("crop coordinates must be non-negative")
    return {"x0": int(x0), "y0": int(y0), "x1": int(x1),
            "y1": int(y1), "width": int(x1 - x0),
            "height": int(y1 - y0),
            "semantics": "half-open sheet pixels [x0,x1) x [y0,y1); "
                         "normalised coordinates are relative to THIS "
                         "crop, u right and v DOWN, both in [0,1]"}


def to_normalised(box: dict, x: float, y: float) -> tuple:
    """Sheet pixel -> crop-relative normalised (u, v)."""
    u = (float(x) - box["x0"]) / box["width"]
    v = (float(y) - box["y0"]) / box["height"]
    return u, v


def to_sheet(box: dict, u: float, v: float) -> tuple:
    """Crop-relative normalised (u, v) -> sheet pixel."""
    return (box["x0"] + float(u) * box["width"],
            box["y0"] + float(v) * box["height"])


def require_in_frame(u: float, v: float, name: str = "point") -> None:
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        raise AnnotationError(
            f"{name} at ({u:.4f}, {v:.4f}) is outside its own crop; a "
            f"normalised coordinate is crop-relative and must lie in "
            f"[0, 1]")


# ---------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------


class Visibility(str, Enum):
    """Whether the evidence shows the point at all.

    Kept separate from `Confidence`: a point can be confidently
    OCCLUDED. Collapsing the two would let "I cannot see it" quietly
    become "it is not there".
    """

    #: plainly visible and its position is readable
    VISIBLE = "VISIBLE"
    #: the anatomy is present but partially covered (jewelry, the
    #: joint, smoke, hair) — a position may still be readable, with
    #: reduced confidence
    PARTIAL = "PARTIAL"
    #: hidden by the pose or by another part of the head
    OCCLUDED = "OCCLUDED"
    #: outside this view's frame
    OUT_OF_FRAME = "OUT_OF_FRAME"


#: Visibilities that may carry a coordinate at all.
POSITIONABLE = frozenset({Visibility.VISIBLE, Visibility.PARTIAL})


# ---------------------------------------------------------------------
# Landmarks
# ---------------------------------------------------------------------

LANDMARK_SCHEMA_VERSION = "rc1g-reference-landmarks-0.1.0"

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,47}\.(L|R|C)$")

#: The landmark vocabulary, id -> (region, what it means).
#: Ids end in an ANATOMICAL side. This is the whole namespace: an
#: annotation naming anything else is rejected, so a typo cannot
#: silently create a landmark nothing measures.
LANDMARKS: dict = {
    # --- cranium -----------------------------------------------------
    "crown.C": (Region.CRANIUM, "topmost point of the skull between "
                                "the ear roots"),
    "forehead_centre.C": (Region.CRANIUM,
                          "midline of the forehead plane"),
    "occiput.C": (Region.CRANIUM, "rearmost point of the skull; "
                                  "profile/three-quarter only"),
    "skull_side.L": (Region.CRANIUM, "widest point of the skull, "
                                     "character's left"),
    "skull_side.R": (Region.CRANIUM, "widest point of the skull, "
                                     "character's right"),
    # --- brow --------------------------------------------------------
    "brow_inner.L": (Region.BROW, "inner end of the brow ridge"),
    "brow_inner.R": (Region.BROW, "inner end of the brow ridge"),
    "brow_peak.L": (Region.BROW, "highest point of the brow ridge"),
    "brow_peak.R": (Region.BROW, "highest point of the brow ridge"),
    # --- eyes --------------------------------------------------------
    "canthus_inner.L": (Region.EYES, "inner corner of the eye"),
    "canthus_inner.R": (Region.EYES, "inner corner of the eye"),
    "canthus_outer.L": (Region.EYES, "outer corner of the eye"),
    "canthus_outer.R": (Region.EYES, "outer corner of the eye"),
    "eye_apex_upper.L": (Region.EYES, "highest point of the aperture"),
    "eye_apex_upper.R": (Region.EYES, "highest point of the aperture"),
    "eye_apex_lower.L": (Region.EYES, "lowest point of the aperture"),
    "eye_apex_lower.R": (Region.EYES, "lowest point of the aperture"),
    "eye_centre.L": (Region.EYES, "centroid of the visible aperture"),
    "eye_centre.R": (Region.EYES, "centroid of the visible aperture"),
    # --- nose --------------------------------------------------------
    "nose_root.C": (Region.NOSE, "where the bridge meets the brow"),
    "nose_bridge.C": (Region.NOSE, "midpoint of the bridge"),
    "nose_tip.C": (Region.NOSE, "foremost/lowest point of the nose "
                                "pad"),
    "nose_side.L": (Region.NOSE, "lateral extreme of the nose pad"),
    "nose_side.R": (Region.NOSE, "lateral extreme of the nose pad"),
    # --- muzzle / whisker pads ---------------------------------------
    "muzzle_side.L": (Region.MUZZLE, "lateral extreme of the muzzle "
                                     "mass"),
    "muzzle_side.R": (Region.MUZZLE, "lateral extreme of the muzzle "
                                     "mass"),
    "muzzle_upper.C": (Region.MUZZLE, "top of the muzzle mass at the "
                                      "midline"),
    "muzzle_lower.C": (Region.MUZZLE, "bottom of the muzzle mass at "
                                      "the midline"),
    "whisker_pad_centre.L": (Region.WHISKER_PADS,
                             "centre of the whisker pad"),
    "whisker_pad_centre.R": (Region.WHISKER_PADS,
                             "centre of the whisker pad"),
    # --- mouth -------------------------------------------------------
    "mouth_corner.L": (Region.MOUTH, "corner of the mouth"),
    "mouth_corner.R": (Region.MOUTH, "corner of the mouth"),
    "mouth_upper.C": (Region.MOUTH, "midline of the upper lip"),
    "mouth_lower.C": (Region.MOUTH, "midline of the lower lip"),
    # --- jaw ---------------------------------------------------------
    "jaw_angle.L": (Region.JAW, "gonial corner of the mandible"),
    "jaw_angle.R": (Region.JAW, "gonial corner of the mandible"),
    "jaw_side.L": (Region.JAW, "lateral extreme of the jaw"),
    "jaw_side.R": (Region.JAW, "lateral extreme of the jaw"),
    # --- chin --------------------------------------------------------
    "chin_bottom.C": (Region.CHIN, "lowest point of the chin"),
    "chin_front.C": (Region.CHIN, "foremost point of the chin; "
                                  "profile/three-quarter only"),
    # --- ears --------------------------------------------------------
    "ear_tip.L": (Region.EARS, "apex of the ear"),
    "ear_tip.R": (Region.EARS, "apex of the ear"),
    "ear_root_front.L": (Region.EARS, "front of the ear root"),
    "ear_root_front.R": (Region.EARS, "front of the ear root"),
    "ear_root_rear.L": (Region.EARS, "rear of the ear root"),
    "ear_root_rear.R": (Region.EARS, "rear of the ear root"),
    "ear_side.L": (Region.EARS, "outermost point of the ear"),
    "ear_side.R": (Region.EARS, "outermost point of the ear"),
    "ear_inner.L": (Region.EARS, "deepest visible point of the "
                                 "concha"),
    "ear_inner.R": (Region.EARS, "deepest visible point of the "
                                 "concha"),
    # --- neck --------------------------------------------------------
    "neck_junction.L": (Region.NECK,
                        "where the head silhouette meets the neck"),
    "neck_junction.R": (Region.NECK,
                        "where the head silhouette meets the neck"),
}

#: Landmarks whose position can be taken straight from a silhouette
#: rather than judged by eye. Deriving these mechanically removes the
#: largest source of annotation error, so they are marked.
SILHOUETTE_DERIVABLE = frozenset({
    "crown.C", "occiput.C", "skull_side.L", "skull_side.R",
    "ear_tip.L", "ear_tip.R", "ear_side.L", "ear_side.R",
    "jaw_side.L", "jaw_side.R", "chin_bottom.C", "chin_front.C",
    "neck_junction.L", "neck_junction.R",
})


def landmark_region(landmark_id: str) -> Region:
    try:
        return LANDMARKS[landmark_id][0]
    except KeyError:
        raise AnnotationError(
            f"{landmark_id!r} is not in the AF-RC1G landmark "
            f"vocabulary; a landmark nothing measures is a typo, not "
            f"a new feature") from None


def landmark_side(landmark_id: str) -> Side:
    if not _ID_RE.match(landmark_id):
        raise AnnotationError(
            f"{landmark_id!r} must be snake_case ending in .L, .R or "
            f".C (an ANATOMICAL side)")
    return Side(landmark_id.rsplit(".", 1)[1])


def mirror_of(landmark_id: str) -> str | None:
    """The same landmark on the other side, or None for a centreline
    landmark."""
    side = landmark_side(landmark_id)
    if side is Side.CENTRE:
        return None
    stem = landmark_id.rsplit(".", 1)[0]
    other = "R" if side is Side.LEFT else "L"
    return f"{stem}.{other}"


def landmark(landmark_id: str, view: ViewId, *, u=None, v=None,
             visibility: Visibility = Visibility.VISIBLE,
             confidence: Confidence = Confidence.MEASURED,
             method: str = "", note: str | None = None) -> dict:
    """One annotated point.

    Enforces, rather than trusts:
      - the id is in the vocabulary;
      - a positionable landmark carries a coordinate, and an occluded
        or out-of-frame one carries none;
      - UNKNOWN confidence carries no coordinate;
      - coordinates lie inside their own crop;
      - a method is always stated, so a reader can tell a silhouette
        extremum from a hand-placed point.
    """
    region = landmark_region(landmark_id)
    side = landmark_side(landmark_id)
    view = ViewId(view)
    visibility = Visibility(visibility)
    confidence = Confidence(confidence)
    if not method:
        raise AnnotationError(
            f"{landmark_id!r} records no method; how a point was "
            f"obtained is the difference between evidence and a guess")
    positioned = u is not None and v is not None
    if visibility in POSITIONABLE and confidence is not \
            Confidence.UNKNOWN:
        if not positioned:
            raise AnnotationError(
                f"{landmark_id!r} is {visibility.value} at "
                f"{confidence.value} confidence but carries no "
                f"coordinate")
        require_in_frame(float(u), float(v), landmark_id)
    else:
        if positioned:
            raise AnnotationError(
                f"{landmark_id!r} is {visibility.value}/"
                f"{confidence.value} but carries a coordinate; a "
                f"point that cannot be seen has no position")
    record = {
        "id": landmark_id,
        "view": view.value,
        "region": region.value,
        "side": side.value,
        "u": float(u) if positioned else None,
        "v": float(v) if positioned else None,
        "visibility": visibility.value,
        "confidence": confidence.value,
        "method": method,
        "silhouette_derivable": landmark_id in SILHOUETTE_DERIVABLE,
    }
    if note:
        record["note"] = note
    return record


def usable_landmark(record) -> bool:
    return (record.get("u") is not None
            and record.get("confidence") != Confidence.UNKNOWN.value)


# ---------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------

MASK_SCHEMA_VERSION = "rc1g-reference-silhouette-0.1.0"


class MaskKind(str, Enum):
    """What a stored mask means.

    SUBJECT is the anatomy AF-RC1G measures. EXCLUDED is everything
    that is present in the picture but is not anatomy — jewelry,
    smoke, the joint, garments. Keeping them apart is the difference
    between measuring a head and measuring a head wearing earrings.
    """

    SUBJECT = "subject"
    EXCLUDED = "excluded"
    UNCERTAIN = "uncertain"


#: Stored as 8-bit greyscale PNG, 0 or 255 only, at the crop's own
#: pixel size, written through `factory.rc1.pngio` so the bytes are
#: reproducible and the file's own hash is usable evidence.
MASK_FORMAT = {
    "format": "PNG",
    "bit_depth": 8,
    "channels": 1,
    "values": [0, 255],
    "size": "the view crop's own width x height",
    "writer": "factory.rc1.pngio.write_png (pinned compression, so "
              "identical pixels give identical bytes)",
}


# ---------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------

CAMERA_SCHEMA_VERSION = "rc1g-reference-camera-0.1.0"


class CameraStatus(str, Enum):
    """How much authority a calibrated view has.

    A stylised painting need not be physically realisable. A view that
    cannot be fitted is EXCLUDED_FROM_METRIC_GATE rather than forced:
    a forced camera reports a shape error that is really a pose error.
    """

    USABLE = "USABLE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    EXCLUDED_FROM_METRIC_GATE = "EXCLUDED_FROM_METRIC_GATE"


# ---------------------------------------------------------------------
# Target origin — the rule that keeps pixels and priors apart
# ---------------------------------------------------------------------


class Origin(str, Enum):
    """Where a target value came from.

    REFERENCE_PIXEL   read off the concept sheet
    ANATOMY_PRIOR     an authored band from feline_anatomy.TARGETS
    DERIVED           computed from other targets, carrying the
                      weakest origin among its inputs
    """

    REFERENCE_PIXEL = "REFERENCE_PIXEL"
    ANATOMY_PRIOR = "ANATOMY_PRIOR"
    DERIVED = "DERIVED"


def weakest_origin(origins) -> Origin:
    """A derived value is only as reference-grounded as its weakest
    input. Anything touching a prior is not a pixel measurement."""
    origins = [Origin(o) for o in origins]
    if not origins:
        raise RC1GError("no origins to combine")
    if any(o is Origin.ANATOMY_PRIOR for o in origins):
        return Origin.ANATOMY_PRIOR
    if any(o is Origin.DERIVED for o in origins):
        return Origin.DERIVED
    return Origin.REFERENCE_PIXEL


# ---------------------------------------------------------------------
# The metric input contract
# ---------------------------------------------------------------------

#: What a reference comparison must be handed. Named so a comparator
#: cannot quietly measure against a different view, camera or mask
#: than the one it reports.
METRIC_INPUT_FIELDS = (
    "view",              # ViewId
    "camera_digest",     # the frozen camera the render was made with
    "landmarks_digest",  # the annotation set measured against
    "mask_digest",       # the reference subject mask
    "render_digest",     # the candidate render's own bytes
)


def metric_input(view: ViewId, *, camera_digest: str,
                 landmarks_digest: str, mask_digest: str,
                 render_digest: str) -> dict:
    record = {
        "view": ViewId(view).value,
        "camera_digest": camera_digest,
        "landmarks_digest": landmarks_digest,
        "mask_digest": mask_digest,
        "render_digest": render_digest,
    }
    missing = [k for k in METRIC_INPUT_FIELDS if not record.get(k)]
    if missing:
        raise RC1GError(
            f"metric input is missing {missing}; a measurement that "
            f"cannot name the evidence it used is not evidence")
    record["digest"] = digest(record)
    return record
