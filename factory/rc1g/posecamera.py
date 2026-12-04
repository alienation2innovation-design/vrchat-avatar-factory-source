"""AF-RC1G WAVE B-R1 — a camera that CANNOT absorb morphology.

Gary's visual gate on Wave B returned REJECTED FOR GEOMETRY-DRIVING
USE. `factory.rc1g.refcamera` fits a camera well, but it fits it to
evidence that includes the very shape RC1G exists to correct, so the
optimiser paid for shape error with rotation: `sheet_profile` came out
at yaw -114.1 deg, a pose held in place by three ear correspondences
that, when dropped, swung it 107 deg. The lane's own ablation recorded
the pose as ABSORBING in three views of four.

This module is the repair, and it is a new architecture rather than a
retuned old one. `refcamera.py` and `data/reference_cameras.json` are
PINNED, FROZEN INPUTS: their digests are checked at import, the
rejected cameras stay loadable so the old pose can be shown beside the
new one, and everything `refcamera` already does correctly is IMPORTED
here rather than copied.

THE ONE IDEA

A correspondence may steer the camera only if its mesh analogue is a
FIXED world point selected by a rule that does not read a boundary
extreme of a disputed region. Interior feature points and centroids
qualify: they move with POSE. Apexes, lateral extremes and
foremost/rearmost points of the ears, cranium, muzzle, jaw and chin do
not: they move with SHAPE. No projected extremum ever qualifies,
because `refcamera._extremum_points` re-selects its world vertex under
the camera being tested — so the correspondence is itself a function
of the camera, and rotating to reduce its error is rewarded.

That single rule partitions the paired landmark vocabulary into
`POSE_ANCHORS` (21) and `MORPHOLOGY_TARGETS` (22). The partition is
checked at import; a landmark that falls through it is a refusal, not
a default.

WHY THIS CANNOT SILENTLY REGRESS

Three separate structural facts, each with a test behind it:

  1. The objective is built from an ANCHOR-ONLY evidence dict. That
     dict has no `extremum` entries and NO MASK GRIDS AT ALL, so
     `refcamera.make_objective`'s silhouette path raises `KeyError`
     rather than quietly contributing. The fit is not merely told to
     ignore morphology; it cannot reach it.
  2. The mesh handed to the objective is `_fit_mesh(...)`: its
     `head_verts` are exactly the anchor world points and it carries
     ZERO silhouette triangles. Deforming the candidate's ears cannot
     change a single number the fit sees.
  3. The camera `target` — the world point that maps to the frame
     centre — is the ANCHOR centroid, not the head centroid. This is
     the one place the design document did not specify and the tests
     forced: a target derived from all head vertices moves when the
     ears move, and the fit then compensates in `centre_u`/`centre_v`.
     An ear-invariance test at 1e-9 will not tolerate that, and it
     should not.

The camera is emitted and FROZEN before morphology is measured.
`measure_morphology()` takes a frozen record by value, verifies the
camera's digest on entry AND on exit, refuses to return anything that
looks like a camera parameter, and hands back residuals only. Moving
one `return` cannot turn it into a feedback loop.

THE VIEW PRIOR IS A CLAMP, NEVER A PENALTY

`yaw_deg` is held inside a hard interval decided BEFORE the fit from
frozen sources only (`contracts.VIEW_ROLE` and the landmark lane's
measured `facing_sign`). The multistart grid lives inside the
interval and the line search is bracketed by it. There is deliberately
no soft penalty term: a large enough shape error would buy its way
past one, which is precisely the failure being repaired.

Handedness is read from `facing_sign` / `shows_anatomical_side` and
never from a string. The side-label PROSE in `views.py` is known to be
mirrored (`WAVE-A-FREEZE.md` section 7); the frozen code is correct
and the descriptions are not, so no direction here is derived from
one.

Pitch and roll get no prior at all. There is no measurement of this
sheet's eye level, so a pitch or roll band would be invented. With the
silhouette term gone, pitch may well be weakly determined — and a
weakly determined pitch is REPORTED as weakly determined
(`parameter_determinacy`), never propped up by shape error.

SUCCESS IS NOT A BETTER SILHOUETTE

Whole-head IoU against a candidate whose morphology is KNOWN to be
wrong is a morphology measurement. Gating a camera on it is what
caused the rejection. `MIN_USABLE_IOU` and `MIN_LOW_CONFIDENCE_IOU`
are therefore RETIRED FROM THE GATE TO REPORTING-ONLY — recorded, with
the reason, rather than quietly dropped. Overlap is expected to get
WORSE in `sheet_profile` and `sheet_front`, and that is the correct
outcome: once the camera is frozen from pose anchors, everything left
over is the geometry error RC1G exists to correct.

RIGHTS

Beeruz is OWNED_ORIGINAL with `exact_reproduction=false`, commercial
not cleared, protected-character constraint ACTIVE. A camera is a
measurement instrument: nothing here scores similarity to the
reference, no similarity score may override an originality constraint,
and the EXCLUDED_FROM_DESIGN_TARGET graffiti image is not an input on
any code path. `feline-head-2.0.0` remains an unapproved WIP; fitting
a camera against it is measurement and is not an approval.
"""

from __future__ import annotations

import copy
import json
import math
from enum import Enum
from pathlib import Path

import numpy as np

from factory.rc1.camera import CameraError, camera, project
from factory.rc1.contracts import (
    Confidence,
    ThresholdState,
    ViewRole,
    algorithm,
    digest,
    file_digest,
)
from factory.rc1g import refcamera, views
from factory.rc1g.contracts import (
    CAMERA_SCHEMA_VERSION,
    VIEW_ORDER,
    VIEW_ROLE,
    CameraStatus,
    MaskKind,
    RC1GError,
    ViewId,
)

POSECAMERA_VERSION = "rc1g-posecamera-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (Path(__file__).resolve().parent / "data"
             / "pose_cameras.json")
REVIEW_ROOT = (REPO_ROOT / "builds" / "_review"
               / "rc1g-camera-decoupling-gate")

#: The candidate this lane calibrates against. Unapproved WIP.
CANDIDATE = refcamera.CANDIDATE


class PoseCameraError(RC1GError):
    """A pose camera could not be produced from anchor evidence."""


#: Reused, not redefined: downstream code that already catches
#: `refcamera.InsufficientEvidence` keeps working unchanged.
InsufficientEvidence = refcamera.InsufficientEvidence


# =====================================================================
# 1. Pinned inputs — verified at import, never edited
# =====================================================================
#
# The rejected work is preserved verbatim and imported. If either file
# moves, this module refuses to load rather than producing a camera
# whose provenance nobody can reconstruct. The hashes are the ones in
# `agents/tasks/rc1g-camera-decoupling.json::input_artifact_hashes`.

PINNED_INPUTS = {
    "factory/rc1g/refcamera.py":
        "abf8bbf601041b1ecdbabac6db1c0b957aced0dab559e7f28ddd844ab19aae02",
    "factory/rc1g/data/reference_cameras.json":
        "eb3bcf734c76349d054af8fa2b31460bfc123ac57a4085b0077fc1f8eaf941b7",
    "factory/rc1g/contracts.py":
        "f1e54e0c95e3c4bccba27c52775b660e6cf05d1a9f81f4b6d7d9c44e3be3e784",
    "factory/rc1g/views.py":
        "6a00bc6c9d253af449c7d8d9668b25cea9e589c792af4bd5086b894b0093d486",
    "factory/rc1g/landmarks.py":
        "86929b154aca05e4ecd76b8bc464340faf0fe1ef6e54f03f21ff248229457422",
    "factory/rc1g/silhouettes.py":
        "bf626e5f02ca84a1bd0d61f3a28307cb3c4ca135cd580fab1f342d5af8ae360f",
    "factory/rc1g/data/reference_landmarks.json":
        "c16beea47efdaa71ddb714f4cac0b51ec1ae759ee12d5fadabd6a44adc813f54",
    "factory/rc1/camera.py":
        "3af9a8ad9965ecdcafb6f61f3fe2f3658f07892c99172aa4f17ca1783cca2219",
    "factory/rc1/contracts.py":
        "63f7ea1753089cd72ed46f8626b908b275ba5f087de4da7d49ca661c10655573",
    "factory/rc1/silhouette.py":
        "3319510c64ee1a45fafe2347f01f31407b7754ce94892f26ee9c287df7bb0312",
    "factory/rc1/pngio.py":
        "3795efa752452d8c124da42787d2efc789af010bd418d64cdfe9920d391e3f6f",
}


def verify_pinned_inputs() -> dict:
    """Re-hash every pinned input. Raise on the first that has moved."""
    seen = {}
    for relative, expected in sorted(PINNED_INPUTS.items()):
        path = REPO_ROOT / relative
        actual = file_digest(path)
        if actual != expected:
            raise PoseCameraError(
                f"{relative} is a PINNED INPUT of this lane and has "
                f"moved: expected {expected}, found {actual}. The "
                f"rejected camera work must be preserved verbatim, so "
                f"this module refuses to run rather than fit against "
                f"an input nobody can reconstruct.")
        seen[relative] = actual
    return seen


#: Private names imported from sibling modules in the same package.
#: Recorded so the coupling is on the record rather than discovered by
#: the next reader. The lane brief authorises this explicitly.
BORROWED_PRIVATE_NAMES = (
    "refcamera._BRACKET",
    "refcamera._MULTIPLICATIVE",
    "refcamera._YAW_STARTS",
    "refcamera._line_search",
    "refcamera._normalise_angles",
    "refcamera._uncertainty",
    "refcamera._static_world",
    "refcamera._extremum_points",
    "refcamera._iou",
    "refcamera._outline",
    "refcamera._segment",
    "refcamera._jsonable",
    "landmarks._GLYPHS (via landmarks._draw_text)",
    "landmarks._draw_text",
    "landmarks._draw_marker",
)


# =====================================================================
# 2. Thresholds
# =====================================================================
#
# Two kinds, kept visibly apart. The INHERITED ones are read straight
# off `refcamera` at use time so they cannot drift, and they keep their
# meaning because the residual unit (crop width) and the weighting
# (CONFIDENCE_WEIGHT x VISIBILITY_WEIGHT) are unchanged. The NEW ones
# are all EXPERIMENTAL and each says what would promote it.

#: Half-width of the yaw band about a view class's centre. NOT a new
#: number: it is the camera lane's own pre-registered ABSORBING
#: boundary, fixed before its ablation results were read. A view whose
#: yaw must leave its declared class by more than the amount that
#: already counts as absorbing is not that view.
VIEW_PRIOR_HALF_WIDTH_DEG = 10.0

#: Starts in the restricted multistart grid, evenly spaced across the
#: band inclusive of both ends, plus the clamped seed. The frozen
#: 45-degree grid cannot be reused: on a 20-degree band every one of
#: its offsets lands outside.
BAND_START_COUNT = 5

#: How close to a band edge counts as being held AT it. The line
#: search returns a bracket midpoint, so an exactly-equal test would
#: never fire.
AT_BOUND_TOL_DEG = 0.05

#: Pre-registered ablation bands, taken unchanged from the camera
#: lane's `ablation_answer.bands.angle_deg` as quoted in
#: `docs/rc1g/WAVE-B-R1-DESIGN.md` section 5.1. Fixed before any
#: number in this lane was computed.
ABLATION_BANDS = {
    "ROBUST": "< 3.0",
    "PARTIAL": "3.0 - 10.0",
    "ABSORBING": "> 10.0",
}
_ABLATION_ROBUST_DEG = 3.0
_ABLATION_ABSORBING_DEG = 10.0

EXPERIMENTAL_PARAMETERS = {
    "view_prior_half_width_deg": {
        "value": VIEW_PRIOR_HALF_WIDTH_DEG,
        "state": ThresholdState.EXPERIMENTAL.value,
        "provenance":
            "the camera lane's own pre-registered ABSORBING boundary, "
            "fixed before its ablation numbers were read; reused, not "
            "invented",
        "evidence_needed":
            "the spread of recovered yaw across a synthetic corpus of "
            "known cameras rendered at each view class; the "
            "half-width belongs where recovery error stops falling",
    },
    "band_start_count": {
        "value": BAND_START_COUNT,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the fewest starts inside a band that still recover the "
            "same optimum as an exhaustive sweep of that band on the "
            "synthetic corpus",
    },
    "at_bound_tol_deg": {
        "value": AT_BOUND_TOL_DEG,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the residual bracket width of the golden-section search "
            "at the production schedule, measured rather than "
            "assumed; the tolerance belongs just above it",
    },
    "ablation_robust_deg": {
        "value": _ABLATION_ROBUST_DEG,
        "state": ThresholdState.EXPERIMENTAL.value,
        "provenance": "pre-registered by the camera lane, reused",
        "evidence_needed":
            "the pose shift a known-good camera shows under the same "
            "ablation on synthetic evidence, which bounds what counts "
            "as noise",
    },
    "ablation_absorbing_deg": {
        "value": _ABLATION_ABSORBING_DEG,
        "state": ThresholdState.EXPERIMENTAL.value,
        "provenance": "pre-registered by the camera lane, reused",
        "evidence_needed": "as above, for the upper band",
    },
}

#: Inherited unchanged. Read from `refcamera` at use time, and a test
#: asserts these four still equal the frozen module's values -- so a
#: future edit to either side is a test failure rather than a silent
#: loosening.
INHERITED_THRESHOLDS = (
    "MIN_CORRESPONDENCE_WEIGHT",
    "MIN_LANDMARK_SPREAD",
    "MAX_USABLE_LANDMARK_RMS",
    "MAX_LOW_CONFIDENCE_LANDMARK_RMS",
)

#: Retired FROM THE GATE, not deleted. Recorded with the reason,
#: because a threshold that silently disappears is indistinguishable
#: from one that was quietly failed.
RETIRED_THRESHOLDS = {
    "min_usable_iou": {
        "value": refcamera.MIN_USABLE_IOU,
        "was": "a gate on CameraStatus.USABLE",
        "now": "REPORTING_ONLY",
        "reason":
            "whole-head IoU against a candidate that is KNOWN to have "
            "wrong morphology is a morphology measurement. Gating a "
            "camera on it rewarded the fit for absorbing shape error, "
            "because absorbing it made the number that decided the "
            "camera's status go down. This is not a loosened gate: "
            "sheet_front cleared MIN_LOW_CONFIDENCE_IOU by 0.0026 "
            "under the old rule, and that margin never described the "
            "camera at all. A high morphology residual must not fail "
            "camera calibration if the pose anchors are sound, or the "
            "calibration could not measure the very error RC1G exists "
            "to correct.",
    },
    "min_low_confidence_iou": {
        "value": refcamera.MIN_LOW_CONFIDENCE_IOU,
        "was": "a gate on CameraStatus.LOW_CONFIDENCE",
        "now": "REPORTING_ONLY",
        "reason": "see min_usable_iou",
    },
    "silhouette_weight": {
        "value": refcamera.SILHOUETTE_WEIGHT,
        "was": "the weight of the silhouette term in the objective",
        "now": "NOT_APPLICABLE",
        "reason":
            "there is no silhouette term. The head silhouette of this "
            "character IS ears, cranium, muzzle, jaw and chin, so it "
            "carries no pose-anchor content whatsoever; the camera "
            "lane measured the term moving pitch by 13-15 deg in "
            "every view on that evidence alone.",
    },
}


# =====================================================================
# 3. The two classes
# =====================================================================
#
# Membership is decided by ONE mechanical test, and the reason travels
# with the entry rather than in a comment somewhere else:
#
#   A correspondence may steer the camera only if its mesh analogue is
#   a FIXED world point selected by a rule that does not read a
#   boundary extreme of a disputed region.

#: Class A. Every one is a `refcamera.STATIC_PAIRINGS` entry, so its
#: world point is camera-INDEPENDENT.
POSE_ANCHORS: dict = {
    "eye_centre.L":
        "centroid of the eye aperture; the eye-line is the single "
        "strongest roll and yaw cue on this head",
    "eye_centre.R": "see eye_centre.L",
    "canthus_inner.L":
        "medial eye corner -- an interior junction, not a silhouette",
    "canthus_inner.R": "see canthus_inner.L",
    "canthus_outer.L":
        "lateral corner of an INTERIOR feature; it is not a "
        "head-boundary extreme, so it is not re-selected by the "
        "camera under test",
    "canthus_outer.R": "see canthus_outer.L",
    "eye_apex_upper.L":
        "aperture extreme within the eye rim, well inside the head "
        "outline; the rim is a fixed vertex set",
    "eye_apex_upper.R": "see eye_apex_upper.L",
    "eye_apex_lower.L": "see eye_apex_upper.L",
    "eye_apex_lower.R": "see eye_apex_upper.L",
    "brow_inner.L":
        "MEDIAL end of the brow -- a midline-adjacent interior point. "
        "brow_peak is a height and is already UNPAIRED, because the "
        "candidate's brow ridge is two rows of constant z and 'the "
        "highest point' selects a 15-way tie.",
    "brow_inner.R": "see brow_inner.L",
    "nose_root.C": "facial centreline; foremost midline vertex of a "
                   "named row",
    "nose_bridge.C": "facial centreline",
    "nose_tip.C": "facial centreline",
    "mouth_upper.C": "mouth centre, midline",
    "mouth_lower.C": "mouth centre, midline",
    "mouth_corner.L": "corner of an interior feature",
    "mouth_corner.R": "see mouth_corner.L",
    "whisker_pad_centre.L":
        "a CENTROID -- a mean over a region rather than its boundary. "
        "That is exactly why it is admissible where muzzle_side, "
        "which is the same region's lateral extreme, is not.",
    "whisker_pad_centre.R": "see whisker_pad_centre.L",
}

#: Class B. Measured AFTER the freeze; never allowed near the fit.
MORPHOLOGY_TARGETS: dict = {
    "ear_tip.L": "ear apex -- a PROJECTED EXTREMUM, so its world "
                 "point is chosen by the camera under test",
    "ear_tip.R": "see ear_tip.L",
    "ear_side.L": "ear outer boundary / width -- projected extremum",
    "ear_side.R": "see ear_side.L",
    "ear_root_front.L": "ear placement on a disputed cranium",
    "ear_root_front.R": "see ear_root_front.L",
    "ear_root_rear.L": "see ear_root_front.L",
    "ear_root_rear.R": "see ear_root_front.L",
    "ear_inner.L": "concha depth; ear shape",
    "ear_inner.R": "see ear_inner.L",
    "crown.C": "cranium silhouette apex -- projected extremum",
    "forehead_centre.C":
        "cranium silhouette; and its own PAIRING_CAVEATS entry says "
        "the mesh analogue is defensible but not unique",
    "muzzle_side.L": "muzzle width",
    "muzzle_side.R": "see muzzle_side.L",
    "muzzle_upper.C": "muzzle projection",
    "muzzle_lower.C": "muzzle projection",
    "nose_side.L":
        "nose-pad WIDTH. A width is morphology even in an "
        "anchor-rich region, so the nose contributes three anchors "
        "and two targets rather than five of either.",
    "nose_side.R": "see nose_side.L",
    "jaw_side.L": "jaw taper / width -- projected extremum",
    "jaw_side.R": "see jaw_side.L",
    "chin_bottom.C":
        "chin position -- projected extremum, and it carries a "
        "PAIRING_CAVEATS warning that the reference lane's lowest "
        "anatomy-mask row and the mesh's lowest chin vertex are not "
        "the same question",
    "chin_front.C": "chin projection -- projected extremum",
}

#: Not a landmark, so it cannot live in the table above, but it is the
#: single largest Class-B quantity and it is named here so that its
#: exclusion is explicit rather than incidental.
MORPHOLOGY_TARGETS_NON_LANDMARK = {
    "whole_head_silhouette_iou":
        "the head silhouette of this character IS ears, cranium, "
        "muzzle, jaw and chin. It contains no pose-anchor content, "
        "so it is measured and reported and never optimised.",
}

#: Anchor groups the ablation drops one at a time. These are the
#: landmark REGIONS the anchors fall in, and nothing else.
ANCHOR_GROUPS = ("brow", "eyes", "mouth", "nose", "whisker_pads")


def _check_partition() -> None:
    """The two classes must PARTITION the paired vocabulary.

    Checked at import, not trusted. A landmark that `refcamera` pairs
    and this module classifies neither way would silently vanish from
    both the fit and the measurement -- the quietest possible failure,
    and the one that would look like success.
    """
    paired = set(refcamera.STATIC_PAIRINGS) | set(
        refcamera.EXTREMUM_PAIRINGS)
    ours = set(POSE_ANCHORS) | set(MORPHOLOGY_TARGETS)
    both = sorted(set(POSE_ANCHORS) & set(MORPHOLOGY_TARGETS))
    if both:
        raise PoseCameraError(
            f"{both} are classified as BOTH pose anchor and "
            f"morphology target; the classification rule admits "
            f"exactly one answer per landmark")
    missing = sorted(paired - ours)
    if missing:
        raise PoseCameraError(
            f"{missing} are paired by refcamera but classified by "
            f"neither table. A landmark that falls through the "
            f"partition is a refusal, not a default: classify it or "
            f"unpair it.")
    extra = sorted(ours - paired)
    if extra:
        raise PoseCameraError(
            f"{extra} are classified here but refcamera does not pair "
            f"them, so they name a correspondence that does not exist")
    # The rule of section 2 has a hard consequence: NO projected
    # extremum may ever be an anchor, because its world point is
    # re-chosen by the camera under test.
    leaked = sorted(set(refcamera.EXTREMUM_PAIRINGS) & set(POSE_ANCHORS))
    if leaked:
        raise PoseCameraError(
            f"{leaked} are projected extrema and cannot be pose "
            f"anchors: the correspondence is a function of the camera "
            f"being tested, which is the strongest absorbing "
            f"mechanism there is")
    if not set(POSE_ANCHORS) <= set(refcamera.STATIC_PAIRINGS):
        raise PoseCameraError(
            "every pose anchor must be a STATIC pairing with a "
            "camera-independent world point")
    for name in POSE_ANCHORS:
        region = refcamera.LANDMARKS[name][0]
        value = region.value if hasattr(region, "value") else region
        if value not in ANCHOR_GROUPS:
            raise PoseCameraError(
                f"{name} sits in region {value!r}, which is not an "
                f"ablatable anchor group; the ablation would not "
                f"cover it")


# =====================================================================
# 4. The view prior — a pre-fit clamp read from frozen sources
# =====================================================================


class ViewPriorCompliance(str, Enum):
    """Whether the fitted yaw needed the prior to stay in its class."""

    INSIDE = "INSIDE"
    AT_BOUND = "AT_BOUND"
    REFUSED = "REFUSED"


class YawDeterminedBy(str, Enum):
    """What actually decided the fitted yaw."""

    #: the free optimum lies strictly inside the band
    ANCHORS = "ANCHORS"
    #: the fit is held at an edge of the band
    PRIOR_BOUND = "PRIOR_BOUND"


def yaw_band(view: ViewId, facing_sign: int) -> tuple:
    """The hard yaw interval for a view, in degrees.

    Read from `contracts.VIEW_ROLE` and the landmark lane's MEASURED
    `facing_sign`, and from nothing else. `refcamera._seed` fixes the
    sign convention: a subject facing the viewer's right presents its
    right side, which is a NEGATIVE yaw, so a profile's class centre is
    -90 * facing_sign.

    The three-quarter band invents no new constant. A three-quarter
    view is by definition neither a front nor a profile, so its band is
    the arc left over on the facing side once the FRONT and PROFILE
    bands are removed. It is wide because we have no measurement of
    this sheet's three-quarter angle and inventing one would be exactly
    the arbitrary tuning the mission forbids; its job is only to
    prevent a view-class FLIP.
    """
    view = ViewId(view)
    role = VIEW_ROLE[view]
    half = VIEW_PRIOR_HALF_WIDTH_DEG
    facing = int(facing_sign)
    if role is ViewRole.FRONT:
        return (-half, half)
    if facing == 0:
        raise InsufficientEvidence(
            f"{view.value}: role {role.value} needs a measured facing "
            f"sign to place its yaw band, and the landmark lane "
            f"recorded 0. A band guessed from a view name would be an "
            f"invented direction.")
    if role is ViewRole.PROFILE:
        centre = -90.0 * facing
        return (centre - half, centre + half)
    if role is ViewRole.THREE_QUARTER:
        lo = -facing * half
        hi = -facing * (90.0 - half)
        return (min(lo, hi), max(lo, hi))
    raise PoseCameraError(f"no yaw band defined for role {role!r}")


def in_band(yaw_deg: float, band: tuple) -> bool:
    """Strictly inside, edges excluded."""
    return band[0] < float(yaw_deg) < band[1]


def _clamp(value: float, band: tuple) -> float:
    return min(max(float(value), band[0]), band[1])


def view_bands(data: dict | None = None) -> dict:
    """Every view's band, so a reader can check the classes are apart."""
    data = refcamera.load_reference_landmarks() if data is None else data
    out = {}
    for view in VIEW_ORDER:
        record = data["views"][view.value]
        out[view.value] = {
            "role": record["role"],
            "facing_sign": int(record["facing_sign"]),
            "shows_anatomical_side": record["shows_anatomical_side"],
            "band_deg": list(yaw_band(view, record["facing_sign"])),
        }
    return out


# =====================================================================
# 5. Anchor evidence — Class A and nothing else
# =====================================================================


def anchor_evidence(view: ViewId, data: dict | None = None,
                    *, full: dict | None = None) -> dict:
    """The ONLY evidence the fit is allowed to see.

    Deliberately not a filtered copy of `refcamera.reference_evidence`:
    the mask grids and the scored-band row are ABSENT, so
    `refcamera.make_objective`'s silhouette path raises rather than
    quietly contributing, and `extremum` is empty, so
    `_extremum_points` returns nothing. The objective cannot reach a
    Class-B quantity even if a future edit asked it to.
    """
    view = ViewId(view)
    full = (refcamera.reference_evidence(view, data) if full is None
            else full)
    static = {name: entry for name, entry in sorted(full["static"].items())
              if name in POSE_ANCHORS}
    dropped = {name: MORPHOLOGY_TARGETS[name]
               for name in sorted(set(full["static"])
                                  | set(full["extremum"]))
               if name in MORPHOLOGY_TARGETS}
    return {
        "view": view.value,
        "role": full["role"],
        "frame": full["frame"],
        "static": static,
        # empty by construction, and it stays empty
        "extremum": {},
        "facing_sign": int(full["facing_sign"]),
        "shows_anatomical_side": full["shows_anatomical_side"],
        "skipped": dict(full["skipped"]),
        "excluded_as_morphology": dropped,
        "landmarks_digest": full["landmarks_digest"],
    }


def anchor_world_points(mesh: dict | None = None) -> dict:
    """The candidate world point behind each pose anchor.

    Camera-independent by construction: every anchor is a
    `STATIC_PAIRINGS` entry, so this is a pure function of the mesh.
    """
    points = refcamera.mesh_landmark_points(mesh)
    return {name: points[name] for name in sorted(POSE_ANCHORS)}


def anchor_budget(evidence: dict, world: dict) -> dict:
    """The per-view evidence budget, recomputed at fit time.

    Weight uses the FROZEN `CONFIDENCE_WEIGHT x VISIBILITY_WEIGHT`
    unchanged, so `MIN_CORRESPONDENCE_WEIGHT` keeps its meaning and is
    reused rather than re-derived.
    """
    names = sorted(evidence["static"])
    weight = float(sum(evidence["static"][n]["weight"] for n in names))
    image = np.array([evidence["static"][n]["image"] for n in names],
                     dtype=np.float64) if names else np.zeros((0, 2))
    spread = float(np.ptp(image, axis=0).max()) if len(image) else 0.0
    points = np.array([world[n] for n in names], dtype=np.float64) \
        if names else np.zeros((0, 3))
    ratios = None
    if len(points) >= 3:
        centred = points - points.mean(axis=0)
        singular = np.linalg.svd(centred, compute_uv=False)
        first = max(float(singular[0]), 1e-12)
        ratios = [float(singular[1] / first), float(singular[2] / first)]
    return {
        "pose_anchor_count": len(names),
        "pose_anchor_weight": weight,
        "pose_anchor_spread": spread,
        "pose_anchor_world_svd_ratios": ratios,
        "pose_anchor_names": names,
        "weighting":
            "frozen refcamera CONFIDENCE_WEIGHT x VISIBILITY_WEIGHT, "
            "unchanged; residuals are in units of CROP WIDTH in the "
            "square-normalised fit frame, also unchanged",
    }


def _check_anchor_evidence(evidence: dict, world: dict,
                           budget: dict) -> None:
    """Refuse, rather than fit, anchors that cannot fix a camera.

    There is deliberately no fallback to Class B. The fallback IS the
    bug: backfilling ear correspondences to reach the weight floor is
    exactly how `sheet_profile` ended up at -114.1 degrees.
    """
    view = evidence["view"]
    if budget["pose_anchor_weight"] < refcamera.MIN_CORRESPONDENCE_WEIGHT:
        raise InsufficientEvidence(
            f"{view}: pose-anchor weight "
            f"{budget['pose_anchor_weight']:.2f} is below the frozen "
            f"minimum {refcamera.MIN_CORRESPONDENCE_WEIGHT}. This "
            f"lane does not backfill from morphology targets to reach "
            f"the floor; a camera steered by ears is the defect being "
            f"repaired.")
    if budget["pose_anchor_spread"] < refcamera.MIN_LANDMARK_SPREAD:
        raise InsufficientEvidence(
            f"{view}: the pose anchors span only "
            f"{budget['pose_anchor_spread']:.4f} of the fit frame; "
            f"they are effectively coincident and cannot fix a camera")
    ratios = budget["pose_anchor_world_svd_ratios"]
    if ratios is None:
        raise InsufficientEvidence(
            f"{view}: fewer than three anchor world points, so "
            f"rotation is not determined even in principle")
    if ratios[0] < 1e-6:
        raise InsufficientEvidence(
            f"{view}: the anchor world points are collinear "
            f"(sigma2/sigma1 = {ratios[0]:.3e}), so a camera fitted to "
            f"them would be underdetermined in rotation")
    missing = sorted(set(evidence["static"]) - set(world))
    if missing:
        raise PoseCameraError(
            f"{view}: no candidate world point for {missing}")


# =====================================================================
# 6. The anchors-only objective, and a BOUNDED optimiser
# =====================================================================


def _fit_mesh(world: dict, names: list) -> dict:
    """A mesh-shaped object carrying ONLY the anchor world points.

    `refcamera.make_objective` reads three things off a mesh:
    `head_verts` (for the projected head, which only the extremum
    machinery consumes), `verts` and `silhouette_tris` (which only the
    silhouette term consumes). Handing it the anchor points and an
    EMPTY triangle set means the objective is not merely told to
    ignore the candidate's shape -- there is no candidate shape in the
    object it was built from. Deforming the ears cannot move a number
    it can see.
    """
    points = (np.array([world[n] for n in names], dtype=np.float64)
              if names else np.zeros((0, 3)))
    return {
        "candidate": CANDIDATE,
        "head_verts": points,
        "verts": np.zeros((0, 3), dtype=np.float64),
        "silhouette_tris": np.zeros((0, 3), dtype=np.int64),
    }


def anchor_objective(evidence: dict, world: dict, template: dict):
    """The scalar cost. Anchors only, no silhouette, no extremum.

    Reuses `refcamera.make_objective` so the residual definition, the
    weighting and the unit are the frozen ones rather than a
    re-derivation. Only the SCALAR half of its return is kept: the
    detail half computes a silhouette, and on anchor evidence -- which
    carries no mask grids -- it raises. That is the intended
    behaviour, and `test_posecamera.py` asserts it.
    """
    names = sorted(evidence["static"])
    cost, _detail = refcamera.make_objective(
        evidence, _fit_mesh(world, names), template,
        {name: world[name] for name in names}, {},
        use_silhouette=False)
    return cost


def anchor_detail(cam: dict, evidence: dict, world: dict) -> dict:
    """Per-anchor residuals under a given camera.

    The same weighted-RMS definition the objective uses, written out so
    the REPORTED number is computed by code that can be read rather
    than inferred from a cost scalar. A test asserts the two agree to
    1e-12, which is what makes this a restatement and not a second
    opinion.
    """
    names = sorted(evidence["static"])
    if not names:
        raise PoseCameraError("no pose anchors to score")
    image = np.array([evidence["static"][n]["image"] for n in names],
                     dtype=np.float64)
    weights = np.array([evidence["static"][n]["weight"] for n in names],
                       dtype=np.float64)
    got = project(cam, np.array([world[n] for n in names],
                                dtype=np.float64))
    delta = got - image
    errors = np.hypot(delta[:, 0], delta[:, 1])
    total = float(weights.sum())
    rms = math.sqrt(float((weights * errors * errors).sum()) / total)
    bias = delta.mean(axis=0)
    by_region: dict = {}
    for index, name in enumerate(names):
        by_region.setdefault(
            evidence["static"][name]["region"], []).append(
                float(errors[index]))
    per_region = {
        region: {"rms": float(np.sqrt(np.mean(np.square(values)))),
                 "max": float(max(values)), "count": len(values)}
        for region, values in sorted(by_region.items())}
    return {
        "pose_anchor_rms": rms,
        "pose_anchor_max": float(errors.max()),
        "per_landmark": {name: round(float(errors[i]), 6)
                         for i, name in enumerate(names)},
        "per_landmark_delta": {
            name: [round(float(delta[i, 0]), 6),
                   round(float(delta[i, 1]), 6)]
            for i, name in enumerate(names)},
        "per_region": per_region,
        "worst": names[int(np.argmax(errors))],
        "bias_norm": float(np.hypot(bias[0], bias[1])),
        "scatter_norm": float(np.sqrt(
            ((delta - bias) ** 2).sum(axis=1).mean())),
        "units": "fractions of CROP WIDTH in the square-normalised "
                 "fit frame",
    }


def _descend_bounded(params, cost, order, sweeps, steps,
                     bounds: dict) -> dict:
    """`refcamera._descend`, with hard intervals on named parameters.

    The bound is applied to the SEARCH, never to the cost. A soft
    penalty would let a large enough shape error buy its way out of
    the band, which is the failure being repaired.
    """
    params = dict(params)
    bracket = {key: refcamera._BRACKET[key] for key in order}
    for _sweep in range(sweeps):
        for key in order:
            span = bracket[key]
            if key in refcamera._MULTIPLICATIVE:
                low = max(params[key] / (1.0 + span), 1e-6)
                high = params[key] * (1.0 + span)
            else:
                low, high = params[key] - span, params[key] + span
            if key in bounds:
                band = bounds[key]
                low, high = max(low, band[0]), min(high, band[1])
                if high <= low:
                    low = high = _clamp(params[key], band)
            params[key] = refcamera._line_search(
                params, key, low, high, cost, steps)
            bracket[key] = span * 0.5
    return params


def band_starts(band: tuple, seed_yaw: float,
                count: int = BAND_START_COUNT) -> list:
    """The restricted multistart grid: starts INSIDE the band only.

    `refcamera._YAW_STARTS` is a 45-degree grid over the whole circle
    and cannot be reused -- on a 20-degree band every one of its
    offsets falls outside, so restricting it would leave a single
    start. The grid is therefore evenly spaced across the band itself,
    with the clamped seed first so ties break toward the evidence.
    """
    lo, hi = float(band[0]), float(band[1])
    starts = [_clamp(seed_yaw, band)]
    if count > 1:
        for index in range(count):
            starts.append(lo + (hi - lo) * index / (count - 1))
    else:
        starts.append((lo + hi) / 2.0)
    out: list = []
    for value in starts:
        if not any(abs(value - kept) < 1e-9 for kept in out):
            out.append(float(value))
    return out


def _multistart_bounded(base, cost, order, sweeps, steps, bounds,
                        starts) -> tuple:
    """Deterministic: fixed start order, strict improvement only."""
    best, score = None, float("inf")
    for start in starts:
        trial = dict(base)
        if "yaw_deg" in bounds:
            trial["yaw_deg"] = _clamp(start, bounds["yaw_deg"])
        else:
            trial["yaw_deg"] = float(start)
        trial = _descend_bounded(trial, cost, order, sweeps, steps,
                                 bounds)
        value = cost(trial)
        if value < score:
            best, score = trial, value
    if best is None:
        raise PoseCameraError("the multistart grid was empty")
    return best, score


def _seed(evidence: dict, world: dict, band: tuple) -> dict:
    """A start derived from the anchors themselves, clamped into band.

    Scale is seeded from the ratio of the anchors' IMAGE extent to
    their own WORLD extent, and the centre from the anchors' image
    mean -- consistent with a camera whose `target` is the anchor
    centroid, so the seed is already a roughly correct camera rather
    than a guess the multistart has to rescue.
    """
    names = sorted(evidence["static"])
    image = np.array([evidence["static"][n]["image"] for n in names],
                     dtype=np.float64)
    points = np.array([world[n] for n in names], dtype=np.float64)
    extent = float(np.ptp(points, axis=0).max()) or 1.0
    spread = float(np.ptp(image, axis=0).max())
    role = evidence["role"]
    facing = int(evidence["facing_sign"])
    if role == ViewRole.PROFILE.value:
        yaw = -90.0 * facing
    elif role == ViewRole.THREE_QUARTER.value:
        yaw = -40.0 * facing
    else:
        yaw = 0.0
    return {
        "yaw_deg": _clamp(yaw, band),
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "subject_scale": float(max(spread, 1e-3) / extent),
        "centre_u": float(image[:, 0].mean()),
        "centre_v": float(image[:, 1].mean()),
    }


# =====================================================================
# 7. Fit the pose, then FREEZE it
# =====================================================================


def _template(evidence: dict, world: dict, names: list) -> dict:
    """The camera skeleton the fit varies.

    `target` is the ANCHOR CENTROID, not the head centroid. This is the
    one place the design document left open and the invariance tests
    closed: a target derived from every head vertex MOVES when the ears
    move, and the fit then absorbs that motion into centre_u/centre_v.
    A camera whose pivot is a function of disputed morphology is not
    decoupled from it, however carefully the objective is filtered.
    """
    points = np.array([world[n] for n in names], dtype=np.float64)
    frame = evidence["frame"]
    return camera(
        evidence["role"], yaw_deg=0.0, pitch_deg=0.0,
        subject_scale=1.0, target=points.mean(axis=0),
        projection="orthographic",
        crop=(frame["crop"]["x0"], frame["crop"]["y0"],
              frame["crop"]["x1"], frame["crop"]["y1"]))


def _ablate(evidence: dict, world: dict, band: tuple, fitted: dict,
            schedule: dict) -> dict:
    """Drop each anchor group, refit locally, record the pose shift.

    Refitted from the full answer rather than from the seed, because
    the question is 'how far does the pose MOVE when this group goes',
    not 'where would a fresh search land'. A group whose removal takes
    the budget below the frozen weight floor is recorded as
    NOT_ABLATABLE -- an unmeasured group is not a passing one, and
    saying so is the whole point of the exercise.
    """
    order = refcamera.PARAMETER_ORDER
    bounds = {"yaw_deg": band}
    out: dict = {}
    for group in ANCHOR_GROUPS:
        kept = {name: entry
                for name, entry in evidence["static"].items()
                if entry["region"] != group}
        dropped = sorted(set(evidence["static"]) - set(kept))
        if not dropped:
            out[group] = {"verdict": "ABSENT_IN_VIEW", "dropped": [],
                          "note": "no anchor of this group is usable "
                                  "in this view, so there is nothing "
                                  "to drop"}
            continue
        reduced = dict(evidence)
        reduced["static"] = kept
        budget = anchor_budget(reduced, world)
        if budget["pose_anchor_weight"] < \
                refcamera.MIN_CORRESPONDENCE_WEIGHT or \
                budget["pose_anchor_count"] < 3:
            out[group] = {
                "verdict": "NOT_ABLATABLE",
                "dropped": dropped,
                "remaining_weight": budget["pose_anchor_weight"],
                "note":
                    f"dropping this group leaves weight "
                    f"{budget['pose_anchor_weight']:.2f}, below the "
                    f"frozen floor "
                    f"{refcamera.MIN_CORRESPONDENCE_WEIGHT}. The "
                    f"refit is refused rather than run on evidence "
                    f"this lane would not accept for a real camera, "
                    f"so this group's contribution is UNMEASURED.",
            }
            continue
        names = sorted(kept)
        cost = anchor_objective(reduced, world,
                                _template(reduced, world, names))
        params = _descend_bounded(
            {k: fitted[k] for k in order}, cost, order,
            schedule["landmark_sweeps"],
            schedule["landmark_line_steps"], bounds)
        params = refcamera._normalise_angles(params)
        shift = {key: float(params[key] - fitted[key])
                 for key in ("yaw_deg", "pitch_deg", "roll_deg")}
        largest = max(abs(value) for value in shift.values())
        if largest < _ABLATION_ROBUST_DEG:
            verdict = "ROBUST"
        elif largest <= _ABLATION_ABSORBING_DEG:
            verdict = "PARTIAL"
        else:
            verdict = "ABSORBING"
        out[group] = {
            "verdict": verdict,
            "dropped": dropped,
            "remaining_weight": budget["pose_anchor_weight"],
            "angle_shift_deg": shift,
            "largest_angle_shift_deg": float(largest),
            "scale_shift_relative": float(
                params["subject_scale"] / fitted["subject_scale"] - 1.0),
        }
    return out


def pose_status(pose_fit: dict) -> tuple:
    """Map a POSE_FIT_SCORE onto a status and a confidence.

    Section 5.3 of the design contract, implemented literally. It reads
    the pose fit and NOTHING about morphology: a large morphology
    residual must not fail camera calibration when the pose anchors are
    sound, or the calibration could not measure the very error RC1G
    exists to correct.
    """
    rms = float(pose_fit["pose_anchor_rms"])
    weight = float(pose_fit["pose_anchor_weight"])
    compliance = pose_fit["view_prior_compliance"]
    absorbing = [group for group, entry
                 in pose_fit["anchor_group_ablation"].items()
                 if entry["verdict"] == "ABSORBING"]
    if (rms <= refcamera.MAX_USABLE_LANDMARK_RMS
            and compliance == ViewPriorCompliance.INSIDE.value
            and weight >= refcamera.MIN_CORRESPONDENCE_WEIGHT
            and not absorbing):
        return CameraStatus.USABLE, Confidence.MEASURED
    if (rms <= refcamera.MAX_LOW_CONFIDENCE_LANDMARK_RMS
            and compliance in (ViewPriorCompliance.INSIDE.value,
                               ViewPriorCompliance.AT_BOUND.value)):
        return CameraStatus.LOW_CONFIDENCE, Confidence.ESTIMATED
    return CameraStatus.EXCLUDED_FROM_METRIC_GATE, Confidence.UNKNOWN


def fit_pose(view: ViewId, data: dict | None = None, *,
             evidence: dict | None = None, mesh: dict | None = None,
             schedule: dict | None = None) -> dict:
    """Calibrate ONE view's camera from pose anchors alone, and freeze it.

    Returns a complete camera record. Nothing about the candidate's
    ears, cranium, muzzle, jaw or chin, and nothing about the head
    silhouette, took any part in producing it.
    """
    view = ViewId(view)
    evidence = (anchor_evidence(view, data) if evidence is None
                else evidence)
    world = anchor_world_points(mesh)
    budget = anchor_budget(evidence, world)
    _check_anchor_evidence(evidence, world, budget)
    band = yaw_band(view, evidence["facing_sign"])
    plan = refcamera._schedule(schedule)

    names = sorted(evidence["static"])
    template = _template(evidence, world, names)
    cost = anchor_objective(evidence, world, template)
    order = refcamera.PARAMETER_ORDER
    bounds = {"yaw_deg": band}
    seed = _seed(evidence, world, band)

    params, score = _multistart_bounded(
        seed, cost, order, plan["landmark_sweeps"],
        plan["landmark_line_steps"], bounds,
        band_starts(band, seed["yaw_deg"]))
    params = refcamera._normalise_angles(params)
    params["yaw_deg"] = _clamp(params["yaw_deg"], band)
    score = cost(params)
    if not math.isfinite(score):
        raise InsufficientEvidence(
            f"{view.value}: the anchor fit did not converge to a "
            f"realisable orthographic camera")

    # What the anchors would have said with no prior at all. Reported,
    # never used: it is how `yaw_determined_by` is answered by
    # measurement rather than by a tolerance guess.
    free_params, _free_score = refcamera._multistart_descend(
        dict(seed), cost, order, plan["landmark_sweeps"],
        plan["landmark_line_steps"])
    free_params = refcamera._normalise_angles(free_params)
    free_inside = in_band(free_params["yaw_deg"], band)

    edge = min(abs(params["yaw_deg"] - band[0]),
               abs(params["yaw_deg"] - band[1]))
    at_bound = edge <= AT_BOUND_TOL_DEG
    compliance = (ViewPriorCompliance.AT_BOUND if at_bound
                  else ViewPriorCompliance.INSIDE)
    determined = (YawDeterminedBy.ANCHORS
                  if free_inside and not at_bound
                  else YawDeterminedBy.PRIOR_BOUND)

    cam = dict(template)
    cam.update({key: float(params[key]) for key in order})
    for key in ("algorithm", "correspondences", "landmark_names",
                "residual", "uncertainty", "confidence"):
        cam.pop(key, None)
    cam = {key: cam[key] for key in sorted(cam)}

    detail = anchor_detail(cam, evidence, world)
    ablation = _ablate(evidence, world, band, params, plan)

    pose_fit = {
        "pose_anchor_rms": detail["pose_anchor_rms"],
        "pose_anchor_max": detail["pose_anchor_max"],
        "pose_anchor_count": budget["pose_anchor_count"],
        "pose_anchor_weight": budget["pose_anchor_weight"],
        "pose_anchor_spread": budget["pose_anchor_spread"],
        "pose_anchor_world_svd_ratios":
            budget["pose_anchor_world_svd_ratios"],
        "per_landmark": detail["per_landmark"],
        "per_landmark_delta": detail["per_landmark_delta"],
        "per_region": detail["per_region"],
        "worst": detail["worst"],
        "bias_norm": detail["bias_norm"],
        "scatter_norm": detail["scatter_norm"],
        "yaw_band_deg": [float(band[0]), float(band[1])],
        "view_prior_compliance": compliance.value,
        "distance_to_band_edge_deg": float(edge),
        "yaw_determined_by": determined.value,
        "free_fit_no_prior": {
            "yaw_deg": float(free_params["yaw_deg"]),
            "pitch_deg": float(free_params["pitch_deg"]),
            "roll_deg": float(free_params["roll_deg"]),
            "inside_band": bool(free_inside),
            "note":
                "the unclamped anchor optimum, REPORTED AND NOT USED. "
                "It answers 'did the anchors choose this yaw, or did "
                "the prior hold it?' by measurement instead of by a "
                "tolerance on the band edge.",
        },
        "parameter_determinacy": refcamera._uncertainty(
            params, cost, order, score),
        "parameter_determinacy_note":
            "how far each parameter moves before the anchor cost "
            "doubles, probed on the UNCLAMPED cost surface -- the "
            "honest question is what the anchors determine, not what "
            "the prior permits. `null` means the cost never doubled "
            "inside the probe, i.e. the anchors barely constrain that "
            "axis. With the silhouette term gone, pitch and roll are "
            "expected to be weakly determined on a near-frontal view, "
            "and that is reported rather than propped up.",
        "anchor_group_ablation": ablation,
        "ablation_bands_deg": dict(ABLATION_BANDS),
        "units": detail["units"],
    }
    status, confidence = pose_status(pose_fit)
    pose_fit["pose_fit_confidence"] = confidence.value

    record = {
        "schema_version": CAMERA_SCHEMA_VERSION,
        "posecamera_version": POSECAMERA_VERSION,
        "view": view.value,
        "view_role": evidence["role"],
        "candidate": CANDIDATE,
        "candidate_note":
            "an unapproved work in progress; calibrating a camera "
            "against it is measurement and is not an approval",
        "frame": evidence["frame"],
        "camera": cam,
        "camera_digest": digest(cam),
        "status": status.value,
        "confidence": confidence.value,
        "independently_calibrated": True,
        "pose_fit": pose_fit,
        "decoupling": {
            "fitted_from": sorted(evidence["static"]),
            "excluded_as_morphology": evidence["excluded_as_morphology"],
            "silhouette_term": "ABSENT",
            "extremum_correspondences": "ABSENT",
            "objective_saw_mask_grids": False,
            "objective_saw_candidate_triangles": False,
            "camera_target":
                "the ANCHOR CENTROID, so the pivot is not a function "
                "of disputed morphology",
            "guarantee":
                "the objective was built from an anchor-only evidence "
                "dict carrying no mask grids and no extremum entries, "
                "over a mesh object whose vertices ARE the anchor "
                "world points and which has zero triangles. It could "
                "not read a Class-B quantity if it were asked to.",
        },
        "evidence": {
            "landmarks_digest": evidence["landmarks_digest"],
            "sheet_sha256": views.SHEET_SHA256,
            "anchors": sorted(evidence["static"]),
            "anchor_weighting": budget["weighting"],
            "unpaired_present_in_view": sorted(evidence["skipped"]),
            "facing_sign": evidence["facing_sign"],
            "shows_anatomical_side": evidence["shows_anatomical_side"],
            "handedness_source":
                "facing_sign / shows_anatomical_side from the "
                "integrated landmark data. The side-label PROSE in "
                "views.py is known to be mirrored; no direction here "
                "is derived from a string.",
        },
        "model_selection": {
            "chosen": "orthographic",
            "perspective_considered": False,
            "rationale":
                "orthographic is the honest default for flat concept "
                "art, and this lane has no anchor evidence of "
                "foreshortening to justify the extra parameter. The "
                "camera lane, which did try perspective, chose "
                "orthographic in all four views anyway.",
        },
        "algorithm": algorithm("rc1g_fit_pose", "1.0.0", {
            "schedule": plan,
            "production_schedule": plan == refcamera.SCHEDULE,
            "parameter_order": list(order),
            "yaw_band_deg": [float(band[0]), float(band[1])],
            "band_starts": band_starts(band, seed["yaw_deg"]),
            "prior_kind": "HARD_CLAMP_ON_SEARCH_NEVER_A_COST_TERM",
            "silhouette_weight": None,
            "multiplicative": sorted(refcamera._MULTIPLICATIVE),
        }),
        "thresholds": EXPERIMENTAL_PARAMETERS,
        "inherited_thresholds": {
            name.lower(): getattr(refcamera, name)
            for name in INHERITED_THRESHOLDS
        },
        "retired_thresholds": RETIRED_THRESHOLDS,
        "notes": [],
    }
    if determined is YawDeterminedBy.PRIOR_BOUND:
        record["notes"].append(
            "yaw is held by the view prior rather than chosen by the "
            "anchors; the free optimum is "
            f"{free_params['yaw_deg']:.2f} deg, "
            f"{'inside' if free_inside else 'OUTSIDE'} the band. This "
            "is reported, not resolved: widening the band to make the "
            "fit free would restore the failure being repaired.")
    for name in sorted(set(evidence["static"])
                       & set(refcamera.PAIRING_CAVEATS)):
        record["notes"].append(
            f"{name}: {refcamera.PAIRING_CAVEATS[name]}")
    record["digest"] = pose_digest(record)
    return record


def pose_digest(record: dict) -> str:
    """SHA-256 of a record, EXCLUDING its own digest field."""
    return digest({k: v for k, v in record.items() if k != "digest"})


# =====================================================================
# 8. AFTER the freeze: measure morphology, return residuals only
# =====================================================================

#: Names that would make a return value a camera. `measure_morphology`
#: refuses to hand any of them back, at any depth. The point is not
#: politeness: it is that moving one `return` cannot turn the
#: measurement into a feedback loop, because the guard would fire.
_PARAMETER_KEYS = frozenset(
    refcamera.PERSPECTIVE_PARAMETER_ORDER) | {
        "camera", "target", "projection", "lens_mm", "params"}


def _assert_returns_no_parameters(payload, path="morphology") -> None:
    if isinstance(payload, dict):
        offending = sorted(set(payload) & _PARAMETER_KEYS)
        if offending:
            raise PoseCameraError(
                f"{path} would return camera parameter(s) {offending}. "
                f"The morphology measurement takes a frozen camera and "
                f"returns residuals; returning a parameter is the "
                f"feedback loop this architecture exists to prevent.")
        for key, value in payload.items():
            _assert_returns_no_parameters(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            _assert_returns_no_parameters(value, f"{path}[{index}]")


def measure_morphology(record: dict, *, mesh: dict | None = None,
                       data: dict | None = None,
                       full: dict | None = None) -> dict:
    """Everything the frozen camera leaves over. The PRODUCT, not a fault.

    Takes the camera BY VALUE: the record is deep-copied on entry and
    its `camera_digest` is verified on entry and again on exit, so a
    measurement that mutated the pose would be a hard error rather than
    a silent one. Returns residuals and nothing that could be fed back.

    Projected extrema are legitimate HERE, where they were not in the
    fit: with the camera frozen, the fact that `_extremum_points`
    re-selects its vertex under the camera no longer creates a channel
    from shape error into rotation. It just measures the candidate's
    outline where the reference lane measured the painting's.
    """
    frozen = copy.deepcopy(record)
    cam = frozen["camera"]
    if digest(cam) != frozen["camera_digest"]:
        raise PoseCameraError(
            f"{frozen['view']}: the camera does not hash to its own "
            f"recorded digest, so it is not the frozen camera")
    view = ViewId(frozen["view"])
    mesh = refcamera.candidate_mesh() if mesh is None else mesh
    full = (refcamera.reference_evidence(view, data) if full is None
            else full)
    points = refcamera.mesh_landmark_points(mesh)
    pools = refcamera.extremum_vertex_sets(mesh)

    per_landmark: dict = {}
    unmeasured: dict = {}
    reference_xy: dict = {}
    candidate_xy: dict = {}

    static_targets = sorted(set(full["static"]) & set(MORPHOLOGY_TARGETS))
    if static_targets:
        got = project(cam, np.array([points[n] for n in static_targets],
                                    dtype=np.float64))
        for index, name in enumerate(static_targets):
            want = full["static"][name]["image"]
            delta = [float(got[index, 0] - want[0]),
                     float(got[index, 1] - want[1])]
            per_landmark[name] = {
                "error": float(np.hypot(delta[0], delta[1])),
                "delta": delta,
                "kind": "static",
                "region": full["static"][name]["region"],
                "confidence": full["static"][name]["confidence"],
                "visibility": full["static"][name]["visibility"],
            }
            reference_xy[name] = [float(want[0]), float(want[1])]
            candidate_xy[name] = [float(got[index, 0]),
                                  float(got[index, 1])]

    projected_head = project(cam, mesh["head_verts"])
    extrema = refcamera._extremum_points(cam, pools, full, projected_head)
    for name in sorted(full["extremum"]):
        entry = full["extremum"][name]
        want = entry["image"]
        if name not in extrema:
            unmeasured[name] = (
                "the extremum axis this landmark is taken along does "
                "not reach the image under this camera, so the "
                "candidate's analogue is a tie-break rather than a "
                "measurement and it is left unmeasured")
            continue
        px, py, component = extrema[name]
        value = (px, py)[component]
        delta = [0.0, 0.0]
        delta[component] = float(value - want[component])
        per_landmark[name] = {
            "error": abs(float(value - want[component])),
            "delta": delta,
            "kind": "extremum",
            "axis": ("x", "y")[component],
            "region": entry["region"],
            "confidence": entry["confidence"],
            "visibility": entry["visibility"],
        }
        reference_xy[name] = [float(want[0]), float(want[1])]
        candidate_xy[name] = [float(px), float(py)]

    for name in sorted(MORPHOLOGY_TARGETS):
        if name in per_landmark or name in unmeasured:
            continue
        unmeasured[name] = (
            "not usable in this view (occluded, out of frame, or "
            "carrying no coordinate). Absence of evidence is not "
            "agreement, so no number is invented for it.")

    by_region: dict = {}
    for name, entry in per_landmark.items():
        by_region.setdefault(entry["region"], []).append(entry["error"])
    per_region = {
        region: {"rms": float(np.sqrt(np.mean(np.square(values)))),
                 "max": float(max(values)), "count": len(values)}
        for region, values in sorted(by_region.items())}

    candidate = refcamera.candidate_mask(frozen)
    iou, dice, union = refcamera._iou(candidate, full)

    return_value = {
        "view": view.value,
        "measured_through":
            "the FROZEN camera, passed by value; this function returns "
            "residuals and no parameter of any kind",
        "frozen_camera_digest": frozen["camera_digest"],
        "mesh_digest": mesh["digest"],
        "landmarks_digest": full["landmarks_digest"],
        "mask_digest": full["mask_digest"],
        "per_landmark": {name: round(entry["error"], 6)
                         for name, entry in sorted(per_landmark.items())},
        "per_landmark_detail": {name: entry for name, entry
                                in sorted(per_landmark.items())},
        "unmeasured": unmeasured,
        "per_region": per_region,
        "dominant_region": (max(per_region,
                                key=lambda r: per_region[r]["rms"])
                            if per_region else None),
        "worst": (max(per_landmark,
                      key=lambda k: per_landmark[k]["error"])
                  if per_landmark else None),
        "morphology_rms": (
            float(np.sqrt(np.mean(np.square(
                [e["error"] for e in per_landmark.values()]))))
            if per_landmark else None),
        "silhouette_iou": float(iou),
        "silhouette_dice": float(dice),
        "silhouette_scored_cells": int(union),
        "silhouette_note":
            "REPORTED, NOT OPTIMISED. Whole-head IoU is a Class-B "
            "quantity: the head outline of this character is ears, "
            "cranium, muzzle, jaw and chin. It decides nothing about "
            "the camera, and a low value here on a candidate known to "
            "have wrong morphology is the measurement working, not "
            "the camera failing.",
        "signed_extent_delta": _signed_extent_delta(
            per_landmark, reference_xy, candidate_xy),
        "units": "fractions of CROP WIDTH in the square-normalised fit "
                 "frame; x runs right and y runs DOWN",
        "decides_about_the_camera": "NOTHING",
    }
    _assert_returns_no_parameters(return_value)
    if digest(frozen["camera"]) != record["camera_digest"]:
        raise PoseCameraError(
            f"{view.value}: the frozen camera was mutated while "
            f"morphology was measured")
    return return_value


def _signed_extent_delta(per_landmark: dict, reference_xy: dict,
                         candidate_xy: dict) -> dict:
    """Per region: is the candidate wider / taller than the reference?

    A sign RC1G can act on. `x` runs right and `y` runs DOWN, so a
    positive `height_delta` means the candidate spans MORE image height
    than the reference does across the same landmarks. An extent needs
    two points to exist; with one, only the centroid offset is given,
    and the extent is `null` rather than zero.
    """
    grouped: dict = {}
    for name, entry in per_landmark.items():
        grouped.setdefault(entry["region"], []).append(name)
    out: dict = {}
    for region, names in sorted(grouped.items()):
        ref = np.array([reference_xy[n] for n in sorted(names)])
        got = np.array([candidate_xy[n] for n in sorted(names)])
        centroid = (got.mean(axis=0) - ref.mean(axis=0)).tolist()
        entry = {
            "landmarks": sorted(names),
            "centroid_delta": [float(centroid[0]), float(centroid[1])],
            "width_delta": None,
            "height_delta": None,
            "reading": None,
        }
        if len(names) >= 2:
            width = float(np.ptp(got[:, 0]) - np.ptp(ref[:, 0]))
            height = float(np.ptp(got[:, 1]) - np.ptp(ref[:, 1]))
            entry["width_delta"] = width
            entry["height_delta"] = height
            entry["reading"] = (
                f"candidate is {'wider' if width > 0 else 'narrower'} "
                f"by {abs(width):.4f} and "
                f"{'taller' if height > 0 else 'shorter'} by "
                f"{abs(height):.4f} of crop width, across "
                f"{len(names)} landmark(s)")
        else:
            entry["reading"] = (
                "one landmark only; an extent is undefined, so just "
                "the offset is given")
        out[region] = entry
    return out


# =====================================================================
# 9. One view, all four views, and the old pose beside the new
# =====================================================================


def calibrate_view(view: ViewId, data: dict | None = None, *,
                   mesh: dict | None = None,
                   schedule: dict | None = None) -> dict:
    """Fit, freeze, then measure -- strictly in that order."""
    view = ViewId(view)
    full = refcamera.reference_evidence(view, data)
    record = fit_pose(view, data,
                      evidence=anchor_evidence(view, data, full=full),
                      mesh=mesh, schedule=schedule)
    morphology = measure_morphology(record, mesh=mesh, full=full)
    return {"camera_record": record, "morphology_residual": morphology}


def old_new_delta(record: dict, old: dict | None = None) -> dict:
    """The rejected pose beside the new one, for one view.

    Possible only because `reference_cameras.json` is a pinned input
    rather than an overwritten file.
    """
    old = refcamera.load_cameras() if old is None else old
    view = record["view"]
    previous = old.get("views", {}).get(view)
    if previous is None:
        return {"old_camera_available": False}
    before, after = previous["camera"], record["camera"]
    band = record["pose_fit"]["yaw_band_deg"]
    return {
        "old_camera_available": True,
        "old_refcamera_version": previous.get("refcamera_version"),
        "old_status": previous["status"],
        "new_status": record["status"],
        "old": {key: float(before[key])
                for key in refcamera.PARAMETER_ORDER},
        "new": {key: float(after[key])
                for key in refcamera.PARAMETER_ORDER},
        "delta": {key: float(after[key] - before[key])
                  for key in refcamera.PARAMETER_ORDER},
        "old_yaw_inside_new_band": in_band(before["yaw_deg"], band),
        "old_silhouette_iou": previous["residual"]["silhouette_iou"],
        "old_landmark_rms_norm":
            previous["residual"]["landmark_rms_norm"],
        "comparability_note":
            "the two residuals are NOT comparable. The old number is a "
            "pooled RMS over anchors AND morphology targets with a "
            "silhouette term; the new one is over pose anchors only. "
            "They are recorded side by side as provenance, not as a "
            "score.",
    }


def calibrate_all(*, schedule: dict | None = None,
                  data: dict | None = None) -> dict:
    """Every view, each fitted alone, plus the cross-view disagreement."""
    pinned = verify_pinned_inputs()
    data = refcamera.load_reference_landmarks() if data is None else data
    sheet = views.verify_sheet()
    mesh = refcamera.candidate_mesh()
    old = refcamera.load_cameras()
    records, morphology, comparison, refused = {}, {}, {}, {}
    for view in VIEW_ORDER:
        try:
            result = calibrate_view(view, data, mesh=mesh,
                                    schedule=schedule)
        except InsufficientEvidence as error:
            refused[view.value] = str(error)
            continue
        records[view.value] = result["camera_record"]
        morphology[view.value] = result["morphology_residual"]
        comparison[view.value] = old_new_delta(result["camera_record"],
                                               old)
    return {
        "schema_version": CAMERA_SCHEMA_VERSION,
        "posecamera_version": POSECAMERA_VERSION,
        "candidate": CANDIDATE,
        "candidate_note":
            "an unapproved work in progress. No camera here is an "
            "approval of feline-head-2.0.0, and Gary is the visual "
            "gate.",
        "sheet": sheet,
        "landmarks_digest": data["digest"],
        "mesh_digest": mesh["digest"],
        "pinned_inputs": pinned,
        "borrowed_private_names": list(BORROWED_PRIVATE_NAMES),
        "classification": {
            "rule":
                "a correspondence may steer the camera only if its "
                "mesh analogue is a FIXED world point selected by a "
                "rule that does not read a boundary extreme of a "
                "disputed region. No projected extremum ever "
                "qualifies, because its world point is re-chosen by "
                "the camera under test.",
            "pose_anchors": POSE_ANCHORS,
            "morphology_targets": MORPHOLOGY_TARGETS,
            "morphology_targets_non_landmark":
                MORPHOLOGY_TARGETS_NON_LANDMARK,
            "partition_checked_at_import": True,
        },
        "view_priors": view_bands(data),
        "views": records,
        "morphology_residual": morphology,
        "old_vs_new": comparison,
        "refused": refused,
        "cross_view": cross_view_report(records),
        "thresholds": EXPERIMENTAL_PARAMETERS,
        "inherited_thresholds": {
            name.lower(): getattr(refcamera, name)
            for name in INHERITED_THRESHOLDS
        },
        "retired_thresholds": RETIRED_THRESHOLDS,
        "acceptance":
            "camera status is decided by POSE_FIT_SCORE. Silhouette "
            "IoU is reporting-only. A large morphology residual must "
            "NOT fail the camera: that residual is the product of this "
            "milestone, and making it small by rotating the camera "
            "would destroy the only signal RC1G is here to produce.",
        "rights": {
            "subject": "Lord Beeruz",
            "mode": "OWNED_ORIGINAL",
            "exact_reproduction": False,
            "commercial_cleared": False,
            "protected_character_constraint": "ACTIVE",
            "note":
                "a camera is a measurement instrument. Nothing here "
                "scores similarity to the reference, and no similarity "
                "score may override an originality constraint. The "
                "EXCLUDED_FROM_DESIGN_TARGET graffiti image is not an "
                "input on any code path in this module.",
        },
    }


def cross_view_report(records: dict) -> dict:
    """REPORT the disagreement between independently fitted views.

    Never resolve it, exactly as the camera lane did not. One extra
    thing is said here that could not be said before: removing the
    silhouette term can WIDEN the pitch and roll spread, because that
    term was pulling all four views toward a common answer using only
    disputed-shape evidence. A wider spread of honestly measured poses
    is better evidence than a narrow spread of absorbed ones.
    """
    usable = {name: r for name, r in sorted(records.items())
              if r["status"] != CameraStatus.EXCLUDED_FROM_METRIC_GATE
              .value}
    if len(usable) < 2:
        return {"comparable_views": len(usable),
                "note": "fewer than two calibrated views; there is "
                        "nothing to compare"}
    scales = np.array([r["camera"]["subject_scale"]
                       for r in usable.values()])
    return {
        "algorithm": algorithm("rc1g_pose_cross_view", "1.0.0", {}),
        "views": sorted(usable),
        "subject_scale": {n: r["camera"]["subject_scale"]
                          for n, r in usable.items()},
        "subject_scale_relative_spread":
            float(np.ptp(scales) / max(float(scales.mean()), 1e-12)),
        "yaw_deg": {n: r["camera"]["yaw_deg"] for n, r in usable.items()},
        "pitch_deg": {n: r["camera"]["pitch_deg"]
                      for n, r in usable.items()},
        "roll_deg": {n: r["camera"]["roll_deg"]
                     for n, r in usable.items()},
        "pitch_spread_deg": float(np.ptp(
            [r["camera"]["pitch_deg"] for r in usable.values()])),
        "roll_spread_deg": float(np.ptp(
            [r["camera"]["roll_deg"] for r in usable.values()])),
        "view_prior_compliance": {
            n: r["pose_fit"]["view_prior_compliance"]
            for n, r in usable.items()},
        "yaw_determined_by": {n: r["pose_fit"]["yaw_determined_by"]
                              for n, r in usable.items()},
        "resolution":
            "REPORTED, NOT RESOLVED. Each view was fitted alone and no "
            "multi-view consistency was imposed. An intolerable spread "
            "is a property of the reference art and maps to "
            "StopReason.REFERENCE_CONFLICT, not to a camera to be "
            "averaged.",
    }


# =====================================================================
# 10. Freezing the result to disk
# =====================================================================


def write_pose_cameras(payload: dict, path: Path | None = None) -> Path:
    """Write the emitted cameras with LF line endings.

    `newline=""` so the bytes are LF on every platform. Without it
    Windows writes CRLF, git normalises to LF in the index, and the
    file's own SHA-256 then depends on which machine checked it out --
    a data file whose digest is not portable cannot be pinned by a
    downstream lane. Wave A fixed this in 6913778 and the camera lane
    hit it again.
    """
    path = DATA_PATH if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.loads(json.dumps(payload, default=refcamera._jsonable))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(body, indent=1, sort_keys=True,
                                ensure_ascii=False) + "\n")
    return path


def load_pose_cameras(path: Path | None = None) -> dict:
    path = DATA_PATH if path is None else Path(path)
    if not path.exists():
        raise PoseCameraError(f"no committed pose cameras at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for name, record in sorted(data.get("views", {}).items()):
        if record.get("digest") != pose_digest(record):
            raise PoseCameraError(
                f"{name}: the committed camera does not hash to its "
                f"own content; a frozen camera that does not hash to "
                f"itself is not frozen")
        if digest(record["camera"]) != record.get("camera_digest"):
            raise PoseCameraError(
                f"{name}: the camera block does not match its "
                f"camera_digest")
    return data


def pose_camera_for(view: ViewId, data: dict | None = None) -> dict:
    """A committed pose camera, or a clear refusal."""
    view = ViewId(view)
    data = load_pose_cameras() if data is None else data
    record = data.get("views", {}).get(view.value)
    if record is None:
        reason = data.get("refused", {}).get(
            view.value, "it was not calibrated")
        raise PoseCameraError(f"{view.value}: no camera -- {reason}")
    if record["status"] == CameraStatus.EXCLUDED_FROM_METRIC_GATE.value:
        raise PoseCameraError(
            f"{view.value} is EXCLUDED_FROM_METRIC_GATE (pose-anchor "
            f"rms {record['pose_fit']['pose_anchor_rms']:.4f}, "
            f"view prior {record['pose_fit']['view_prior_compliance']}). "
            f"A forced camera reports a shape error that is really a "
            f"pose error.")
    return record


def verify_file_digest(path: Path | None = None) -> str:
    return file_digest(DATA_PATH if path is None else Path(path))


def render_params(record: dict) -> dict:
    """What a Blender driver needs, reusing the frozen shape."""
    return refcamera.render_params(record)


# =====================================================================
# 11. The visual acceptance pack
# =====================================================================
#
# Four rows (one per view) by five columns. The question it must answer
# is "is the camera looking at the reference from the correct
# direction?" and NOT "did rotating the camera make the wrong head
# silhouette overlap?".
#
# The POSE-ANCHOR FIT column carries Class-A annotations and nothing
# else. If a reader can see an ear in that column, the column is lying
# about what fitted the camera -- so the names it draws come from
# `anchor_annotation_names()`, and a test asserts they are disjoint
# from `MORPHOLOGY_TARGETS`.
#
# Colours avoid GREEN throughout. Green is the reference's own trap
# colour: the eyes, the tiara gems, the necklace pendant and the smoke
# are all saturated green and are not separable by hue, so a green
# marker over a green eye is unreadable exactly where a reader most
# needs to check the work.

#: (height, width) of one cell. Text lives in a HEADER STRIP above the
#: picture rather than on top of it: the REFERENCE column is required
#: to be the raw crop undimmed, and a caption drawn over a reader's
#: only undisturbed view of the painting defeats the point of having
#: one. It also means the type is sized in FINAL pixels, so a 170-pixel
#: crop and a 425-pixel crop caption at the same legibility.
PANEL = (740, 430)          # (height, width) of one cell, in pixels
VALUES_PANEL = (740, 640)
_BG = (16, 16, 20)
_INK = (235, 235, 235)
_DIM = (150, 150, 150)
_REF_OUTLINE = (255, 235, 60)        # yellow
_CAND_OUTLINE = (80, 210, 255)       # cyan
_OLD_OUTLINE = (255, 150, 40)        # amber
_ANCHOR_REF = (80, 210, 255)         # cyan
_ANCHOR_GOT = (255, 80, 200)         # magenta
_REGION_COLOUR = {
    "ears": (255, 60, 60),
    "muzzle": (255, 120, 220),
    "cranium": (255, 180, 60),
    "jaw": (200, 120, 255),
    "chin": (120, 180, 255),
    "nose": (255, 230, 120),
}

#: Regions drawn LOUDLY -- thick strokes. The brief is explicit that
#: large morphology errors are the product and must not be hidden.
_LOUD_REGIONS = ("ears", "muzzle")


def anchor_annotation_names(view: ViewId,
                            data: dict | None = None) -> list:
    """Exactly the landmark ids the POSE-ANCHOR FIT column may draw."""
    return sorted(anchor_evidence(view, data)["static"])


def _crop_canvas(view: ViewId, dim: float) -> np.ndarray:
    from factory.rc1g import silhouettes
    rgb = silhouettes.crop_rgb(ViewId(view))
    return np.clip(rgb * 255.0 * dim, 0, 255).astype(np.uint8)


def _pixel_of(frame: dict, height: int, width: int, x, y) -> tuple:
    u, v = refcamera.to_crop_normalised(frame, x, y)
    return int(round(u * width)), int(round(v * height))


def _thick(canvas, start, end, colour, weight=1) -> None:
    for dx in range(-weight + 1, weight):
        for dy in range(-weight + 1, weight):
            refcamera._segment(canvas,
                               (start[0] + dx, start[1] + dy),
                               (end[0] + dx, end[1] + dy), colour)


def _text_scale(lines: list, height: int, width: int) -> int:
    """The largest legible scale that fits, chosen rather than assumed.

    A caption that runs off the edge of a gate artefact is a caption
    the gate cannot read, so the size is derived from the content.
    """
    longest = max((len(line) for line in lines), default=0)
    for scale in (3, 2, 1):
        if (len(lines) * (8 * scale + 2) + 10 <= height
                and longest * 6 * scale + 12 <= width):
            return scale
    return 1


def _label(canvas, lines, colour=_INK, scale=2, top=6) -> int:
    from factory.rc1g import landmarks as landmarks_module
    y = top
    for line in lines:
        landmarks_module._draw_text(canvas, 6, y, line, colour, scale)
        y += 8 * scale + 2
    return y


def _cell(image, lines, size=PANEL) -> np.ndarray:
    """One grid cell: a caption strip, then the picture beneath it.

    Nearest-neighbour scaling, so the cell is a deterministic function
    of the pixels that went into it.
    """
    height, width = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = _BG
    scale = _text_scale(lines, height if image is None else height // 3,
                        width)
    used = _label(canvas, lines, _INK, scale, top=8)
    if image is not None:
        top = used + 6
        room = height - top
        src_h, src_w = image.shape[:2]
        factor = min(room / src_h, width / src_w)
        out_h, out_w = max(1, int(src_h * factor)), max(1,
                                                        int(src_w * factor))
        rows = (np.arange(out_h) * src_h) // out_h
        cols = (np.arange(out_w) * src_w) // out_w
        y0 = top + (room - out_h) // 2
        x0 = (width - out_w) // 2
        canvas[y0:y0 + out_h, x0:x0 + out_w] = \
            image[rows[:, None], cols[None, :]]
    canvas[:, :2] = _DIM
    canvas[:2, :] = _DIM
    return canvas


def _panel_reference(record: dict) -> tuple:
    """The raw crop, UNDIMMED and unannotated. The reader's control."""
    return (_crop_canvas(record["view"], 1.0),
            ["REFERENCE (RAW)", record["view"].upper()])


def _panel_anchor_fit(record: dict, evidence: dict,
                      world: dict) -> np.ndarray:
    canvas = _crop_canvas(record["view"], 0.55)
    height, width = canvas.shape[:2]
    frame = record["frame"]
    cam = record["camera"]
    names = sorted(evidence["static"])
    got = project(cam, np.array([world[n] for n in names],
                                dtype=np.float64))
    from factory.rc1g import landmarks as landmarks_module
    for index, name in enumerate(names):
        want = evidence["static"][name]["image"]
        a = _pixel_of(frame, height, width, want[0], want[1])
        b = _pixel_of(frame, height, width, float(got[index, 0]),
                      float(got[index, 1]))
        refcamera._segment(canvas, a, b, (255, 255, 255))
        landmarks_module._draw_marker(
            canvas, a[0], a[1], _ANCHOR_REF,
            evidence["static"][name]["visibility"] != "VISIBLE")
        for dx, dy in ((0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            if 0 <= b[1] + dy < height and 0 <= b[0] + dx < width:
                canvas[b[1] + dy, b[0] + dx] = _ANCHOR_GOT
    fit = record["pose_fit"]
    return canvas, [
        "POSE-ANCHOR FIT (CLASS A ONLY)",
        "NO EAR CRANIUM MUZZLE OR CHIN HERE",
        "CYAN=REFERENCE MAGENTA=PROJECTED",
        f"N={fit['pose_anchor_count']} "
        f"W={fit['pose_anchor_weight']:.2f} "
        f"RMS={fit['pose_anchor_rms']:.4f}",
    ]


def _panel_frozen_outline(record: dict) -> np.ndarray:
    from factory.rc1g import silhouettes
    view = ViewId(record["view"])
    canvas = _crop_canvas(view, 0.55)
    height, width = canvas.shape[:2]
    mesh = refcamera.candidate_mesh()
    projected = project(record["camera"], mesh["verts"])
    candidate = refcamera.fill_triangles(
        projected[:, 0] * width, projected[:, 1] * width,
        mesh["silhouette_tris"], height, width)
    reference = silhouettes.load_masks(view)["masks"][
        MaskKind.SUBJECT.value]
    canvas[refcamera._outline(reference)] = _REF_OUTLINE
    canvas[refcamera._outline(candidate)] = _CAND_OUTLINE
    return canvas, [
        "FROZEN CAMERA + CURRENT HEAD",
        "YELLOW=REFERENCE CYAN=CANDIDATE",
        "THE GAP IS THE MEASUREMENT,",
        "NOT A THING THE FIT TRIED TO CLOSE",
    ]


def _panel_morphology(record: dict, morphology: dict) -> np.ndarray:
    canvas = _crop_canvas(record["view"], 0.45)
    height, width = canvas.shape[:2]
    frame = record["frame"]
    for name, entry in sorted(
            morphology["per_landmark_detail"].items()):
        colour = _REGION_COLOUR.get(entry["region"], (255, 255, 255))
        want = None
        got = None
        delta = entry["delta"]
        # reference point is recoverable from the candidate point and
        # the recorded delta, in the same square-normalised frame
        cand = entry.get("candidate")
        if cand is None:
            continue
        got = cand
        want = [cand[0] - delta[0], cand[1] - delta[1]]
        a = _pixel_of(frame, height, width, want[0], want[1])
        b = _pixel_of(frame, height, width, got[0], got[1])
        weight = 3 if entry["region"] in _LOUD_REGIONS else 2
        _thick(canvas, a, b, colour, weight)
    lines = ["MORPHOLOGY RESIDUAL (MEASURED", "AFTER THE FREEZE)"]
    for region, stats in sorted(
            morphology["per_region"].items(),
            key=lambda kv: -kv[1]["rms"])[:6]:
        # the 5x7 font carries no angle brackets, so a marker made of
        # them would render as the glyph-not-found box in the one place
        # the pack is shouting
        loud = "  ++LOUD" if region in _LOUD_REGIONS else ""
        lines.append(f"{region.upper():9s}RMS={stats['rms']:.4f}{loud}")
    lines.append(f"IOU={morphology['silhouette_iou']:.4f} "
                 f"(REPORTING ONLY)")
    return canvas, lines


def _panel_values(record: dict, morphology: dict,
                  comparison: dict) -> np.ndarray:
    height, width = VALUES_PANEL
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = _BG
    cam = record["camera"]
    fit = record["pose_fit"]
    band = fit["yaw_band_deg"]
    lines = [
        "MEASURED VALUES",
        record["view"].upper(),
        "",
        f"YAW   {cam['yaw_deg']:8.3f}",
        f"PITCH {cam['pitch_deg']:8.3f}",
        f"ROLL  {cam['roll_deg']:8.3f}",
        f"SCALE {cam['subject_scale']:8.4f}",
        f"CU    {cam['centre_u']:8.4f}",
        f"CV    {cam['centre_v']:8.4f}",
        "",
        f"BAND {band[0]:.0f} TO {band[1]:.0f}",
        f"PRIOR {fit['view_prior_compliance']}",
        f"YAW BY {fit['yaw_determined_by']}",
        f"FREE YAW {fit['free_fit_no_prior']['yaw_deg']:.2f}",
        "",
        "POSE FIT SCORE",
        f"RMS   {fit['pose_anchor_rms']:.5f}",
        f"MAX   {fit['pose_anchor_max']:.5f}",
        f"N={fit['pose_anchor_count']} W={fit['pose_anchor_weight']:.2f}",
        f"CONF {fit['pose_fit_confidence']}",
        f"STATUS {record['status']}",
        "",
        "ABLATION",
    ]
    for group in ANCHOR_GROUPS:
        entry = fit["anchor_group_ablation"][group]
        shift = entry.get("largest_angle_shift_deg")
        value = f"{shift:.2f}" if shift is not None else "--"
        lines.append(f"{group[:9].upper():10s}{entry['verdict'][:11]}"
                     f" {value}")
    lines += [
        "",
        "MORPHOLOGY RESIDUAL",
        f"RMS  {morphology['morphology_rms']:.5f}"
        if morphology["morphology_rms"] is not None else "RMS  --",
        f"WORST {str(morphology['worst'])[:18].upper()}",
        f"REGION {str(morphology['dominant_region']).upper()}",
        f"IOU {morphology['silhouette_iou']:.4f} DICE "
        f"{morphology['silhouette_dice']:.4f}",
        "IOU IS REPORTING ONLY",
    ]
    if comparison.get("old_camera_available"):
        lines += [
            "",
            "OLD (REJECTED) POSE",
            f"YAW {comparison['old']['yaw_deg']:.2f} NOW "
            f"{comparison['new']['yaw_deg']:.2f}",
            f"OLD IOU {comparison['old_silhouette_iou']:.4f}",
        ]
    _label(canvas, lines, _INK,
           _text_scale(lines, height, width), top=8)
    canvas[:, :2] = _DIM
    canvas[:2, :] = _DIM
    return canvas


def _panel_old_vs_new(record: dict, comparison: dict) -> np.ndarray:
    from factory.rc1g import silhouettes
    view = ViewId(record["view"])
    canvas = _crop_canvas(view, 0.5)
    height, width = canvas.shape[:2]
    mesh = refcamera.candidate_mesh()
    reference = silhouettes.load_masks(view)["masks"][
        MaskKind.SUBJECT.value]
    canvas[refcamera._outline(reference)] = _REF_OUTLINE
    if comparison.get("old_camera_available"):
        old_cam = dict(record["camera"])
        old_cam.update(comparison["old"])
        projected = project(old_cam, mesh["verts"])
        old_mask = refcamera.fill_triangles(
            projected[:, 0] * width, projected[:, 1] * width,
            mesh["silhouette_tris"], height, width)
        canvas[refcamera._outline(old_mask)] = _OLD_OUTLINE
    projected = project(record["camera"], mesh["verts"])
    new_mask = refcamera.fill_triangles(
        projected[:, 0] * width, projected[:, 1] * width,
        mesh["silhouette_tris"], height, width)
    canvas[refcamera._outline(new_mask)] = _CAND_OUTLINE
    lines = ["OLD POSE BESIDE NEW",
             "AMBER=REJECTED WAVE B CYAN=WAVE B-R1",
             "YELLOW=REFERENCE"]
    if comparison.get("old_camera_available"):
        lines.append(f"YAW WAS {comparison['old']['yaw_deg']:.1f} "
                     f"NOW {comparison['new']['yaw_deg']:.1f}")
    return canvas, lines


def write_review_pack(payload: dict, root: Path | None = None) -> dict:
    """The four-row, five-column acceptance pack.

    Do not beautify. Do not hide large morphology errors. They are the
    product.
    """
    from factory.rc1.pngio import write_png

    root = REVIEW_ROOT if root is None else Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "views").mkdir(parents=True, exist_ok=True)
    written: dict = {}
    rows = []
    for view in VIEW_ORDER:
        record = payload["views"].get(view.value)
        if record is None:
            continue
        morphology = payload["morphology_residual"][view.value]
        comparison = payload["old_vs_new"][view.value]
        evidence = anchor_evidence(view)
        world = anchor_world_points()
        detail = morphology["per_landmark_detail"]
        # attach the candidate's projected position so the residual
        # panel can draw both ends of every Class-B correspondence
        cam = record["camera"]
        points = refcamera.mesh_landmark_points()
        pools = refcamera.extremum_vertex_sets()
        full = refcamera.reference_evidence(view)
        projected_head = project(cam, refcamera.candidate_mesh()
                                 ["head_verts"])
        extrema = refcamera._extremum_points(cam, pools, full,
                                             projected_head)
        for name, entry in detail.items():
            if entry["kind"] == "static":
                got = project(cam, points[name][None, :])[0]
                entry["candidate"] = [float(got[0]), float(got[1])]
            elif name in extrema:
                x, y, _component = extrema[name]
                entry["candidate"] = [float(x), float(y)]
        panels = [
            ("reference", _panel_reference(record)),
            ("pose-anchor-fit",
             _panel_anchor_fit(record, evidence, world)),
            ("frozen-camera", _panel_frozen_outline(record)),
            ("morphology-residual",
             _panel_morphology(record, morphology)),
        ]
        cells = [_cell(image, lines) for _name, (image, lines) in panels]
        cells.append(_panel_values(record, morphology, comparison))
        rows.append(np.concatenate(cells, axis=1))
        for name, (image, lines) in panels + [
                ("old-vs-new",
                 _panel_old_vs_new(record, comparison))]:
            path = root / "views" / f"{view.value}--{name}.png"
            write_png(path, _cell(image, lines))
            written[str(path.relative_to(root))] = file_digest(path)
    if rows:
        sheet = np.concatenate(rows, axis=0)
        path = root / "contact-sheet.png"
        write_png(path, sheet)
        written["contact-sheet.png"] = file_digest(path)
    return written


def emit(*, schedule: dict | None = None,
         path: Path | None = None,
         review_root: Path | None = None) -> dict:
    """Fit all four views, freeze them to disk, and build the pack.

    The single reproducible entry point for this lane's product:

        python -c "import sys; sys.path.insert(0, '');
                   from factory.rc1g import posecamera;
                   print(posecamera.emit()['data_digest'])"
    """
    payload = calibrate_all(schedule=schedule)
    written = write_pose_cameras(payload, path)
    pack = write_review_pack(payload, review_root)
    return {
        "data_path": str(written),
        "data_digest": file_digest(written),
        "review_pack": pack,
        "payload": payload,
    }


_check_partition()
verify_pinned_inputs()


if __name__ == "__main__":                          # pragma: no cover
    print(json.dumps({k: v for k, v in emit().items()
                      if k != "payload"}, indent=1, sort_keys=True))


__all__ = [
    "emit",
    "POSECAMERA_VERSION", "CANDIDATE", "DATA_PATH", "REVIEW_ROOT",
    "PoseCameraError", "InsufficientEvidence",
    "PINNED_INPUTS", "verify_pinned_inputs", "BORROWED_PRIVATE_NAMES",
    "POSE_ANCHORS", "MORPHOLOGY_TARGETS",
    "MORPHOLOGY_TARGETS_NON_LANDMARK", "ANCHOR_GROUPS",
    "VIEW_PRIOR_HALF_WIDTH_DEG", "BAND_START_COUNT",
    "AT_BOUND_TOL_DEG", "ABLATION_BANDS", "EXPERIMENTAL_PARAMETERS",
    "INHERITED_THRESHOLDS", "RETIRED_THRESHOLDS",
    "ViewPriorCompliance", "YawDeterminedBy",
    "yaw_band", "in_band", "view_bands",
    "anchor_evidence", "anchor_world_points", "anchor_budget",
    "anchor_objective", "anchor_detail", "band_starts",
    "fit_pose", "pose_status", "pose_digest",
    "measure_morphology", "calibrate_view", "calibrate_all",
    "old_new_delta", "cross_view_report",
    "write_pose_cameras", "load_pose_cameras", "pose_camera_for",
    "verify_file_digest", "render_params",
    "anchor_annotation_names", "write_review_pack",
]
