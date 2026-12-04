"""AF-RC1G WAVE F / LANE C — breaking the orbital circularity.

THE PROBLEM, RESTATED PRECISELY

All twelve candidate eye and brow landmarks already exist and all
twelve are `posecamera.POSE_ANCHORS`. They helped *fit* the camera, so
scoring morphology with their in-sample residuals is circular: the
camera moved until they matched. `refcamera.MIN_CORRESPONDENCE_WEIGHT`
is 6.0 and the `eyes` group carries 5.00 / 10.00 / 2.50 / 2.50 of the
10.00 / 15.25 / 6.50 / 6.50 available in front / closeup /
three_quarter / profile, so dropping it lands at 5.00 / 5.25 / 4.00 /
4.00 and the group is `NOT_ABLATABLE` in every view. That is measured
again here, and **the floor is not lowered**: lowering a threshold to
obtain a measurement is the failure this milestone exists to prevent.

THE FINDING

The circularity is **two-dimensional, not six**, and that is an exact
algebraic fact about the camera model rather than an approximation.

`factory.rc1.camera.project` on an orthographic camera is

    u = centre_u + s * (d . right)
    v = centre_v - s * (d . up)

with `(right, up)` obtained from `basis(yaw, pitch, roll)`, where roll
acts *only* by rotating `(right, up)` within their own plane. So

  * `roll_deg` rotates the image point set,
  * `subject_scale` scales it isotropically,
  * `centre_u` / `centre_v` translate it,

and those four parameters together act on the projected points as the
**exact 2-D similarity group**. Any scalar functional of the image
points that is invariant under rotation, uniform scale and translation
is therefore invariant to four of the six fitted parameters *exactly* —
not to first order, not approximately. A ratio of two Euclidean image
spans is such a functional.

Only `yaw_deg` and `pitch_deg` remain. So a similarity-invariant
orbital discrepancy can be an artefact of the fit **only if some
(yaw, pitch) error explains it away**, and that is a two-parameter
question this module answers by scanning it.

THREE LAYERS, ALL MEASURED

  1. IMMUNITY (algebraic, exact, no refit). The quantities in
     `QUANTITIES` are built from Euclidean spans between landmarks that
     are already paired, so they cannot be moved by roll, scale or
     centre. `similarity_probe_cameras` and the region tests check this
     numerically at 1e-12, and check that a quantity the frozen
     vocabulary defines with AXIS-ALIGNED spans -- `refmetrics`'
     `eye_height_over_eye_width_l`, a y-extent over an x-extent -- does
     move, so the test can tell the two apart.

  2. BREAKDOWN (a scan, per view, per quantity). Over a stated box of
     (yaw, pitch) about the frozen pose, what values can the candidate
     take? If the reference value is unreachable anywhere in the box,
     no camera error inside it explains the discrepancy. If it is
     reachable, the smallest excursion that reaches it is reported and
     compared against 10.0 deg -- the camera lane's own pre-registered
     ABSORBING boundary, reused from `posecamera.ABLATION_BANDS` rather
     than invented here.

  3. LEAVE-OUT (a refit, where the frozen floor permits one). The
     `eyes` group cannot be dropped. The `brow` group CAN: dropping it
     leaves 9.00 / 14.25 / 6.00 / 6.00 against the unmodified floor of
     6.00, so a genuinely brow-blind camera exists in all four views
     and the brow residual measured through it is out-of-sample by
     construction. For the eyes, leave-ONE-out is available everywhere,
     and it bounds how much the in-sample residual understates the
     out-of-sample one.

WHAT THE LEAVE-ONE-OUT MEASUREMENT IS AND IS NOT

It removes SELF-fitting: the landmark took no part in the camera it is
scored against. It does not remove WITHIN-GROUP substitution: nine
other eye anchors still steer the pose, and they are strongly
correlated with the one that left. So the LOO inflation factor is a
**lower bound** on the true out-of-sample residual, and it is reported
as one. It is not evidence that the eyes are nearly right.

WHAT THIS MODULE REFUSES TO MEASURE

  * `brow_peak.L/R` has NO candidate analogue: `refcamera.UNPAIRED`
    records that the candidate's brow ridge is two grid rows of
    constant z, so "highest point of the brow" is a 15-way tie. Three
    of the 23 gate-eligible orbital target names rest on it
    (`brow_width_over_head_height`, `brow_to_eye_over_lower_face_height`
    left and right). They stay UNKNOWN. That is a candidate-geometry
    finding, not a circularity finding, and the two are not merged.
  * `eye_slant_deg` / `eye_slant_deg_r` are angles above the IMAGE
    horizontal, and `eye_height_over_eye_width_l/r` are a y-extent over
    an x-extent. All four are roll-sensitive, and roll carries no prior
    at all in `posecamera` -- its reported determinacy is 35.2 deg in
    sheet_front and 37.3 deg in sheet_closeup, and `null` (unbounded)
    in the other two. Measured here: at roll +37 deg,
    `eye_height_over_eye_width_l` moves from 0.709 to 0.329. Those four
    are reported as ROLL_CONFOUNDED and are not certified.
    `canthal_slant_sum_deg` recovers what can be recovered: the two
    slants are defined over `abs(run)`, so roll adds to one and
    subtracts from the other and their SUM is exactly roll-invariant.
    Measured, not assumed.
  * Transverse orbital spans in `sheet_profile` are DEPTHS, not widths.
    The refusal reuses `pixel_targets.plane_visible_in`, which is the
    frozen guard that already refuses `eye_height_over_eye_width_r`
    there -- and this module's own re-derivation reproduces that
    module's 0.7500 for the profile eye, which is the cross-check that
    the two are talking about one quantity.

WHAT IS NOT CERTIFIED EVEN WHEN A VERDICT SAYS NON_CIRCULAR

A verdict of NON_CIRCULAR says the discrepancy cannot be explained by
a camera-pose error of the stated size. It says NOTHING about
annotation error on the reference side. This lane has no annotation
error model and does not invent one, so no band here is a tolerance and
nothing here is a gate.

CORRECTS NOTHING

`canonical_write` is false for this lane. No vertex moves, no
`CORRECTION_BOUNDS` entry is written, no camera is refitted into any
committed artefact, and `feline-head-2.0.0` remains an unapproved work
in progress. Gary is the visual gate.

RIGHTS

Beeruz is OWNED_ORIGINAL, `exact_reproduction=false`, commercial not
cleared, protected-character constraint ACTIVE. Every number here is a
measurement of disagreement between a candidate and an authorised
PRIMARY reference; none of it is a similarity score, and no similarity
score may override an originality constraint. The
EXCLUDED_FROM_DESIGN_TARGET graffiti image is not an input on any code
path in this module.
"""

from __future__ import annotations

import json
import math
from enum import Enum
from pathlib import Path

import numpy as np

from factory.rc1.camera import basis, project
from factory.rc1.contracts import Confidence, ThresholdState, algorithm, digest
from factory.rc1g import posecamera, refcamera
from factory.rc1g import pixel_targets as rc1g_pixel_targets
from factory.rc1g import views as rc1g_views
from factory.rc1g.contracts import VIEW_ORDER, RC1GError, ViewId

ORBITALRESIDUAL_VERSION = "rc1g-orbital-residual-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The ONLY directory this module may write to. Enforced in
#: `write_report`, because a measurement lane that can write anywhere
#: is a lane whose promise not to move geometry rests on nobody
#: checking.
OUTPUT_NAMESPACE = (REPO_ROOT / "builds" / "_agents"
                    / "rc1g-orbital-residual")


class OrbitalResidualError(RC1GError):
    """An orbital residual could not be produced honestly."""


#: Reused, not redefined.
InsufficientEvidence = refcamera.InsufficientEvidence

#: The candidate. An unapproved work in progress; measuring it is not
#: an approval of it.
CANDIDATE = refcamera.CANDIDATE

#: Private names borrowed from sibling modules in the same package,
#: recorded so the coupling is on the record rather than discovered.
#: `posecamera` set the precedent for each of these.
BORROWED_PRIVATE_NAMES = (
    "posecamera._template",
    "posecamera._descend_bounded",
    "posecamera._ABLATION_ABSORBING_DEG",
    "posecamera._ABLATION_ROBUST_DEG",
    "refcamera._normalise_angles",
    "refcamera._schedule",
)


# =====================================================================
# 1. The two classes of camera parameter
# =====================================================================
#
# This partition is the whole argument, so it is written as data and
# checked, not left in prose.

#: Parameters whose action on the projected point set is an EXACT 2-D
#: similarity. A similarity-invariant functional cannot be moved by
#: any of them, by any amount.
SIMILARITY_PARAMETERS = ("roll_deg", "subject_scale",
                         "centre_u", "centre_v")

#: Parameters that genuinely re-pose the subject in three dimensions.
#: These are the ONLY channel through which the fit could have hidden a
#: morphology error inside a similarity-invariant quantity.
POSE_PARAMETERS = ("yaw_deg", "pitch_deg")

IMMUNITY_PROOF = (
    "project() computes u = centre_u + s*(d.right) and "
    "v = centre_v - s*(d.up) for an orthographic camera, and "
    "basis(yaw, pitch, roll) applies roll ONLY as a rotation of "
    "(right, up) inside their own plane. Hence roll rotates the image "
    "point set, subject_scale scales it isotropically, and centre_u / "
    "centre_v translate it: together they are exactly the 2-D "
    "similarity group. A ratio of two Euclidean image spans is "
    "similarity-invariant, so no value of those four parameters can "
    "change it. Six fitted parameters minus four that cannot reach the "
    "quantity leaves yaw and pitch: the circularity is "
    "two-dimensional, and two dimensions can be scanned."
)


def _check_parameter_partition() -> None:
    """The two classes must partition the fitted parameter order."""
    ours = set(SIMILARITY_PARAMETERS) | set(POSE_PARAMETERS)
    fitted = set(refcamera.PARAMETER_ORDER)
    if set(SIMILARITY_PARAMETERS) & set(POSE_PARAMETERS):
        raise OrbitalResidualError(
            "a camera parameter cannot be both a similarity and a "
            "pose parameter")
    missing = sorted(fitted - ours)
    if missing:
        raise OrbitalResidualError(
            f"{missing} are fitted by posecamera but classified by "
            f"neither table here. An unclassified parameter would be "
            f"silently assumed harmless, which is the assumption this "
            f"module exists to replace with a proof.")
    extra = sorted(ours - fitted)
    if extra:
        raise OrbitalResidualError(
            f"{extra} are classified here but are not fitted "
            f"parameters, so the immunity claim would be about "
            f"something the camera does not have")


#: Deterministic probes used to DEMONSTRATE the immunity rather than
#: assert it. Each is `(label, parameter, transform)`; the magnitudes
#: are deliberately larger than anything the fit could plausibly be
#: wrong by -- the roll probes are the reported roll determinacy of
#: sheet_closeup, and the rest are gross.
SIMILARITY_PROBES = (
    ("roll +37.265625 deg (sheet_closeup roll determinacy)",
     "roll_deg", lambda v: v + 37.265625),
    ("roll -37.265625 deg", "roll_deg", lambda v: v - 37.265625),
    ("roll +85 deg", "roll_deg", lambda v: v + 85.0),
    ("subject_scale x 3.7", "subject_scale", lambda v: v * 3.7),
    ("subject_scale / 2.9", "subject_scale", lambda v: v / 2.9),
    ("centre_u + 0.31", "centre_u", lambda v: v + 0.31),
    ("centre_v - 0.22", "centre_v", lambda v: v - 0.22),
)


def similarity_probe_cameras(cam: dict) -> dict:
    """`{label: camera}` for every similarity probe of `cam`."""
    out = {}
    for label, key, transform in SIMILARITY_PROBES:
        if key not in cam:
            raise OrbitalResidualError(
                f"the camera has no parameter {key!r} to probe")
        trial = dict(cam)
        trial[key] = float(transform(cam[key]))
        out[label] = trial
    return out


# =====================================================================
# 2. The orbital anchor set — derived, never listed by hand
# =====================================================================

#: The landmark regions this lane is about.
ORBITAL_REGIONS = ("eyes", "brow")


def _region_of(name: str) -> str:
    region = refcamera.LANDMARKS[name][0]
    return region.value if hasattr(region, "value") else str(region)


#: Every pose anchor that sits in an orbital region. DERIVED from the
#: frozen tables so it cannot drift out of step with them, and checked
#: at import.
ORBITAL_ANCHORS = tuple(sorted(
    name for name in posecamera.POSE_ANCHORS
    if _region_of(name) in ORBITAL_REGIONS))


def _check_orbital_anchors() -> None:
    """Every orbital anchor must be a STATIC pairing and an anchor.

    Checked rather than trusted, because the entire lane rests on the
    claim that these twelve points are camera-independent functions of
    the mesh -- which is true of a `STATIC_PAIRINGS` entry and false of
    an `EXTREMUM_PAIRINGS` one.
    """
    if not ORBITAL_ANCHORS:
        raise OrbitalResidualError(
            "no orbital pose anchors were found; the frozen tables "
            "have changed shape and this lane's premise is gone")
    leaked = sorted(set(ORBITAL_ANCHORS) & set(refcamera.EXTREMUM_PAIRINGS))
    if leaked:
        raise OrbitalResidualError(
            f"{leaked} are projected extrema; their world point is "
            f"re-chosen by the camera under test, so no immunity "
            f"argument about them would hold")
    outside = sorted(set(ORBITAL_ANCHORS) - set(refcamera.STATIC_PAIRINGS))
    if outside:
        raise OrbitalResidualError(
            f"{outside} are not STATIC pairings, so they have no "
            f"camera-independent mesh analogue")


# =====================================================================
# 3. The quantities — mechanical rules over landmarks that EXIST
# =====================================================================
#
# The hard limit for this lane is: INVENT NO HIDDEN POINT. Every
# quantity below is built from landmarks that `refcamera` already pairs
# to the mesh by a mechanical rule, and `_check_quantities` refuses at
# import any definition that reaches for something else. Nothing here
# selects a new vertex, and nothing here is placed to make a number
# appear.


class Immunity(str, Enum):
    """What the quantity is immune to."""

    #: invariant to roll, scale and centre EXACTLY; only yaw and pitch
    #: can move it
    SIMILARITY_IMMUNE = "SIMILARITY_IMMUNE"
    #: invariant to scale and centre, and to roll only in a stated
    #: combination
    ROLL_INVARIANT_COMBINATION = "ROLL_INVARIANT_COMBINATION"
    #: moves with roll, which carries no prior; not certifiable here
    ROLL_SENSITIVE = "ROLL_SENSITIVE"


class Verdict(str, Enum):
    """What the scan concluded about one quantity in one view."""

    #: no (yaw, pitch) inside the scanned box reproduces the reference
    NON_CIRCULAR_UNREACHABLE = "NON_CIRCULAR_UNREACHABLE"
    #: reachable, but only past the pre-registered ABSORBING boundary
    NON_CIRCULAR = "NON_CIRCULAR"
    #: a small pose error would explain it; it stays UNKNOWN
    CONFOUNDED_BY_POSE = "CONFOUNDED_BY_POSE"
    #: the reference cannot supply it in this view
    UNMEASURABLE_REFERENCE = "UNMEASURABLE_REFERENCE"
    #: the candidate has no analogue for a landmark it needs
    UNMEASURABLE_CANDIDATE = "UNMEASURABLE_CANDIDATE"
    #: the span means a different thing in this view's plane
    REFUSED_AXIS_SEMANTICS = "REFUSED_AXIS_SEMANTICS"


#: Span kinds. Both are Euclidean lengths, which is what makes a ratio
#: of them similarity-invariant; an axis-aligned extent would not be.
#:   ("d", a, b)              |a - b|
#:   ("m", centre, a, b)      |centre - midpoint(a, b)|
def _span(kind_spec, points) -> float:
    kind = kind_spec[0]
    if kind == "d":
        _, a, b = kind_spec
        return float(np.hypot(*(points[a] - points[b])))
    if kind == "m":
        _, centre, a, b = kind_spec
        mid = 0.5 * (points[a] + points[b])
        return float(np.hypot(*(points[centre] - mid)))
    raise OrbitalResidualError(f"unknown span kind {kind_spec[0]!r}")


def _span_landmarks(kind_spec) -> tuple:
    return tuple(kind_spec[1:])


_FRONTAL = rc1g_pixel_targets.Plane.FRONTAL

QUANTITIES: dict = {}


def _quantity(name, *, numerator, denominator, region, what,
              stands_in_for=None, why_restated=None,
              immunity=Immunity.SIMILARITY_IMMUNE, plane=_FRONTAL,
              side="C", kind="euclidean_ratio"):
    QUANTITIES[name] = {
        "kind": kind, "numerator": numerator,
        "denominator": denominator, "region": region, "what": what,
        "stands_in_for": stands_in_for, "why_restated": why_restated,
        "immunity": immunity.value, "plane": plane, "side": side,
    }


_ROLL_FIX = (
    "the frozen definition divides a y-extent by an x-extent, which "
    "roll rotates apart; measured here, roll +37 deg (this view's own "
    "reported roll determinacy) moves it from 0.709 to 0.329. The "
    "same two landmark pairs taken as EUCLIDEAN spans give a quantity "
    "no roll can touch."
)
_BROW_PEAK_FIX = (
    "the frozen definition needs brow_peak, which refcamera.UNPAIRED "
    "refuses because the candidate's brow ridge is two rows of "
    "constant z and 'the highest point' is a 15-way tie. brow_inner "
    "IS paired, by the medial rule, so the brow's vertical placement "
    "can be measured even though its peak cannot."
)

for _s in ("L", "R"):
    _l = _s.lower()
    _quantity(
        "eye_aperture_ratio_%s" % _l,
        numerator=("d", "eye_apex_upper.%s" % _s, "eye_apex_lower.%s" % _s),
        denominator=("d", "canthus_inner.%s" % _s, "canthus_outer.%s" % _s),
        region="eyes", side=_s,
        what="aperture height over aperture width, character's %s"
             % ("left" if _s == "L" else "right"),
        stands_in_for="eye_height_over_eye_width_%s" % _l,
        why_restated=_ROLL_FIX)
    _quantity(
        "eye_centre_offset_over_eye_width_%s" % _l,
        numerator=("m", "eye_centre.%s" % _s,
                   "canthus_inner.%s" % _s, "canthus_outer.%s" % _s),
        denominator=("d", "canthus_inner.%s" % _s, "canthus_outer.%s" % _s),
        region="eyes", side=_s,
        what="how far the eye-rim centroid sits off the canthal "
             "midpoint, as a fraction of aperture width -- an aperture "
             "SHAPE descriptor that survives when both canthi do")
    _quantity(
        "brow_to_eye_over_eye_width_%s" % _l,
        numerator=("d", "brow_inner.%s" % _s, "eye_centre.%s" % _s),
        denominator=("d", "canthus_inner.%s" % _s, "canthus_outer.%s" % _s),
        region="brow", side=_s,
        what="medial brow above the eye, as a fraction of the eye's "
             "own width",
        stands_in_for="brow_to_eye_over_lower_face_height_%s" % _l,
        why_restated=_BROW_PEAK_FIX)
    _quantity(
        "eye_width_over_interocular_%s" % _l,
        numerator=("d", "canthus_inner.%s" % _s, "canthus_outer.%s" % _s),
        denominator=("d", "eye_centre.L", "eye_centre.R"),
        region="eyes", side=_s,
        what="aperture width against the interocular span",
        stands_in_for="eye_width_over_head_height_%s" % _l,
        why_restated="the frozen denominator is crown.C -> "
                     "chin_bottom.C, and BOTH are projected extrema of "
                     "disputed regions, so that ratio mixes an orbital "
                     "error with a cranium and chin error. The "
                     "interocular span is two STATIC orbital anchors, "
                     "so this one is region-pure.")

_quantity(
    "intercanthal_over_interocular",
    numerator=("d", "canthus_inner.L", "canthus_inner.R"),
    denominator=("d", "eye_centre.L", "eye_centre.R"),
    region="eyes",
    what="how much of the interocular span sits between the eyes",
    stands_in_for="eye_spacing_over_head_height",
    why_restated="same reason: a head_height denominator is crown.C "
                 "and chin_bottom.C, both projected extrema of "
                 "disputed regions")
_quantity(
    "brow_inner_span_over_interocular",
    numerator=("d", "brow_inner.L", "brow_inner.R"),
    denominator=("d", "eye_centre.L", "eye_centre.R"),
    region="brow",
    what="how far apart the medial brow ends sit, against the "
         "interocular span",
    stands_in_for="brow_width_over_head_height",
    why_restated=_BROW_PEAK_FIX)

#: The one angle that survives. `pixel_targets.ANGLES` measures each
#: slant as atan2(inner_y - outer_y, ABS(outer_x - inner_x)), and that
#: absolute value is what makes roll add to one side and subtract from
#: the other -- so the SUM is roll-invariant and the difference is not.
#: This is measured by `similarity_probe_cameras`, not assumed.
_quantity(
    "canthal_slant_sum_deg",
    numerator=("d", "canthus_inner.L", "canthus_outer.L"),
    denominator=("d", "canthus_inner.R", "canthus_outer.R"),
    region="eyes", kind="roll_invariant_angle_sum",
    immunity=Immunity.ROLL_INVARIANT_COMBINATION,
    what="eye_slant_deg + eye_slant_deg_r, in degrees. Neither slant "
         "is roll-invariant on its own and neither is certifiable; "
         "their sum is, and it still carries the pair's opening angle",
    stands_in_for="eye_slant_deg + eye_slant_deg_r",
    why_restated="roll has NO prior in posecamera and its reported "
                 "determinacy is 35.2 deg (front), 37.3 deg "
                 "(closeup) and null in the other two views, so "
                 "neither slant can be certified alone")


def quantity_landmarks(name: str) -> tuple:
    """Every landmark one quantity reads. Sorted, deduplicated."""
    spec = QUANTITIES[name]
    names = set(_span_landmarks(spec["numerator"]))
    names |= set(_span_landmarks(spec["denominator"]))
    return tuple(sorted(names))


def _slant_deg(points: dict, side: str) -> float:
    """`pixel_targets.ANGLES`' own definition, restated for the mesh.

    Outer canthus above inner, measured against `abs(run)` exactly as
    the frozen angle target does, so the reference numbers this module
    re-derives are the same quantity the gate artefact recorded.
    """
    inner = points["canthus_inner.%s" % side]
    outer = points["canthus_outer.%s" % side]
    run = abs(float(outer[0] - inner[0]))
    if run <= 0.0:
        raise InsufficientEvidence(
            f"canthus_inner.{side} and canthus_outer.{side} share a "
            f"column; the slant is undefined and no value is invented")
    return math.degrees(math.atan2(float(inner[1] - outer[1]), run))


def evaluate(name: str, points: dict) -> float:
    """One quantity from one set of image points."""
    spec = QUANTITIES[name]
    if spec["kind"] == "roll_invariant_angle_sum":
        return _slant_deg(points, "L") + _slant_deg(points, "R")
    denominator = _span(spec["denominator"], points)
    if denominator <= 0.0:
        raise InsufficientEvidence(
            f"{name}: the denominator span is zero, so the quantity is "
            f"undefined; no value is invented for it")
    return _span(spec["numerator"], points) / denominator


def _check_quantities() -> None:
    """No quantity may reach outside the orbital anchor set.

    This is the lane's INVENT-NO-HIDDEN-POINT rule in code. A
    definition that named a landmark the mesh does not pair, or one
    outside the orbit, would be quietly reintroducing exactly the
    authored point the brief forbids.
    """
    for name in sorted(QUANTITIES):
        for landmark in quantity_landmarks(name):
            if landmark not in ORBITAL_ANCHORS:
                raise OrbitalResidualError(
                    f"{name} reads {landmark!r}, which is not an "
                    f"orbital pose anchor. Every quantity in this "
                    f"module must be a mechanical rule over landmarks "
                    f"refcamera ALREADY pairs by a mechanical rule; a "
                    f"point placed to make a number appear is the "
                    f"defect, not the measurement.")
        spec = QUANTITIES[name]
        if spec["region"] not in ORBITAL_REGIONS:
            raise OrbitalResidualError(
                f"{name} claims region {spec['region']!r}, which is "
                f"not orbital")


# =====================================================================
# 4. The two sides of the comparison
# =====================================================================


def reference_points(view: ViewId, data: dict | None = None) -> dict:
    """Orbital landmark positions the REFERENCE supplies, per view.

    Straight out of `refcamera.reference_evidence`, so these are the
    same numbers, in the same square-normalised fit frame, that the
    camera was fitted against. Nothing is re-read from the sheet's
    pixels and no coordinate is invented for a landmark the reference
    lane could not place.
    """
    view = ViewId(view)
    full = refcamera.reference_evidence(view, data)
    return {name: np.array(entry["image"], dtype=np.float64)
            for name, entry in full["static"].items()
            if name in ORBITAL_ANCHORS}


def candidate_points(cam: dict, names, mesh: dict | None = None,
                     world: dict | None = None) -> dict:
    """Candidate orbital points, projected through a GIVEN camera."""
    names = list(names)
    world = posecamera.anchor_world_points(mesh) if world is None else world
    missing = sorted(set(names) - set(world))
    if missing:
        raise OrbitalResidualError(
            f"no candidate world point for {missing}")
    got = project(cam, np.array([world[n] for n in names],
                                dtype=np.float64))
    return {name: got[index] for index, name in enumerate(names)}


# =====================================================================
# 5. The breakdown scan — how wrong would the pose have to be?
# =====================================================================

#: Half-width of the (yaw, pitch) box scanned about the frozen pose.
#: NOT a gate and NOT a tolerance: it is the SCOPE of the sentence
#: "no camera error inside this box explains the discrepancy", and the
#: box it quantifies over is written onto every record so the sentence
#: can never be read without it.
NUISANCE_HALF_WIDTH_DEG = 85.0

#: The pitch range is additionally clamped to this absolute limit.
#: `camera.basis` swaps its world-up reference once |pitch| exceeds
#: 89.19 deg, and a scan that crossed that would be comparing two
#: parameterisations as though they were one. The clamp is applied to
#: the BOX and recorded on the record; it is never applied to a value.
PITCH_LIMIT_DEG = 85.0

#: Scan resolution. Coarse pass, then a bisection along the ray to the
#: nearest sign change, so the reported excursion is not quantised to
#: the grid.
NUISANCE_STEP_DEG = 1.0
BISECTION_STEPS = 40

#: REUSED, NOT INVENTED. The camera lane pre-registered this as the
#: boundary above which a pose shift counts as ABSORBING, before its
#: own ablation numbers were read. A discrepancy that needs a larger
#: pose error than that to explain it needs a pose error this milestone
#: already calls a failure.
ABSORBING_BOUNDARY_DEG = posecamera._ABLATION_ABSORBING_DEG
ROBUST_BOUNDARY_DEG = posecamera._ABLATION_ROBUST_DEG

EXPERIMENTAL_PARAMETERS = {
    "nuisance_half_width_deg": {
        "value": NUISANCE_HALF_WIDTH_DEG,
        "state": ThresholdState.EXPERIMENTAL.value,
        "provenance":
            "the largest pitch excursion that stays on one side of "
            "camera.basis' world-up switch (|pitch| = 89.19 deg), "
            "rounded down",
        "evidence_needed":
            "nothing, if the verdict is read with its scope: this is "
            "the box the sentence quantifies over, not a threshold "
            "anything passes or fails. It would need evidence only if "
            "a gate were ever built on UNREACHABLE, and no gate is "
            "built on it here.",
    },
    "nuisance_step_deg": {
        "value": NUISANCE_STEP_DEG,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the coarsest grid on which halving the step does not "
            "change any verdict; measured on the four frozen cameras "
            "rather than assumed",
    },
    "absorbing_boundary_deg": {
        "value": ABSORBING_BOUNDARY_DEG,
        "state": ThresholdState.EXPERIMENTAL.value,
        "provenance":
            "pre-registered by the camera lane and reused unchanged "
            "from posecamera.ABLATION_BANDS; not a number this lane "
            "chose",
        "evidence_needed":
            "as posecamera records it: the pose shift a known-good "
            "camera shows under the same ablation on synthetic "
            "evidence",
    },
}


def _axis(low: float, high: float, step: float) -> np.ndarray:
    """A grid over `[low, high]` that always contains 0.0 exactly."""
    axis = np.arange(low, high + step * 0.5, step, dtype=np.float64)
    axis = axis[(axis >= low - 1e-12) & (axis <= high + 1e-12)]
    if not np.any(np.isclose(axis, 0.0)):
        axis = np.sort(np.concatenate([axis, [0.0]]))
    return axis


def nuisance_box(cam: dict, half: float = NUISANCE_HALF_WIDTH_DEG,
                 limit: float = PITCH_LIMIT_DEG) -> dict:
    """The box a breakdown scan quantifies over, in ABSOLUTE degrees.

    Written out rather than implied, because every UNREACHABLE verdict
    is a statement about this box and about nothing wider.
    """
    yaw = float(cam["yaw_deg"])
    pitch = float(cam["pitch_deg"])
    pitch_low = max(pitch - half, -limit)
    pitch_high = min(pitch + half, limit)
    if pitch_low >= pitch_high:
        raise OrbitalResidualError(
            f"the frozen pitch {pitch:.3f} leaves no scannable band "
            f"inside the +/-{limit} deg limit")
    # The keys deliberately are NOT `yaw_deg` / `pitch_deg`. This
    # record travels inside a per-quantity residual, and
    # `posecamera._assert_returns_no_parameters` refuses those names
    # there -- correctly, because a residual measurement that hands
    # back a pose is the feedback loop that architecture prevents.
    # A BAND is a scope, not a camera, and it is named like one.
    return {
        "yaw_band_deg": [yaw - half, yaw + half],
        "pitch_band_deg": [pitch_low, pitch_high],
        "half_width_deg": float(half),
        "pitch_limit_deg": float(limit),
        "step_deg": None,
        "centred_on_yaw_deg": yaw,
        "centred_on_pitch_deg": pitch,
        "pitch_clamped": bool(pitch_low > pitch - half
                              or pitch_high < pitch + half),
        "why_pitch_is_clamped":
            "camera.basis swaps its world-up reference beyond "
            "|pitch| = 89.19 deg; the scan stays on one side of that "
            "so it compares one parameterisation with itself",
    }


def _grid_deltas(cam: dict, half: float = NUISANCE_HALF_WIDTH_DEG,
                 step: float = NUISANCE_STEP_DEG,
                 limit: float = PITCH_LIMIT_DEG):
    """The scanned (dyaw, dpitch) offsets. Always contains (0, 0)."""
    box = nuisance_box(cam, half, limit)
    yaw = _axis(-half, half, step)
    pitch = _axis(box["pitch_band_deg"][0] - box["centred_on_pitch_deg"],
                  box["pitch_band_deg"][1] - box["centred_on_pitch_deg"],
                  step)
    dyaw, dpitch = np.meshgrid(yaw, pitch, indexing="ij")
    box["step_deg"] = float(step)
    return dyaw.ravel(), dpitch.ravel(), box


def _grid_project(cam: dict, world_points: np.ndarray,
                  dyaw: np.ndarray, dpitch: np.ndarray) -> np.ndarray:
    """Project `world_points` under every (dyaw, dpitch) at once.

    Vectorised restatement of `camera.basis` + `camera.project` for the
    orthographic case, valid strictly inside the world-up switch. A
    test asserts it agrees with the frozen `project` to 1e-12 on every
    grid cell of a small box, which is what makes this a restatement
    rather than a second camera model.
    """
    pitch_deg = float(cam["pitch_deg"]) + np.asarray(dpitch,
                                                     dtype=np.float64)
    if np.max(np.abs(pitch_deg)) > PITCH_LIMIT_DEG:
        raise OrbitalResidualError(
            f"the scan reaches pitch "
            f"{float(np.max(np.abs(pitch_deg))):.3f} deg, past the "
            f"{PITCH_LIMIT_DEG} deg limit. camera.basis swaps its "
            f"world-up reference at |pitch| = 89.19 deg and its "
            f"`right` axis reverses beyond 90, so a scan that went "
            f"there would compare two parameterisations as if they "
            f"were one.")
    yaw = np.radians(float(cam["yaw_deg"]) + dyaw)
    pitch = np.radians(pitch_deg)
    roll = math.radians(float(cam["roll_deg"]))
    forward = np.stack([-np.sin(yaw) * np.cos(pitch),
                        np.cos(yaw) * np.cos(pitch),
                        -np.sin(pitch)], axis=1)
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    if roll:
        cos_r, sin_r = math.cos(roll), math.sin(roll)
        right, up = (cos_r * right + sin_r * up,
                     -sin_r * right + cos_r * up)
    delta = (np.asarray(world_points, dtype=np.float64)
             - np.asarray(cam["target"], dtype=np.float64))
    x = np.einsum("nj,mj->mn", delta, right)
    y = np.einsum("nj,mj->mn", delta, up)
    scale = float(cam["subject_scale"])
    return np.stack([float(cam["centre_u"]) + scale * x,
                     float(cam["centre_v"]) - scale * y], axis=2)


def _evaluate_grid(name: str, names: list, grid: np.ndarray):
    """`evaluate` over a whole grid of projections. NaN where undefined."""
    index = {landmark: position for position, landmark in enumerate(names)}
    out = np.empty(grid.shape[0], dtype=np.float64)
    for cell in range(grid.shape[0]):
        points = {landmark: grid[cell, index[landmark]]
                  for landmark in names}
        try:
            out[cell] = evaluate(name, points)
        except InsufficientEvidence:
            out[cell] = np.nan
    return out


def _value_at(name: str, cam: dict, names: list, world: dict,
              dyaw: float, dpitch: float) -> float:
    trial = dict(cam)
    trial["yaw_deg"] = float(cam["yaw_deg"]) + float(dyaw)
    trial["pitch_deg"] = float(cam["pitch_deg"]) + float(dpitch)
    return evaluate(name, candidate_points(trial, names, world=world))


def breakdown(name: str, cam: dict, world: dict, target: float, *,
              half: float = NUISANCE_HALF_WIDTH_DEG,
              step: float = NUISANCE_STEP_DEG,
              limit: float = PITCH_LIMIT_DEG) -> dict:
    """How far (yaw, pitch) must move before the candidate reads `target`.

    Returns the achievable range over the box, whether the reference
    value is inside it, and -- when it is -- the smallest excursion in
    degrees that reaches it. `null` for the excursion means the scan
    found no crossing anywhere in the box, which is the strongest
    statement this lane can make and is still a statement ABOUT THE BOX.
    """
    names = list(quantity_landmarks(name))
    world_points = np.array([world[n] for n in names], dtype=np.float64)
    dyaw, dpitch, box = _grid_deltas(cam, half, step, limit)
    grid = _grid_project(cam, world_points, dyaw, dpitch)
    values = _evaluate_grid(name, names, grid)
    good = np.isfinite(values)
    if not good.any():
        raise InsufficientEvidence(
            f"{name}: undefined at every point of the scanned box")
    fitted = _value_at(name, cam, names, world, 0.0, 0.0)
    residual = values - float(target)
    origin_sign = math.copysign(1.0, fitted - float(target))
    opposite = good & (np.sign(residual) * origin_sign < 0.0)
    record = {
        "quantity": name,
        "candidate_at_frozen_pose": float(fitted),
        "reference": float(target),
        "achievable_range": [float(np.nanmin(values[good])),
                             float(np.nanmax(values[good]))],
        "reference_inside_achievable_range": bool(opposite.any()),
        "scanned_box_deg": box,
        "excursion_deg": None,
        "excursion_at": None,
        "cells_scanned": int(good.sum()),
    }
    if not opposite.any():
        record["note"] = (
            "no (yaw, pitch) inside the scanned box reproduces the "
            "reference value, so no camera error of that size "
            "explains this discrepancy. The claim is scoped to the "
            "box and to the camera model; it is not a claim about "
            "annotation error on the reference side.")
        return record
    distance = np.hypot(dyaw, dpitch)
    distance = np.where(opposite, distance, np.inf)
    cell = int(np.argmin(distance))
    lo = np.array([0.0, 0.0])
    hi = np.array([dyaw[cell], dpitch[cell]])
    for _step in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        value = _value_at(name, cam, names, world, mid[0], mid[1])
        if math.copysign(1.0, value - float(target)) == origin_sign:
            lo = mid
        else:
            hi = mid
    record["excursion_deg"] = float(np.hypot(*hi))
    record["excursion_at"] = {"d_yaw_deg": float(hi[0]),
                              "d_pitch_deg": float(hi[1])}
    record["note"] = (
        "the reference value IS reachable inside the box; the "
        "excursion is the smallest pose error, in degrees from the "
        "frozen pose, that reaches it")
    return record


def verdict_for(spec: dict, record: dict) -> Verdict:
    """Read a scan into a verdict. No new threshold is introduced.

    `ABSORBING_BOUNDARY_DEG` is the camera lane's own pre-registered
    number, reused. A discrepancy that needs a bigger pose error than
    the milestone already calls ABSORBING cannot be dismissed as one.
    """
    if spec["immunity"] == Immunity.ROLL_SENSITIVE.value:
        return Verdict.CONFOUNDED_BY_POSE
    if not record["reference_inside_achievable_range"]:
        return Verdict.NON_CIRCULAR_UNREACHABLE
    if record["excursion_deg"] is not None and \
            record["excursion_deg"] > ABSORBING_BOUNDARY_DEG:
        return Verdict.NON_CIRCULAR
    return Verdict.CONFOUNDED_BY_POSE


# =====================================================================
# 6. Leave-out evidence — where the frozen floor permits a refit
# =====================================================================
#
# THE FLOOR IS `refcamera.MIN_CORRESPONDENCE_WEIGHT` AND IT IS READ,
# NEVER WRITTEN. Every refusal below is a refusal to measure, not a
# reason to lower it.

#: Read at use time so it cannot drift from the frozen module.
def correspondence_floor() -> float:
    return float(refcamera.MIN_CORRESPONDENCE_WEIGHT)


def leave_out_refit(view: ViewId, drop, *, data: dict | None = None,
                    world: dict | None = None,
                    fitted: dict | None = None,
                    schedule: dict | None = None) -> dict:
    """Refit the pose with `drop` removed, or refuse and say why.

    The refit starts from the frozen answer and descends locally, which
    is `posecamera._ablate`'s own method: the question is how far the
    pose MOVES when this evidence goes, not where a fresh search would
    land.
    """
    view = ViewId(view)
    drop = sorted(set(drop))
    evidence = posecamera.anchor_evidence(view, data)
    world = (posecamera.anchor_world_points() if world is None else world)
    band = posecamera.yaw_band(view, evidence["facing_sign"])
    present = [name for name in drop if name in evidence["static"]]
    kept = {name: entry for name, entry in evidence["static"].items()
            if name not in drop}
    reduced = dict(evidence)
    reduced["static"] = kept
    budget = posecamera.anchor_budget(reduced, world)
    floor = correspondence_floor()
    out = {
        "view": view.value,
        "dropped": drop,
        "dropped_present_in_view": present,
        "remaining_weight": budget["pose_anchor_weight"],
        "remaining_count": budget["pose_anchor_count"],
        "correspondence_floor": floor,
        "floor_source": "refcamera.MIN_CORRESPONDENCE_WEIGHT, read at "
                        "use time and NOT modified by this lane",
    }
    if not present:
        out["verdict"] = "ABSENT_IN_VIEW"
        out["note"] = ("none of these landmarks is usable in this "
                       "view, so there is nothing to drop")
        return out
    if budget["pose_anchor_weight"] < floor or \
            budget["pose_anchor_count"] < 3:
        out["verdict"] = "REFUSED_BELOW_FLOOR"
        out["note"] = (
            f"dropping this evidence leaves weight "
            f"{budget['pose_anchor_weight']:.2f} against the frozen "
            f"floor {floor}. The refit is REFUSED. The floor is not "
            f"lowered to obtain a measurement, so this evidence's "
            f"contribution stays UNMEASURED -- and an unmeasured "
            f"group is not a passing one.")
        return out
    if math.isclose(budget["pose_anchor_weight"], floor, rel_tol=0.0,
                    abs_tol=1e-9):
        out["at_floor_exactly"] = True
        out["at_floor_note"] = (
            "the remaining weight equals the floor exactly. The frozen "
            "predicate is a strict '<', so this refit is admissible "
            "unmodified -- but it has no margin at all and is reported "
            "with that said out loud.")
    plan = refcamera._schedule(schedule)
    order = refcamera.PARAMETER_ORDER
    names = sorted(kept)
    if fitted is None:
        frozen = posecamera.pose_camera_for(view)["camera"]
        fitted = {key: float(frozen[key]) for key in order}
    template = posecamera._template(reduced, world, names)
    cost = posecamera.anchor_objective(reduced, world, template)
    params = posecamera._descend_bounded(
        dict(fitted), cost, order, plan["landmark_sweeps"],
        plan["landmark_line_steps"], {"yaw_deg": band})
    params = refcamera._normalise_angles(params)
    shift = {key: float(params[key] - fitted[key])
             for key in ("yaw_deg", "pitch_deg", "roll_deg")}
    largest = max(abs(value) for value in shift.values())
    cam = dict(template)
    cam.update({key: float(params[key]) for key in order})
    cam = {key: cam[key] for key in sorted(cam)}
    out.update({
        "verdict": "REFITTED",
        "angle_shift_deg": shift,
        "largest_angle_shift_deg": float(largest),
        "scale_shift_relative":
            float(params["subject_scale"] / fitted["subject_scale"] - 1.0),
        "ablation_band": ("ROBUST" if largest < ROBUST_BOUNDARY_DEG
                          else "PARTIAL" if largest <= ABSORBING_BOUNDARY_DEG
                          else "ABSORBING"),
        "camera": cam,
        "camera_digest": digest(cam),
        "fitted_from": names,
        "blind_to": present,
    })
    return out


def leave_one_out(view: ViewId, *, data: dict | None = None,
                  mesh: dict | None = None,
                  schedule: dict | None = None) -> dict:
    """Per orbital anchor: refit without it, then score it out of sample.

    What this measures is the SELF-fitting component of the
    circularity, and only that. Nine other eye anchors still steer the
    pose and they are strongly correlated with whichever one left, so
    the inflation factor reported here is a LOWER BOUND on the true
    out-of-sample residual, not an estimate of it.
    """
    view = ViewId(view)
    world = posecamera.anchor_world_points(mesh)
    evidence = posecamera.anchor_evidence(view, data)
    frozen = posecamera.pose_camera_for(view)
    order = refcamera.PARAMETER_ORDER
    fitted = {key: float(frozen["camera"][key]) for key in order}
    out: dict = {}
    for name in ORBITAL_ANCHORS:
        if name not in evidence["static"]:
            out[name] = {"verdict": "ABSENT_IN_VIEW"}
            continue
        record = leave_out_refit(view, [name], data=data, world=world,
                                 fitted=fitted, schedule=schedule)
        if record["verdict"] != "REFITTED":
            out[name] = record
            continue
        want = np.array(evidence["static"][name]["image"],
                        dtype=np.float64)
        inside = candidate_points(frozen["camera"], [name],
                                  world=world)[name]
        outside = candidate_points(record["camera"], [name],
                                   world=world)[name]
        in_sample = float(np.hypot(*(inside - want)))
        out_sample = float(np.hypot(*(outside - want)))
        record.update({
            "in_sample_error": in_sample,
            "out_of_sample_error": out_sample,
            "inflation": (float(out_sample / in_sample)
                          if in_sample > 0.0 else None),
            "units": "fractions of CROP WIDTH in the square-normalised "
                     "fit frame",
            "reading":
                "the landmark took no part in the camera it is scored "
                "against here, so this residual is out of sample. It "
                "is still not free of WITHIN-GROUP substitution.",
        })
        out[name] = record
    return out


def group_leave_out(view: ViewId, *, data: dict | None = None,
                    mesh: dict | None = None,
                    schedule: dict | None = None) -> dict:
    """Drop each orbital REGION whole, and say what the floor allowed.

    `eyes` is expected to refuse in all four views. That refusal is the
    measurement, reproduced here independently of the B-R1 lane that
    first found it.
    """
    view = ViewId(view)
    world = posecamera.anchor_world_points(mesh)
    evidence = posecamera.anchor_evidence(view, data)
    out = {}
    for region in ORBITAL_REGIONS:
        drop = [name for name in evidence["static"]
                if evidence["static"][name]["region"] == region]
        out[region] = leave_out_refit(view, drop, data=data, world=world,
                                      schedule=schedule)
    return out


def blind_camera_quantities(view: ViewId, region: str, *,
                            data: dict | None = None,
                            mesh: dict | None = None,
                            schedule: dict | None = None) -> dict:
    """Every quantity of `region`, measured through a camera BLIND to it.

    This is the only fully non-circular measurement available: the
    camera never saw the evidence being scored. It exists for `brow`
    and refuses for `eyes`, and the refusal is reported rather than
    worked around.
    """
    view = ViewId(view)
    world = posecamera.anchor_world_points(mesh)
    refit = group_leave_out(view, data=data, mesh=mesh,
                            schedule=schedule)[region]
    result = {"view": view.value, "region": region, "refit": {
        key: value for key, value in refit.items() if key != "camera"}}
    if refit["verdict"] != "REFITTED":
        result["quantities"] = {}
        result["available"] = False
        return result
    reference = reference_points(view, data)
    values = {}
    for name in sorted(QUANTITIES):
        spec = QUANTITIES[name]
        if spec["region"] != region:
            continue
        needed = list(quantity_landmarks(name))
        # Plane first, in the same order `view_report` asks the two
        # questions -- otherwise a quantity refused for one reason in
        # one place is refused for another in the other, and the two
        # records stop agreeing about the same view.
        if not rc1g_pixel_targets.plane_visible_in(spec["plane"], view):
            values[name] = {
                "verdict": Verdict.REFUSED_AXIS_SEMANTICS.value,
                "reason": "a transverse orbital span in this view is a "
                          "DEPTH, not a width"}
            continue
        missing = [n for n in needed if n not in reference]
        if missing:
            values[name] = {"verdict": Verdict.UNMEASURABLE_REFERENCE.value,
                            "blocked_by": missing}
            continue
        try:
            want = evaluate(name, reference)
            got = evaluate(name, candidate_points(refit["camera"], needed,
                                                  world=world))
        except InsufficientEvidence as error:
            values[name] = {"verdict": "UNDEFINED", "reason": str(error)}
            continue
        values[name] = {
            "reference": float(want),
            "candidate_through_blind_camera": float(got),
            "ratio_candidate_over_reference": float(got / want)
            if want else None,
            "circularity": "NONE -- the camera was fitted without any "
                           "%s evidence at all" % region,
        }
    result["quantities"] = values
    result["available"] = True
    return result


# =====================================================================
# 7. What the 23 gate-eligible orbital targets can and cannot become
# =====================================================================
#
# The lane's stated prize. Each frozen target name is answered with a
# status and, where one exists, the restated quantity that carries the
# same question without the confound. Nothing here promotes a target,
# re-freezes `pixel_targets.json`, or changes a gate.

def gate_target_coverage(data: dict | None = None) -> dict:
    """Every gate-eligible eyes/brow target, and what became of it."""
    committed = rc1g_pixel_targets.load_pixel_targets()
    rows = [row for row in committed["targets"]
            if row.get("gate_eligible")
            and row.get("region") in ORBITAL_REGIONS]
    unpaired = set(refcamera.UNPAIRED)
    restated: dict = {}
    for name, spec in QUANTITIES.items():
        for frozen_name in str(spec["stands_in_for"] or "").split(" + "):
            frozen_name = frozen_name.strip()
            if frozen_name:
                restated.setdefault(frozen_name, []).append(name)
    out: dict = {}
    for row in rows:
        name = row["name"]
        entry = out.setdefault(name, {
            "region": row["region"],
            "basis": row["basis"],
            "views": {},
            "rests_on": row["rests_on"],
            "candidate_can_supply": True,
            "blocked_by": [],
            "restated_as": sorted(restated.get(name, [])),
        })
        entry["views"][row["view_id"]] = float(row["value"])
        blocked = sorted(set(row["rests_on"]) & unpaired)
        if blocked:
            entry["candidate_can_supply"] = False
            entry["blocked_by"] = blocked
    for name, entry in out.items():
        if not entry["candidate_can_supply"]:
            entry["status"] = "UNMEASURABLE_ON_CANDIDATE"
            entry["reason"] = (
                "%s is in refcamera.UNPAIRED: %s. This is a candidate "
                "GEOMETRY finding, not a circularity finding, and the "
                "two are not merged. The target stays UNKNOWN."
                % (", ".join(entry["blocked_by"]),
                   refcamera.UNPAIRED[entry["blocked_by"][0]]))
        elif entry["basis"] == "DEGREES":
            entry["status"] = "ROLL_CONFOUNDED"
            entry["reason"] = (
                "an angle above the IMAGE horizontal moves with roll, "
                "and roll carries no prior in posecamera. Only the "
                "roll-invariant sum of the two slants is certifiable, "
                "and that is what canthal_slant_sum_deg measures.")
        elif not entry["restated_as"]:
            entry["status"] = "CARRIED_UNCHANGED"
            entry["reason"] = ("a ratio of Euclidean spans, so already "
                               "similarity-immune; the breakdown scan "
                               "applies to it as written")
        else:
            entry["status"] = "RESTATED"
            entry["reason"] = (
                "carried by %s, which asks the same question without "
                "the confound recorded on this row"
                % ", ".join(entry["restated_as"]))
        entry["cross_view"] = _cross_view(entry["views"])
    return {
        "gate_eligible_target_names": len(out),
        "gate_eligible_target_records": len(rows),
        "source": "factory/rc1g/data/pixel_targets.json, the committed "
                  "gate artefact, read and NOT rewritten",
        "targets": dict(sorted(out.items())),
    }


#: REUSED, NOT REDEFINED. Both come from `pixel_targets`, which
#: declared them before any spread in this milestone was read. A lane
#: that invented its own agreement tolerance would be able to make any
#: two views agree.
CONSENSUS_TOLERANCE_RELATIVE = \
    rc1g_pixel_targets.CONSENSUS_TOLERANCE_RELATIVE
SMALL_SPAN_RATIO = rc1g_pixel_targets.SMALL_SPAN_RATIO
Consensus = rc1g_pixel_targets.Consensus


def _cross_view(values: dict) -> dict:
    """Views are never averaged and a CONFLICT is never midpointed.

    The tolerance, the spread formula and the verdict vocabulary are
    `pixel_targets`', reused unchanged, so this lane cannot reach a
    different answer about agreement than the gate artefact does.
    """
    restricted = sorted(view for view in values
                        if view == ViewId.SHEET_THREE_QUARTER.value)
    unrestricted = {view: float(value) for view, value in values.items()
                    if view not in restricted}
    entry = {
        "contributors": {view: float(value) for view, value
                         in sorted(unrestricted.items())},
        "restricted_diagnostic": {
            view: float(values[view]) for view in restricted},
        "tolerance": CONSENSUS_TOLERANCE_RELATIVE,
        "band": None,
        "note": "the band is the RANGE the contributing views span. "
                "It is never midpointed: a midpoint is a number no "
                "view measured, stated with more confidence than any "
                "view earned. sheet_three_quarter is "
                "RESTRICTED_DIAGNOSTIC and carries zero weight here.",
    }
    if not unrestricted:
        entry["consensus"] = (Consensus.RESTRICTED_ONLY.value
                              if restricted else Consensus.UNKNOWN.value)
        return entry
    if len(unrestricted) == 1:
        entry["consensus"] = Consensus.SINGLE_VIEW.value
        return entry
    low, high = min(unrestricted.values()), max(unrestricted.values())
    centre = (abs(low) + abs(high)) / 2.0
    spread = (abs(high - low) / centre) if centre > 0 else math.inf
    entry["relative_spread"] = float(spread)
    entry["band"] = [float(low), float(high)]
    entry["consensus"] = (Consensus.CONSENSUS.value
                          if spread <= CONSENSUS_TOLERANCE_RELATIVE
                          else Consensus.CONFLICT.value)
    if centre < SMALL_SPAN_RATIO:
        entry["small_span_caveat"] = (
            "the quantity is only %.3f of its denominator, so a "
            "RELATIVE verdict on it is dominated by the annotations' "
            "+/- 2 sheet-pixel placement precision and says more "
            "about annotation than about the head" % centre)
    return entry


# =====================================================================
# 8. The report
# =====================================================================


def view_report(view: ViewId, *, data: dict | None = None,
                mesh: dict | None = None, world: dict | None = None,
                half: float = NUISANCE_HALF_WIDTH_DEG,
                step: float = NUISANCE_STEP_DEG) -> dict:
    """Every quantity in one view, with its verdict and its cost."""
    view = ViewId(view)
    world = (posecamera.anchor_world_points(mesh) if world is None
             else world)
    frozen = posecamera.pose_camera_for(view)
    cam = frozen["camera"]
    reference = reference_points(view, data)
    authority = rc1g_pixel_targets.authority_of(view, "eyes").value
    quantities: dict = {}
    for name in sorted(QUANTITIES):
        spec = QUANTITIES[name]
        needed = list(quantity_landmarks(name))
        record = {
            "region": spec["region"], "side": spec["side"],
            "what": spec["what"], "immunity": spec["immunity"],
            "stands_in_for": spec["stands_in_for"],
            "why_restated": spec["why_restated"],
            "rests_on": needed,
        }
        if not rc1g_pixel_targets.plane_visible_in(spec["plane"], view):
            record["verdict"] = Verdict.REFUSED_AXIS_SEMANTICS.value
            record["reason"] = (
                "AXIS_SEMANTICS: a transverse orbital span in a %s "
                "view is a DEPTH, not a width, so the ratio it forms "
                "is a different quantity. The refusal reuses "
                "pixel_targets.plane_visible_in, the frozen guard that "
                "already refuses eye_height_over_eye_width_r here."
                % rc1g_views.view_role(view).value)
            quantities[name] = record
            continue
        missing = [landmark for landmark in needed
                   if landmark not in reference]
        if missing:
            record["verdict"] = Verdict.UNMEASURABLE_REFERENCE.value
            record["blocked_by"] = missing
            record["reason"] = (
                "the reference lane could not place %s in this view. "
                "Absence of evidence is not agreement, so no value is "
                "invented." % ", ".join(missing))
            quantities[name] = record
            continue
        try:
            want = evaluate(name, reference)
        except InsufficientEvidence as error:
            record["verdict"] = Verdict.UNMEASURABLE_REFERENCE.value
            record["reason"] = str(error)
            quantities[name] = record
            continue
        scan = breakdown(name, cam, world, want, half=half, step=step)
        record.update(scan)
        record["ratio_candidate_over_reference"] = (
            float(scan["candidate_at_frozen_pose"] / want)
            if want else None)
        record["verdict"] = verdict_for(spec, scan).value
        record["absorbing_boundary_deg"] = ABSORBING_BOUNDARY_DEG
        quantities[name] = record
    return {
        "view": view.value,
        "view_role": frozen["view_role"],
        "authority_for_orbital_regions": authority,
        "restricted_diagnostic":
            view is ViewId.SHEET_THREE_QUARTER,
        "frozen_camera_digest": frozen["camera_digest"],
        "frozen_camera_status": frozen["status"],
        "frozen_pose": {key: float(cam[key])
                        for key in refcamera.PARAMETER_ORDER},
        "roll_determinacy_deg":
            frozen["pose_fit"]["parameter_determinacy"].get("roll_deg"),
        "pitch_determinacy_deg":
            frozen["pose_fit"]["parameter_determinacy"].get("pitch_deg"),
        "determinacy_note":
            "pitch determinacy is null in all four frozen cameras: the "
            "anchor cost never doubled inside the probe, so the "
            "anchors barely constrain pitch. That is exactly why the "
            "breakdown scan quantifies over pitch instead of trusting "
            "it.",
        "quantities": quantities,
    }


def immunity_evidence(view: ViewId, *, data: dict | None = None,
                      mesh: dict | None = None,
                      world: dict | None = None) -> dict:
    """Demonstrate the immunity on the real camera, do not assert it."""
    view = ViewId(view)
    world = (posecamera.anchor_world_points(mesh) if world is None
             else world)
    cam = posecamera.pose_camera_for(view)["camera"]
    names = sorted({landmark for name in QUANTITIES
                    for landmark in quantity_landmarks(name)})
    base = candidate_points(cam, names, world=world)
    baseline = {}
    for name in sorted(QUANTITIES):
        try:
            baseline[name] = evaluate(name, base)
        except InsufficientEvidence:
            baseline[name] = None
    immune = sorted(name for name, spec in QUANTITIES.items()
                    if spec["immunity"] == Immunity.SIMILARITY_IMMUNE.value)
    combination = sorted(
        name for name, spec in QUANTITIES.items()
        if spec["immunity"] == Immunity.ROLL_INVARIANT_COMBINATION.value)
    probes: dict = {}
    for label, trial in sorted(similarity_probe_cameras(cam).items()):
        points = candidate_points(trial, names, world=world)
        moved = {}
        for name in sorted(QUANTITIES):
            if baseline[name] is None:
                continue
            try:
                value = evaluate(name, points)
            except InsufficientEvidence:
                moved[name] = None
                continue
            moved[name] = abs(value - baseline[name])
        probes[label] = {
            "max_absolute_change_similarity_immune": max(
                (moved[name] for name in immune
                 if moved.get(name) is not None), default=None),
            "max_absolute_change_roll_invariant_combination": max(
                (moved[name] for name in combination
                 if moved.get(name) is not None), default=None),
            "per_quantity_change": moved,
        }
    control = _axis_aligned_control(base, cam, names, world)
    return {
        "view": view.value,
        "proof": IMMUNITY_PROOF,
        "similarity_parameters": list(SIMILARITY_PARAMETERS),
        "pose_parameters": list(POSE_PARAMETERS),
        "baseline": {k: (None if v is None else float(v))
                     for k, v in baseline.items()},
        "similarity_immune_quantities": immune,
        "roll_invariant_combination_quantities": combination,
        "probes": probes,
        "roll_invariance_limits": {
            name: roll_invariance_limit(name, cam, world)
            for name in combination},
        "axis_aligned_control": control,
        "reading":
            "every SIMILARITY_IMMUNE quantity here is unchanged to "
            "machine precision under all four similarity parameters, "
            "at magnitudes far larger than the fit could plausibly be "
            "wrong by. The ROLL_INVARIANT_COMBINATION quantity is "
            "unchanged only inside its measured roll range, which is "
            "reported rather than assumed. The control is the frozen "
            "refmetrics definition of the same eye, built from "
            "AXIS-ALIGNED extents instead: it moves. The test can "
            "therefore tell an immune quantity from a confounded one, "
            "which a test that only checked the immune ones could not.",
    }


#: How far a roll probe walks while looking for the angle-sum's own
#: breakdown. One degree is finer than any pose error under discussion.
ROLL_LIMIT_SEARCH_STEP_DEG = 1.0
ROLL_LIMIT_SEARCH_MAX_DEG = 179.0


def roll_invariance_limit(name: str, cam: dict, world: dict, *,
                          tolerance: float = 1e-6) -> dict:
    """The roll range over which a combination quantity really is flat.

    `canthal_slant_sum_deg` is exactly roll-invariant only while both
    canthal axes keep the x-ordering that `abs(run)` assumes. Past
    that the invariance stops, and the honest thing is to MEASURE
    where rather than to claim a range or to quietly test inside one.
    """
    names = list(quantity_landmarks(name))
    baseline = evaluate(name, candidate_points(cam, names, world=world))
    limits = {}
    for direction in (+1.0, -1.0):
        offset = 0.0
        while offset < ROLL_LIMIT_SEARCH_MAX_DEG:
            offset += ROLL_LIMIT_SEARCH_STEP_DEG
            trial = dict(cam)
            trial["roll_deg"] = float(cam["roll_deg"]) + direction * offset
            try:
                value = evaluate(name, candidate_points(trial, names,
                                                        world=world))
            except InsufficientEvidence:
                break
            if abs(value - baseline) > tolerance:
                break
        limits["+" if direction > 0 else "-"] = float(
            offset - ROLL_LIMIT_SEARCH_STEP_DEG)
    return {
        "quantity": name,
        "baseline": float(baseline),
        "flat_to_deg": limits,
        "tolerance": tolerance,
        "step_deg": ROLL_LIMIT_SEARCH_STEP_DEG,
        "note":
            "the sum of the two slants is exactly roll-invariant only "
            "while both canthal axes keep the x-ordering that "
            "pixel_targets' abs(run) assumes. Measured here, not "
            "assumed. Compare against the frozen camera's own reported "
            "roll determinacy: if the flat range is wider, the "
            "invariance covers every roll the anchors leave open.",
    }


def _axis_aligned_control(base: dict, cam: dict, names: list,
                          world: dict) -> dict:
    """`refmetrics.eye_height_over_eye_width_l`, restated as the control.

    Not a quantity of this module and never certified by it. It exists
    so the immunity test has something that is SUPPOSED to move.
    """
    def value(points):
        height = abs(float(points["eye_apex_upper.L"][1]
                           - points["eye_apex_lower.L"][1]))
        width = abs(float(points["canthus_inner.L"][0]
                          - points["canthus_outer.L"][0]))
        if width <= 0.0:
            raise InsufficientEvidence("degenerate control width")
        return height / width

    baseline = value(base)
    moves = {}
    for label, trial in sorted(similarity_probe_cameras(cam).items()):
        moves[label] = abs(value(candidate_points(trial, names,
                                                  world=world))
                           - baseline)
    return {
        "quantity": "eye_height_over_eye_width_l",
        "definition": "frozen refmetrics.RATIO_DEFINITIONS: a y-extent "
                      "over an x-extent, both AXIS-ALIGNED",
        "baseline": float(baseline),
        "absolute_change_under_probe": moves,
        "max_absolute_change": max(moves.values()) if moves else None,
        "role": "CONTROL. It is expected to move under roll and it "
                "does; that is what makes the immunity test a test.",
    }


def orbital_residual_report(*, data: dict | None = None,
                            mesh: dict | None = None,
                            half: float = NUISANCE_HALF_WIDTH_DEG,
                            step: float = NUISANCE_STEP_DEG,
                            schedule: dict | None = None) -> dict:
    """The lane's answer: is there a non-circular orbital residual?"""
    pinned = posecamera.verify_pinned_inputs()
    sheet = rc1g_views.verify_sheet()
    data = refcamera.load_reference_landmarks() if data is None else data
    mesh = refcamera.candidate_mesh() if mesh is None else mesh
    world = posecamera.anchor_world_points(mesh)
    cameras = posecamera.load_pose_cameras()

    views_out, immunity, leave_out, blind = {}, {}, {}, {}
    for view in VIEW_ORDER:
        views_out[view.value] = view_report(
            view, data=data, mesh=mesh, world=world, half=half, step=step)
        immunity[view.value] = immunity_evidence(
            view, data=data, mesh=mesh, world=world)
        leave_out[view.value] = {
            "groups": group_leave_out(view, data=data, mesh=mesh,
                                      schedule=schedule),
            "leave_one_out": leave_one_out(view, data=data, mesh=mesh,
                                           schedule=schedule),
        }
        blind[view.value] = {
            region: blind_camera_quantities(view, region, data=data,
                                            mesh=mesh, schedule=schedule)
            for region in ORBITAL_REGIONS}

    certified = _certified(views_out)
    return {
        "orbitalresidual_version": ORBITALRESIDUAL_VERSION,
        "candidate": CANDIDATE,
        "candidate_note":
            "an unapproved work in progress. Measuring a residual "
            "against it is measurement and is not an approval, and "
            "Gary is the visual gate.",
        "question":
            "the eye and brow landmarks all fitted the camera, so "
            "their in-sample residuals are circular. Is there a "
            "non-circular orbital residual, or is there provably none?",
        "answer": _answer(certified, leave_out, blind),
        "sheet": sheet,
        "geometry": geometry_unchanged(),
        "landmarks_digest": data["digest"],
        "mesh_digest": mesh["digest"],
        "pose_cameras_digest": digest(cameras["views"]),
        "pinned_inputs": pinned,
        "borrowed_private_names": list(BORROWED_PRIVATE_NAMES),
        "immunity_argument": {
            "proof": IMMUNITY_PROOF,
            "similarity_parameters": list(SIMILARITY_PARAMETERS),
            "pose_parameters": list(POSE_PARAMETERS),
            "circularity_dimension": len(POSE_PARAMETERS),
            "fitted_parameter_count": len(refcamera.PARAMETER_ORDER),
            "per_view": immunity,
        },
        "orbital_anchors": list(ORBITAL_ANCHORS),
        "quantities": {name: {k: v for k, v in spec.items()
                              if k != "plane"}
                       for name, spec in sorted(QUANTITIES.items())},
        "views": views_out,
        "cross_view": cross_view_quantities(views_out),
        "certified": certified,
        "leave_out_evidence": leave_out,
        "blind_camera_measurements": blind,
        "gate_target_coverage": gate_target_coverage(data),
        "thresholds": EXPERIMENTAL_PARAMETERS,
        "inherited": {
            "min_correspondence_weight": correspondence_floor(),
            "absorbing_boundary_deg": ABSORBING_BOUNDARY_DEG,
            "robust_boundary_deg": ROBUST_BOUNDARY_DEG,
            "note": "read from the frozen modules at use time and "
                    "NOT modified. No threshold was lowered to obtain "
                    "any measurement in this report.",
        },
        "algorithm": algorithm("rc1g_orbital_residual", "1.0.0", {
            "nuisance_half_width_deg": half,
            "nuisance_step_deg": step,
            "bisection_steps": BISECTION_STEPS,
            "similarity_probes": [label for label, _, _
                                  in SIMILARITY_PROBES],
        }),
        "lane": {
            "task_id": "rc1g-orbital-residual",
            "wave": "AF-RC1G WAVE F, LANE C",
            "canonical_write": False,
            "produced": _produced(),
            "assumptions": [
                "the four committed pose cameras in "
                "factory/rc1g/data/pose_cameras.json are taken AS "
                "FROZEN. They are re-verified against their own "
                "digests on load and are not refitted, except inside "
                "the leave-out experiments, which produce throwaway "
                "cameras that are never written anywhere.",
                "the reference side is the committed annotation set "
                "read through refcamera.reference_evidence, in the "
                "same square-normalised fit frame the camera was "
                "fitted in. Nothing is re-read from the sheet's "
                "pixels and views.RECON is not cited as a "
                "measurement.",
                "the projection is orthographic, as all four frozen "
                "cameras are. The immunity argument is stated for "
                "that model and is not claimed for a perspective one; "
                "under perspective, scale and centre would still be "
                "similarities but the argument would need restating.",
                "a breakdown scan is resolved at 1 degree and refined "
                "by bisection. An UNREACHABLE verdict is 'no crossing "
                "was found on a 1-degree-resolved scan of the stated "
                "box', which is a measurement rather than a proof of "
                "non-existence, and the box is carried on every "
                "record so it cannot be read without its scope.",
                "annotation error on the reference side is NOT "
                "modelled. This lane has no error model for it and "
                "invents none, so no verdict here is a tolerance.",
            ],
            "deliberately_not_done": [
                "NO GEOMETRY MOVED. No vertex, no region JSON, no "
                "builder knob, and no canonical write of any kind.",
                "NO THRESHOLD LOWERED. MIN_CORRESPONDENCE_WEIGHT "
                "stays at 6.0 and the eyes group stays NOT_ABLATABLE "
                "in all four views. The refusal is reported as the "
                "measurement it is.",
                "NO NEW LANDMARK INVENTED. Every quantity is a "
                "mechanical rule over landmarks refcamera already "
                "pairs; _check_quantities refuses anything else at "
                "import. The eye and brow landmarks were never "
                "missing and none was added.",
                "NO CORRECTION WIRED. CORRECTION_BOUNDS lives in "
                "factory/rc1/corrections.py, which is Lane B's file "
                "and forbidden here. This lane produces the "
                "measurement a correction would need and stops.",
                "NO FROZEN MODULE EDITED. posecamera.py, refcamera.py, "
                "views.py and landmarks.py are byte-pinned and "
                "verified at import; this module is written beside "
                "them exactly as posecamera was written beside "
                "refcamera.",
                "NO GATE ARTEFACT RE-FROZEN. pixel_targets.json is "
                "read and never rewritten, and no target is promoted, "
                "demoted or re-keyed.",
                "NO VISUAL APPROVAL RECORDED. feline-head-2.0.0 is an "
                "unapproved WIP, LB-3 stays BLOCKED, and Gary is the "
                "visual gate.",
                "NO CROSS-VIEW MIDPOINT TAKEN and no view pooled. "
                "sheet_three_quarter is reported and is authoritative "
                "over nothing.",
                "NO RENDER PRODUCED. Making the orbital finding "
                "visible is Lane A's shape of work, not this one's.",
            ],
        },
        "what_this_does_not_claim": [
            "it does not claim a tolerance. A NON_CIRCULAR verdict "
            "says a camera-pose error of the stated size cannot "
            "explain the discrepancy; it says nothing about "
            "annotation error on the reference side, and this lane "
            "has no annotation error model and invents none.",
            "it does not claim the eyes are correctable. That needs a "
            "knob whose measured sensitivity moves the measured "
            "quantity, which is Lane B's file and not this one's.",
            "it does not claim the candidate is wrong in a direction "
            "anybody should act on without Gary's visual gate.",
            "it moves no geometry, writes no CORRECTION_BOUNDS entry, "
            "re-freezes no gate artefact and refits no committed "
            "camera.",
        ],
        "rights": {
            "subject": "Lord Beeruz",
            "mode": "OWNED_ORIGINAL",
            "exact_reproduction": False,
            "commercial_cleared": False,
            "protected_character_constraint": "ACTIVE",
            "note":
                "a residual is a measurement of disagreement, not a "
                "similarity score, and no similarity score may "
                "override an originality constraint. The "
                "EXCLUDED_FROM_DESIGN_TARGET graffiti image is not an "
                "input on any code path in this module.",
        },
    }


def cross_view_quantities(views_out: dict) -> dict:
    """Each quantity across the views that could measure it.

    REPORTED, never resolved. The reference side and the candidate
    side get their own row, because a candidate value that agrees
    across two independently fitted cameras is evidence the quantity
    really is camera-immune, while a reference value that disagrees
    across two views is evidence about the annotations.
    """
    out: dict = {}
    for name in sorted(QUANTITIES):
        reference, candidate, verdicts = {}, {}, {}
        for view, record in sorted(views_out.items()):
            entry = record["quantities"][name]
            verdicts[view] = entry["verdict"]
            if "reference" not in entry:
                continue
            reference[view] = entry["reference"]
            candidate[view] = entry["candidate_at_frozen_pose"]
        out[name] = {
            "verdicts": verdicts,
            "reference": _cross_view(reference),
            "candidate_through_frozen_cameras": _cross_view(candidate),
        }
    return out


#: The champion assembly. This lane must reproduce it EXACTLY at
#: finish, and it proves that rather than asserting it.
GEOMETRY_HASH = \
    "0023f660397dcf29b2cdb52a0cef26b00c43d91bc6eb4cc0ce64a645fe2f42a0"

#: Both canonical region sets. FORBIDDEN to this lane and required to
#: be byte-identical at finish. `data/feline/` is what
#: `factory.rc1.corrections` reads; `data/feline_head/` is the
#: separate builder-knob split it does not.
CANONICAL_REGION_SETS = (
    "blender_scripts/builder/v2/data/feline",
    "blender_scripts/builder/v2/data/feline_head",
)


def geometry_unchanged() -> dict:
    """Rebuild the assembly and check it still hashes to the champion.

    The hashing recipe is `tools/af/qa_rc1g.py::audit_parameters`',
    reused verbatim so this lane and the QA lane cannot disagree about
    what the geometry hash IS.
    """
    import hashlib

    refcamera.candidate_mesh()          # puts blender_scripts on the path
    from builder.v2 import beeruz_assembly, feline_head2

    avatar = beeruz_assembly.build_beeruz_avatar(head_module=feline_head2)
    payload = json.dumps(
        {"verts": [[round(c, 9) for c in v] for v in avatar["verts"]],
         "faces": [list(f) for f in avatar["faces"]]},
        sort_keys=True, separators=(",", ":"))
    built = hashlib.sha256(payload.encode()).hexdigest()
    regions = {}
    for relative in CANONICAL_REGION_SETS:
        root = REPO_ROOT / relative
        regions[relative] = {
            path.relative_to(root).as_posix():
                hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()
        } if root.exists() else "ABSENT"
    return {
        "expected": GEOMETRY_HASH,
        "built": built,
        "unchanged": built == GEOMETRY_HASH,
        "method": "tools/af/qa_rc1g.py::audit_parameters' recipe, "
                  "reused verbatim",
        "canonical_region_sets": regions,
        "note": "this lane MEASURES. It moves no vertex and writes "
                "into no region set; both are listed with their file "
                "digests so a reader can diff them rather than take "
                "the sentence on trust.",
    }


#: What this lane wrote, with the digest of each file, so the record
#: names its own artefacts rather than leaving a reader to guess.
PRODUCED_FILES = (
    "factory/rc1g/orbitalresidual.py",
    "tests/unit/rc1g/test_orbitalresidual.py",
)


def _produced() -> dict:
    from factory.rc1.contracts import file_digest
    out = {}
    for relative in PRODUCED_FILES:
        path = REPO_ROOT / relative
        out[relative] = (file_digest(path) if path.exists()
                         else "ABSENT")
    out["builds/_agents/rc1g-orbital-residual/result.json"] = (
        "this file; its own digest is the `digest` key of the "
        "write_report return value and cannot be embedded in itself")
    scratch = OUTPUT_NAMESPACE / "scratch"
    if scratch.exists():
        out["builds/_agents/rc1g-orbital-residual/scratch/"] = (
            "exploratory scripts used to design the module, kept "
            "rather than deleted. NOT a deliverable: every conclusion "
            "they reached is reproduced by this module and by "
            "tests/unit/rc1g/test_orbitalresidual.py, and builds/ is "
            "gitignored so none of it is committed. Files: %s"
            % ", ".join(sorted(path.name for path in scratch.iterdir())))
    return out


def _certified(views_out: dict) -> dict:
    """The quantities that survived, per view. Nothing is pooled."""
    out: dict = {}
    for view, record in sorted(views_out.items()):
        rows = {}
        for name, entry in sorted(record["quantities"].items()):
            if entry["verdict"] not in (
                    Verdict.NON_CIRCULAR.value,
                    Verdict.NON_CIRCULAR_UNREACHABLE.value):
                continue
            rows[name] = {
                "verdict": entry["verdict"],
                "reference": entry["reference"],
                "candidate": entry["candidate_at_frozen_pose"],
                "ratio_candidate_over_reference":
                    entry["ratio_candidate_over_reference"],
                "excursion_deg": entry["excursion_deg"],
                "region": entry["region"],
            }
        out[view] = {
            "restricted_diagnostic": record["restricted_diagnostic"],
            "authority": record["authority_for_orbital_regions"],
            "count": len(rows),
            "quantities": rows,
        }
    return out


def _answer(certified: dict, leave_out: dict, blind: dict) -> dict:
    """The lane's verdict, stated in one place and derived from data."""
    unrestricted = [view for view, entry in certified.items()
                    if not entry["restricted_diagnostic"]]
    total = sum(certified[view]["count"] for view in unrestricted)
    eyes_refused = all(
        leave_out[view]["groups"]["eyes"]["verdict"]
        == "REFUSED_BELOW_FLOOR" for view in leave_out)
    brow_blind = sorted(view for view in blind
                        if blind[view]["brow"]["available"])
    return {
        "circularity_broken": total > 0,
        "certified_quantity_view_pairs_in_unrestricted_views": total,
        "eyes_group_not_ablatable_in_every_view": eyes_refused,
        "brow_group_ablatable_in": brow_blind,
        "summary":
            "the circularity is broken, and it is broken in two "
            "independent ways. (1) ALGEBRAICALLY: four of the six "
            "fitted camera parameters act on the image as an exact 2-D "
            "similarity, so a ratio of Euclidean image spans cannot be "
            "moved by them at all, and the confound is reduced from "
            "six dimensions to two -- which a scan can then quantify. "
            "(2) BY REFIT, for the brow only: the brow group CAN be "
            "dropped without touching the frozen correspondence floor, "
            "so a brow-blind camera exists and the brow residual "
            "measured through it is out of sample by construction. "
            "The eyes group cannot be dropped -- that is confirmed "
            "again here and the floor is not lowered -- so the eyes "
            "rest on (1) plus a leave-one-out bound on the "
            "self-fitting component.",
        "confidence": Confidence.MEASURED.value,
    }


# =====================================================================
# 9. Emitting the report — into this lane's namespace and nowhere else
# =====================================================================


def guard_write(path: Path) -> Path:
    """Refuse any path outside this lane's own output namespace."""
    path = Path(path).resolve()
    root = OUTPUT_NAMESPACE.resolve()
    if path != root and root not in path.parents:
        raise OrbitalResidualError(
            f"{path} is outside this lane's output namespace {root}. "
            f"This lane measures; it writes nowhere else, and the "
            f"refusal is in code rather than in a promise.")
    return path


def write_report(path: Path | None = None, *, report: dict | None = None,
                 **kwargs) -> dict:
    """Compute (or accept) the report and write it, jailed to the namespace."""
    path = (OUTPUT_NAMESPACE / "result.json") if path is None else Path(path)
    path = guard_write(path)
    report = orbital_residual_report(**kwargs) if report is None else report
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=1, sort_keys=True,
                         ensure_ascii=False)
    path.write_text(payload + "\n", encoding="utf-8")
    return {"path": str(path), "bytes": len(payload) + 1,
            "digest": digest(report)}


_check_parameter_partition()
_check_orbital_anchors()
_check_quantities()


if __name__ == "__main__":                          # pragma: no cover
    print(json.dumps(write_report(), indent=1, sort_keys=True))


__all__ = [
    "ORBITALRESIDUAL_VERSION", "CANDIDATE", "OrbitalResidualError",
    "InsufficientEvidence", "BORROWED_PRIVATE_NAMES",
    "SIMILARITY_PARAMETERS", "POSE_PARAMETERS", "IMMUNITY_PROOF",
    "SIMILARITY_PROBES", "similarity_probe_cameras",
    "ORBITAL_REGIONS", "ORBITAL_ANCHORS",
    "Immunity", "Verdict", "QUANTITIES", "quantity_landmarks",
    "evaluate", "reference_points", "candidate_points",
    "NUISANCE_HALF_WIDTH_DEG", "NUISANCE_STEP_DEG", "PITCH_LIMIT_DEG",
    "ABSORBING_BOUNDARY_DEG", "ROBUST_BOUNDARY_DEG",
    "CONSENSUS_TOLERANCE_RELATIVE", "SMALL_SPAN_RATIO", "Consensus",
    "EXPERIMENTAL_PARAMETERS", "nuisance_box", "breakdown",
    "verdict_for", "roll_invariance_limit",
    "correspondence_floor", "leave_out_refit", "leave_one_out",
    "group_leave_out", "blind_camera_quantities",
    "gate_target_coverage", "view_report", "immunity_evidence",
    "cross_view_quantities", "orbital_residual_report",
    "GEOMETRY_HASH", "CANONICAL_REGION_SETS", "geometry_unchanged",
    "OUTPUT_NAMESPACE", "guard_write", "write_report",
]
