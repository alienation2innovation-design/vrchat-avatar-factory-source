"""AF-RC1G WAVE B2 — TARGETS READ OFF REFERENCE PIXELS.

AF-RC1 measured the head against `feline_anatomy.TARGETS`: bands a
human authored from the concept sheet by eye. That makes metric
improvement agreement-with-the-author, not convergence on the
reference. This module produces the other kind of target — values read
off the sheet's own pixels, carrying `Origin.REFERENCE_PIXEL` — and
puts them BESIDE the anatomy prior.

THE RULE THAT DEFINES THIS MODULE

    Do not overwrite the prior.

For every quantity a controller can ask "did this come from the sheet
or from a band somebody authored?" and get a straight answer. A value
that touched a prior is `ANATOMY_PRIOR`; a value converted through a
camera is `DERIVED`; only a dimensionless proportion read within one
view is `REFERENCE_PIXEL`. `contracts.weakest_origin` decides, not
this module's optimism.

WHAT THE POLICY IS, AND WHERE IT COMES FROM

`docs/rc1g/WAVE-B2-DESIGN.md` fixed the policy before anything was
measured, implementing the human visual gate recorded in
`docs/rc1g/WAVE-B-R1-GATE.md`. Three rules of it are load-bearing here
and are enforced in code, not merely documented:

  1. EVIDENCE AUTHORITY IS A PROPERTY OF (VIEW, REGION).
     `sheet_three_quarter` is `RESTRICTED_DIAGNOSTIC` for every region,
     unconditionally: it is reported in full, it never enters the gate
     set, it never breaks a tie, and it contributes ZERO weight to a
     consensus. A reduced weight would still be domination.
  2. THE VIEWS ARE NOT AVERAGED. Per-view records are primary and are
     always emitted. A consensus needs two or more non-restricted views
     agreeing within a declared tolerance and carries its contributors
     inline. A disagreement is a CONFLICT and is never midpointed — a
     midpoint is a number no view measured, stated with more confidence
     than any view earned.
  3. UNKNOWN REMAINS UNKNOWN. An occluded dependency yields UNKNOWN
     with the blocking landmark named. It is never backfilled from the
     anatomy prior, and no skull-width target is invented behind the
     ears.

THREE TRAPS THIS MODULE EXISTS TO NOT FALL INTO

  * A PIXEL LENGTH IS NOT A WORLD LENGTH. Every world-unit value goes
    through a named camera and comes back `DERIVED`. All four frozen
    cameras are `LOW_CONFIDENCE` and the gate did not promote them, so
    no millimetre here may drive a gate. Dimensionless within-view
    ratios need only a geometrically consistent camera, so they stay
    `REFERENCE_PIXEL` — prefer them everywhere.

  * AN X-SPAN IN A PROFILE IS A DEPTH, NOT A WIDTH. The frozen
    `refmetrics.RATIO_DEFINITIONS` are in-plane definitions and
    `ratio_values` will evaluate them against any view whose landmarks
    happen to exist. In `sheet_profile` that yields, for instance,
    `eye_height_over_eye_width_r = 0.75` — the eye's height over its
    DEPTH. `AXIS_SEMANTICS` refuses those rather than reporting them.

  * A 2-D LENGTH OF A 3-D APPENDAGE DIFFERS BY VIEW BY CONSTRUCTION.
    The ear leans outward and backward, so its projected length is not
    the same quantity in the front and in the profile. Ear lengths are
    `Plane.OBLIQUE_3D`: emitted per view, never pooled, never made into
    a cross-view conflict.

WHAT THE REFERENCE TURNED OUT TO BE ABLE TO SAY

Less than the frozen vocabulary assumes, and the reason is one
occluder. `skull_side.L/R` is OCCLUDED in all four views (ear bases
frontally, edge-on in profile), which kills the `_HEAD_W` denominator
that 12 of the 20 frozen `RATIO_DEFINITIONS` are built on. `occiput.C`
is OCCLUDED in all four views (the near ear covers the entire rear
cranium), which kills all three `DEPTH_RATIOS` — including
`skull_depth_over_head_height`, the one the `rear_front_ratio` question
rests on. So this module adds a SUPPLEMENTARY family with denominators
that survive; every entry names the frozen definition it stands in for
and the landmark that blocked it, so the two cannot drift apart into
two vocabularies for one quantity.

WHAT THIS MODULE DOES NOT DO

It measures. It corrects nothing, promotes nothing, re-fits no camera,
and records no visual approval. `feline-head-2.0.0` remains an
unapproved work in progress and Gary is the visual gate.
"""

from __future__ import annotations

import json
import math
from enum import Enum
from pathlib import Path

import numpy as np

from factory.rc1.contracts import (
    Basis,
    BasisError,
    Confidence,
    Region,
    REGION_ORDER,
    ViewRole,
    algorithm,
    canonical_json,
    digest,
    measurement,
)
from factory.rc1g import landmarks as rc1g_landmarks
from factory.rc1g import posecamera, refmetrics, silhouettes
from factory.rc1g import views as rc1g_views
from factory.rc1g.contracts import (
    CameraStatus,
    Origin,
    RC1GError,
    ViewId,
    VIEW_ORDER,
    weakest_origin,
)

PIXEL_TARGETS_VERSION = "rc1g-pixel-targets-0.1.0"

DATA_PATH = (Path(__file__).resolve().parent / "data"
             / "pixel_targets.json")


class PixelTargetError(RC1GError):
    """A pixel target could not be built meaningfully."""


# ---------------------------------------------------------------------
# 1 — Evidence authority (WAVE-B2-DESIGN.md section 2)
# ---------------------------------------------------------------------


class Authority(str, Enum):
    """Permission to speak. NOT a statement about numeric quality.

    A `RESTRICTED_DIAGNOSTIC` measurement may be numerically tight and
    it changes nothing; a `PRIMARY` view with an occluded landmark
    supplies nothing at all. Authority is orthogonal to `Confidence`
    for the same reason `Visibility` is.
    """

    #: may be the sole source of a target and may enter the gate set
    PRIMARY = "PRIMARY"
    #: may corroborate, but may not solely source a gate target
    SUPPORTING = "SUPPORTING"
    #: reported, never authoritative: no gate, no tie-break, no weight
    RESTRICTED_DIAGNOSTIC = "RESTRICTED_DIAGNOSTIC"


#: The fixed grant, transcribed from WAVE-B2-DESIGN.md section 2.1,
#: which transcribes Gary's visual gate. Regions not listed for a view
#: are SUPPORTING there. `sheet_three_quarter` appears in no grant and
#: is pinned to RESTRICTED_DIAGNOSTIC below, unconditionally.
AUTHORITY_GRANT: dict = {
    #: "eye placement and spacing, brow/orbit relationships, nose
    #: position, cheek relationships, muzzle width, jaw taper, chin
    #: location, ear base separation, ear width and ear angle, cranium
    #: width as seen frontally, neck/head transition width"
    ViewId.SHEET_FRONT: frozenset({
        Region.CRANIUM, Region.BROW, Region.EYES, Region.NOSE,
        Region.MUZZLE, Region.WHISKER_PADS, Region.JAW, Region.CHIN,
        Region.EARS, Region.NECK,
    }),
    #: "eyes, orbit, nose/muzzle, mouth, cheek and chin relationships
    #: where measured. SUPPORTING elsewhere."
    ViewId.SHEET_CLOSEUP: frozenset({
        Region.BROW, Region.EYES, Region.NOSE, Region.MUZZLE,
        Region.MOUTH, Region.WHISKER_PADS, Region.CHIN,
    }),
    #: "muzzle projection and height, chin projection, cranium height
    #: and rear extent, ear apex/base positions in the sagittal plane,
    #: ear height, neck/head transition depth, rear_front_ratio"
    ViewId.SHEET_PROFILE: frozenset({
        Region.CRANIUM, Region.MUZZLE, Region.CHIN, Region.EARS,
        Region.NECK,
    }),
    ViewId.SHEET_THREE_QUARTER: frozenset(),
}

#: The one view whose authority is fixed by the human gate rather than
#: by what it can see. Stated as its own constant so the restriction
#: cannot be lost inside a table edit.
RESTRICTED_VIEWS = frozenset({ViewId.SHEET_THREE_QUARTER})

RESTRICTION_REASON = (
    "Gary's visual gate (docs/rc1g/WAVE-B-R1-GATE.md) accepted the "
    "three-quarter camera as an instrument under RESTRICTED authority: "
    "its yaw is +80.000 deg AT_BOUND against a free anchor optimum of "
    "-24.35 deg, i.e. the prior is holding it, not the evidence. It is "
    "reported in full and is never authoritative.")


def authority_of(view, region) -> Authority:
    """The authority class of one (view, region) pair.

    Region-level, which is the granularity the design contract
    mandates. Where the grant distinguishes finer than a region — the
    front owns ear WIDTH and ANGLE while the profile owns ear HEIGHT —
    both views come back PRIMARY here and the distinction is carried on
    the individual target as `grant_note`. It informs a reader; it is
    never used to silently resolve a disagreement.
    """
    view = ViewId(view)
    region = Region(region)
    if view in RESTRICTED_VIEWS:
        return Authority.RESTRICTED_DIAGNOSTIC
    if region in AUTHORITY_GRANT[view]:
        return Authority.PRIMARY
    return Authority.SUPPORTING


#: Where the grant is finer than a region. (view, quantity) -> note.
GRANT_NOTES: dict = {
    (ViewId.SHEET_PROFILE, "ear_h_over_w"):
        "the gate grants sheet_profile ear APEX/BASE and ear HEIGHT; "
        "ear WIDTH is granted to sheet_front",
    (ViewId.SHEET_FRONT, "ear_height_over_skull"):
        "the gate grants ear HEIGHT to sheet_profile; sheet_front is "
        "granted ear width, angle and base separation",
    (ViewId.SHEET_CLOSEUP, "ear_height_over_skull"):
        "the gate grants ear HEIGHT to sheet_profile; sheet_closeup is "
        "SUPPORTING for ears",
}


# ---------------------------------------------------------------------
# 2 — Planes: what a view can and cannot see
# ---------------------------------------------------------------------


class Plane(str, Enum):
    """Which anatomical plane a quantity lives in.

    This is what makes cross-view comparison legitimate or a category
    error. A lateral width read in a profile is a depth; a depth read
    in a front view does not exist; a projected appendage length is
    neither and is not the same number in two views.
    """

    #: lateral, in the coronal plane — needs a front-facing view
    FRONTAL = "FRONTAL"
    #: front-to-back — needs a view that shows depth
    SAGITTAL = "SAGITTAL"
    #: a vertical extent. Yaw does not foreshorten a vertical, so this
    #: is the one plane all four views can be asked for and the only
    #: one the profile — which has no surviving lateral span and no
    #: scale span of its own — can contribute to at all.
    VERTICAL = "VERTICAL"
    #: the projected length of an appendage that leans out of every
    #: principal plane. Per-view only: two views measure two different
    #: projections of one 3-D thing, so their disagreement is not
    #: evidence of an error.
    OBLIQUE_3D = "OBLIQUE_3D"


#: Which view ROLES can measure a plane at all. A view outside this set
#: is refused with AXIS_SEMANTICS rather than reported.
PLANE_ROLES: dict = {
    Plane.FRONTAL: frozenset({ViewRole.FRONT, ViewRole.THREE_QUARTER}),
    Plane.SAGITTAL: frozenset({ViewRole.PROFILE,
                               ViewRole.THREE_QUARTER}),
    Plane.VERTICAL: frozenset({ViewRole.FRONT,
                                       ViewRole.PROFILE,
                                       ViewRole.THREE_QUARTER}),
    Plane.OBLIQUE_3D: frozenset({ViewRole.FRONT, ViewRole.PROFILE,
                                 ViewRole.THREE_QUARTER}),
}

#: Planes that may be compared across views at all. OBLIQUE_3D is
#: excluded by construction, not by policy.
CROSS_VIEW_COMPARABLE = frozenset({Plane.FRONTAL, Plane.SAGITTAL,
                                   Plane.VERTICAL})

AXIS_SEMANTICS = "AXIS_SEMANTICS"


def plane_visible_in(plane: Plane, view: ViewId) -> bool:
    return rc1g_views.view_role(ViewId(view)) in PLANE_ROLES[Plane(plane)]


# ---------------------------------------------------------------------
# 3 — Geometry, in isotropic image units
# ---------------------------------------------------------------------
#
# Two normalisations are in play and confusing them silently rescales
# everything:
#
#   refmetrics.to_isotropic  x = u * W/H, y = v      -> CROP HEIGHTS
#   refcamera.view_frame     x = u,       y = v * H/W -> CROP WIDTHS
#
# Measurement happens in the refmetrics frame, because that is the one
# the frozen ratio vocabulary is written in. Conversion to world units
# happens in the camera's own frame, because that is the frame
# `subject_scale` was fitted in. `_to_square` is the single bridge.


def _point(records: dict, view: ViewId, landmark_id: str):
    record = records.get(landmark_id)
    if record is None or record.get("u") is None:
        return None
    return refmetrics.to_isotropic(view, record["u"], record["v"])


def _euclid(records, view, a, b):
    pa, pb = _point(records, view, a), _point(records, view, b)
    if pa is None or pb is None:
        return None
    return math.hypot(pa[0] - pb[0], pa[1] - pb[1])


def _to_square(view: ViewId, length_isotropic: float) -> float:
    """A length in crop-HEIGHT units -> the camera frame's crop-WIDTH
    units. One multiplication, in one place, named."""
    return float(length_isotropic) / refmetrics.view_aspect(view)


def image_to_world_m(length_isotropic: float, camera: dict | None,
                     view: ViewId) -> float:
    """An isotropic image length -> metres, through a named camera.

    Refuses without a camera, exactly as
    `factory.rc1.targets.convert_image_to_world` refuses: a pixel
    length has no world meaning and inventing a scale would make an
    image-space number silently comparable to a world-space one.

    IT DOES NOT DELEGATE TO THAT FUNCTION, AND THAT IS DELIBERATE.
    `rc1.targets.convert_image_to_world` MULTIPLIES by `subject_scale`,
    documenting it as "world units per pixel". The cameras this lane
    is given define it the other way round:
    `rc1.camera.camera()` says `subject_scale` is "NORMALISED IMAGE
    UNITS PER WORLD METRE", and `rc1.camera.project` uses it as
    `u = centre_u + subject_scale * x_world`. Multiplying therefore
    inflates a length by `subject_scale**2` — for `sheet_front` a
    factor of 6.5, turning a 182 mm head into a 1186 mm one. So the
    conversion divides, and the discrepancy is reported to the Lead
    rather than propagated.
    """
    if not camera:
        raise BasisError(
            "converting an image length to world space requires a "
            "calibrated camera; AF-RC1G does not guess a scale")
    scale = camera.get("subject_scale")
    if scale is None or not math.isfinite(float(scale)) \
            or float(scale) <= 0.0:
        raise BasisError(
            "camera carries no usable subject_scale; a length cannot "
            "be converted through it")
    return _to_square(view, length_isotropic) / float(scale)


# ---------------------------------------------------------------------
# 4 — The quantities
# ---------------------------------------------------------------------
#
# `refmetrics.RATIO_DEFINITIONS` and `DEPTH_RATIOS` are the frozen
# vocabulary and are evaluated verbatim. The SUPPLEMENTARY table below
# exists only because two occluders killed most of that vocabulary
# against this reference; every entry names the frozen definition it
# stands in for and the landmark that blocked it.

#: The two denominators that survive. Both are Euclidean, so neither
#: is disturbed by the fitted camera roll (-7.87 deg in the profile).
_HEAD_HEIGHT = ("crown.C", "chin_bottom.C")
_LOWER_FACE_HEIGHT = ("nose_root.C", "chin_bottom.C")

#: `_HEAD_HEIGHT` is the anatomy contract's own head_height: crown down
#: to the base of the mandible. `chin_bottom.C` is "lowest point of the
#: chin", which is that base — the substitution is recorded here rather
#: than assumed, because it is what makes `ear_height_over_skull`
#: definitionally comparable to the prior at all.
HEAD_HEIGHT_NOTE = (
    "crown.C to chin_bottom.C. feline_anatomy measures head_height "
    "from the crown down to the jaw_base LEVEL; chin_bottom.C is the "
    "lowest point of the mandible, which is that level read as a "
    "point. The substitution is the assumption that makes this "
    "comparable to the prior.")

LOWER_FACE_HEIGHT_NOTE = (
    "nose_root.C to chin_bottom.C. The only span positioned in ALL "
    "FOUR views, and midline, so yaw does not foreshorten it. It is "
    "the denominator that lets sheet_profile — PRIMARY for depth and "
    "otherwise scale-less, since crown.C is occluded there — produce "
    "any dimensionless target at all.")

#: name -> definition.
#:   numerator      (a, b) Euclidean span, or ("SIGNED_X", a, b)
#:   denominator    one of the two survivors, or an explicit span
#:   region, plane, basis
#:   replaces       the frozen definition this stands in for
#:   blocked_by     the landmark that made the frozen one impossible
SUPPLEMENTARY: dict = {}


def _supp(name, *, numerator, denominator, region, plane,
          replaces=None, blocked_by=None, what="", basis=Basis.RATIO):
    SUPPLEMENTARY[name] = {
        "numerator": numerator, "denominator": denominator,
        "region": region, "plane": plane, "basis": basis,
        "replaces": replaces, "blocked_by": blocked_by, "what": what,
    }


_DEAD_HEAD_W = "skull_side.L / skull_side.R"
_DEAD_OCCIPUT = "occiput.C"

# --- lateral: the _HEAD_W denominator is dead, so normalise by height.
# This mixes axes (an x extent over a y extent), which is exact only
# under zero pitch; the fitted pitches are -6.16 deg (front) and -9.28
# deg (closeup), i.e. 0.6% and 1.3% of foreshortening. The mix is
# recorded on every record as `axis_mix`.
for _name, _num, _replaces, _region, _what in [
        ("brow_width_over_head_height", ("brow_peak.L", "brow_peak.R"),
         "brow_width_over_head_width", Region.BROW, "brow ridge span"),
        ("eye_width_over_head_height_l",
         ("canthus_inner.L", "canthus_outer.L"),
         "eye_width_over_head_width_l", Region.EYES,
         "aperture width, character's left"),
        ("eye_width_over_head_height_r",
         ("canthus_inner.R", "canthus_outer.R"),
         "eye_width_over_head_width_r", Region.EYES,
         "aperture width, character's right"),
        ("eye_spacing_over_head_height",
         ("canthus_inner.L", "canthus_inner.R"),
         "eye_spacing_over_head_width", Region.EYES,
         "intercanthal span"),
        ("eye_centre_span_over_head_height",
         ("eye_centre.L", "eye_centre.R"), None, Region.EYES,
         "interocular span between aperture centroids"),
        ("nose_width_over_head_height", ("nose_side.L", "nose_side.R"),
         None, Region.NOSE, "nose pad width"),
        ("muzzle_width_over_head_height",
         ("muzzle_side.L", "muzzle_side.R"),
         "muzzle_width_over_head_width", Region.MUZZLE,
         "muzzle mass across the face"),
        ("mouth_width_over_head_height",
         ("mouth_corner.L", "mouth_corner.R"), None, Region.MOUTH,
         "mouth span"),
        ("whisker_pad_span_over_head_height",
         ("whisker_pad_centre.L", "whisker_pad_centre.R"),
         "whisker_pad_span_over_head_width", Region.WHISKER_PADS,
         "how far apart the pads sit"),
        ("jaw_width_over_head_height", ("jaw_side.L", "jaw_side.R"),
         "jaw_width_over_head_width", Region.JAW,
         "the jaw's own lateral extreme. NOT a face width and NOT a "
         "taper: jaw_side is the widest point of the jaw region, so "
         "dividing it by itself would make cheek_to_jaw_ratio exactly "
         "1.000 by construction"),
        ("ear_span_over_head_height", ("ear_side.L", "ear_side.R"),
         "ear_span_over_head_width", Region.EARS,
         "how far outboard the ears sit"),
        ("ear_root_span_over_head_height",
         ("ear_root_front.L", "ear_root_front.R"),
         "ear_root_span_over_head_width", Region.EARS,
         "where the ears are planted"),
        ("neck_width_over_head_height",
         ("neck_junction.L", "neck_junction.R"),
         "neck_width_over_head_width", Region.NECK,
         "neck against the head"),
]:
    _supp(_name, numerator=_num, denominator=_HEAD_HEIGHT,
          region=_region, plane=Plane.FRONTAL, replaces=_replaces,
          blocked_by=(_DEAD_HEAD_W if _replaces else None), what=_what)

# --- midline verticals: reach sheet_profile, which has no crown.
for _name, _num, _replaces, _region, _what in [
        ("head_height_over_lower_face_height", _HEAD_HEIGHT, None,
         Region.CRANIUM,
         "the bridge between the two denominators, so a reader can "
         "convert one family of ratios into the other"),
        ("cranial_height_over_lower_face_height",
         ("crown.C", "nose_root.C"), "cranial_height_over_head_height",
         Region.CRANIUM, "braincase above the face"),
        ("nose_height_over_lower_face_height",
         ("nose_root.C", "nose_tip.C"), "nose_height_over_head_height",
         Region.NOSE, "bridge length"),
        ("muzzle_height_over_lower_face_height",
         ("muzzle_upper.C", "muzzle_lower.C"),
         "muzzle_height_over_head_height", Region.MUZZLE,
         "muzzle depth down the face"),
        ("chin_height_over_lower_face_height",
         ("mouth_lower.C", "chin_bottom.C"),
         "chin_height_over_head_height", Region.CHIN,
         "chin drop below the lower lip"),
        ("mouth_height_over_lower_face_height",
         ("mouth_upper.C", "mouth_lower.C"), None, Region.MOUTH,
         "lip separation"),
        ("brow_to_eye_over_lower_face_height_l",
         ("brow_peak.L", "canthus_outer.L"), None, Region.BROW,
         "brow ridge above the outer canthus, character's left"),
        ("brow_to_eye_over_lower_face_height_r",
         ("brow_peak.R", "canthus_outer.R"), None, Region.BROW,
         "brow ridge above the outer canthus, character's right"),
]:
    _supp(_name, numerator=_num, denominator=_LOWER_FACE_HEIGHT,
          region=_region, plane=Plane.VERTICAL,
          replaces=_replaces,
          blocked_by=("crown.C is OCCLUDED in sheet_profile"
                      if _replaces else None), what=_what)

# --- sagittal: SIGNED, because "the chin recedes" is the finding and
# an absolute value would erase it. The sign convention is the view's
# own `facing_sign`, so positive always means FORWARD on the character.
_supp("muzzle_projection_over_lower_face_height",
      numerator=("SIGNED_X", "nose_tip.C", "forehead_centre.C"),
      denominator=_LOWER_FACE_HEIGHT, region=Region.MUZZLE,
      plane=Plane.SAGITTAL,
      replaces="muzzle_projection_over_skull_depth",
      blocked_by=_DEAD_OCCIPUT,
      what="how far the nose tip carries forward of the forehead "
           "plane, as a fraction of the lower face height")
_supp("chin_projection_over_lower_face_height",
      numerator=("SIGNED_X", "chin_front.C", "nose_tip.C"),
      denominator=_LOWER_FACE_HEIGHT, region=Region.CHIN,
      plane=Plane.SAGITTAL,
      replaces="chin_projection_over_skull_depth",
      blocked_by=_DEAD_OCCIPUT,
      what="the chin's forward reach relative to the nose tip. "
           "NEGATIVE means the chin sits BEHIND the nose tip. The "
           "anatomy prior's chin_projection_mm is measured against the "
           "JAW ANGLE, which is occluded in all four views, so this is "
           "a related quantity and not the same one")

# --- ears: projected lengths of a leaning appendage. Per-view only.
# `ear_tip -> ear_root_front` is the frozen vocabulary's own ear-height
# span (`ear_height_over_head_height_*`); reusing it is what keeps the
# two families talking about one ear.
for _side in ("l", "r"):
    _S = _side.upper()
    _supp("ear_height_over_lower_face_height_%s" % _side,
          numerator=("ear_tip.%s" % _S, "ear_root_front.%s" % _S),
          denominator=_LOWER_FACE_HEIGHT, region=Region.EARS,
          plane=Plane.OBLIQUE_3D,
          replaces="ear_height_over_head_height_%s" % _side,
          blocked_by="crown.C is OCCLUDED in sheet_profile",
          what="ear length, reaching the profile view")

#: Quantities whose NAME is the anatomy prior's own, measured here in
#: image space against the prior's own definition. Reusing the name is
#: only legitimate because the definition matches; where it cannot
#: match, a new name is used and `PRIOR_LINKS` records the relation.
_supp("ear_h_over_w",
      numerator=("ear_tip.L", "ear_root_front.L"),
      denominator=("ear_root_front.L", "ear_root_rear.L"),
      region=Region.EARS, plane=Plane.OBLIQUE_3D,
      what="ear length over ear base breadth, character's left")
SUPPLEMENTARY["ear_h_over_w"]["side"] = "L"
SUPPLEMENTARY["ear_h_over_w_r"] = dict(
    SUPPLEMENTARY["ear_h_over_w"],
    numerator=("ear_tip.R", "ear_root_front.R"),
    denominator=("ear_root_front.R", "ear_root_rear.R"), side="R",
    what="ear length over ear base breadth, character's right")
_supp("ear_height_over_skull",
      numerator=("ear_tip.L", "ear_root_front.L"),
      denominator=_HEAD_HEIGHT, region=Region.EARS,
      plane=Plane.OBLIQUE_3D,
      what="ear length over head height, character's left")
SUPPLEMENTARY["ear_height_over_skull"]["side"] = "L"
SUPPLEMENTARY["ear_height_over_skull_r"] = dict(
    SUPPLEMENTARY["ear_height_over_skull"],
    numerator=("ear_tip.R", "ear_root_front.R"), side="R",
    what="ear length over head height, character's right")

#: Angles. `eye_slant_deg` is the prior's own name and definition
#: (outer canthus above inner). It is a FRONTAL quantity, so the axis
#: guard refuses it in the profile, where the canthus separation is a
#: depth. It is measured in IMAGE axes and is NOT corrected for the
#: fitted camera roll — correcting would route it through a
#: LOW_CONFIDENCE camera and cost it Origin.REFERENCE_PIXEL — so the
#: roll is carried on the record instead.
ANGLES: dict = {
    "eye_slant_deg": {
        "inner": "canthus_inner.L", "outer": "canthus_outer.L",
        "side": "L", "region": Region.EYES, "plane": Plane.FRONTAL,
    },
    "eye_slant_deg_r": {
        "inner": "canthus_inner.R", "outer": "canthus_outer.R",
        "side": "R", "region": Region.EYES, "plane": Plane.FRONTAL,
    },
}

#: World-unit quantities. Every one is `Origin.DERIVED` and never
#: gate-eligible: all four cameras are LOW_CONFIDENCE and the visual
#: gate did not promote them. They exist so a reader can see roughly
#: what the sheet implies in millimetres, beside the prior's band.
WORLD_QUANTITIES: dict = {
    "head_height_mm": {"span": _HEAD_HEIGHT, "region": Region.CRANIUM,
                       "plane": Plane.VERTICAL, "side": "C"},
    "eye_aperture_width_mm": {
        "span": ("canthus_inner.L", "canthus_outer.L"),
        "region": Region.EYES, "plane": Plane.FRONTAL, "side": "L"},
    "eye_aperture_height_mm": {
        "span": ("eye_apex_upper.L", "eye_apex_lower.L"),
        "region": Region.EYES, "plane": Plane.FRONTAL, "side": "L"},
    "ear_height_mm": {"span": ("ear_tip.L", "ear_root_front.L"),
                      "region": Region.EARS,
                      "plane": Plane.OBLIQUE_3D, "side": "L"},
    "ear_base_width_mm": {
        "span": ("ear_root_front.L", "ear_root_rear.L"),
        "region": Region.EARS, "plane": Plane.OBLIQUE_3D, "side": "L"},
}

#: Prior name -> how a pixel target relates to it.
#:   COMPARABLE              same definition, may be compared directly
#:   RELATED_NOT_COMPARABLE  near neighbour, must NEVER be differenced
PRIOR_LINKS: dict = {
    "ear_h_over_w": ("ear_h_over_w", "COMPARABLE"),
    "ear_h_over_w_r": ("ear_h_over_w", "COMPARABLE"),
    "ear_height_over_skull": ("ear_height_over_skull", "COMPARABLE"),
    "ear_height_over_skull_r": ("ear_height_over_skull", "COMPARABLE"),
    "eye_slant_deg": ("eye_slant_deg", "COMPARABLE"),
    "eye_slant_deg_r": ("eye_slant_deg", "COMPARABLE"),
    "head_height_mm": ("head_height_mm", "COMPARABLE"),
    "eye_aperture_width_mm": ("eye_aperture_width_mm", "COMPARABLE"),
    "eye_aperture_height_mm": ("eye_aperture_height_mm", "COMPARABLE"),
    "ear_height_mm": ("ear_height_mm", "COMPARABLE"),
    "ear_base_width_mm": ("ear_base_width_mm", "COMPARABLE"),
    "chin_projection_over_lower_face_height":
        ("chin_projection_mm", "RELATED_NOT_COMPARABLE"),
    "muzzle_width_over_head_height":
        ("muzzle_width_mm", "RELATED_NOT_COMPARABLE"),
    "jaw_width_over_head_height":
        ("jaw_width_mm", "RELATED_NOT_COMPARABLE"),
    "envelope_width_incl_ears_over_head_height":
        ("face_width_mm", "RELATED_NOT_COMPARABLE"),
}

#: Prior quantities the reference cannot supply at all, with the
#: occluder that stops it. Emitted as UNKNOWN targets rather than
#: omitted: a quantity that silently vanishes vanishes from every
#: error map, and the absence IS the finding.
UNSUPPLIABLE: dict = {
    "face_width_mm": (
        Region.JAW,
        "the cheekbone lateral extreme has no landmark: skull_side.L/R "
        "is OCCLUDED in all four views (ear bases frontally, edge-on "
        "in profile) and jaw_side is the JAW's extreme, not the "
        "midface's. feline_anatomy measures face_width in a slab at "
        "the midface LEVEL, and no view locates that level laterally."),
    "jaw_width_mm": (
        Region.JAW,
        "the prior is a width at the jaw_angle LEVEL over the face "
        "width. jaw_angle.L/R is OCCLUDED in all four views ('not "
        "separable from the cheek mass') and face_width is unavailable "
        "above."),
    "cheek_to_jaw_ratio": (
        Region.JAW,
        "needs a cheekbone width AND a gonial width; neither exists in "
        "the reference. Substituting jaw_side for both — the only "
        "lateral jaw landmark there is — would return exactly 1.000 by "
        "construction, which is the tautology factory/rc1/targets.py "
        "already documents. Reported UNKNOWN rather than tautologous."),
    "muzzle_width_mm": (
        Region.MUZZLE,
        "the prior is a RATIO of the muzzle width to the FACE width, "
        "and the face width is unavailable. The muzzle width itself IS "
        "measured, as muzzle_width_over_head_height."),
    "chin_projection_mm": (
        Region.CHIN,
        "the prior measures the chin against the JAW's forward "
        "extreme. jaw_angle.L/R and jaw_side.L/R are both OCCLUDED in "
        "sheet_profile, the only view that shows depth at all, so "
        "there is no jaw datum to project against. "
        "chin_projection_over_lower_face_height is measured instead "
        "and is RELATED_NOT_COMPARABLE."),
    "rear_front_ratio": (
        Region.CRANIUM,
        "see REAR_FRONT_VERDICT: occiput.C is OCCLUDED in all four "
        "views and the neck interface the ratio is taken about is not "
        "locatable in sheet_profile either."),
}

#: The mandated non-target: skull width, and why it stays absent.
SKULL_WIDTH_REFUSAL = {
    "quantity": "skull_width_over_head_height",
    "region": Region.CRANIUM,
    "blocking_landmarks": ["skull_side.L", "skull_side.R"],
    "per_view_reason": {
        "sheet_front": "the ear base covers the lateral cranium",
        "sheet_closeup": "the ear base covers the lateral cranium",
        "sheet_three_quarter": "the ear base covers the lateral "
                               "cranium; and the view shows one side",
        "sheet_profile": "a profile shows no lateral extent",
    },
    "must_not_be_reconstructed_from": [
        "ear base separation (ear_root_span_over_head_height)",
        "a front silhouette span at cranium height",
        "mirror symmetry about the midline",
        "the anatomy prior dressed as a pixel value",
    ],
    "what_is_measurable_instead":
        "envelope_width_incl_ears_over_head_height, which is the OUTER "
        "envelope INCLUDING the ears and is not a cranium width. The "
        "name says so and no consumer may read one as the other.",
}

#: The mask-derived envelope of section 3.2. It is not a landmark
#: ratio, so it is built separately.
ENVELOPE_QUANTITY = "envelope_width_incl_ears_over_head_height"


# ---------------------------------------------------------------------
# 5 — Thresholds
# ---------------------------------------------------------------------

#: How far two non-restricted views may disagree and still be called a
#: consensus. Derived from the evidence's own precision, NOT tuned to
#: the values: the landmark lane placed interior points "by eye on a
#: magnified crop with a 10-pixel grid", which is about +/- 2 sheet
#: pixels on a head roughly 80 crop pixels tall, so about 2.5% per
#: point, about 3.5% per span and about 5% for a ratio of two spans;
#: the inter-view camera foreshortening at the fitted yaws adds up to
#: about 1.5%. Doubling that floor gives 10%.
EXPERIMENTAL_PARAMETERS: dict = {
    "consensus_tolerance_relative": {
        "value": 0.10,
        "state": "EXPERIMENTAL",
        "provenance": "derived from the landmark lane's stated "
                      "placement method and the fitted inter-view "
                      "foreshortening, before the per-quantity spreads "
                      "were read",
        "evidence_needed": "the spread of the same ratio re-annotated "
                           "independently on the same view by the same "
                           "method, which bounds what counts as "
                           "agreement rather than assuming it",
    },
}

CONSENSUS_TOLERANCE_RELATIVE = float(
    EXPERIMENTAL_PARAMETERS["consensus_tolerance_relative"]["value"])

#: Below this, a ratio is so small that a RELATIVE tolerance on it is
#: measuring the annotation, not the head: at +/- 2 sheet pixels on a
#: span of a few pixels the relative error is unbounded. The verdict is
#: still emitted — suppressing it would hide evidence — but it is
#: flagged so a reader does not act on it.
SMALL_SPAN_RATIO = 0.15


class Consensus(str, Enum):
    """What several views jointly said. Never a midpoint."""

    #: two or more non-restricted views inside the tolerance
    CONSENSUS = "CONSENSUS"
    #: two or more non-restricted views outside it. Both values are
    #: kept; no average is taken.
    CONFLICT = "CONFLICT"
    #: exactly one non-restricted view could measure it
    SINGLE_VIEW = "SINGLE_VIEW"
    #: only restricted views could measure it
    RESTRICTED_ONLY = "RESTRICTED_ONLY"
    #: two views' numbers are two projections of one 3-D thing
    NOT_CROSS_VIEW_COMPARABLE = "NOT_CROSS_VIEW_COMPARABLE"
    #: nothing measured it
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------
# 6 — The rear_front_ratio verdict
# ---------------------------------------------------------------------

REAR_FRONT_VERDICT: dict = {
    "verdict": "C",
    "means": "the reference imagery itself cannot resolve it. NOT "
             "because a camera was excluded — sheet_profile is "
             "ACCEPTED and PRIMARY — but because the pixels the ratio "
             "needs are not in the sheet.",
    "quantity": "rear_front_ratio",
    "prior_band": [0.7, 1.2],
    "rests_on_view": "sheet_profile",
    "confidence": "HIGH that the reference cannot resolve it",
    "why": [
        "occiput.C, the rearmost point of the skull, is OCCLUDED in "
        "ALL FOUR views. The landmark lane's profile method reads: "
        "'the near ear covers the entire rear cranium in this view; "
        "the sheet carries no occiput pixel'. Independently confirmed "
        "by reading the sheet_profile crop directly: the rear contour "
        "above the neck belongs to the near ear and its hoop stack, "
        "not to the braincase.",
        "crown.C is ALSO occluded in sheet_profile ('no cranial span "
        "exists between two ear tips in this view's outline'), so the "
        "view cannot even supply a cranial height to normalise a depth "
        "by. sheet_profile has no surviving scale span at all: "
        "refmetrics.reference_scale returns UNKNOWN for it.",
        "rear_front_ratio is skull mass BEHIND the neck interface over "
        "the mass in front of it. neck_junction.L and neck_junction.R "
        "are both OCCLUDED in sheet_profile, so the plane the ratio is "
        "taken about is not locatable in the only depth view either.",
        "all three frozen DEPTH_RATIOS — including "
        "skull_depth_over_head_height, which refmetrics itself "
        "annotates as 'the rear_front question rests on this' — are "
        "UNAVAILABLE in every view, for the same occiput.",
    ],
    "what_was_refused": (
        "the rearmost point of the sheet_profile SUBJECT MASK is "
        "available and would have produced a number. It is the EAR, "
        "not the cranium. Using it would be exactly the section 3.2 "
        "failure — a region boundary defined by an occluder reported "
        "as the region — so it was refused rather than reported as a "
        "weak measurement."),
    "consequence": (
        "the AF-RC1 finding stands unsettled: the head needs roughly "
        "+37% rear depth while the architecture bound is 25%. The "
        "bound is KEPT and the question ESCALATES. This lane produces "
        "no evidence for A and none for B, and producing none is the "
        "result, not a failure to produce one."),
    "what_would_settle_it": (
        "a reference view that shows the rear cranium unoccluded by "
        "the near ear — the turnaround BACK view is recorded in "
        "views.NOT_USED as carrying no facial landmark, but it may "
        "carry a cranial rear silhouette; or an annotated occiput on a "
        "new reference. Neither is this lane's to author."),
}


# ---------------------------------------------------------------------
# 7 — Building one target record
# ---------------------------------------------------------------------

_SOURCE = ("PRIMARY concept sheet %s (sha256 %s), read through the "
           "frozen AF-RC1G view registry"
           % (rc1g_views.SHEET_RELATIVE, rc1g_views.SHEET_SHA256[:12]))


def _gate_eligible(*, origin: Origin, authority: Authority,
                   confidence: Confidence,
                   camera_status: str | None) -> tuple:
    """May this target drive a gate, and if not, why not."""
    reasons = []
    if confidence is Confidence.UNKNOWN:
        reasons.append("UNKNOWN carries no value")
    if origin is not Origin.REFERENCE_PIXEL:
        reasons.append(
            "origin is %s: a value that touched a prior or a "
            "LOW_CONFIDENCE camera is not a reference pixel"
            % origin.value)
    if authority is Authority.RESTRICTED_DIAGNOSTIC:
        reasons.append(
            "authority is RESTRICTED_DIAGNOSTIC; " + RESTRICTION_REASON)
    if camera_status == CameraStatus.EXCLUDED_FROM_METRIC_GATE.value:
        reasons.append(
            "the view's camera is EXCLUDED_FROM_METRIC_GATE, so "
            "nothing measured in it enters the gate set")
    return (not reasons), reasons


def _target(name, value, basis, *, view, region, origin, authority,
            confidence, rests_on, camera, provenance, plane,
            side="C", note=None, extra=None) -> dict:
    view = ViewId(view)
    record = measurement(
        name, value, basis, confidence, source=_SOURCE,
        provenance=provenance, view=rc1g_views.view_role(view),
        note=note)
    camera_status = (camera or {}).get("status")
    eligible, why_not = _gate_eligible(
        origin=origin, authority=authority, confidence=confidence,
        camera_status=camera_status)
    record.update({
        "view_id": view.value,
        "region": Region(region).value,
        "origin": Origin(origin).value,
        "authority": Authority(authority).value,
        "plane": Plane(plane).value,
        "side": side,
        "gate_eligible": eligible,
        "rests_on": sorted(rests_on),
        "camera_digest": (camera or {}).get("camera_digest"),
        "camera_status": camera_status,
    })
    if why_not:
        record["not_gate_eligible_because"] = why_not
    grant = GRANT_NOTES.get((view, name))
    if grant:
        record["grant_note"] = grant
    if extra:
        record.update(extra)
    return record


def _unknown_target(name, *, view, region, reason, blocking, basis,
                    plane, origin=Origin.REFERENCE_PIXEL, side="C",
                    camera=None) -> dict:
    """A quantity the reference does not establish, with the occluder
    named. It carries no value and is never backfilled."""
    view_id = ViewId(view) if view is not None else None
    record = _target(
        name, None, basis, view=view_id or ViewId.SHEET_FRONT,
        region=region, origin=origin,
        authority=(authority_of(view_id, region) if view_id
                   else Authority.SUPPORTING),
        confidence=Confidence.UNKNOWN, rests_on=blocking,
        camera=camera, plane=plane, side=side,
        provenance="not measurable: %s" % reason)
    if view_id is None:
        record["view_id"] = None
        record["view"] = None
    record["blocked_by"] = sorted(blocking)
    record["unknown_reason"] = reason
    return record


# ---------------------------------------------------------------------
# 8 — Evaluating the frozen vocabulary, with the axis guard
# ---------------------------------------------------------------------


def _definition_plane(spec: dict, override: Plane | None) -> Plane:
    """Which plane a frozen definition lives in.

    `RATIO_DEFINITIONS` are in-plane by construction, so an x span in
    one of them is a lateral WIDTH and the plane follows from the span
    kinds. `DEPTH_RATIOS` are kept out of that table precisely because
    their x spans are front-to-back, so they are declared SAGITTAL by
    the caller rather than inferred — inferring would classify a depth
    as a width and then refuse it in the only view that can measure it.
    """
    if override is not None:
        return override
    kinds = {spec[role][0] for role in ("numerator", "denominator")}
    if "x" in kinds:
        return Plane.FRONTAL
    return Plane.VERTICAL


def _frozen_targets(view: ViewId, records: dict, camera: dict | None,
                    definitions: dict, family: str,
                    plane_override: Plane | None = None) -> list:
    """The frozen ratio vocabulary, evaluated against one view.

    `refmetrics.ratio_values` is used verbatim — it is the frozen
    evaluator and re-implementing it would be the drift the brief
    forbids. What is added here is the axis guard: `ratio_values` will
    happily evaluate an in-plane definition against a PROFILE, where an
    x span is a DEPTH, and the resulting number is a category error
    rather than a low-confidence measurement.
    """
    view = ViewId(view)
    role = rc1g_views.view_role(view)
    out = []
    guarded = {}
    refused = {}
    for name, spec in sorted(definitions.items()):
        plane = _definition_plane(spec, plane_override)
        if not plane_visible_in(plane, view):
            refused[name] = (plane, spec)
        else:
            guarded[name] = spec
    evaluated = refmetrics.ratio_values(
        list(records.values()), view, definitions=guarded) if guarded \
        else {"values": {}, "unavailable": {}}

    for name, spec in sorted(definitions.items()):
        region = spec["region"]
        plane = _definition_plane(spec, plane_override)
        rests = sorted({spec[role_][1] for role_ in
                        ("numerator", "denominator")}
                       | {spec[role_][2] for role_ in
                          ("numerator", "denominator")})
        authority = authority_of(view, region)
        if name in refused:
            out.append(_unknown_target(
                name, view=view, region=region, basis=Basis.RATIO,
                plane=plane, blocking=rests, camera=camera,
                reason="%s: this definition is a %s quantity and "
                       "%s is a %s view. An x span here is a DEPTH, "
                       "not a width, so the number would be a "
                       "category error rather than a weak measurement"
                       % (AXIS_SEMANTICS, plane.value, view.value,
                          role.value)))
            out[-1]["refusal_kind"] = AXIS_SEMANTICS
            out[-1]["family"] = family
            continue
        if name in evaluated["values"]:
            record = _target(
                name, float(evaluated["values"][name]), Basis.RATIO,
                view=view, region=region,
                origin=Origin.REFERENCE_PIXEL, authority=authority,
                confidence=Confidence.MEASURED, rests_on=rests,
                camera=camera, plane=plane,
                provenance="frozen refmetrics.%s evaluated on the "
                           "committed reference annotations, in "
                           "isotropic image units (%s)"
                           % (family, refmetrics.ISOTROPIC_UNITS),
                note=spec.get("what"))
        else:
            record = _unknown_target(
                name, view=view, region=region, basis=Basis.RATIO,
                plane=plane, blocking=rests, camera=camera,
                reason=evaluated["unavailable"].get(
                    name, "not evaluated"))
        record["family"] = family
        record["frozen_definition"] = True
        out.append(record)
    return out


# ---------------------------------------------------------------------
# 9 — Evaluating the supplementary vocabulary
# ---------------------------------------------------------------------


def _span_landmarks(span) -> list:
    if span and span[0] == "SIGNED_X":
        return [span[1], span[2]]
    return [span[0], span[1]]


def _supplementary_targets(view: ViewId, records: dict,
                           camera: dict | None,
                           block: dict) -> list:
    view = ViewId(view)
    facing = int(block.get("facing_sign", 0))
    out = []
    for name, spec in sorted(SUPPLEMENTARY.items()):
        region = spec["region"]
        plane = spec["plane"]
        num, den = spec["numerator"], spec["denominator"]
        rests = sorted(set(_span_landmarks(num)) | set(_span_landmarks(den)))
        authority = authority_of(view, region)
        side = spec.get("side", "C")
        extra = {
            "family": "SUPPLEMENTARY",
            "what": spec["what"],
            "denominator": "%s -> %s" % (den[0], den[1]),
        }
        if spec["replaces"]:
            extra["replaces_frozen_definition"] = spec["replaces"]
            extra["frozen_definition_blocked_by"] = spec["blocked_by"]
        if plane is Plane.FRONTAL and den in (_HEAD_HEIGHT,):
            extra["axis_mix"] = (
                "a lateral (x) extent over a vertical (y) one. Exact "
                "only at zero pitch; this view's frozen camera fits "
                "pitch %s deg. The frozen _HEAD_W denominator that "
                "would have matched axes is dead in every view."
                % (None if camera is None
                   else round(camera["camera"]["pitch_deg"], 3)))

        if not plane_visible_in(plane, view):
            record = _unknown_target(
                name, view=view, region=region, basis=Basis.RATIO,
                plane=plane, blocking=rests, camera=camera, side=side,
                reason="%s: %s is a %s quantity and %s is a %s view"
                       % (AXIS_SEMANTICS, name, plane.value,
                          view.value,
                          rc1g_views.view_role(view).value))
            record["refusal_kind"] = AXIS_SEMANTICS
            record.update(extra)
            out.append(record)
            continue

        denominator = _euclid(records, view, den[0], den[1])
        if num[0] == "SIGNED_X":
            pa = _point(records, view, num[1])
            pb = _point(records, view, num[2])
            numerator = (None if (pa is None or pb is None or not facing)
                         else facing * (pa[0] - pb[0]))
        else:
            numerator = _euclid(records, view, num[0], num[1])

        missing = [lid for lid in rests
                   if _point(records, view, lid) is None]
        if numerator is None or denominator is None or denominator <= 0.0:
            if num[0] == "SIGNED_X" and not facing and not missing:
                reason = ("this view carries facing_sign 0, so FORWARD "
                          "has no direction in it and a signed depth "
                          "cannot be oriented")
                blocking = rests
            elif missing:
                reason = ("needs %s, not measurable in this view"
                          % sorted(set(missing)))
                blocking = sorted(set(missing))
            else:
                reason = "the denominator span is zero or undefined"
                blocking = rests
            record = _unknown_target(
                name, view=view, region=region, basis=Basis.RATIO,
                plane=plane, blocking=blocking, camera=camera,
                side=side, reason=reason)
            record.update(extra)
            out.append(record)
            continue

        record = _target(
            name, float(numerator) / float(denominator), Basis.RATIO,
            view=view, region=region, origin=Origin.REFERENCE_PIXEL,
            authority=authority, confidence=Confidence.MEASURED,
            rests_on=rests, camera=camera, plane=plane, side=side,
            provenance="Euclidean spans in isotropic image units (%s), "
                       "read from the committed reference annotations"
                       % refmetrics.ISOTROPIC_UNITS,
            extra=extra, note=spec["what"])
        if num[0] == "SIGNED_X":
            record["sign_convention"] = (
                "positive is FORWARD on the character, oriented by "
                "this view's facing_sign (%+d)" % facing)
        out.append(record)
    return out


def _angle_targets(view: ViewId, records: dict,
                   camera: dict | None) -> list:
    view = ViewId(view)
    out = []
    for name, spec in sorted(ANGLES.items()):
        region, plane = spec["region"], spec["plane"]
        rests = [spec["inner"], spec["outer"]]
        if not plane_visible_in(plane, view):
            record = _unknown_target(
                name, view=view, region=region, basis=Basis.DEGREES,
                plane=plane, blocking=rests, camera=camera,
                side=spec["side"],
                reason="%s: a canthus separation in a %s view is a "
                       "DEPTH, so the angle it subtends is not the "
                       "eye's slant"
                       % (AXIS_SEMANTICS,
                          rc1g_views.view_role(view).value))
            record["refusal_kind"] = AXIS_SEMANTICS
            out.append(record)
            continue
        inner = _point(records, view, spec["inner"])
        outer = _point(records, view, spec["outer"])
        if inner is None or outer is None:
            out.append(_unknown_target(
                name, view=view, region=region, basis=Basis.DEGREES,
                plane=plane, camera=camera, side=spec["side"],
                blocking=[lid for lid, p in ((spec["inner"], inner),
                                             (spec["outer"], outer))
                          if p is None],
                reason="needs both canthi in this view"))
            continue
        run = abs(outer[0] - inner[0])
        if run <= 0.0:
            out.append(_unknown_target(
                name, view=view, region=region, basis=Basis.DEGREES,
                plane=plane, blocking=rests, camera=camera,
                side=spec["side"],
                reason="the two canthi share a column; the slant is "
                       "undefined"))
            continue
        value = math.degrees(math.atan2(inner[1] - outer[1], run))
        roll = (None if camera is None
                else round(camera["camera"]["roll_deg"], 3))
        out.append(_target(
            name, value, Basis.DEGREES, view=view, region=region,
            origin=Origin.REFERENCE_PIXEL,
            authority=authority_of(view, region),
            confidence=Confidence.MEASURED, rests_on=rests,
            camera=camera, plane=plane, side=spec["side"],
            provenance="angle of the inner->outer canthus axis above "
                       "the image horizontal, outer end up, in "
                       "isotropic image units",
            note="the prior's own definition: outer canthus above "
                 "inner",
            extra={"family": "SUPPLEMENTARY",
                   "roll_not_corrected": roll,
                   "roll_caveat":
                       "measured in IMAGE axes. This view's frozen "
                       "camera fits roll %s deg; correcting for it "
                       "would route the value through a "
                       "LOW_CONFIDENCE camera and cost it "
                       "Origin.REFERENCE_PIXEL, so the roll is "
                       "reported and NOT applied." % roll}))
    return out


def _world_targets(view: ViewId, records: dict,
                   camera: dict | None) -> list:
    """Millimetres. Always DERIVED, never gate-eligible."""
    view = ViewId(view)
    out = []
    for name, spec in sorted(WORLD_QUANTITIES.items()):
        region, plane = spec["region"], spec["plane"]
        a, b = spec["span"]
        rests = [a, b]
        authority = authority_of(view, region)
        if not plane_visible_in(plane, view):
            record = _unknown_target(
                name, view=view, region=region, basis=Basis.WORLD_M,
                plane=plane, blocking=rests, camera=camera,
                origin=Origin.DERIVED, side=spec["side"],
                reason="%s: %s is a %s quantity and %s is a %s view"
                       % (AXIS_SEMANTICS, name, plane.value,
                          view.value,
                          rc1g_views.view_role(view).value))
            record["refusal_kind"] = AXIS_SEMANTICS
            out.append(record)
            continue
        length = _euclid(records, view, a, b)
        if length is None:
            missing = sorted(lid for lid in rests
                             if _point(records, view, lid) is None)
            out.append(_unknown_target(
                name, view=view, region=region, basis=Basis.WORLD_M,
                plane=plane, camera=camera, origin=Origin.DERIVED,
                side=spec["side"], blocking=missing,
                reason="needs %s in this view" % missing))
            continue
        excluded = (camera or {}).get("status") == \
            CameraStatus.EXCLUDED_FROM_METRIC_GATE.value
        if camera is None or excluded:
            out.append(_unknown_target(
                name, view=view, region=region, basis=Basis.WORLD_M,
                plane=plane, camera=camera, origin=Origin.DERIVED,
                side=spec["side"], blocking=rests,
                reason=("the view's camera is "
                        "EXCLUDED_FROM_METRIC_GATE; a forced camera "
                        "reports a shape error that is really a pose "
                        "error, so it may not authorise a conversion"
                        if excluded else
                        "no usable camera for this view; a pixel "
                        "length has no world meaning without one and "
                        "AF-RC1G does not guess a scale")))
            continue
        metres = image_to_world_m(length, camera["camera"], view)
        origin = weakest_origin([Origin.REFERENCE_PIXEL,
                                 Origin.DERIVED])
        out.append(_target(
            name, metres * 1000.0, Basis.WORLD_M, view=view,
            region=region, origin=origin, authority=authority,
            confidence=Confidence.ESTIMATED, rests_on=rests,
            camera=camera, plane=plane, side=spec["side"],
            provenance="isotropic image length %.6f crop-heights, "
                       "converted through the frozen %s camera "
                       "(subject_scale %.6f normalised image units per "
                       "world metre, status %s)"
                       % (length, view.value,
                          camera["camera"]["subject_scale"],
                          camera["status"]),
            note="a millimetre value through a LOW_CONFIDENCE camera. "
                 "Origin.DERIVED and never gate-eligible: the visual "
                 "gate accepted the cameras as instruments and did NOT "
                 "promote any of them to USABLE.",
            extra={"family": "WORLD",
                   "unit": "millimetres",
                   "image_length_isotropic": float(length)}))
    return out


def _envelope_target(view: ViewId, records: dict, masks: dict | None,
                     camera: dict | None) -> dict:
    """The section 3.2 envelope: what IS measurable where skull width
    is not. Named so it can never be read as a cranium width."""
    view = ViewId(view)
    rests = ["subject mask (widest row)", "crown.C", "chin_bottom.C"]
    plane = Plane.FRONTAL
    region = Region.CRANIUM
    if not plane_visible_in(plane, view):
        record = _unknown_target(
            ENVELOPE_QUANTITY, view=view, region=region,
            basis=Basis.RATIO, plane=plane, blocking=rests,
            camera=camera,
            reason="%s: a frontal envelope width has no meaning in a "
                   "%s view" % (AXIS_SEMANTICS,
                                rc1g_views.view_role(view).value))
        record["refusal_kind"] = AXIS_SEMANTICS
        record["family"] = "MASK"
        return record
    head_height = _euclid(records, view, *_HEAD_HEIGHT)
    subject = None if masks is None else masks.get("masks", {}).get(
        "subject")
    if head_height is None or subject is None:
        record = _unknown_target(
            ENVELOPE_QUANTITY, view=view, region=region,
            basis=Basis.RATIO, plane=plane, camera=camera,
            blocking=([] if head_height is not None
                      else list(_HEAD_HEIGHT)),
            reason=("no head_height span in this view (crown.C or "
                    "chin_bottom.C is occluded)" if head_height is None
                    else "no committed subject mask supplied"))
        record["family"] = "MASK"
        return record
    spans = np.zeros(subject.shape[0], dtype=np.int64)
    for row in range(subject.shape[0]):
        columns = np.flatnonzero(subject[row])
        if columns.size:
            spans[row] = int(columns.max() - columns.min() + 1)
    widest_row = int(np.argmax(spans))
    # isotropic units are CROP HEIGHTS on both axes, so a pixel span
    # divides by the crop height, not the crop width
    envelope = float(spans[widest_row]) / float(subject.shape[0])
    record = _target(
        ENVELOPE_QUANTITY, envelope / head_height, Basis.RATIO,
        view=view, region=region, origin=Origin.REFERENCE_PIXEL,
        authority=authority_of(view, region),
        confidence=Confidence.MEASURED, rests_on=rests, camera=camera,
        plane=plane,
        provenance="widest row span of the committed SUBJECT mask over "
                   "the crown-to-chin span, both in isotropic image "
                   "units",
        note="THE OUTER ENVELOPE INCLUDING THE EARS. It is NOT a "
             "cranium width and must never be read as one: the "
             "cranium's lateral extent is occluded by the ear bases "
             "and stays UNKNOWN (see SKULL_WIDTH_REFUSAL).",
        extra={"family": "MASK",
               "widest_row": widest_row,
               "widest_row_span_px": int(spans[widest_row]),
               "crop_height_px": int(subject.shape[0]),
               "mask_digest": silhouettes.mask_digest(view)})
    return record


# ---------------------------------------------------------------------
# 10 — Cross-view rollup: consensus, or conflict, never a midpoint
# ---------------------------------------------------------------------


def _rollup(targets: list) -> dict:
    """Group per-view targets by (quantity, side) and say what the
    views JOINTLY support — without averaging any of them."""
    grouped: dict = {}
    for record in targets:
        grouped.setdefault((record["name"], record["side"]),
                           []).append(record)

    out: dict = {}
    for (name, side), records in sorted(grouped.items()):
        plane = Plane(records[0]["plane"])
        region = records[0]["region"]
        contributors = [
            r for r in records
            if r["value"] is not None
            and r["authority"] != Authority.RESTRICTED_DIAGNOSTIC.value]
        restricted = [
            r for r in records
            if r["value"] is not None
            and r["authority"] == Authority.RESTRICTED_DIAGNOSTIC.value]

        entry = {
            "quantity": name,
            "side": side,
            "region": region,
            "plane": plane.value,
            "basis": records[0]["basis"],
            "per_view": {r["view_id"]: r["value"] for r in
                         sorted(records, key=lambda r: r["view_id"])},
            "unknown_in": {
                r["view_id"]: r.get("unknown_reason")
                for r in sorted(records, key=lambda r: r["view_id"])
                if r["value"] is None},
            "restricted_views_excluded_from_consensus": sorted(
                r["view_id"] for r in restricted),
            "restriction_reason": (RESTRICTION_REASON if restricted
                                   else None),
        }
        values = [r["value"] for r in contributors]
        if not values:
            entry["consensus"] = (Consensus.RESTRICTED_ONLY.value
                                  if restricted
                                  else Consensus.UNKNOWN.value)
            entry["value"] = None
            out[(name, side)] = entry
            continue
        basis = Basis(records[0]["basis"])
        if basis is not Basis.RATIO and len(values) > 1:
            entry["consensus"] = Consensus.NOT_CROSS_VIEW_COMPARABLE.value
            entry["value"] = None
            entry["why"] = (
                "%s is %s. WAVE-B2-DESIGN section 4.5: subject_scale "
                "differs per view (2.15 to 2.55) and the cameras are "
                "LOW_CONFIDENCE, so ONLY dimensionless ratios may be "
                "compared across views at all. Comparing two views' mm "
                "conversions, pixel lengths or image-plane angles is a "
                "refusal." % (name, basis.value))
            out[(name, side)] = entry
            continue
        if plane not in CROSS_VIEW_COMPARABLE and len(values) > 1:
            entry["consensus"] = Consensus.NOT_CROSS_VIEW_COMPARABLE.value
            entry["value"] = None
            entry["why"] = (
                "%s is a %s quantity: two views measure two different "
                "projections of one 3-D feature, so their difference "
                "is geometry, not disagreement. Per-view values stand "
                "on their own." % (name, plane.value))
            out[(name, side)] = entry
            continue
        if len(values) == 1:
            only = contributors[0]
            entry["consensus"] = Consensus.SINGLE_VIEW.value
            entry["value"] = only["value"]
            entry["sourced_from"] = only["view_id"]
            entry["source_authority"] = only["authority"]
            entry["sole_source_permitted"] = (
                only["authority"] == Authority.PRIMARY.value)
            if not entry["sole_source_permitted"]:
                entry["caveat"] = (
                    "the only non-restricted view that measured this "
                    "is %s, which is SUPPORTING for %s. A SUPPORTING "
                    "view may not be the SOLE source of a gate target."
                    % (only["view_id"], region))
            out[(name, side)] = entry
            continue

        lo, hi = min(values), max(values)
        centre = (abs(lo) + abs(hi)) / 2.0
        spread = (abs(hi - lo) / centre) if centre > 0 else math.inf
        entry["relative_spread"] = float(spread)
        entry["tolerance"] = CONSENSUS_TOLERANCE_RELATIVE
        if centre < SMALL_SPAN_RATIO:
            entry["small_span_caveat"] = (
                "the quantity itself is only %.3f of its denominator. "
                "A RELATIVE tolerance on a span this small is "
                "dominated by the +/- 2 sheet-pixel placement "
                "precision of the annotations, so a verdict here says "
                "more about annotation than about the head."
                % centre)
        entry["contributors"] = [
            {"view": r["view_id"], "value": r["value"],
             "authority": r["authority"], "confidence": r["confidence"]}
            for r in sorted(contributors, key=lambda r: r["view_id"])]
        if spread <= CONSENSUS_TOLERANCE_RELATIVE:
            entry["consensus"] = Consensus.CONSENSUS.value
            entry["value"] = None
            entry["agreed_range"] = [float(lo), float(hi)]
            entry["note"] = (
                "a RANGE, not an average. The contributing per-view "
                "values are carried inline and are the primary record.")
        else:
            entry["consensus"] = Consensus.CONFLICT.value
            entry["value"] = None
            entry["conflict_range"] = [float(lo), float(hi)]
            entry["note"] = (
                "the contributing views disagree by %.1f%%, beyond the "
                "declared %.0f%% tolerance. NO midpoint is taken: a "
                "midpoint is a number no view measured."
                % (100.0 * spread, 100.0 * CONSENSUS_TOLERANCE_RELATIVE))
        out[(name, side)] = entry
    return out


# ---------------------------------------------------------------------
# 11 — The anatomy prior, reported BESIDE the pixel value
# ---------------------------------------------------------------------


def _anatomy():
    try:
        from builder.v2 import feline_anatomy
    except ImportError as error:                     # pragma: no cover
        raise PixelTargetError(
            "builder.v2.feline_anatomy is not importable; add "
            "blender_scripts to sys.path the way the v2 tests do"
        ) from error
    return feline_anatomy


def prior_band(name: str) -> dict | None:
    """One anatomy prior, as a record that is unmistakably a PRIOR."""
    anatomy = _anatomy()
    band = anatomy.TARGETS.get(name)
    if band is None:
        return None
    low, high = float(band[0]), float(band[1])
    return {
        "name": name,
        "low": low,
        "high": high,
        "origin": Origin.ANATOMY_PRIOR.value,
        "confidence": Confidence.ESTIMATED.value,
        "source": anatomy.REFERENCE,
        "provenance": (
            "%s TARGETS, authored from the tracked PRIMARY concept "
            "sheet as PROPORTION DIRECTION; art direction, not a pixel "
            "measurement of the sheet" % anatomy.ANATOMY_VERSION),
        "value_is": "a BAND. It is reported beside the pixel value and "
                    "is never overwritten by it, and no pixel value is "
                    "ever backfilled from it.",
    }


def _band_verdict(value: float, band: dict) -> str:
    if value < band["low"]:
        return "BELOW_PRIOR_BAND"
    if value > band["high"]:
        return "ABOVE_PRIOR_BAND"
    return "WITHIN_PRIOR_BAND"


def compare_origins(spec: dict) -> dict:
    """Per region: what the pixels said, what the prior says, and where
    they disagree.

    Neither side is edited. A pixel value that falls outside a prior
    band is reported as a disagreement between two DIFFERENT KINDS of
    evidence, not as one of them being wrong — and a disagreement whose
    pixel side is `DERIVED` (a millimetre through a LOW_CONFIDENCE
    camera) is explicitly marked non-binding.
    """
    by_region: dict = {}
    conflicts: list = []

    for region in REGION_ORDER:
        rows = []
        for target in spec["targets"]:
            if target["region"] != region.value:
                continue
            name = target["name"]
            link = PRIOR_LINKS.get(name)
            if link is None:
                continue
            prior_name, relation = link
            band = prior_band(prior_name)
            if band is None:
                continue
            row = {
                "pixel_quantity": name,
                "view": target["view_id"],
                "side": target["side"],
                "pixel_value": target["value"],
                "pixel_origin": target["origin"],
                "pixel_authority": target["authority"],
                "pixel_basis": target["basis"],
                "gate_eligible": target["gate_eligible"],
                "prior_quantity": prior_name,
                "prior_band": [band["low"], band["high"]],
                "prior_origin": band["origin"],
                "relation": relation,
            }
            if relation != "COMPARABLE":
                row["verdict"] = "NOT_COMPARED"
                row["why"] = (
                    "%s and %s are near neighbours measured against "
                    "different data. Differencing them would be the "
                    "image/world and definition mix the contract "
                    "forbids." % (name, prior_name))
            elif target["value"] is None:
                row["verdict"] = "PIXEL_UNKNOWN"
                row["why"] = target.get("unknown_reason")
            else:
                row["verdict"] = _band_verdict(target["value"], band)
                if row["verdict"] != "WITHIN_PRIOR_BAND":
                    row["binding"] = bool(target["gate_eligible"])
                    row["why"] = (
                        "the reference pixel disagrees with the "
                        "authored band. Neither is overwritten."
                        if target["gate_eligible"] else
                        "the reference-derived value falls outside the "
                        "band, but it is %s and NOT gate-eligible, so "
                        "it cannot bind anything."
                        % target["origin"])
                    conflicts.append(dict(row))
            rows.append(row)

        unsupplied = []
        for name, (reg, reason) in sorted(UNSUPPLIABLE.items()):
            if reg is not region:
                continue
            band = prior_band(name)
            unsupplied.append({
                "prior_quantity": name,
                "verdict": "REFERENCE_CANNOT_SUPPLY",
                "prior_band": (None if band is None
                               else [band["low"], band["high"]]),
                "why": reason,
                "not_backfilled": "the prior is NOT copied into the "
                                  "pixel side to fill this hole",
            })
        if rows or unsupplied:
            by_region[region.value] = {
                "compared": rows,
                "reference_cannot_supply": unsupplied,
            }

    cross_view_conflicts = sorted(
        (entry for entry in spec["cross_view"]
         if entry["consensus"] == Consensus.CONFLICT.value),
        key=lambda e: (e["quantity"], e["side"]))
    return {
        "algorithm": algorithm("compare_origins", "1.0.0", {}),
        "rule": "the prior is reported BESIDE the pixel value and is "
                "never overwritten by it; an UNKNOWN pixel value is "
                "never backfilled from the prior",
        "by_region": by_region,
        "pixel_vs_prior_conflicts": conflicts,
        "cross_view_conflicts": [
            {"quantity": e["quantity"], "side": e["side"],
             "region": e["region"], "plane": e["plane"],
             "contributors": e.get("contributors"),
             "relative_spread": e.get("relative_spread"),
             "tolerance": e.get("tolerance"),
             "midpoint_taken": False}
            for e in cross_view_conflicts],
        "counts": {
            "pixel_vs_prior_conflicts": len(conflicts),
            "cross_view_conflicts": len(cross_view_conflicts),
            "prior_quantities_reference_cannot_supply":
                len(UNSUPPLIABLE),
        },
    }


# ---------------------------------------------------------------------
# 12 — Silhouette residuals, per view, never pooled
# ---------------------------------------------------------------------


def _silhouette_residuals(cameras: dict) -> dict:
    """Per-view residuals, RE-REPORTED from the frozen B-R1 record.

    They are not recomputed here: recomputing needs a render of the
    candidate through each frozen camera, which needs Blender, and the
    B-R1 lane already measured and froze exactly that, bound to the
    same mask and camera digests. What this adds is the section 6
    framing — per view, never pooled, never a camera metric, and
    RESTRICTED for the three-quarter like everything else it produces.
    """
    out: dict = {}
    for view in VIEW_ORDER:
        record = cameras.get("morphology_residual", {}).get(view.value)
        if record is None:
            out[view.value] = {"status": "ABSENT_FROM_FROZEN_RECORD"}
            continue
        restricted = view in RESTRICTED_VIEWS
        out[view.value] = {
            "view": view.value,
            "authority": (Authority.RESTRICTED_DIAGNOSTIC.value
                          if restricted else Authority.PRIMARY.value),
            "silhouette_iou": record["silhouette_iou"],
            "silhouette_dice": record["silhouette_dice"],
            "scored_cells": record["silhouette_scored_cells"],
            "mask_digest": record["mask_digest"],
            "camera_digest": record["frozen_camera_digest"],
            "mesh_digest": record["mesh_digest"],
            "dominant_region": record["dominant_region"],
            "per_region_landmark_rms": {
                name: block["rms"] for name, block
                in sorted(record.get("per_region", {}).items())},
            "source": "re-reported verbatim from the frozen B-R1 "
                      "pose_cameras.json; not recomputed here",
            "decides_about_the_camera": "NOTHING",
            "policy": "reported PER VIEW and never pooled. IoU was "
                      "retired to reporting-only by B-R1 and the "
                      "visual gate reaffirmed that the poor overlap is "
                      "the GEOMETRY residual, not a camera failure. A "
                      "silhouette residual is never converted into a "
                      "geometry target on its own; it localises where "
                      "a target is missing.",
        }
        if restricted:
            out[view.value]["restriction_reason"] = RESTRICTION_REASON
    out["pooled"] = None
    out["why_not_pooled"] = (
        "pooling four views' residuals would produce one number no "
        "view measured, and would let the restricted three-quarter "
        "contribute weight it is not permitted to have.")
    return out


# ---------------------------------------------------------------------
# 13 — Assembly
# ---------------------------------------------------------------------


def build_pixel_targets(landmarks: dict | None = None,
                        masks: dict | None = None,
                        cameras: dict | None = None) -> dict:
    """The versioned pixel-target spec.

    `landmarks` is a `landmarks.load_landmarks()` payload, `masks` maps
    a view value to a `silhouettes.load_masks()` payload, and `cameras`
    is a `posecamera.load_pose_cameras()` payload. All three are PINNED
    inputs; they are taken as plain dicts so a test can inject an
    EXCLUDED_FROM_METRIC_GATE camera and watch the gate set empty out.
    """
    sheet = rc1g_views.verify_sheet()
    landmarks = (rc1g_landmarks.load_landmarks() if landmarks is None
                 else landmarks)
    cameras = (posecamera.load_pose_cameras() if cameras is None
               else cameras)
    if masks is None:
        masks = {view.value: silhouettes.load_masks(view)
                 for view in VIEW_ORDER}

    targets: list = []
    per_view: dict = {}
    for view in VIEW_ORDER:
        block = landmarks["views"][view.value]
        records = block["landmarks"]
        try:
            camera = posecamera.pose_camera_for(view, cameras)
            camera_refusal = None
        except posecamera.PoseCameraError as error:
            camera = (cameras.get("views", {}) or {}).get(view.value)
            camera_refusal = str(error)

        view_targets = []
        view_targets += _frozen_targets(
            view, records, camera, refmetrics.RATIO_DEFINITIONS,
            "RATIO_DEFINITIONS")
        view_targets += _frozen_targets(
            view, records, camera, refmetrics.DEPTH_RATIOS,
            "DEPTH_RATIOS", plane_override=Plane.SAGITTAL)
        view_targets += _supplementary_targets(view, records, camera,
                                               block)
        view_targets += _angle_targets(view, records, camera)
        view_targets += _world_targets(view, records, camera)
        view_targets.append(_envelope_target(
            view, records, masks.get(view.value), camera))
        # the mandated absence, emitted per view so it cannot vanish
        view_targets.append(_unknown_target(
            SKULL_WIDTH_REFUSAL["quantity"], view=view,
            region=SKULL_WIDTH_REFUSAL["region"], basis=Basis.RATIO,
            plane=Plane.FRONTAL, camera=camera,
            blocking=SKULL_WIDTH_REFUSAL["blocking_landmarks"],
            reason=SKULL_WIDTH_REFUSAL["per_view_reason"][view.value]))
        view_targets[-1]["family"] = "MANDATED_UNKNOWN"

        targets += view_targets
        positioned = sum(1 for r in records.values()
                         if r.get("u") is not None)
        per_view[view.value] = {
            "view": view.value,
            "role": rc1g_views.view_role(view).value,
            "facing_sign": block["facing_sign"],
            "shows_anatomical_side": block["shows_anatomical_side"],
            "camera_digest": (camera or {}).get("camera_digest"),
            "camera_status": (camera or {}).get("status"),
            "camera_refusal": camera_refusal,
            "camera_pose": {
                key: round(camera["camera"][key], 6)
                for key in ("yaw_deg", "pitch_deg", "roll_deg",
                            "subject_scale")} if camera else None,
            "view_prior_compliance": (
                camera["pose_fit"]["view_prior_compliance"]
                if camera else None),
            "yaw_determined_by": (
                camera["pose_fit"]["yaw_determined_by"]
                if camera else None),
            "authority_by_region": {
                region.value: authority_of(view, region).value
                for region in REGION_ORDER},
            "landmarks_positioned": positioned,
            "landmarks_total": len(records),
            "targets_with_a_value": sum(
                1 for t in view_targets if t["value"] is not None),
            "targets_unknown": sum(
                1 for t in view_targets if t["value"] is None),
            "targets_gate_eligible": sum(
                1 for t in view_targets if t["gate_eligible"]),
            "reference_scale": refmetrics.reference_scale(
                list(records.values()), view),
        }

    targets.sort(key=lambda t: (t["name"], t["view_id"] or "",
                                t["side"]))
    cross_view = [entry for _, entry in
                  sorted(_rollup(targets).items())]

    spec = {
        "schema_version": PIXEL_TARGETS_VERSION,
        "algorithm": algorithm("build_pixel_targets", "1.0.0", {
            "consensus_tolerance_relative":
                CONSENSUS_TOLERANCE_RELATIVE,
            "frozen_families": ["RATIO_DEFINITIONS", "DEPTH_RATIOS"],
            "refmetrics_version": refmetrics.REFMETRICS_VERSION,
            "landmarks_version": landmarks["landmarks_version"],
            "view_registry_version": rc1g_views.VIEW_REGISTRY_VERSION,
        }),
        "design_contract": "docs/rc1g/WAVE-B2-DESIGN.md",
        "human_gate": "docs/rc1g/WAVE-B-R1-GATE.md",
        "sheet": sheet,
        "inputs": {
            "landmarks_digest": landmarks["digest"],
            "pose_cameras_digest": posecamera.verify_file_digest(),
            "mask_digests": {
                view.value: silhouettes.mask_digest(view)
                for view in VIEW_ORDER},
            "rejected_wave_b_cameras": {
                "path": "factory/rc1g/data/reference_cameras.json",
                "status": "REJECTED for geometry-driving use",
                "used_here": False,
                "note": "loadable for side-by-side review only. No "
                        "target in this file was derived through it.",
            },
        },
        "rights": {
            "character": "Beeruz",
            "mode": "OWNED_ORIGINAL",
            "exact_reproduction": False,
            "commercial_cleared": False,
            "protected_character_constraint": "ACTIVE",
            "excluded_from_design_target": [
                "the graffiti image 9eac8bff... is EXCLUDED and is "
                "never a positive target on any code path"],
            "note": "a higher similarity score NEVER overrides an "
                    "originality constraint.",
        },
        "candidate": cameras.get("candidate"),
        "candidate_note": "an unapproved work in progress. Nothing in "
                          "this file is an approval, and Gary is the "
                          "visual gate.",
        "experimental_parameters": EXPERIMENTAL_PARAMETERS,
        "authority": {
            "grant": {view.value: sorted(r.value for r in regions)
                      for view, regions in
                      sorted(AUTHORITY_GRANT.items(),
                             key=lambda kv: kv[0].value)},
            "restricted_views": sorted(v.value for v
                                       in RESTRICTED_VIEWS),
            "restriction_reason": RESTRICTION_REASON,
        },
        "denominators": {
            "head_height": {"span": list(_HEAD_HEIGHT),
                            "note": HEAD_HEIGHT_NOTE},
            "lower_face_height": {"span": list(_LOWER_FACE_HEIGHT),
                                  "note": LOWER_FACE_HEIGHT_NOTE},
        },
        "views": per_view,
        "targets": targets,
        "cross_view": cross_view,
        "silhouette_residuals": _silhouette_residuals(cameras),
        "skull_width_refusal": dict(
            SKULL_WIDTH_REFUSAL,
            region=SKULL_WIDTH_REFUSAL["region"].value),
        "rear_front_ratio_verdict": REAR_FRONT_VERDICT,
        "prior_quantities_reference_cannot_supply": {
            name: {"region": region.value, "why": reason,
                   "band": [prior_band(name)["low"],
                            prior_band(name)["high"]]
                   if prior_band(name) else None}
            for name, (region, reason) in sorted(UNSUPPLIABLE.items())},
    }
    spec["compare_origins"] = compare_origins(spec)
    spec["digest"] = pixel_targets_digest(spec)
    return spec


def pixel_targets_digest(spec: dict) -> str:
    payload = {k: v for k, v in spec.items() if k != "digest"}
    return digest(payload)


def targets_for_region(spec: dict, region) -> list:
    """Every target for one region, per view, pixel and prior together.

    The prior is attached BESIDE each record under `anatomy_prior`; it
    is never merged into the value and never fills an UNKNOWN.
    """
    region = Region(region)
    out = []
    for target in spec["targets"]:
        if target["region"] != region.value:
            continue
        record = dict(target)
        link = PRIOR_LINKS.get(target["name"])
        if link:
            prior_name, relation = link
            band = prior_band(prior_name)
            if band is not None:
                record["anatomy_prior"] = dict(band, relation=relation)
        out.append(record)
    return out


def gate_set(spec: dict) -> list:
    """The targets that may drive a gate. Everything else is
    information."""
    return [t for t in spec["targets"] if t["gate_eligible"]]


# ---------------------------------------------------------------------
# 14 — Persistence
# ---------------------------------------------------------------------


def write_pixel_targets(spec: dict | None = None,
                        path: Path | None = None) -> Path:
    spec = build_pixel_targets() if spec is None else spec
    path = DATA_PATH if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" explicitly: the default would translate to CRLF on
    # Windows, so the committed blob and the file the writer produces
    # would differ byte for byte and a clean-room rebuild would report
    # a modification that is only a line ending.
    path.write_text(canonical_json(spec) + "\n", encoding="utf-8",
                    newline="\n")
    return path


def load_pixel_targets(path: Path | None = None) -> dict:
    path = DATA_PATH if path is None else Path(path)
    if not path.exists():
        raise PixelTargetError(f"no committed pixel targets at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != PIXEL_TARGETS_VERSION:
        raise PixelTargetError(
            f"schema_version {data.get('schema_version')!r}, expected "
            f"{PIXEL_TARGETS_VERSION!r}")
    stored = data.get("digest")
    actual = pixel_targets_digest(data)
    if stored != actual:
        raise PixelTargetError(
            f"digest mismatch: file says {stored!r}, content hashes to "
            f"{actual!r}")
    return data
