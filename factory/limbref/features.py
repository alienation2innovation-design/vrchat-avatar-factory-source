"""AF-R14 LIMB FEATURE REGISTER — the coverage verdict, per feature.

The brief predicted the result and the result is what it predicted:

    Running criterion 7 against the existing limb specs today would
    fail them.

It does. Of the THIRTY-TWO limb features the Factory is currently
authoring from, NINE are reference-grounded in the sense
`docs/rc1g/REFERENCE-GROUNDING-GATE.md` criterion 7 means — a
dimensionless proportion or a qualitative shape fact read within one
view of the concept sheet at MEASURED confidence. The other
twenty-three are anatomy priors, values derived through the rig's own
stature, quantities measurable but never measured, quantities the
artwork does not contain at all, or — in two cases — quantities two
design authorities disagree about. `verdict_table()` is the whole
list and `docs/r14/ZYVRAX-REFERENCE-AUTHORITY.md` prints it.

Three of the twenty-three are the interesting ones:
`triceps_belly`, `forearm_extensor_prominence` and `interdigit_web`
were all recorded SILENT or direction-only, and all three are
MEASURABLE_UNMEASURED — a PRIMARY view shows them and nobody looked.
Two of those three are in the turnaround BACK figure, which no limb
document has ever opened.

REPORTED, NOT REPAIRED. Every entry below carries the origin it
actually has. None was upgraded to make a coverage table look
complete, which is the specific failure criterion 7 polices:

    A `REFERENCE_PIXEL` value that actually came from `feline_anatomy`
    is a gate failure, not a detail.

THE MILLIMETRE RULE, which decides most of these on its own

`rc1g.pixel_targets` states it for the head and it is not weaker here:
A PIXEL LENGTH IS NOT A WORLD LENGTH. Every millimetre in
`docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md` is a sheet pixel count
multiplied by 2.67083 mm/px, and that scale is 1741.38 / 652 — the
RIG's own crown stature over a sheet span. So every mm target in the
arm spec has touched a rig quantity and comes back `DERIVED`. The
DIMENSIONLESS RATIOS beside them — 0.3067 stature bideltoid, 1.45
biceps-over-supracondylar, 1.85 forearm-over-wrist, 0.85 digit-over-
palm, the landmark height fractions — have not, and stay
`REFERENCE_PIXEL`. Prefer them everywhere; they are what survives.

This is not a criticism of docs/r10, which stated its own uncertainty
per row in section 11 and declared its one contradiction openly in
section 5.2. The defect is that nothing downstream carries those
declarations, so a moderate-confidence value derived through a rig
constant is consumed exactly like a measured one.
"""

from __future__ import annotations

from enum import Enum

from factory.limbref.authority import authority_of
from factory.limbref.contracts import (
    Authority,
    AuthoritySource,
    Basis,
    Confidence,
    LimbRefError,
    LimbRegion,
    LimbViewId,
    Origin,
    Plane,
    PoseClass,
    gate_eligible,
    rest_form_comparable,
)

FEATURES_VERSION = "af-limbref-features-0.1.0"

__all__ = [
    "FEATURES_VERSION", "Grounding", "LIMB_FEATURES", "feature",
    "features_by_grounding", "features_for_region", "verdict_table",
    "REFERENCE_GROUNDED_FEATURES", "NO_AUTHORITY_EXISTS",
    "SOLE_SUPPORTING_SOURCE_FEATURES",
]

_R10 = "docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md"
_R11 = "docs/r11/ZYVRAX-REFERENCE-MATRIX.md"
_HAND = "contracts/hands/lord-zyvrax.json"


class Grounding(str, Enum):
    """What a feature's authority actually amounts to."""

    #: a dimensionless proportion read within one view of the concept
    #: sheet at MEASURED confidence. Gate-eligible.
    REFERENCE_GROUNDED = "REFERENCE_GROUNDED"
    #: a PRIMARY view is granted it and can see it, and nobody has
    #: taken the measurement. Carries no value, so it carries
    #: Confidence.UNKNOWN and is not gate-eligible — an unmeasured
    #: quantity is not a weak measurement. This state exists because
    #: three rows entered this table as SILENT verdicts that were
    #: reached without opening the view that shows them.
    MEASURABLE_UNMEASURED = "MEASURABLE_UNMEASURED"
    #: measurable only on the approved original, and the measurement
    #: has not been taken. Admissible once it is; needs Blender.
    SOURCE_PENDING = "SOURCE_PENDING"
    #: a real sheet reading multiplied through the rig's stature, or
    #: otherwise resting on a non-reference input. Honest evidence,
    #: never a reference pixel.
    DERIVED = "DERIVED"
    #: an authored band. No image behind it, and in some cases none
    #: can exist.
    PRIOR_ONLY = "PRIOR_ONLY"
    #: two design authorities disagree, or a prior contradicts a sheet
    #: reading. Escalates; never midpointed.
    CONFLICTED = "CONFLICTED"
    #: nothing in the asset set shows it at all.
    UNGROUNDED = "UNGROUNDED"


def _f(**kw) -> dict:
    """One feature verdict, with the authority and gate columns
    COMPUTED rather than asserted.

    A row cannot claim to be gate-eligible; it declares its origin,
    its views and its confidence, and `gate_eligible` decides — the
    same separation `rc1g.pixel_targets._target` enforces.
    """
    views = tuple(LimbViewId(v) for v in kw.get("views", ()))
    region = LimbRegion(kw["region"])
    origin = Origin(kw["origin"])
    confidence = Confidence(kw["confidence"])
    authority_source = AuthoritySource(kw["authority_source"])
    pose = PoseClass(kw.get("pose", PoseClass.REST))

    if views:
        authority = max(
            (authority_of(v, region) for v in views),
            key=lambda a: (a is Authority.PRIMARY,
                           a is Authority.SUPPORTING))
    else:
        authority = Authority.SUPPORTING

    eligible, why_not = gate_eligible(
        origin=origin, authority=authority, confidence=confidence,
        camera_status=None)
    comparable, why_not_cmp = rest_form_comparable(
        authority_source=authority_source, pose=pose,
        authority=authority, confidence=confidence)

    grounding = Grounding(kw["grounding"])
    # The one consistency rule this table enforces on itself: a row
    # may not be called REFERENCE_GROUNDED unless the gate agrees.
    if grounding is Grounding.REFERENCE_GROUNDED and not eligible:
        raise LimbRefError(
            f"{kw['id']!r} claims REFERENCE_GROUNDED but "
            f"gate_eligible refuses it: {why_not}")
    if eligible and grounding in (Grounding.PRIOR_ONLY,
                                  Grounding.UNGROUNDED):
        raise LimbRefError(
            f"{kw['id']!r} is {grounding.value} yet passes "
            f"gate_eligible; one of the two is wrong")
    if (grounding is Grounding.MEASURABLE_UNMEASURED
            and confidence is not Confidence.UNKNOWN):
        raise LimbRefError(
            f"{kw['id']!r} is MEASURABLE_UNMEASURED but carries "
            f"{confidence.value} confidence; an unmeasured quantity "
            f"is not a weak measurement")

    # `rc1g.pixel_targets.Authority` says SUPPORTING "may corroborate,
    # but may not solely source a gate target". `gate_eligible` does
    # not enforce that — it only refuses RESTRICTED_DIAGNOSTIC — so
    # the condition is computed here and surfaced, rather than being
    # left to a reader to notice.
    kw["sole_supporting_source"] = bool(
        views and all(authority_of(v, region) is Authority.SUPPORTING
                      for v in views))

    kw.update({
        "region": region, "views": views, "origin": origin,
        "confidence": confidence, "authority": authority,
        "authority_source": authority_source, "pose": pose,
        "grounding": grounding, "gate_eligible": eligible,
        "rest_form_comparable": comparable,
        "basis": Basis(kw["basis"]), "plane": Plane(kw["plane"]),
    })
    if why_not:
        kw["not_gate_eligible_because"] = why_not
    if why_not_cmp:
        kw["not_rest_form_comparable_because"] = why_not_cmp
    return kw


_FRONT = (LimbViewId.SHEET_FRONT_ARM_R, LimbViewId.SHEET_FRONT_ARM_L)
_BACK = (LimbViewId.SHEET_BACK_ARM_R, LimbViewId.SHEET_BACK_ARM_L)
_PROFILE = (LimbViewId.SHEET_PROFILE_ARM_L,)


LIMB_FEATURES: tuple[dict, ...] = (

    # ---- shoulder / deltoid -----------------------------------------
    _f(
        id="shoulder_bideltoid_over_stature",
        region=LimbRegion.SHOULDER,
        quantity="deltoid surface to deltoid surface, as a fraction "
                 "of crown stature",
        current_value=0.3067,
        current_value_source=_R10 + " section 3",
        basis=Basis.RATIO, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="a lateral span over a vertical span, both read in the "
            "same view. 196-200 px across luminance thresholds "
            "60-120, on BOTH arms, with the outermost pixel verified "
            "as skin rather than vest (" + _R10 + " sections 3 and "
            "11). Dimensionless, so it never touches the rig.",
        note="the 534 mm form of the same number is DERIVED — see "
             "shoulder_bideltoid_mm.",
    ),
    _f(
        id="shoulder_bideltoid_mm",
        region=LimbRegion.SHOULDER,
        quantity="deltoid surface to deltoid surface, millimetres",
        current_value=534.2,
        current_value_source=_R10 + " section 3",
        basis=Basis.WORLD_M, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.DERIVED,
        why="200 px x 2.67083 mm/px, and 2.67083 is 1741.38/652 — "
            "the RIG's crown stature over a sheet span. The "
            "millimetre has touched a rig constant, so it is DERIVED "
            "and not gate-eligible as a reference pixel. Use "
            "shoulder_bideltoid_over_stature to gate and multiply "
            "afterwards.",
    ),
    _f(
        id="deltoid_cap_depth",
        region=LimbRegion.DELTOID,
        quantity="joint axis to lateral skin, horizontal",
        current_value=97.0,
        current_value_source=_R10 + " section 5.1",
        basis=Basis.WORLD_M, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary", "master_renders"),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.CONFLICTED,
        why="(bideltoid - joint separation) / 2, and the joint "
            "separation is the soft half of the sheet: " + _R10 +
            " section 3b gives a supported range of 310-380 mm and "
            "rates it 'moderate'. 97.0 mm is the value at the chosen "
            "340 mm, not a measurement.",
        conflict="sourcelock.AUTHORITY_CONFLICTS/"
                 "sheet_vs_master_arm_volume — the approved original "
                 "appears to carry no cap at all. OBSERVED in "
                 "renders/front.png, not measured; the measurement "
                 "is recipe job `deltoid_circle_fit`.",
        blocked_by=("glenohumeral joint separation",
                    "an unmeasured master"),
    ),
    _f(
        id="deltoid_crest_radius",
        region=LimbRegion.DELTOID,
        quantity="cap radius perpendicular to the arm axis at s=0.00",
        current_value=88.4,
        current_value_source=_R10 + " section 5.3",
        basis=Basis.WORLD_M, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.DERIVED,
        why="the underlying circle fit is the best single piece of "
            "limb evidence on the sheet — 24 contour points, radius "
            "40.21 px, rms residual 0.62 px, max 1.45 px. In PIXELS "
            "that fit is a reference measurement. In millimetres it "
            "has gone through the stature scale, so it is DERIVED.",
        defect_found="the annotation carries the WRONG ANATOMICAL "
                     "SIDE. " + _R10 + " section 3b calls it 'the "
                     "left deltoid' and places its centre at x=114.64 "
                     "px. The front figure's midline is x=173.0 "
                     "(surfaces 75 and 271 at the joint row), so "
                     "114.64 is 58 px VIEWER-LEFT of the midline, "
                     "which in a frontal view is the character's "
                     "RIGHT. The VALUE is unaffected — a radius is "
                     "sideless — but the record cannot be used as a "
                     "side-carrying annotation, which is exactly the "
                     "defect rc1g.contracts rule 2 exists to catch.",
    ),
    _f(
        id="axilla_shape",
        region=LimbRegion.AXILLA,
        quantity="the armpit surface between torso and upper arm",
        current_value=None,
        current_value_source="no contract names it",
        basis=Basis.RATIO, plane=Plane.FRONTAL,
        views=(), sources=("master_raw_audit",),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.UNKNOWN,
        grounding=Grounding.UNGROUNDED,
        why="the vest covers it in both coronal figures, the arm "
            "covers it in the profile, and the approved original "
            "cannot be posed to open one — raw_model_audit.json "
            "records armatures 0. NO VIEW IS GRANTED THIS REGION.",
        blocked_by=("the vest", "no rig on the approved original"),
    ),

    # ---- upper arm ---------------------------------------------------
    _f(
        id="upper_arm_lateral_station_radii",
        region=LimbRegion.UPPER_ARM,
        quantity="lateral half-width at stations s=0.00..0.40",
        current_value="88.4 / 82.1 / 73.0 / 71.0 / 73.0 / 68.5 / "
                      "61.0 / 54.3 / 50.5 mm",
        current_value_source=_R10 + " section 5.3",
        basis=Basis.WORLD_M, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.DERIVED,
        why="traced off the front silhouette, which is real evidence, "
            "then converted through the stature scale. " + _R10 +
            " section 11 rates s=0.35-0.70 'good' (unoccluded) and "
            "s=0.15-0.30 'moderate' — the armband relief was removed "
            "at 2 px = 5.3 mm and the biceps maximum survives that "
            "correction.",
        note="the RATIOS between these stations are the "
             "gate-eligible form: see biceps_over_supracondylar.",
    ),
    _f(
        id="biceps_over_supracondylar",
        region=LimbRegion.UPPER_ARM,
        quantity="station radius at s=0.20 over the minimum at s=0.40",
        current_value=1.45,
        current_value_source=_R10 + " section 5.3",
        basis=Basis.RATIO, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="two radii in one view, in one plane, at MEASURED "
            "confidence — the ratio is dimensionless and never "
            "touches the stature scale. This is the number that "
            "distinguishes an arm from a tube: a tube has it at "
            "1.00, and no gain coefficient can move it.",
    ),
    _f(
        id="deltoid_over_supracondylar",
        region=LimbRegion.UPPER_ARM,
        quantity="crest radius at s=0.00 over the minimum at s=0.40",
        current_value=1.75,
        current_value_source=_R10 + " section 5.3",
        basis=Basis.RATIO, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="dimensionless, one view, one plane. Like "
            "biceps_over_supracondylar it is 1.00 on a tube.",
        note="the CONFLICTED deltoid_cap_depth does not infect this "
             "row: the ratio is a silhouette property and does not "
             "need the glenohumeral joint. It is the form in which "
             "the deltoid question can be gated at all.",
    ),
    _f(
        id="triceps_belly",
        region=LimbRegion.UPPER_ARM,
        quantity="a posterior mass at s=0.20, separate from the "
                 "biceps, with a lateral groove between them",
        current_value=None,
        current_value_source=_R11 + " TRICEPS row (which carries the "
                                    "paired biceps number, not an "
                                    "observation of a triceps)",
        basis=Basis.RATIO, plane=Plane.SAGITTAL,
        views=_BACK + _PROFILE, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.UNKNOWN,
        grounding=Grounding.MEASURABLE_UNMEASURED,
        why=_R11 + " records the reference as SILENT here and " + _R10
            + " section 5.3 lists the posterior belly as a SHAPE "
              "REQUIREMENT rather than a measurement. BOTH VERDICTS "
              "WERE REACHED WITHOUT OPENING THE BACK VIEW. Turnaround "
              "figure 3 shows the posterior arm directly and is "
              "granted PRIMARY here. The verdict is therefore "
              "PARTIALLY OVERTURNED: a triceps mass is measurable, it "
              "has not been measured, and the value in the table is "
              "still the paired biceps number rather than an "
              "observation.",
        action="measure it. The crop, the datum and the scale "
               "cross-check are all in factory.limbref.views; this "
               "lane specified the instrument and did not run it.",
    ),

    # ---- elbow -------------------------------------------------------
    _f(
        id="elbow_fraction",
        region=LimbRegion.ELBOW,
        quantity="upper-arm length as a fraction of the "
                 "shoulder-to-wrist chain",
        current_value=0.55,
        current_value_source=_R10 + " sections 5.2 and 7",
        basis=Basis.RATIO, plane=Plane.VERTICAL,
        views=(), sources=("sheet_primary",),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.CONFLICTED,
        why="the sheet reads 0.45-0.49 and the spec keeps 0.55. "
            + _R10 + " section 5.2 says so in as many words and "
            "section 11 rates elbow position 'low, +/-0.05'. 0.55 is "
            "the declared target of both body profiles and a gate "
            "that currently passes.",
        conflict="sourcelock.AUTHORITY_CONFLICTS/"
                 "sheet_vs_prior_elbow_fraction",
        blocked_by=("the glenohumeral joint is an interior point that "
                    "no silhouette or render recovers",),
        note="the value is not the defect. " + _R10 + " declared the "
             "contradiction openly and refused to move a cleared "
             "gate on soft evidence, which was right. The defect is "
             "that nothing downstream carries the declaration, so "
             "0.55 is consumed as though it were reference-grounded. "
             "Declare it ANATOMY_PRIOR permanently and carry the "
             "0.45-0.49 beside it.",
    ),
    _f(
        id="elbow_supracondylar_minimum",
        region=LimbRegion.ELBOW,
        quantity="the narrowest point of the upper arm, s=0.40",
        current_value=50.5,
        current_value_source=_R10 + " section 5.3",
        basis=Basis.WORLD_M, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.DERIVED,
        why="unoccluded contour, rated 'good' by " + _R10 + " section "
            "11 — but in millimetres, through the stature scale. The "
            "ratio forms are gate-eligible; this is not.",
    ),
    _f(
        id="elbow_epicondyle_width",
        region=LimbRegion.ELBOW,
        quantity="epicondylar half-width at s=0.45",
        current_value=54.4,
        current_value_source=_R10 + " section 5.3",
        basis=Basis.WORLD_M, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.DERIVED,
        why="same as the supracondylar row: real contour, converted "
            "through a rig constant.",
    ),

    # ---- forearm -----------------------------------------------------
    _f(
        id="forearm_belly_over_wrist",
        region=LimbRegion.FOREARM,
        quantity="flexor belly radius at s=0.55 over the wrist radius",
        current_value=1.85,
        current_value_source=_R10 + " section 5.3",
        basis=Basis.RATIO, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.DERIVED,
        why="dimensionless, and it WOULD be reference-grounded except "
            "for its denominator: the wrist radius is not visible in "
            "any view. " + _R10 + " section 11 records it as 'taken "
            "from the cuff's narrowest span less its thickness'. A "
            "ratio is only as grounded as its weakest input, which is "
            "`weakest_origin`'s whole job.",
        blocked_by=("the wrist cuff",),
    ),
    _f(
        id="forearm_flexor_belly_height",
        region=LimbRegion.FOREARM,
        quantity="the height of the forearm's radius maximum, as a "
                 "fraction of stature",
        current_value=0.6135,
        current_value_source=_R10 + " section 3",
        basis=Basis.RATIO, plane=Plane.VERTICAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="a height over a height, in one view, on an unoccluded "
            "contour. That the flexor mass is PROXIMAL is the shape "
            "fact that matters and this is the number that carries "
            "it.",
    ),
    _f(
        id="forearm_extensor_prominence",
        region=LimbRegion.FOREARM,
        quantity="whether a separate extensor mass exists on the "
                 "dorsal face",
        current_value=None,
        current_value_source=_R11 + " FOREARM EXTENSOR MASS row: "
                                    "SILENT",
        basis=Basis.RATIO, plane=Plane.SAGITTAL,
        views=_BACK, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.UNKNOWN,
        grounding=Grounding.MEASURABLE_UNMEASURED,
        why="SILENT, like the triceps, was decided from the front and "
            "profile views only. The back view shows the extensor "
            "face and is granted PRIMARY. Measurable, unmeasured.",
        action="measure it in SHEET_BACK_ARM_R/L.",
    ),
    _f(
        id="forearm_ellipticity",
        region=LimbRegion.FOREARM,
        quantity="anterior-posterior depth as a fraction of lateral "
                 "width at s=0.55",
        current_value="0.80-0.85 (a '15-20% below' direction)",
        current_value_source=_R11 + " FOREARM EXTENSOR MASS row, "
                                    "explicitly 'conservative until "
                                    "sheet extensor callout exists'",
        basis=Basis.RATIO, plane=Plane.SAGITTAL,
        views=(), sources=("master_blend_0_1_0",),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.SOURCE_PENDING,
        why="a depth-over-width needs the profile and the front to be "
            "ONE calibrated camera, and they are not — the sheet's "
            "figures are painted independently. A matched-camera "
            "orthographic pair rendered from the approved original "
            "settles it and needs no posing.",
        action="recipe views `forearm_dorsal_l` and "
               "`forearm_lateral_l`.",
    ),

    # ---- wrist -------------------------------------------------------
    _f(
        id="anatomical_wrist_radius",
        region=LimbRegion.WRIST,
        quantity="the narrowest radius of the whole limb, s=1.00",
        current_value=36.5,
        current_value_source=_R10 + " section 5.3",
        basis=Basis.WORLD_M, plane=Plane.FRONTAL,
        views=(), sources=("sheet_primary", "master_component_map"),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.UNGROUNDED,
        why="EVERY WRIST IN THE ASSET SET IS INSIDE A CUFF, including "
            "the one in the panel captioned WRIST & HAND. " + _R10 +
            " section 11 records the value as the cuff's narrowest "
            "span less its thickness — a measurement of a bracelet, "
            "corrected by an assumption about how proud it sits. And "
            "the approved original cannot rescue it: "
            "component_map.json records ONE object welded to a single "
            "closed shell at 1 micron, so the cuff is not a hideable "
            "object and the arm surface beneath it may not exist at "
            "all.",
        blocked_by=("the wrist cuff, in the artwork",
                    "the wrist cuff, welded into the master's mesh"),
        note="NO VIEW IS GRANTED THIS REGION, AND NOW NO RENDER "
             "CARRIES IT EITHER: across Z2-R's thirteen "
             "matched-camera frames the region `wrist` appears in "
             "no frame's region list at all. That is not an "
             "omission to correct — the cuff is welded into "
             "the master's single closed shell at 1 micron, so "
             "there is no camera that sees the anatomical wrist "
             "and the surface beneath the cuff may not exist. "
             "36.5 mm is therefore an authored design decision "
             "and must be recorded as one. Whether it is "
             "PERMANENTLY so is Gary's call and is not asserted "
             "here: the alternative — somebody draws a bare "
             "wrist — is a commission, not an impossibility.",
    ),
    _f(
        id="wrist_height_over_stature",
        region=LimbRegion.WRIST,
        quantity="wrist height above the sole, as a fraction of "
                 "stature",
        current_value=0.4908,
        current_value_source=_R10 + " section 3",
        basis=Basis.RATIO, plane=Plane.VERTICAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="the CUFF'S LOWER EDGE, read as a height ratio in one "
            "view, rated 'high, +/-3 px'. Note what this row is and "
            "is not: the wrist's POSITION is grounded and the wrist's "
            "SHAPE is not. The chain length derivation rests on this "
            "row, which is why " + _R10 + " section 5.2 survives "
            "every joint assumption.",
    ),

    # ---- palm --------------------------------------------------------
    _f(
        id="palm_length_over_stature",
        region=LimbRegion.PALM,
        quantity="wrist to knuckle, as a fraction of stature",
        current_value=0.0706,
        current_value_source=_R10 + " section 3 (0.4908 - 0.4202)",
        basis=Basis.RATIO, plane=Plane.VERTICAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="two landmark heights in one view. Independently "
            "corroborated: 46 px x 2.67083 = 122.9 mm against the "
            "rig's LeftHand bone at 122.998 mm, agreement 0.1 mm. "
            "The palm was never the problem.",
    ),
    _f(
        id="palm_width_and_depth",
        region=LimbRegion.PALM,
        quantity="palm breadth and dorsal-palmar depth",
        current_value="a '10-15% narrower, +8-12 mm arch' direction",
        current_value_source=_R11 + " PALM row",
        basis=Basis.RATIO, plane=Plane.SAGITTAL,
        views=(LimbViewId.SHEET_WRIST_HAND,),
        sources=("sheet_primary", "master_blend_0_1_0",
                 "retopo_boards_final"),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.SOURCE_PENDING,
        why="breadth is readable in the WRIST & HAND callout, but "
            "only as a fraction of the cuff's own width — the callout "
            "shares no landmark with the turnaround figures, so "
            "nothing converts a pixel in it to a millimetre. Depth "
            "needs the palmar surface, which appears in NO artwork.",
        action="recipe views `hand_dorsal_l` and `hand_palmar_l`, "
               "BOTH RENDERED by Z2-R and neither MEASURED. The "
               "palmar render was admissible — camera placement "
               "only, no posing — and the surface does exist in the "
               "master even though nobody drew it. Two things "
               "stand between those frames and this row: they are "
               "NOT REGISTERED in zyvrax-limb-source-lock.json, so "
               "`coverage.before_pass` refuses a stage that cites "
               "them; and their palmar ASSIGNMENT is itself "
               "DERIVED, from a measured medial normal, not "
               "confirmed by eye. Gary is the visual gate.",
    ),
    _f(
        id="palm_transverse_arch",
        region=LimbRegion.PALM,
        quantity="the transverse arch of the palm",
        current_value=8.29,
        current_value_source=_HAND + "#/anatomy_targets/preserve/"
                                     "transverse_arch_mm",
        basis=Basis.WORLD_M, plane=Plane.SAGITTAL,
        views=(), sources=("master_blend_0_1_0",),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.SOURCE_PENDING,
        why="an arch is a property of the palmar surface and the "
            "palmar surface is in no view on the sheet. The hand "
            "contract is honest about this: it marks the 8.29 mm "
            "`preserve` rather than `target`, i.e. keep what the mesh "
            "has, do not chase a number.",
        action="recipe view `hand_palmar_l`, RENDERED by Z2-R "
               "(2048x2048, 0.1206 mm/px, 0.30 m depth slab) and "
               "NOT MEASURED. It is also not registered in the "
               "source lock, so no stage may cite it yet. The "
               "8.29 mm arch stays an ANATOMY_PRIOR that the hand "
               "contract correctly marks `preserve` rather than "
               "`target`.",
    ),
    _f(
        id="mcp_knuckle_ridge",
        region=LimbRegion.PALM,
        quantity="a per-digit convex knuckle ridge on the dorsum, "
                 "readable AT REST",
        current_value="shape requirement, no number",
        current_value_source=_R10 + " section 5.4",
        basis=Basis.COUNT, plane=Plane.SAGITTAL,
        views=(LimbViewId.SHEET_WRIST_HAND,),
        sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="THE ONE THING THE WRIST & HAND CALLOUT ACTUALLY "
            "DELIVERS. The panel is the highest-magnification hand "
            "image in the asset set and it draws the MCP row as a "
            "visible convex ridge per digit, at rest, with extensor "
            "tendons running proximally from it. That is a "
            "qualitative fact read off sheet pixels under a PRIMARY "
            "grant, and it is the fact the candidate most obviously "
            "fails.",
    ),
    _f(
        id="extensor_tendons",
        region=LimbRegion.PALM,
        quantity="tendons visible on the dorsum, running proximally "
                 "from the knuckles",
        current_value="shape requirement, no number",
        current_value_source=_R10 + " section 5.4",
        basis=Basis.COUNT, plane=Plane.SAGITTAL,
        views=(LimbViewId.SHEET_WRIST_HAND,),
        sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="drawn plainly in the callout at the sheet's highest hand "
            "magnification.",
    ),

    # ---- digits ------------------------------------------------------
    _f(
        id="digit_count",
        region=LimbRegion.INDEX,
        quantity="how many digits the hand has",
        current_value=4,
        current_value_source=_HAND + "#/digit_count",
        basis=Basis.COUNT, plane=Plane.FRONTAL,
        views=_FRONT, sources=("sheet_primary", "banner_art_direction",
                               "master_renders",
                               "quest_frames_uningested"),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.DERIVED,
        why="one thumb plus three fingers, each ringed, is legible in "
            "SHEET_FRONT_ARM_R at 6x, corroborated in the art "
            "banner's splayed right hand and in the master's own "
            "hand render. It is DERIVED rather than REFERENCE_PIXEL "
            "for an honest reason: at 2.67083 mm/px a digit is about "
            "16 px wide in the turnaround, so the count rests on "
            "reading four ringed lobes at the edge of the view's "
            "resolution rather than on a clean silhouette. The CANON "
            "is what settles it — " + _HAND + " calls four digits "
            "permanent — and the canon is a decision, not a pixel. "
            "GARY MADE A NEW DECISION ON 2026-09-08: see "
            "`ruling` below. `current_value` still reports 4 because "
            "that is what the source it cites actually says today; "
            "the requirement is 5 and the contract edit is Phase 2.",
        note="the corroboration matters more than the origin here: "
             "four independent artefacts agree, including a CANDIDATE "
             "one, so the risk this row is wrong is very low. That "
             "corroboration is about what the OLD hand WAS, and it "
             "was never a statement about what the hand must BE.",
        ruling={
            "by": "Gary Barrios",
            "when_utc": "2026-09-08",
            "required_value": 5,
            "scope": "LORD ZYVRAX ONLY",
            "what": "digit_count is FIVE — thumb, index, middle, "
                    "ring, little — on both hands. Both hands are "
                    "rebuilt to the approved reference through the "
                    "head's generation method, not repaired.",
            "authority": "hand_rebuild_anchor_v1, sha256 c7448a93…, "
                         "registered in the source lock as "
                         "DESIGN_AUTHORITY / PRIMARY_FOR_HAND_FORM.",
            "supersedes": "the four-digit acceptance FOR THIS AVATAR. "
                          "docs/LB-PC1-PC-RETOPOLOGY.md records that "
                          "Gary amended the requirement from five to "
                          "four TO MATCH what the generated master "
                          "could produce — a concession to one "
                          "generation, not a decision about the "
                          "character.",
            "does_not_supersede": "Kairo, Gumbo, or the shared "
                                  "vrchat-humanoid-hand-4 / paw-4 "
                                  "archetypes, which three characters "
                                  "bind and which are untouched.",
            "conflict": "four_digit_acceptance_vs_five_digit_hand_"
                        "design, RESOLVED, in "
                        "zyvrax-limb-source-lock.json"
                        "#/authority_conflicts",
            "chronicle": "requirement:zyvrax-digit-count-five",
            "current_value_is_stale_until": (
                _HAND + " is edited to 5, which is Phase 2 and must "
                "not land before blender_scripts/builder/v2/"
                "skeleton2.py stops asserting "
                "FINGERS == _digit_names_from_anatomy() at import — "
                "editing the contract first raises AssertionError for "
                "Kairo, Gumbo and the whole v2 body builder."),
        },
    ),
    _f(
        id="digit_length_over_palm",
        region=LimbRegion.MIDDLE,
        quantity="longest digit over palm length",
        current_value=0.85,
        current_value_source=_R10 + " section 5.4",
        basis=Basis.RATIO, plane=Plane.VERTICAL,
        views=_FRONT, sources=("sheet_primary", "master_blend_0_1_0"),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.DERIVED,
        why="the sheet's digits measure 98.8 mm in VERTICAL "
            "PROJECTION and about 106.8 mm after an in-plane angle "
            "correction taken from the side view. A correction that "
            "crosses two independently-calibrated figures is not a "
            "within-view ratio. " + _R10 + " section 11 rates digit "
            "length 'moderate' and says the digits are foreshortened "
            "in every view; 0.85 deliberately UNDER-shoots the "
            "illustration.",
        note="the rig's current 0.47 is not a stylisation, it is half "
             "a hand. Nothing in this verdict softens that.",
    ),
    _f(
        id="digit_segment_ratios",
        region=LimbRegion.INDEX,
        quantity="proximal : intermediate : distal within one digit",
        current_value="preserved from the existing rig, scaled "
                      "x1.807",
        current_value_source=_R10 + " section 5.4",
        basis=Basis.RATIO, plane=Plane.VERTICAL,
        views=(), sources=("master_blend_0_1_0",),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.SOURCE_PENDING,
        why="the WRIST & HAND panel's own frame CROPS THE DIGITS "
            "below the proximal phalanges — no fingertip is in the "
            "sheet's only hand reference. In the turnaround figures a "
            "104.6 mm digit is about 39 px and one phalanx about 13 "
            "px. NO VIEW IS GRANTED THIS QUANTITY.",
        action="recipe views `hand_dorsal_l` and `hand_lateral_l` "
               "give segment lengths, and BOTH NOW EXIST — "
               "Z2-R rendered them at 0.1206 mm/px behind a 0.30 m "
               "depth slab. The blocker has MOVED, not cleared: "
               "from 'the view does not exist' to 'the view "
               "exists, is NOT REGISTERED in the source lock, and "
               "nobody has measured it'. Separability itself HAS "
               "been measured and the earlier fusion observation "
               "is refuted: six consecutive sections at d = +0.025 "
               "to +0.050 m each give FOUR clusters at a 2 mm "
               "link, every cluster 123-231 points. The operational "
               "warning survives and is stronger than first "
               "stated: at d = +0.025 and +0.030 a 4 mm link "
               "returns ONE cluster, so any downstream weld, merge "
               "or proximity tolerance above about 4 mm reads this "
               "hand as COMPLETELY fused near the knuckles. The "
               "sweep is single-sided — recon.hands.R has no "
               "digit_separability key at all.",
        blocked_by=("the callout's own frame", "view resolution"),
    ),
    _f(
        id="digit_taper",
        region=LimbRegion.MIDDLE,
        quantity="each digit narrows proximal to distal",
        current_value="shape requirement, no number",
        current_value_source=_R10 + " section 5.4",
        basis=Basis.RATIO, plane=Plane.FRONTAL,
        views=(LimbViewId.SHEET_WRIST_HAND,),
        sources=("sheet_primary", "master_blend_0_1_0"),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.SOURCE_PENDING,
        why="the callout shows proximal width and then the frame cuts "
            "the digit, so a taper needs a distal width nothing "
            "draws.",
        action="recipe view `hand_dorsal_l`, RENDERED by Z2-R and "
               "NOT MEASURED, and not registered in the source "
               "lock. A taper still needs a distal width, which "
               "the callout crops and which nobody has taken off "
               "the render.",
    ),
    _f(
        id="interdigit_web",
        region=LimbRegion.LITTLE,
        quantity="the height of the web between digits, relative to "
                 "the MCP row",
        current_value=None,
        current_value_source=_R11 + " WEBBING row carries a "
                                    "'reduce ~20-30%' DIRECTION read "
                                    "off CANDIDATE captures, not a "
                                    "reference reading",
        basis=Basis.RATIO, plane=Plane.FRONTAL,
        views=(LimbViewId.SHEET_WRIST_HAND,),
        sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.UNKNOWN,
        grounding=Grounding.MEASURABLE_UNMEASURED,
        why=_R11 + " marks the exact web height SILENT and it is "
                   "right that no MILLIMETRE exists. But the callout "
                   "does draw the web BELOW the MCP row rather than "
                   "fusing the digits, so the RELATIVE height is "
                   "measurable in the panel and has not been "
                   "measured.",
        action="measure the web apex height as a fraction of the "
               "MCP-row-to-panel-crop span in SHEET_WRIST_HAND.",
        note="CORRECTED. This note used to read that the master "
             "cannot corroborate the web because its own digits "
             "appear partially fused. That was an observation of a "
             "render by eye and it is refuted by measurement: four "
             "clusters at a 2 mm link across six consecutive "
             "sections. The master CAN corroborate this row. It "
             "still cannot SOURCE it — a generated view of "
             "the approved original is DERIVED_EVIDENCE and cannot "
             "drive a gate — and the sheet-side measurement "
             "this row names has not been taken, so the grounding "
             "is unchanged at MEASURABLE_UNMEASURED. Note also "
             "that any instrument with a merge tolerance above "
             "about 4 mm will read this hand as fused and will "
             "measure a web that is an artefact of its own "
             "tolerance.",
    ),

    # ---- thumb -------------------------------------------------------
    _f(
        id="thumb_opposition_intent",
        region=LimbRegion.THUMB,
        quantity="whether the thumb is MEANT to oppose and grip",
        current_value=True,
        current_value_source=_HAND + "#/thumb/opposable",
        basis=Basis.COUNT, plane=Plane.OBLIQUE_3D,
        views=(), sources=("banner_art_direction", "sheet_primary"),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.DERIVED,
        why="the art-direction banner draws the character's LEFT hand "
            "HOLDING A LIT JOINT between opposed digits. That is the "
            "only image in the asset set showing the thumb opposing "
            "anything, and nothing in this repository has ever cited "
            "it. It settles the DESIGN INTENT question with a yes. It "
            "is DERIVED and RESTRICTED_DIAGNOSTIC because the banner "
            "is stylised, in perspective, with no scale datum and no "
            "landmark shared with the turnaround sheet.",
    ),
    _f(
        id="thumb_trajectory",
        region=LimbRegion.THUMB,
        quantity="segment lengths, base position and opposition angle",
        current_value="Proximal 36.0 / Intermediate 19.3 / Distal "
                      "14.7 mm, base_f_fraction -0.336, opposition "
                      "50 deg",
        current_value_source=_HAND + "#/anatomy_targets",
        basis=Basis.WORLD_M, plane=Plane.OBLIQUE_3D,
        views=(), sources=(),
        origin=Origin.ANATOMY_PRIOR,
        authority_source=AuthoritySource.PRIOR,
        confidence=Confidence.ESTIMATED,
        grounding=Grounding.PRIOR_ONLY,
        why="THE CONTRACT SAYS SO ITSELF. " + _HAND +
            "#/anatomy_targets/justified_by reads 'derived from this "
            "hand's own ratios; opposition angle is a design choice', "
            "and opposition_authoring_justified_by reads 'design'. "
            "The thumb is absent from the WRIST & HAND callout "
            "entirely and is about 18 px long in the turnaround "
            "figures. NO VIEW IS GRANTED THIS REGION.",
        blocked_by=("the thumb is not in the hand callout",
                    "view resolution",
                    "no design authority may be posed"),
        note="NOTHING IN THE ASSET SET GROUNDS IT, AND NOTHING "
             "RENDERED SINCE HAS CHANGED THAT. Thumb opposition is "
             "largely a FUNCTIONAL requirement rather than a "
             "reference one: it is exercised by "
             "factory/motion/gates.py (thumb_opposition >= 30 deg, "
             "margin >= 4.0, flexion_plane >= 45 deg, the posed "
             "pinch gap) and by VRChat grip requirements. BUT "
             "WHETHER THAT MAKES ANATOMY_PRIOR THE PERMANENT "
             "ANSWER IS GARY'S RULING AND HE HAS NOT MADE IT. "
             "This row previously asserted the permanence itself; "
             "the assertion is withdrawn and the question is "
             "raised. GATE-Z1C-REFERENCE-COVERAGE-RECORD-2 carries "
             "thumb_trajectory as a DECLARED REFERENCE GAP and no "
             "ruling closes it. Until Gary rules, this stays a "
             "declared gap authored to the MINIMUM ANATOMICALLY "
             "NECESSARY and flagged in the matched visual packet, "
             "per ZYVRAX-AUTHORITY-HIERARCHY.md. It may NOT "
             "inherit the art-direction banner's authority: the "
             "banner establishes that the thumb OPPOSES, which is "
             "intent, and says nothing about segment lengths, base "
             "position or opposition angle, which is trajectory.",
    ),

    # ---- the chain ---------------------------------------------------
    _f(
        id="arm_chain_length",
        region=LimbRegion.UPPER_ARM,
        quantity="shoulder joint to wrist",
        current_value=495.0,
        current_value_source=_R10 + " section 5.2",
        basis=Basis.WORLD_M, plane=Plane.VERTICAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.DERIVED,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.DERIVED,
        why="millimetres, so DERIVED — but the strongest DERIVED row "
            "in the table. It rests on the wrist's HEIGHT rather "
            "than on resolving the joint, and " + _R10 + " section "
            "5.2 shows it lands in 484-499 mm across EVERY joint "
            "separation the sheet permits (311.7 to 443 mm). A value "
            "invariant across its own worst uncertainty is a "
            "different kind of number from one that is not.",
        note="the shipped 572.115 mm is outside that range by 73 mm "
             "at its most generous end.",
    ),
    _f(
        id="fingertip_height_over_stature",
        region=LimbRegion.MIDDLE,
        quantity="fingertip height above the sole, as a fraction of "
                 "stature",
        current_value=0.3635,
        current_value_source=_R10 + " section 3",
        basis=Basis.RATIO, plane=Plane.VERTICAL,
        views=_FRONT, sources=("sheet_primary",),
        origin=Origin.REFERENCE_PIXEL,
        authority_source=AuthoritySource.SHEET,
        confidence=Confidence.MEASURED,
        grounding=Grounding.REFERENCE_GROUNDED,
        why="a clear silhouette with the hands held clear of the "
            "pants, rated 'high, +/-3 px'. With "
            "wrist_height_over_stature this bounds total hand length "
            "without needing any digit to be individually resolvable.",
    ),
)


# ---------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------


def feature(feature_id: str) -> dict:
    for f in LIMB_FEATURES:
        if f["id"] == feature_id:
            return f
    raise LimbRefError(f"{feature_id!r} is not a registered limb "
                       f"feature")


def features_by_grounding(grounding: Grounding) -> tuple[dict, ...]:
    grounding = Grounding(grounding)
    return tuple(f for f in LIMB_FEATURES
                 if f["grounding"] is grounding)


def features_for_region(region: LimbRegion) -> tuple[dict, ...]:
    region = LimbRegion(region)
    return tuple(f for f in LIMB_FEATURES if f["region"] is region)


REFERENCE_GROUNDED_FEATURES: tuple[str, ...] = tuple(
    f["id"] for f in LIMB_FEATURES
    if f["grounding"] is Grounding.REFERENCE_GROUNDED)

#: The list the brief asked for by name: features for which NO
#: reference authority exists. Palm construction and thumb opposition
#: are on it, as predicted.
NO_AUTHORITY_EXISTS: tuple[str, ...] = tuple(
    f["id"] for f in LIMB_FEATURES
    if f["grounding"] in (Grounding.UNGROUNDED, Grounding.PRIOR_ONLY))


def verdict_table() -> tuple[dict, ...]:
    """The per-feature coverage verdict, flattened for a report."""
    return tuple({
        "id": f["id"],
        "region": f["region"].value,
        "grounding": f["grounding"].value,
        "origin": f["origin"].value,
        "authority": f["authority"].value,
        "authority_source": f["authority_source"].value,
        "confidence": f["confidence"].value,
        "gate_eligible": f["gate_eligible"],
        "sole_supporting_source": f["sole_supporting_source"],
        "views": [v.value for v in f["views"]],
        "sources": list(f.get("sources", ())),
    } for f in LIMB_FEATURES)


#: Features whose ONLY views are SUPPORTING. They pass
#: `gate_eligible` — it refuses only RESTRICTED_DIAGNOSTIC — but
#: `Authority.SUPPORTING` says they may not SOLELY source a gate
#: target, so they are named rather than silently gated.
#:
#: All of them are landmark HEIGHTS on the front figure's silhouette.
#: The reason is structural and worth stating: a landmark height is a
#: property of the whole limb chain, and region-level authority cannot
#: express "the front view owns where the wrist IS but not what shape
#: it is". The grant was deliberately NOT widened to paper over that,
#: because widening it would also grant the front view wrist SHAPE,
#: which it cannot see at all.
SOLE_SUPPORTING_SOURCE_FEATURES: tuple[str, ...] = tuple(
    f["id"] for f in LIMB_FEATURES if f["sole_supporting_source"])
