"""AF-R14 LIMB REFERENCE CONTRACT — the vocabulary below the neck.

Mirrors `factory.rc1g.contracts` + the authority half of
`factory.rc1g.pixel_targets`, one region-set down the body. Where a
rule already exists it is IMPORTED, not copied. Where a rule exists but
only for head views, it is mirrored EXACTLY and the mirror is tested
against the original over the whole input cross-product
(`tests/unit/limbref/test_contracts.py`).

BRIEF CORRECTION, recorded because it changes an import line:
`docs/r14/z-reference.md` says to import `Authority` from
`factory.rc1g.contracts`. It is not there. `Authority`, `Plane`,
`AUTHORITY_GRANT`, `authority_of` and `_gate_eligible` all live in
`factory.rc1g.pixel_targets` (`:130`, `:236`, `:156`, `:195`, `:826`).
`Origin`, `Confidence`, `CameraStatus`, `Visibility` and `Side` are in
`rc1g.contracts` / `rc1.contracts` as the brief says.

THE ONE RULE THIS ADDS THAT THE HEAD NEVER NEEDED

    A BACK VIEW DOES NOT MIRROR.

`rc1g.contracts.viewer_side_of` answers only for FRONT views and says
"not-well-defined-in-this-view" for everything else, because no head
lane ever used the turnaround BACK figure — `rc1g.views.NOT_USED`
retired it for carrying no facial landmark. Below the neck the back
view is not optional: it is the ONLY view on the sheet that shows the
posterior arm, so it is the only possible source of triceps and
extensor evidence. And its handedness is the opposite of the front's:
standing behind the character, their left is on YOUR left.

Getting that backwards mirrors every posterior correction, and a
mirrored correction still improves a symmetric metric — the exact
failure mode `rc1g.contracts` rule 2 was written against. So the back
view's handedness is encoded, refused where undefined, and tested.
"""

from __future__ import annotations

import re
from enum import Enum

from factory.rc1.contracts import (
    Basis,
    Confidence,
    Region,
    ViewRole,
    digest,
    measurement,
)
from factory.rc1g.contracts import (
    CameraStatus,
    Origin,
    RC1GError,
    Side,
    Visibility,
    weakest_origin,
)
from factory.rc1g.pixel_targets import Authority, Plane

LIMBREF_CONTRACT_VERSION = "af-limbref-contract-0.1.0"

__all__ = [
    "LIMBREF_CONTRACT_VERSION", "LimbRefError", "LimbViewError",
    "LimbAnnotationError", "LimbRegion", "LIMB_REGION_ORDER",
    "LimbViewId", "LIMB_VIEW_ROLE", "BILATERAL_LIMB_VIEWS",
    "VIEW_SHOWS_SIDE", "limb_viewer_side_of", "gate_eligible",
    "limb_target", "unknown_limb_target", "SourceClass",
    "CoverageState", "AuthoritySource", "PoseClass",
    "rest_form_comparable", "DEFORMED_POSE_ACCEPTANCE",
    # re-exports, so a caller never has to reach past this module for a
    # rule that is shared with the head
    "Authority", "Basis", "CameraStatus", "Confidence", "Origin",
    "Plane", "Region", "Side", "ViewRole", "Visibility", "digest",
    "measurement", "weakest_origin",
]


class LimbRefError(RC1GError):
    """An AF-R14 limb-reference contract violation."""


class LimbViewError(LimbRefError):
    """A limb view was addressed incorrectly."""


class LimbAnnotationError(LimbRefError):
    """A limb target or coverage record is inconsistent."""


# ---------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------


class LimbRegion(str, Enum):
    """The regions AF-R14 attributes limb error to.

    Deliberately NOT members of `rc1.contracts.Region`: head regions
    and limb regions have different provenance, different views and a
    different gate history, and `Region` is frozen inside completed
    waves' input hashes. Kept parallel in shape so a reader who knows
    one knows the other.

    Ordered proximal -> distal, then thumb -> little, which is the
    order the arm chain is authored in and the order a correction
    worker must respect (digit scale BEFORE thumb re-solve, per
    `docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md` section 8).
    """

    SHOULDER = "shoulder"
    DELTOID = "deltoid"
    AXILLA = "axilla"
    UPPER_ARM = "upper_arm"
    ELBOW = "elbow"
    FOREARM = "forearm"
    WRIST = "wrist"
    PALM = "palm"
    THUMB = "thumb"
    INDEX = "index"
    MIDDLE = "middle"
    LITTLE = "little"


LIMB_REGION_ORDER: tuple[LimbRegion, ...] = (
    LimbRegion.SHOULDER,
    LimbRegion.DELTOID,
    LimbRegion.AXILLA,
    LimbRegion.UPPER_ARM,
    LimbRegion.ELBOW,
    LimbRegion.FOREARM,
    LimbRegion.WRIST,
    LimbRegion.PALM,
    LimbRegion.THUMB,
    LimbRegion.INDEX,
    LimbRegion.MIDDLE,
    LimbRegion.LITTLE,
)

#: The four-digit canon, stated where code can read it.
#: `contracts/hands/lord-zyvrax.json#/digit_count` is 4 and
#: `#/character/why` calls it permanent. A fifth digit is not a
#: stylisation choice this package may express.
DIGIT_REGIONS: tuple[LimbRegion, ...] = (
    LimbRegion.THUMB, LimbRegion.INDEX, LimbRegion.MIDDLE,
    LimbRegion.LITTLE,
)


# ---------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------


class LimbViewId(str, Enum):
    """The limb views AF-R14 measures.

    All are named crops of the same tracked PRIMARY concept sheet the
    head lanes used, so `rc1g.views.verify_sheet()` binds them all to
    one set of bytes. They are calibrated INDEPENDENTLY for the same
    reason the head views are: the sheet is AI-generated art and its
    painted figures are not guaranteed to share one physical camera.

    Sides in a view id are ANATOMICAL — the character's own — never
    "left of the picture".
    """

    #: turnaround figure 1, the character's RIGHT arm. The cleanest
    #: limb view on the sheet: its lateral contour has pure backdrop
    #: beside it for the whole acromion-to-fingertip band, and it is
    #: the arm `docs/r10` section 3b actually circle-fitted.
    SHEET_FRONT_ARM_R = "sheet_front_arm_r"
    #: turnaround figure 1, the character's LEFT arm. The mirror pair,
    #: used to corroborate a front reading, never to average with it.
    SHEET_FRONT_ARM_L = "sheet_front_arm_l"
    #: turnaround figure 2, the near (character's LEFT) arm. The only
    #: view carrying arm DEPTH — anterior/posterior contour, elbow
    #: projection, the flexor mass in profile.
    SHEET_PROFILE_ARM_L = "sheet_profile_arm_l"
    #: turnaround figure 3 (the BACK view), the character's LEFT arm.
    SHEET_BACK_ARM_L = "sheet_back_arm_l"
    #: turnaround figure 3, the character's RIGHT arm. Together with
    #: SHEET_BACK_ARM_L this is the ONLY posterior evidence that
    #: exists: triceps, the posterior deltoid head and the forearm
    #: extensor face appear in no other view.
    SHEET_BACK_ARM_R = "sheet_back_arm_r"
    #: turnaround figure 4, three-quarter. RESTRICTED_DIAGNOSTIC, for
    #: the same reason the head lane restricted it.
    SHEET_TQ_ARM = "sheet_three_quarter_arm"
    #: the DETAIL CALLOUTS strip's WRIST & HAND panel — the sheet's
    #: one dedicated hand reference, which no view in this repository
    #: has ever pointed at.
    SHEET_WRIST_HAND = "sheet_wrist_hand_callout"
    #: the lower half of the HEAD & SHOULDER CLOSE-UP panel. Taken so
    #: that what it supplies is a measurement rather than an
    #: assumption; see `views.LIMB_RESTRICTION_REASONS`.
    SHEET_CLOSEUP_SHOULDER = "sheet_closeup_shoulder"


LIMB_VIEW_ORDER: tuple[LimbViewId, ...] = (
    LimbViewId.SHEET_FRONT_ARM_R,
    LimbViewId.SHEET_FRONT_ARM_L,
    LimbViewId.SHEET_BACK_ARM_R,
    LimbViewId.SHEET_BACK_ARM_L,
    LimbViewId.SHEET_PROFILE_ARM_L,
    LimbViewId.SHEET_WRIST_HAND,
    LimbViewId.SHEET_CLOSEUP_SHOULDER,
    LimbViewId.SHEET_TQ_ARM,
)

#: Broad viewpoint per view, in the shared `ViewRole` vocabulary.
LIMB_VIEW_ROLE: dict = {
    LimbViewId.SHEET_FRONT_ARM_R: ViewRole.FRONT,
    LimbViewId.SHEET_FRONT_ARM_L: ViewRole.FRONT,
    LimbViewId.SHEET_PROFILE_ARM_L: ViewRole.PROFILE,
    LimbViewId.SHEET_BACK_ARM_L: ViewRole.BACK,
    LimbViewId.SHEET_BACK_ARM_R: ViewRole.BACK,
    LimbViewId.SHEET_TQ_ARM: ViewRole.THREE_QUARTER,
    LimbViewId.SHEET_WRIST_HAND: ViewRole.DETAIL,
    LimbViewId.SHEET_CLOSEUP_SHOULDER: ViewRole.DETAIL,
}

#: Which anatomical side a view shows, or None where the view shows
#: neither side unambiguously. A limb view is single-sided by
#: construction — an arm view is a crop around ONE arm — which is the
#: opposite of the head, where a frontal view shows a mirrored pair.
#: So there are no bilateral limb views, and asking one for a mirror
#: pair is an error rather than a reduced-confidence answer.
VIEW_SHOWS_SIDE: dict = {
    LimbViewId.SHEET_FRONT_ARM_R: Side.RIGHT,
    LimbViewId.SHEET_FRONT_ARM_L: Side.LEFT,
    LimbViewId.SHEET_PROFILE_ARM_L: Side.LEFT,
    LimbViewId.SHEET_BACK_ARM_L: Side.LEFT,
    LimbViewId.SHEET_BACK_ARM_R: Side.RIGHT,
    LimbViewId.SHEET_TQ_ARM: None,
    LimbViewId.SHEET_WRIST_HAND: None,
    LimbViewId.SHEET_CLOSEUP_SHOULDER: None,
}

BILATERAL_LIMB_VIEWS: frozenset = frozenset()


def limb_viewer_side_of(side: Side, view: LimbViewId) -> str:
    """Where an anatomical side APPEARS in a limb view.

    FRONT: the character faces the viewer, so its left is on the
    viewer's RIGHT — the same answer `rc1g.viewer_side_of` gives.

    BACK: the viewer stands behind the character and both face the
    same way, so the character's left is on the viewer's LEFT. This is
    the OPPOSITE of the front and is the whole reason this function
    exists; `rc1g.viewer_side_of` never had to answer it because the
    head lanes retired the back view.

    Everything else is refused with "not-well-defined-in-this-view",
    exactly as the head contract does. A profile shows one side and a
    three-quarter shows a rotation; neither has a left/right half of
    the picture that means anything.
    """
    view = LimbViewId(view)
    side = Side(side)
    role = LIMB_VIEW_ROLE[view]
    if role is ViewRole.FRONT:
        if side is Side.CENTRE:
            return "centre"
        return "viewer-right" if side is Side.LEFT else "viewer-left"
    if role is ViewRole.BACK:
        if side is Side.CENTRE:
            return "centre"
        return "viewer-left" if side is Side.LEFT else "viewer-right"
    return "not-well-defined-in-this-view"


def require_side_visible(side: Side, view: LimbViewId) -> None:
    """Refuse to read a side a view does not show.

    A limb crop is around ONE arm. Asking `SHEET_FRONT_ARM_R` for a
    left-side value would silently return the wrong arm's contour, and
    the two arms are NOT identical on this sheet (the vest occludes
    different amounts of each medial edge).
    """
    view = LimbViewId(view)
    side = Side(side)
    shown = VIEW_SHOWS_SIDE[view]
    if shown is None:
        raise LimbViewError(
            f"{view.value} does not establish an anatomical side; it "
            f"may not be asked for the character's "
            f"{side.name.lower()}")
    if side is not shown:
        raise LimbViewError(
            f"{view.value} shows the character's "
            f"{shown.name.lower()}; it may not be asked for the "
            f"character's {side.name.lower()}. A limb view is a crop "
            f"around one arm, and the two arms are occluded "
            f"differently by the vest.")


# ---------------------------------------------------------------------
# Source classes and coverage states
# ---------------------------------------------------------------------


class SourceClass(str, Enum):
    """What a registered visual artefact is ALLOWED to be.

    The distinction the source lock exists for. A picture of the
    finished avatar is not a picture of the design: it can prove a
    defect and it can never grant authority to one.
    """

    #: the artwork and the approved original. Controls rest-pose
    #: identity, silhouette, muscular volume, proportion, accessories
    #: and surface appearance.
    DESIGN_AUTHORITY = "DESIGN_AUTHORITY"
    #: reproducible evidence rendered FROM a DESIGN_AUTHORITY artefact
    #: with a declared camera. May drive source-versus-candidate
    #: rest-form comparison. It is derived evidence and NEVER new
    #: artistic authority.
    DERIVED_EVIDENCE = "DERIVED_EVIDENCE"
    #: a picture of a candidate build — a render, a board, a headset
    #: capture. Can only ever say what the candidate looks like.
    CANDIDATE_EVIDENCE = "CANDIDATE_EVIDENCE"
    #: registered so its absence is a decision rather than an
    #: oversight, and refused as a driver of geometry.
    EXCLUDED = "EXCLUDED"


class AuthoritySource(str, Enum):
    """WHICH design authority a value was read from.

    `Origin` already answers "sheet pixel, authored prior, or derived".
    It does NOT answer "which artefact", because the head only ever had
    one — the concept sheet. Below the neck Gary's binding split gives
    the approved original GLB/Blend authority over rest-pose identity,
    silhouette, muscular volume, proportions, accessories and surface
    appearance, so there are now TWO design authorities and they can
    disagree.

    This axis is added ALONGSIDE `Origin` rather than by widening it.
    Widening `REFERENCE_PIXEL` to mean "read off any design authority"
    would make a render of the master indistinguishable from a sheet
    pixel to every head-side reader that already consumes that token —
    which is criterion 7's failure with the labels swapped.
    """

    #: the tracked PRIMARY concept sheet
    SHEET = "SHEET"
    #: a matched-camera view rendered from the approved original.
    #: Reproducible source-derived evidence; NOT new artistic
    #: authority.
    APPROVED_ORIGINAL = "APPROVED_ORIGINAL"
    #: a render, board or headset capture of a candidate build. Can
    #: say what the candidate looks like and nothing else.
    CANDIDATE = "CANDIDATE"
    #: an authored band. `feline_anatomy`-style, or a hand contract's
    #: own `justified_by: design`.
    PRIOR = "PRIOR"


class PoseClass(str, Enum):
    """Whether the evidence shows the rest form or a deformation."""

    REST = "REST"
    DEFORMED = "DEFORMED"
    UNKNOWN = "UNKNOWN"


def rest_form_comparable(*, authority_source: AuthoritySource,
                         pose: PoseClass, authority: Authority,
                         confidence: Confidence
                         ) -> tuple[bool, list[str]]:
    """May this value drive a source-versus-candidate REST-FORM check?

    A separate predicate from `gate_eligible` on purpose. `gate_eligible`
    answers "is this a reference PIXEL that may drive a gate", and a
    render of the approved original is not one — it is `Origin.DERIVED`
    and always will be. But Gary's split explicitly grants the approved
    original authority over rest-pose identity, silhouette, muscular
    volume and proportion, so there has to be somewhere that authority
    is expressed. It is expressed here, narrowly, and never by relaxing
    the other rule.

    The refusals:

      * UNKNOWN carries no value — the same first refusal as the gate.
      * RESTRICTED_DIAGNOSTIC never becomes authoritative by changing
        which question is asked of it.
      * A CANDIDATE cannot be its own reference. This is the whole
        point of the source lock.
      * A PRIOR is not a source at all.
      * A DEFORMED pose of a design authority is REFUSED OUTRIGHT.
        Not down-weighted, refused: an original mesh may be fused or
        inadequately rigged, and the approved original here measurably
        is — `raw_model_audit.json` records `armatures: 0` and one
        `Mesh_0` with the jewellery welded in. Posing it would
        manufacture fist, pinch and opposition authority that nothing
        drew.
    """
    reasons: list[str] = []
    authority_source = AuthoritySource(authority_source)
    pose = PoseClass(pose)
    if Confidence(confidence) is Confidence.UNKNOWN:
        reasons.append("UNKNOWN carries no value")
    if Authority(authority) is Authority.RESTRICTED_DIAGNOSTIC:
        reasons.append(
            "authority is RESTRICTED_DIAGNOSTIC; a restricted view is "
            "not made authoritative by asking it a different question")
    if authority_source is AuthoritySource.CANDIDATE:
        reasons.append(
            "the value came from a CANDIDATE build; a candidate "
            "cannot be its own reference")
    if authority_source is AuthoritySource.PRIOR:
        reasons.append(
            "the value came from an authored PRIOR, which is not a "
            "source-side artefact at all")
    if pose is not PoseClass.REST:
        reasons.append(
            "pose is %s: deformed-pose acceptance is never a posed "
            "design authority. It combines candidate renders, "
            "anatomical constraints, deformation measurements and "
            "functional VRChat requirements." % pose.value)
    return (not reasons), reasons


#: The four things deformed-pose acceptance IS, stated where code can
#: read it, so "we rendered the original making a fist" can never be
#: mistaken for one of them.
DEFORMED_POSE_ACCEPTANCE: dict = {
    "rule": "Deformed-pose acceptance combines FOUR inputs and a "
            "posed design authority is not one of them.",
    "inputs": [
        "candidate renders in the pose under test",
        "anatomical constraints (joint limits, non-interpenetration, "
        "digit clearance)",
        "deformation measurements taken on the candidate rig",
        "functional VRChat requirements (grip, pointing, the "
        "thumb_opposition and pinch gates in factory/motion/gates.py)",
    ],
    "refused": "posing the approved original. Measured reason, not a "
               "precaution: the approved original's own audit "
               "(source-lock id `master_raw_audit`) records "
               "armatures 0 and mesh_objects 1, and its hand render "
               "(source-lock id `master_renders`) shows the digits "
               "APPEARING partially fused at their bases (observed, "
               "not measured). There is nothing to pose, and posing "
               "it would invent authority.",
}


class CoverageState(str, Enum):
    """A feature's or an image's state in the REFERENCE_COVERAGE gate.

    `NOT_APPLICABLE` always carries a reason. `UNMAPPED` is the state
    that fails the gate, and it is never silently promoted.
    """

    MAPPED = "MAPPED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNMAPPED = "UNMAPPED"


# ---------------------------------------------------------------------
# The gate rule — mirrored EXACTLY from rc1g.pixel_targets
# ---------------------------------------------------------------------

#: Why the three-quarter figure is restricted, transcribed unchanged
#: from `rc1g.pixel_targets.RESTRICTION_REASON` and then extended with
#: the limb-specific half. Kept as one string so a table edit cannot
#: lose the restriction.
TQ_RESTRICTION_REASON = (
    "Gary's visual gate (docs/rc1g/WAVE-B-R1-GATE.md) accepted the "
    "three-quarter camera as an instrument under RESTRICTED "
    "authority: its yaw is +80.000 deg AT_BOUND against a free anchor "
    "optimum of -24.35 deg, i.e. the prior is holding it, not the "
    "evidence. It is reported in full and is never authoritative. "
    "Below the neck the restriction is if anything stronger: at that "
    "yaw both arms are foreshortened by an unknown and unequal "
    "amount, so a limb length read there is a projection of a "
    "quantity nothing has calibrated.")


def gate_eligible(*, origin: Origin, authority: Authority,
                  confidence: Confidence,
                  camera_status: str | None,
                  restriction_reason: str = TQ_RESTRICTION_REASON
                  ) -> tuple[bool, list[str]]:
    """May this limb target drive a gate, and if not, why not.

    A byte-for-byte mirror of `rc1g.pixel_targets._gate_eligible`, in
    the same order, with the same four refusals and the same wording
    for the three that are not view-specific. Mirrored rather than
    imported because it is private to a module this lane may not edit
    and whose import surface is not a contract; the mirror is proved
    equivalent over the full input cross-product in
    `tests/unit/limbref/test_contracts.py`, which will fail the day
    the two drift apart.
    """
    reasons: list[str] = []
    if confidence is Confidence.UNKNOWN:
        reasons.append("UNKNOWN carries no value")
    if origin is not Origin.REFERENCE_PIXEL:
        reasons.append(
            "origin is %s: a value that touched a prior or a "
            "LOW_CONFIDENCE camera is not a reference pixel"
            % Origin(origin).value)
    if authority is Authority.RESTRICTED_DIAGNOSTIC:
        reasons.append(
            "authority is RESTRICTED_DIAGNOSTIC; " + restriction_reason)
    if camera_status == CameraStatus.EXCLUDED_FROM_METRIC_GATE.value:
        reasons.append(
            "the view's camera is EXCLUDED_FROM_METRIC_GATE, so "
            "nothing measured in it enters the gate set")
    return (not reasons), reasons


# ---------------------------------------------------------------------
# The target record — the SAME shape rc1g emits, one region-set down
# ---------------------------------------------------------------------

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


def limb_target(name, value, basis, *, view, region, origin, authority,
                confidence, rests_on, provenance, plane, source,
                authority_source, pose=PoseClass.REST,
                camera=None, side=Side.CENTRE, note=None,
                grant_note=None, extra=None) -> dict:
    """One limb target record.

    Extends `rc1.contracts.measurement` with exactly the fields
    `rc1g.pixel_targets._target` adds — `view_id`, `region`, `origin`,
    `authority`, `plane`, `side`, `gate_eligible`, `rests_on`,
    `camera_digest`, `camera_status` and the `not_gate_eligible_
    because` list — so the coverage gate, the head's controllers and
    any later comparator all read one tuple. The brief's instruction
    was to extend the existing record shape rather than invent one;
    this is that shape with `region` drawn from `LimbRegion`.
    """
    view = LimbViewId(view) if view is not None else None
    region = LimbRegion(region)
    origin = Origin(origin)
    authority = Authority(authority)
    confidence = Confidence(confidence)
    side = Side(side)
    if not _NAME_RE.match(name):
        raise LimbAnnotationError(
            f"limb target name {name!r} must be lower_snake_case, "
            f"2-64 chars")
    record = measurement(
        name, value, basis, confidence, source=source,
        provenance=provenance,
        view=LIMB_VIEW_ROLE[view] if view is not None else None,
        note=note)
    camera_status = (camera or {}).get("status")
    eligible, why_not = gate_eligible(
        origin=origin, authority=authority, confidence=confidence,
        camera_status=camera_status)
    comparable, why_not_comparable = rest_form_comparable(
        authority_source=authority_source, pose=pose,
        authority=authority, confidence=confidence)
    record.update({
        "view_id": view.value if view is not None else None,
        "region": region.value,
        "origin": origin.value,
        "authority": authority.value,
        "authority_source": AuthoritySource(authority_source).value,
        "pose": PoseClass(pose).value,
        "plane": Plane(plane).value,
        "side": side.value,
        "gate_eligible": eligible,
        "rest_form_comparable": comparable,
        "rests_on": sorted(rests_on),
        "camera_digest": (camera or {}).get("camera_digest"),
        "camera_status": camera_status,
    })
    if why_not:
        record["not_gate_eligible_because"] = why_not
    if why_not_comparable:
        record["not_rest_form_comparable_because"] = why_not_comparable
    if (origin is Origin.REFERENCE_PIXEL
            and authority_source is not AuthoritySource.SHEET):
        raise LimbAnnotationError(
            f"{name!r} claims Origin.REFERENCE_PIXEL with "
            f"authority_source {AuthoritySource(authority_source).value}. "
            f"REFERENCE_PIXEL means READ OFF THE CONCEPT SHEET — the "
            f"meaning rc1g.contracts.Origin gives it and the meaning "
            f"criterion 7 of the reference-grounding gate polices. A "
            f"value read anywhere else is DERIVED, however good the "
            f"source is.")
    if grant_note:
        record["grant_note"] = grant_note
    if extra:
        record.update(extra)
    return record


def unknown_limb_target(name, *, view, region, reason, blocking, basis,
                        plane, authority, source, origin=None,
                        authority_source=AuthoritySource.SHEET,
                        pose=PoseClass.REST,
                        side=Side.CENTRE, camera=None) -> dict:
    """A limb quantity the reference does not establish.

    Carries no value, names what blocked it, and is never backfilled
    from an anatomy prior. `origin` defaults to REFERENCE_PIXEL so
    that "the sheet was asked and could not answer" stays visibly
    different from "nobody asked the sheet".
    """
    record = limb_target(
        name, None, basis, view=view, region=region,
        origin=Origin.REFERENCE_PIXEL if origin is None else origin,
        authority=authority, confidence=Confidence.UNKNOWN,
        rests_on=blocking, camera=camera, plane=plane, side=side,
        source=source, authority_source=authority_source, pose=pose,
        provenance="not measurable: %s" % reason)
    record["blocked_by"] = sorted(blocking)
    record["unknown_reason"] = reason
    return record
