"""AF-R14 MATCHED VISUAL QA — the vocabulary, and the one rule it enforces.

WHY THIS PACKAGE EXISTS

The Factory compressed artwork into measurements at intake and then
stopped looking at the artwork. That is documented, not theoretical: a
`*_below_neck` reference mask class means "not my subject", so reference
authority was switched off at the neck by a file; and the manifest for
the lane that moved ~5,000 vertices pinned seven markdown files and zero
images, with `required_outputs` of two JSON files and no PNG. It
finished green having shown nobody anything.

So this package's product is a PICTURE PACKET for a human, and every
claim it can make about a picture is one of:

    MATCHED_COMPARABLE   two panels a human may judge against each
                         other, because camera, scale, pose, lighting
                         and framing are provably the same
    POSE_CONFOUNDED      the same anatomy in different poses; a
                         difference between them may not be called
                         anatomical drift
    FRAMING_INVALID      the camera was matched but the subject is not
                         where that camera looks
    NOT_COMPARABLE       different media entirely (drawn artwork beside
                         a render); the panel is AUTHORITY, not a match

THE ONE RULE

`Comparability.MATCHED_COMPARABLE` is the ONLY state from which anatomy
may be certified or rejected, and this package never produces a verdict
of its own — it produces a packet, states the comparability of every
panel in it, and stops. **Gary is the visual gate.** Nothing here
promotes, approves, or asks for a headset test.

WHAT IS DELIBERATELY NOT HERE

No Blender. Z3 holds the capacity-1 lease and is the only canonical
geometry author for this wave. This package prepares the exact job so
rendering starts the moment the lease is released, composes the boards
from whatever PNGs exist, and reports the rest as PENDING_RENDER rather
than inventing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from factory.rc1.contracts import canonical_json, digest, file_digest
from factory.limbref.authority import Authority
from factory.limbref.contracts import AuthoritySource, LimbRegion, LimbViewId, Side

VISUALQA_CONTRACT_VERSION = "af-visualqa-contract-0.1.0"

__all__ = [
    "VISUALQA_CONTRACT_VERSION",
    "VisualQAError", "CameraTransferError", "PanelError", "PacketError",
    "Leg", "LEG_ORDER", "PanelKind", "CameraMode", "PoseId", "POSE_ORDER",
    "RULING_POSES", "PoseSubject", "PoseSupplyVerdict", "PoseSupply",
    "PoseUnanswerableError", "ANSWERABLE_VERDICTS", "POSE_SUBJECT",
    "BODY_POSE_ORDER", "HAND_POSE_ORDER", "pose_subject",
    "poses_of_subject", "PanelState", "Comparability", "CERTIFIABLE",
    "GroundingState", "BriefRegion", "BRIEF_REGION_ORDER", "Aspect",
    # Re-exported so a reader of this package never has to decide which
    # of two same-named enums a value came from: there is one Authority
    # in this repository and it is `rc1g.pixel_targets.Authority`.
    "Authority", "AuthoritySource", "LimbRegion", "LimbViewId", "Side",
    "canonical_json", "digest", "file_digest",
]


class VisualQAError(Exception):
    """A matched-visual-QA precondition was not met."""


class CameraTransferError(VisualQAError):
    """A camera was reused on a subject it does not frame."""


class PanelError(VisualQAError):
    """A panel is malformed, or claims a comparability it did not earn."""


class PacketError(VisualQAError):
    """The packet would mislead the human who reads it."""


class Leg(str, Enum):
    """The three things Gary is shown, side by side, per region.

    Named for what they ARE to him, not for a build number: he is being
    asked "is the new one right", and that question needs the thing that
    was approved and the thing that was rejected in the same picture.
    """

    #: the approved original. Its LOOK was approved under
    #: GATE-LB-VR1-VISUAL, whose own wording is "approves the LOOK, and
    #: nothing else" — so it is authority for character continuity and
    #: surface character, NOT for muscular arm volume.
    ORIGINAL = "original"
    #: the thing that was rejected, and what it was rejected FOR. A
    #: packet without this leg cannot show that a defect went away.
    REJECTED = "rejected"
    #: the candidate under review. Never pre-labelled better.
    NEW = "new"


LEG_ORDER: tuple[Leg, ...] = (Leg.ORIGINAL, Leg.REJECTED, Leg.NEW)


class PanelKind(str, Enum):
    """What a panel is, which decides what may be claimed from it."""

    #: a render, produced under a camera recipe shared with its row.
    MATCHED = "matched"
    #: drawn reference artwork. It has no camera and can never be
    #: camera-matched to a render; it is in the board because Gary's
    #: ruling makes it PRIMARY for muscular silhouette, and a packet
    #: that omits the governing authority is not a QA packet.
    AUTHORITY = "authority"


class CameraMode(str, Enum):
    """How a panel's camera was obtained — the distinction the Z2-R
    manifest forces and that nothing in this repository had named.

    The Z2-R cameras are SUBJECT-ATTACHED. `arm_anterior_l`'s camera
    `up` vector is [-0.671293, 0.198672, 0.71407], which is byte-for-byte
    the master's own fitted arm axis in `recon.arms[L].axis.direction`,
    and every `target_m` is a recon landmark. Reusing those matrices on
    a differently-posed subject therefore points the camera at where the
    ORIGINAL's arm was, not at the candidate's.
    """

    #: the literal matrix, identical for every leg in the row. The only
    #: mode a `MATCHED_COMPARABLE` panel may use — and legal only when
    #: the legs share a pose AND a rest frame.
    WORLD_LOCKED = "world_locked"
    #: the same camera RECIPE (resolution, ortho scale, standoff, clip
    #: slab, the up/forward construction rule) re-derived from each
    #: leg's own recon. Frames the subject correctly and is NOT a
    #: matched camera; a row using it is confounded by construction.
    SUBJECT_RESOLVED = "subject_resolved"


class PoseId(str, Enum):
    """The poses. Five are Gary's ruling; the sixth is a measured fact.

    `docs/r14/ZYVRAX-RULING-LOW-SHOULDER.md`: "For every candidate,
    render identically: 1. arms down 2. T-pose 3. 90-degree abduction
    4. forward raise 5. elbow 90 degrees."

    `AS_AUTHORED` is not one of them and is not optional. The approved
    original records `armatures: 0`, and the limb authority contract
    REFUSES to pose it ("there is nothing to pose, and posing it would
    invent authority"). It can supply exactly one pose — the one it was
    generated in, measured at 44.433 deg (L) / 44.192 deg (R) of
    abduction with the elbow flexed 15.397 deg / 14.582 deg.
    """

    AS_AUTHORED = "as_authored"
    ARMS_DOWN = "arms_down"
    T_POSE = "t_pose"
    ABDUCTION_90 = "abduction_90"
    FORWARD_RAISE = "forward_raise"
    ELBOW_90 = "elbow_90"
    OPEN_HAND = "open_hand"
    FIST = "fist"
    POINT = "point"
    PINCH = "pinch"
    OPPOSITION = "opposition"


#: Ruling order, with the original's unposable pose first because it is
#: the one every other pose has to be compared against.
POSE_ORDER: tuple[PoseId, ...] = (
    PoseId.AS_AUTHORED,
    PoseId.ARMS_DOWN,
    PoseId.T_POSE,
    PoseId.ABDUCTION_90,
    PoseId.FORWARD_RAISE,
    PoseId.ELBOW_90,
)

#: The five Gary named, in his order, without the measured sixth.
RULING_POSES: tuple[PoseId, ...] = (
    PoseId.ARMS_DOWN,
    PoseId.T_POSE,
    PoseId.ABDUCTION_90,
    PoseId.FORWARD_RAISE,
    PoseId.ELBOW_90,
)

BODY_POSE_ORDER = RULING_POSES
HAND_POSE_ORDER: tuple[PoseId, ...] = (
    PoseId.OPEN_HAND,
    PoseId.FIST,
    PoseId.POINT,
    PoseId.PINCH,
    PoseId.OPPOSITION,
)


class PoseSubject(str, Enum):
    BODY = "body"
    HAND = "hand"
    UNPOSED = "unposed"


class PoseSupplyVerdict(str, Enum):
    SUPPLIES = "SUPPLIES"
    DOES_NOT_SUPPLY = "DOES_NOT_SUPPLY"
    UNRECORDED_SUBJECT = "UNRECORDED_SUBJECT"
    NOT_IN_VOCABULARY = "NOT_IN_VOCABULARY"


class PoseUnanswerableError(VisualQAError):
    pass


ANSWERABLE_VERDICTS = frozenset({
    PoseSupplyVerdict.SUPPLIES,
    PoseSupplyVerdict.DOES_NOT_SUPPLY,
})


@dataclass(frozen=True)
class PoseSupply:
    verdict: PoseSupplyVerdict
    subject: PoseSubject | None
    supplies: bool | None
    why: str
    recorded_subjects: tuple[PoseSubject, ...] = ()

    @property
    def answerable(self) -> bool:
        return self.verdict in ANSWERABLE_VERDICTS

    def __bool__(self) -> bool:
        if not self.answerable:
            raise PoseUnanswerableError(self.why)
        return bool(self.supplies)

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict.value,
            "subject": self.subject.value if self.subject else None,
            "answerable": self.answerable,
            "supplies": self.supplies,
            "why": self.why,
            "recorded_subjects": [row.value for row in self.recorded_subjects],
        }


POSE_SUBJECT: dict[PoseId, PoseSubject] = {
    PoseId.AS_AUTHORED: PoseSubject.UNPOSED,
    **{pose: PoseSubject.BODY for pose in BODY_POSE_ORDER},
    **{pose: PoseSubject.HAND for pose in HAND_POSE_ORDER},
}


def pose_subject(pose: PoseId | str) -> PoseSubject:
    return POSE_SUBJECT[PoseId(pose)]


def poses_of_subject(subject: PoseSubject | str) -> tuple[PoseId, ...]:
    want = PoseSubject(subject)
    return tuple(pose for pose in PoseId if POSE_SUBJECT[pose] is want)


class PanelState(str, Enum):
    """Whether the pixels exist yet."""

    #: the PNG exists and its sha256 is recorded.
    RENDERED = "rendered"
    #: the job is specified and the pixels do not exist. This lane holds
    #: no Blender lease, so most of the packet is legitimately here.
    PENDING_RENDER = "pending_render"
    #: this leg cannot supply this pose, and no amount of lease time
    #: changes that. The unrigged original in any posed row is the case.
    IMPOSSIBLE = "impossible"


class Comparability(str, Enum):
    """What a human may conclude from a row of panels."""

    MATCHED_COMPARABLE = "MATCHED_COMPARABLE"
    POSE_CONFOUNDED = "POSE_CONFOUNDED"
    FRAMING_INVALID = "FRAMING_INVALID"
    NOT_COMPARABLE = "NOT_COMPARABLE"


#: The whole point of the enum above. Anatomy may be certified or
#: rejected from exactly one member of it.
CERTIFIABLE: frozenset = frozenset({Comparability.MATCHED_COMPARABLE})


class GroundingState(str, Enum):
    """What reference a region was actually authored against.

    Distinct from `Authority`, which grades one (view, region) grant.
    This is the packet-level answer to "did anybody have a picture of
    this before it was modelled", and Gary's ruling in
    `ZYVRAX-AUTHORITY-HIERARCHY.md` requires it to be shown to him:
    regions with no primary view "do not block authoring provided they
    are ... flagged in the matched visual packet as reference-gap
    regions".
    """

    #: at least one PRIMARY view grants this region.
    GROUNDED = "GROUNDED"
    #: only generated views of an approved artefact support it. Under
    #: `_gate_eligible` a DERIVED value cannot drive a gate, so this is
    #: evidence for a human and never a gate input.
    DERIVED_ONLY = "DERIVED_ONLY"
    #: no authoritative source exists in the repository. Never quietly
    #: waived and never relabelled — relabelling an ANATOMY_PRIOR as a
    #: REFERENCE_PIXEL is criterion 7 of the reference-grounding gate.
    REFERENCE_GAP = "REFERENCE_GAP"


class Aspect(str, Enum):
    """Which face of a region a panel is about.

    Needed because the brief asks for `bicep` and `tricep` and the
    canonical `LimbRegion` has neither: both are `upper_arm`, and the
    limb authority contract's own grant notes forbid pooling them —
    "the back owns the POSTERIOR mass at a station (the triceps belly);
    the ANTERIOR mass at the same station is granted to
    sheet_front_arm_r and the two must not be pooled — they are
    different muscles". An aspect is how this package keeps them apart
    without inventing a region the rest of the repository does not have.
    """

    ANTERIOR = "anterior"
    POSTERIOR = "posterior"
    LATERAL = "lateral"
    #: the region is not decomposed by face.
    WHOLE = "whole"


class BriefRegion(str, Enum):
    """The twelve names the brief asks for, verbatim.

    `docs/r14/z-visual-qa.md`: "Map references to regions: shoulder,
    deltoid, bicep, tricep, elbow, forearm, wrist, palm, thumb, Index,
    Middle, Little."

    Two of them (`bicep`, `tricep`) are not `LimbRegion` members and one
    `LimbRegion` member (`axilla`) is not in the brief's list. The
    brief's list is not wrong, it is a human's list; `regions.py`
    resolves it onto the canonical set and adds `axilla` back, because
    axilla is one of the four REFERENCE GAPS the same brief requires to
    appear in the packet, and a gap that is not in the region map cannot
    be flagged in it.
    """

    SHOULDER = "shoulder"
    DELTOID = "deltoid"
    BICEP = "bicep"
    TRICEP = "tricep"
    ELBOW = "elbow"
    FOREARM = "forearm"
    WRIST = "wrist"
    PALM = "palm"
    THUMB = "thumb"
    INDEX = "index"
    MIDDLE = "middle"
    LITTLE = "little"
    #: NOT in the brief's twelve. Added by this package; see above.
    AXILLA = "axilla"


#: Proximal -> distal, matching `LIMB_REGION_ORDER`, with `axilla`
#: in its canonical position rather than appended.
BRIEF_REGION_ORDER: tuple[BriefRegion, ...] = (
    BriefRegion.SHOULDER,
    BriefRegion.DELTOID,
    BriefRegion.AXILLA,
    BriefRegion.BICEP,
    BriefRegion.TRICEP,
    BriefRegion.ELBOW,
    BriefRegion.FOREARM,
    BriefRegion.WRIST,
    BriefRegion.PALM,
    BriefRegion.THUMB,
    BriefRegion.INDEX,
    BriefRegion.MIDDLE,
    BriefRegion.LITTLE,
)
