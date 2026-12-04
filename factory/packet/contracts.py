"""The vocabulary this compositor adds, and the two seams it has to cross.

Everything already named elsewhere is IMPORTED, not restated:
`Comparability`, `Leg`, `LEG_ORDER`, `PanelKind`, `PanelState`,
`CameraMode` and `Authority` come from `factory.visualqa.contracts`;
`STRIKEABLE` / `REST_EQUIVALENT` / `BLOCKED_CONTRACT` /
`IMPOSSIBLE_NO_ARMATURE` come from `factory.motion.deformharness`. A
second spelling of a frozen enum is how two halves of a packet stop
agreeing, and this package is the half that composes both.

SEAM ONE — THE POSE ID IS SPELLED TWO WAYS, AND BOTH ARE CORRECT

`factory.visualqa.contracts.PoseId` spells the T-pose `t_pose`, because
Gary's ruling in `ZYVRAX-RULING-LOW-SHOULDER.md` lists it that way and
`data/legs.json` records every leg's `supplies_poses` against that enum.
`factory.motion.poseproof.POSE_SPECS` spells it `tpose`, because that is
the id of the pose table nobody wanted to type twice, and
`deformharness.BODY_POSES` therefore carries `tpose` too.

Neither is wrong and neither may be renamed here — `visualqa/` is owned
by `z-visual-qa` and `poseproof` by the pose lane. So the seam is
CROSSED EXPLICITLY, in one table, checked by a test that walks both
enums. A silent `.replace("_", "")` would work today and would stop
working the first time somebody adds `forward_raise_45`.

SEAM TWO — `supplies_poses` IS A BODY-POSE VOCABULARY ONLY

`PoseId` has six members and all six are body poses. Gary's five HAND
poses — `open_hand`, `fist`, `point`, `pinch`, `opposition` — are not in
it, so `legs.can_supply(leg_id, "fist")` is False for every leg in the
registry, including the two rigged ones that can obviously make a fist.

Taking that False at face value would mark all 30 hand panels IMPOSSIBLE
and quietly delete a third of Gary's packet. So `can_supply` is consulted
ONLY for poses it has a vocabulary for, and a hand pose falls through to
the question that actually decides it: does the leg have an armature, and
does any contract declare the axis the pose drives. That is
`deformharness.reachability`, which answers both.
"""

from __future__ import annotations

from enum import Enum

from factory.motion.deformharness import (
    BLOCKED_CONTRACT,
    BODY_POSES,
    BODY_VIEWS,
    HAND_POSES,
    HAND_VIEWS,
    IMPOSSIBLE_NO_ARMATURE,
    REST_EQUIVALENT,
    STRIKEABLE,
)
from factory.visualqa.contracts import (
    Authority,
    BriefRegion,
    CameraMode,
    Comparability,
    Leg,
    LEG_ORDER,
    LimbViewId,
    PanelKind,
    PanelState,
    PoseId,
    canonical_json,
    digest,
)

PACKET_CONTRACT_VERSION = "af-packet-contract-0.1.0"

__all__ = [
    "PACKET_CONTRACT_VERSION", "PacketDriverError",
    "Subject", "SUBJECT_VIEWS", "SUBJECT_POSES", "SUBJECT_REGIONS",
    "POSE_ID_TO_VISUALQA", "POSE_ID_FROM_VISUALQA", "as_visualqa_pose",
    "pose_has_visualqa_vocabulary",
    "Z2R_VIEW_FOR", "SHEET_VIEW_FOR", "SHEET_VIEW_CAVEAT",
    "Refusal", "REFUSAL_WHY", "CELLS_PER_LEG", "PANELS_TOTAL",
    # re-exported so a reader never has to decide which spelling a value
    # came from; there is one of each in this repository.
    "Authority", "BriefRegion", "CameraMode", "Comparability", "Leg",
    "LEG_ORDER", "LimbViewId", "PanelKind", "PanelState", "PoseId",
    "BODY_VIEWS", "HAND_VIEWS", "BODY_POSES", "HAND_POSES",
    "STRIKEABLE", "REST_EQUIVALENT", "BLOCKED_CONTRACT",
    "IMPOSSIBLE_NO_ARMATURE", "canonical_json", "digest",
]


class PacketDriverError(Exception):
    """A precondition of the 90-panel compositor was not met."""


class Subject(str, Enum):
    """What a cell is a picture OF. Not a region and not a view.

    `deformharness.Cell.subject` carries these two strings already; the
    enum exists so the rest of this package cannot typo one.
    """

    BODY = "body"
    HAND = "hand"


#: Which camera views belong to which subject.
SUBJECT_VIEWS: dict = {
    Subject.BODY: tuple(BODY_VIEWS),
    Subject.HAND: tuple(HAND_VIEWS),
}

#: Which poses belong to which subject.
SUBJECT_POSES: dict = {
    Subject.BODY: tuple(BODY_POSES),
    Subject.HAND: tuple(HAND_POSES),
}

#: WHICH REGIONS A SUBJECT'S PICTURE ACTUALLY CONTAINS.
#:
#: This is the table the rejected-leg routing runs on, and it is the one
#: judgement call in this module that is not read out of a committed
#: file. It is drawn conservatively: a whole-body view shows everything
#: from the shoulder girdle to the wrist, and a hand view shows the palm
#: and the four digits. `wrist` sits in the body set because a body view
#: contains it and a hand view is framed on the hand centroid.
#:
#: The consequence is deliberate and is the point: the BODY set spans
#: regions owned by TWO different rejected artefacts plus one region no
#: rejected artefact records at all, so an unfocused body cell cannot
#: name a single rejected leg and says so. See `routing.py`.
SUBJECT_REGIONS: dict = {
    Subject.BODY: (
        BriefRegion.SHOULDER, BriefRegion.DELTOID, BriefRegion.AXILLA,
        BriefRegion.BICEP, BriefRegion.TRICEP, BriefRegion.ELBOW,
        BriefRegion.FOREARM, BriefRegion.WRIST,
    ),
    Subject.HAND: (
        BriefRegion.PALM, BriefRegion.THUMB, BriefRegion.INDEX,
        BriefRegion.MIDDLE, BriefRegion.LITTLE,
    ),
}


# ---------------------------------------------------------------------
# seam one: the two pose spellings
# ---------------------------------------------------------------------

#: `poseproof` / `deformharness` id -> `visualqa.PoseId`. Explicit, because the
#: difference is one underscore in one entry and a mechanical rule would
#: be a rule nobody could see failing.
POSE_ID_TO_VISUALQA: dict = {
    "arms_down": PoseId.ARMS_DOWN,
    "tpose": PoseId.T_POSE,
    "abduction_90": PoseId.ABDUCTION_90,
    "forward_raise": PoseId.FORWARD_RAISE,
    "elbow_90": PoseId.ELBOW_90,
    "open_hand": PoseId.OPEN_HAND,
    "fist": PoseId.FIST,
    "point": PoseId.POINT,
    "pinch": PoseId.PINCH,
    "opposition": PoseId.OPPOSITION,
}

POSE_ID_FROM_VISUALQA: dict = {
    v.value: k for k, v in POSE_ID_TO_VISUALQA.items()}


def pose_has_visualqa_vocabulary(pose_id: str) -> bool:
    """Is this pose one `legs.can_supply()` can answer at all?

    The vocabulary now covers both body and hand poses. Whether the
    registry actually records the subject is a separate typed answer.
    """
    return str(pose_id) in POSE_ID_TO_VISUALQA


def as_visualqa_pose(pose_id: str) -> PoseId:
    """Cross the seam, or refuse loudly."""
    try:
        return POSE_ID_TO_VISUALQA[str(pose_id)]
    except KeyError:
        raise PacketDriverError(
            f"{pose_id!r} has no `visualqa.PoseId` spelling") from None


# ---------------------------------------------------------------------
# Gary's views -> the two things a panel needs to be framed and governed
# ---------------------------------------------------------------------

#: Gary's view -> the Z2-R camera whose RECIPE frames it, or None.
#:
#: MEASURED, not assumed. Z2-R built 13 cameras and every one of them is
#: a LIMB-scale frame: `arm_anterior_l` is 0.736 m of orthographic scale
#: on an arm, `shoulder_coronal_l` is 0.6 m on a shoulder joint. There is
#: no whole-body camera in the plan, so four of Gary's six views have no
#: grounded recipe to inherit and this table says None rather than
#: pointing them at the nearest limb camera.
#:
#: The two hand views map exactly, and that is not a coincidence: Gary's
#: `palm` and `back of hand` are the palmar and dorsal faces Z2-R already
#: rendered.
Z2R_VIEW_FOR: dict = {
    "front": None,
    "three_quarter": None,
    "side": None,
    "back": None,
    "palm": "hand_palmar_l",
    "back_of_hand": "hand_dorsal_l",
}

#: Gary's view -> the drawn sheet view that governs it. Every one of
#: Gary's six has a sheet view; what differs is the AUTHORITY that view
#: was granted, which `driver.py` reads live from
#: `factory.limbref.authority` rather than assuming from this table.
SHEET_VIEW_FOR: dict = {
    "front": LimbViewId.SHEET_FRONT_ARM_R,
    "three_quarter": LimbViewId.SHEET_TQ_ARM,
    "side": LimbViewId.SHEET_PROFILE_ARM_L,
    "back": LimbViewId.SHEET_BACK_ARM_L,
    "palm": LimbViewId.SHEET_WRIST_HAND,
    "back_of_hand": LimbViewId.SHEET_WRIST_HAND,
}

#: What a reader must be told about a sheet view before citing it under
#: one of Gary's captions. Absent from this table means no caveat.
SHEET_VIEW_CAVEAT: dict = {
    "three_quarter": (
        "the sheet's three-quarter arm is RESTRICTED_DIAGNOSTIC for "
        "EVERY region — `factory.limbref.authority` grants it nothing "
        "higher anywhere. It is in the board because Gary named the 3/4 "
        "view, and NOTHING may be cited from it: not a silhouette, not "
        "a proportion, not a width. This is the one of his four body "
        "views with no citable drawn authority at all."),
    "back_of_hand": (
        "the sheet carries exactly ONE hand drawing, and it is granted "
        "PRIMARY for `palm` only. Nothing in the authority contract "
        "declares which FACE of the hand it draws, so it may not be "
        "cited as a dorsal authority under this caption. It is shown "
        "because the alternative is a board with no drawn hand in it."),
}


# ---------------------------------------------------------------------
# the refusals
# ---------------------------------------------------------------------

class Refusal(str, Enum):
    """Why a panel or a row is not the comparison its caption implies.

    The first four are `deformharness`'s, re-exported by value so a
    reader of a board index sees one vocabulary. The rest are this
    package's, and each one exists because a specific alternative would
    have been a quiet lie.
    """

    #: the leg has no armature. Nothing to pose, in any pose, ever.
    IMPOSSIBLE_NO_ARMATURE = IMPOSSIBLE_NO_ARMATURE
    #: the pose drives an axis no contract declares.
    BLOCKED_CONTRACT = BLOCKED_CONTRACT
    #: the pose IS the rest frame; its ratio is 1.000 by construction.
    REST_EQUIVALENT = REST_EQUIVALENT
    #: the pose applies real channels and the frame differs from rest.
    STRIKEABLE = STRIKEABLE

    #: the cell's subject spans regions owned by more than one rejected
    #: artefact, so no single rejected leg belongs in its column.
    AMBIGUOUS_REJECTED_ROUTE = "AMBIGUOUS_REJECTED_ROUTE"
    #: no rejected artefact records a defect in this region at all.
    NO_REJECTED_ARTEFACT = "NO_REJECTED_ARTEFACT"
    #: no Z2-R camera frames this view, so no grounded recipe exists and
    #: this package will not invent one.
    UNGROUNDED_CAMERA_RECIPE = "UNGROUNDED_CAMERA_RECIPE"
    #: the camera was matched and the subject is not where it looks.
    FRAMING_INVALID = "FRAMING_INVALID"
    #: the drawn panel under this caption may not be cited.
    AUTHORITY_RESTRICTED = "AUTHORITY_RESTRICTED"
    #: the world-lock was asked for and cannot be granted until the two
    #: subjects' own anchors are measured, which needs the lease.
    LOCK_UNMEASURED = "LOCK_UNMEASURED"


REFUSAL_WHY: dict = {
    Refusal.AMBIGUOUS_REJECTED_ROUTE: (
        "there is no single 'the rejected build'. Three artefacts were "
        "rejected for three different defects in three different "
        "regions, and this cell's subject spans more than one of them. "
        "Picking either would put one defect beside a candidate for the "
        "other, and a human comparing those panels would be comparing "
        "nothing. Narrow the cell to a region and the route is unique."),
    Refusal.NO_REJECTED_ARTEFACT: (
        "no rejected artefact records a defect in this region. The "
        "packet cannot show a defect going away where none was ever "
        "recorded, and it will not substitute an unrelated one."),
    Refusal.UNGROUNDED_CAMERA_RECIPE: (
        "every one of Z2-R's 13 cameras is a LIMB-scale frame, and this "
        "view is not one of them. A recipe invented here could not be "
        "checked against any committed frame — `board_render."
        "verify_recipe()` grounds every rule against a Z2-R number, and "
        "a rule with no frame to ground against is unfalsifiable. The "
        "render settings still transfer identically; the PLACEMENT does "
        "not, so a row on this view is camera-confounded and may carry "
        "gross silhouette and structure only."),
    Refusal.AUTHORITY_RESTRICTED: (
        "the drawn view under this caption is RESTRICTED_DIAGNOSTIC. "
        "Under `_gate_eligible` a restricted grant cannot drive a gate, "
        "and relabelling it upward is criterion 7 of the "
        "reference-grounding gate. It is shown, labelled, and cited by "
        "nothing."),
    Refusal.LOCK_UNMEASURED: (
        "a world-lock is GRANTED BY MEASUREMENT, never by label. The "
        "two subjects' own anchors for this view have not been measured "
        "because that needs the Blender lease. Until they are, the "
        "panel carries the REQUEST and not the grant."),
}


#: The arithmetic, stated once so a test can compare it against
#: `deformharness.cell_count()` rather than against a comment.
CELLS_PER_LEG = (len(BODY_VIEWS) * len(BODY_POSES)
                 + len(HAND_VIEWS) * len(HAND_POSES))
PANELS_TOTAL = CELLS_PER_LEG * len(LEG_ORDER)
