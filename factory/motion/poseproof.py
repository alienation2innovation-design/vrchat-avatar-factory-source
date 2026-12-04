"""A render labelled with a pose must PROVE the rig was posed.

WHY THIS EXISTS. `factory/motion/poseboards.py` closes with the words
*"Nothing. These are pictures."* — an honest disclaimer that also
describes the whole risk. A contact sheet has a row called "forward
raise"; nothing in the pipeline has ever compared the transforms in
that frame against the transforms in the rest frame. This repository
has shipped rest-pose renders labelled as poses, and a still image
cannot tell you which it is looking at.

So this module is not a pose table. The pose table is the easy half and
`blender_scripts/authoring/motion/arm_sweep.py::POSES` already had one.
This is the PROOF: given a rest baseline and a posed frame, decide
whether the named bones actually moved, and refuse the frame when they
did not.

FOUR THINGS IT DOES THAT A NAIVE CHECK DOES NOT.

  * POSITION ALONE IS BLIND TO A TWIST. `arm.pronation` rotates the
    forearm about local Y, and the anatomy contract records that
    "+/-Y does not move the wrist at all, because that is the bone's
    own length." A proof that only measured the driven bone's head and
    tail would report NOT_APPLIED for a pronation that worked
    perfectly. So each spec names WITNESS bones — the ones downstream
    that must move — separately from the bones it drives, and the
    verdict needs BOTH a rotation on every driven bone and a
    displacement on every witness.

  * ROTATION ALONE IS BLIND TO A DISCONNECTED CHAIN. A quaternion set
    on a pose bone whose child is parented elsewhere rotates nothing
    anybody can see. Hence the witness half.

  * REST-EQUIVALENCE IS DECLARED, NEVER INFERRED. This rig rests in a
    T-pose (`contracts/anatomy/lord-zyvrax.json:rest_pose.space ==
    "t_pose"`), so a T-pose frame is legitimately identical to rest.
    That frame is real and it is not proof of anything, so it gets its
    own verdict `REST_BY_DECLARATION` and can never be reported
    `APPLIED`. A pose that is rest-equivalent by accident — because
    its channels failed to resolve, or because somebody wrote an empty
    channel list — is NOT_APPLIED and is refused.

  * AN AXIS NOBODY DECLARED IS A REFUSAL, NOT A DEFAULT. `arm_sweep`
    already set this precedent for the elbow: `FLEXION` resolves
    through the anatomy contract and "a contract that declares none
    leaves the bone AT REST and the sample says so." The same rule is
    applied here to abduction, digit curl and thumb opposition. Three
    of the seventeen poses the brief asks for resolve to
    REFUSED_UNRESOLVED_AXIS on the contract as it stands today, and
    that refusal is the deliverable — it is what stops a T-pose being
    rendered under the caption "arms down".

    AND AN AXIS SOMEBODY DECLARED IS NOT THE SAME AS AN OBJECTIVE
    SOMEBODY DECLARED. `CURL` used to cite `digit_axis
    .elect_closing_axis` — a function, not a contract key — so the
    axis was refused when it was ABSENT but never checked when it was
    present, and which of that function's two objectives produced it
    belonged to the caller. On Lord Zyvrax the thumb's two candidates
    are 56.391 degrees apart, `fist` and `point` both drive one, and
    the frames they produce put the thumb tip 86.971 mm apart. CURL
    now resolves through `hands.digits[].curl_axis` and asserts the
    basis, exactly as OPPOSE does.

WHAT IT DELIBERATELY DOES NOT DO. It does not open Blender, does not
elect an axis by searching, and does not author a number the contracts
do not carry. `digit_axis.elect_closing_axis` already elects a digit's
closing axis from geometry and `sweep.mirror_pose` already mirrors a
rotation correctly; both are called rather than reimplemented.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Sequence

from factory.motion import digit_axis
from factory.motion import sweep as sweep_mod

SCHEMA_VERSION = "af-pose-proof/1"

# --------------------------------------------------------------------
# Thresholds
# --------------------------------------------------------------------
#
# DECLARED ONCE, WITH THE NUMBER THEY SIT BETWEEN. A threshold that was
# chosen to make something pass is not an instrument, so both of these
# are pinned against measurements already in the repository rather than
# against any frame this harness has seen.

#: A witness bone counts as MOVED when its world head or tail travels
#: at least this far from the rest baseline. The rig's declared mirror
#: tolerance is 0.01 mm (`hands.mirror_tolerance_mm`) and the rest-pose
#: mirror check has always reported 0.00000 mm, so positional noise on
#: this rig is three orders of magnitude below 1 mm. The smallest real
#: displacement any pose in the table produces is far above it: the
#: shallowest is `arm.elbow_15`, and even 15 degrees on a 256.761 mm
#: forearm swings the wrist 67 mm.
MOVED_MM = 1.0

#: A driven bone counts as ROTATED when its pose rotation differs from
#: the rest rotation by at least this angle. The rest-pose tolerance
#: the contract declares is 5.0 degrees and the question it settles is
#: "T-pose or the modelled A-pose, 23 degrees apart"; 0.5 degrees is an
#: order of magnitude below that and two orders below the smallest
#: authored channel in the table (15 degrees).
ROTATED_DEG = 0.5

#: Rounding for the RESOLVED digest. Resolved axis vectors are unit
#: vectors derived from Blender rest matrices, which arrive as float32
#: (relative precision ~1e-7). Six decimals sits above that noise floor
#: and far below any axis difference that means anything — one micro-
#: radian of direction is 0.26 mm at the fingertip of a 260 mm forearm
#: only if you multiply it by a quarter of a million.
AXIS_DECIMALS = 6

# --------------------------------------------------------------------
# Where a sample may be read from
# --------------------------------------------------------------------
#
# `pose.bones[...].head` is the EVALUATED position. `data.bones[...]
# .head_local` is the REST position and does not change when you pose
# the rig — a proof built on it reports NOT_APPLIED for every pose, or
# worse, reports APPLIED because somebody compared two rest reads of
# different bones. The source is therefore carried in the sample and
# checked, not assumed.

SOURCE_POSED = "pose.bones.head"
SOURCE_REST_DATA = "data.bones.head_local"

#: Sample sources a proof will accept. Anything else — including the
#: rest-data read — is refused before any arithmetic happens.
ACCEPTED_SOURCES = (SOURCE_POSED,)

#: The evaluation the sample must have come from. Reading a pose bone
#: off the un-evaluated object gives you the transform you just typed
#: in, not the transform constraints and drivers produced, so the
#: render and the measurement can disagree.
REQUIRED_EVALUATION = "depsgraph"

# --------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------

APPLIED = "APPLIED"
NOT_APPLIED = "NOT_APPLIED"
PARTIAL = "PARTIAL"
REST_BY_DECLARATION = "REST_BY_DECLARATION"
REFUSED_UNRESOLVED_AXIS = "REFUSED_UNRESOLVED_AXIS"
REFUSED_REST_SOURCE = "REFUSED_REST_SOURCE"
REFUSED_UNEVALUATED = "REFUSED_UNEVALUATED"
REFUSED_MISSING_BONE = "REFUSED_MISSING_BONE"
NOT_REVERTED = "NOT_REVERTED"

#: Verdicts under which a frame may carry its pose label. Everything
#: else is a picture of something the label does not describe.
#:
#: REST_BY_DECLARATION IS IN THIS LIST AND IS NOT PROOF. A declared
#: rest-equivalent pose is a legitimate frame — a T-pose row on a rig
#: that rests in a T-pose is exactly right — so it may be labelled. It
#: may not be counted as evidence that posing works, which is what
#: `proves_posing` is for.
LABELLABLE = (APPLIED, REST_BY_DECLARATION)

# --------------------------------------------------------------------
# Axes
# --------------------------------------------------------------------

CARDINAL = {"X": 0, "Y": 1, "Z": 2}

#: Axis names that resolve through a contract rather than naming a
#: local cardinal direction, and where each one is declared.
CONTRACT_AXES = {
    "FLEXION": {
        "cite": "arm_chains[].elbow_bend_axis",
        "what": "the local axis about which an elbow closes",
    },
    "ABDUCTION": {
        "cite": "arm_chains[].abduction_axis",
        "what": "the local axis about which the upper arm raises "
                "away from and lowers toward the body's side",
    },
    "CURL": {
        "cite": "hands.digits[].curl_axis",
        "what": "the hinge a digit flexes about, elected from bone "
                "heads and tails under the objective that contract "
                "key declares",
    },
    "OPPOSE": {
        "cite": "hands.digits[].opposition_axis",
        "what": "the axis that carries a thumb across the palm to "
                "meet another digit tip",
    },
}


@dataclass(frozen=True)
class Channel:
    """One authored rotation: which bone role, about what, how far.

    `axis` is either a local cardinal name or a CONTRACT_AXES key. It
    is never a vector here — a vector in the spec table would be an
    axis authored by whoever typed the table, and the entire point of
    the contract axes is that nobody gets to do that.
    """

    role: str
    axis: str
    degrees: float

    def as_dict(self) -> dict:
        return {"role": self.role, "axis": self.axis,
                "degrees": float(self.degrees)}


@dataclass(frozen=True)
class PoseSpec:
    """One named pose, and what must be true of a frame that claims it.

    `drives` is derived from `channels` and is not typed twice.
    `witness` is typed, because it is a claim about the rig's topology
    that the spec author is making and a reader must be able to check:
    "these are the bones that cannot fail to move if this pose was
    applied."
    """

    id: str
    label: str
    kind: str
    subject: str
    channels: tuple = ()
    witness: tuple = ()
    rest_equivalent: bool = False
    source: str | None = None
    why: str = ""
    notes: tuple = field(default_factory=tuple)

    @property
    def drives(self) -> tuple:
        seen = []
        for channel in self.channels:
            if channel.role not in seen:
                seen.append(channel.role)
        return tuple(seen)

    def as_dict(self) -> dict:
        out = {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "subject": self.subject,
            "channels": [c.as_dict() for c in self.channels],
            "drives": list(self.drives),
            "witness": list(self.witness),
            "rest_equivalent": bool(self.rest_equivalent),
            "why": self.why,
        }
        if self.source:
            out["source"] = self.source
        if self.notes:
            out["notes"] = list(self.notes)
        return out


# --------------------------------------------------------------------
# The pose table
# --------------------------------------------------------------------
#
# EVERY ARM CHANNEL HERE IS THE ONE `arm_sweep.POSES` ALREADY DRIVES.
# Nothing in this table is a new number. Where the brief asks for a
# pose the repository has never had a channel for, the spec says so
# and refuses rather than inventing one — see `arms_down`, `pinch` and
# `opposition` below, which are the three the brief will not get today.
#
# WITNESS CHOICE IS WHERE THE THOUGHT WENT.
#   - a shoulder/upper-arm swing moves the wrist, so the wrist is the
#     witness and the hand is a second one;
#   - an elbow bend moves the wrist but NOT the elbow, so the driven
#     bone's own head is useless as a witness;
#   - a forearm twist moves NEITHER the elbow nor the wrist head —
#     both sit on the axis of rotation — so the witnesses are a digit
#     tip and the hand's tail, which are off-axis;
#   - a digit curl moves the distal joint of the digit it closes, and
#     of no other digit, which is what makes `point` distinguishable
#     from `fist` in the proof rather than only in the caption.

_WRIST_WITNESS = ("hand_head", "hand_tail")
_TWIST_WITNESS = ("hand_tail", "middle_tip")

POSE_SPECS = {
    "arms_down": PoseSpec(
        id="arms_down",
        label="arms down",
        kind="arm",
        subject="body",
        channels=(Channel("upper", "ABDUCTION", -90.0),),
        witness=_WRIST_WITNESS,
        why=(
            "The brief's first pose, and the one this rig cannot "
            "strike. Rest is a T-pose, so 'arms down' is a real "
            "rotation of roughly -90 degrees about the abduction "
            "axis, and NO CONTRACT DECLARES THAT AXIS. It cannot be "
            "read off `arm_sweep.POSES` either: that table drives "
            "the upper arm's local Z at +90 for `arm.overhead` and "
            "at -75 for `arm.cross_body`, and a single axis cannot "
            "sweep both the vertical plane and the horizontal one. "
            "One of those two names is wrong and nothing on the host "
            "side can say which, so this pose refuses. Rendering it "
            "with no channels would produce the T-pose frame under "
            "the caption 'arms down', which is the exact failure "
            "this module exists to prevent."
        ),
        notes=("resolve with poseproof.abduction_probe_plan() once "
               "the Blender lease frees",),
    ),
    "tpose": PoseSpec(
        id="tpose",
        label="T-pose",
        kind="arm",
        subject="body",
        source="arm.tpose",
        channels=(),
        witness=(),
        rest_equivalent=True,
        why=(
            "`contracts/anatomy/lord-zyvrax.json` declares "
            "`rest_pose.space == \"t_pose\"`, so the rest frame IS "
            "the T-pose frame and zero channels is correct. Declared "
            "rest-equivalent so the verdict says REST_BY_DECLARATION "
            "instead of claiming a pose was applied."
        ),
    ),
    "abduction_90": PoseSpec(
        id="abduction_90",
        label="90-degree abduction",
        kind="arm",
        subject="body",
        source="arm.lateral",
        channels=(),
        witness=(),
        rest_equivalent=True,
        why=(
            "90 degrees of abduction from the anatomical position IS "
            "a T-pose, and this rig rests in one. `arm_sweep.POSES` "
            "gives `arm.lateral` an empty channel list for the same "
            "reason. Declared rest-equivalent rather than left to "
            "look like an unfinished row: `arms_down`, `tpose` and "
            "this pose all render the identical frame on this rig, "
            "and only the first of the three is a defect."
        ),
    ),
    "overhead": PoseSpec(
        id="overhead",
        label="overhead",
        kind="arm",
        subject="body",
        source="arm.overhead",
        channels=(Channel("upper", "Z", 90.0),),
        witness=_WRIST_WITNESS,
        why="As driven by arm_sweep.POSES['arm.overhead'].",
    ),
    "forward_raise": PoseSpec(
        id="forward_raise",
        label="forward raise",
        kind="arm",
        subject="body",
        source="arm.forward",
        channels=(Channel("upper", "X", -90.0),),
        witness=_WRIST_WITNESS,
        why="As driven by arm_sweep.POSES['arm.forward'].",
    ),
    "cross_body": PoseSpec(
        id="cross_body",
        label="cross-body",
        kind="arm",
        subject="body",
        source="arm.cross_body",
        channels=(Channel("upper", "Z", -75.0),),
        witness=_WRIST_WITNESS,
        why=(
            "As driven by arm_sweep.POSES['arm.cross_body']. Carried "
            "verbatim and flagged: this shares local Z with "
            "`overhead`, which is the contradiction `arms_down` "
            "refuses on. The channel is not changed here, because a "
            "pose-proof lane is not the authority on which of the two "
            "names is wrong."
        ),
        notes=("shares the upper arm's local Z with `overhead`; see "
               "arms_down.why",),
    ),
    "elbow_90": PoseSpec(
        id="elbow_90",
        label="elbow 90",
        kind="arm",
        subject="body",
        source="arm.elbow_90",
        channels=(Channel("lower", "FLEXION", 90.0),),
        witness=_WRIST_WITNESS,
        why=(
            "FLEXION resolves through `arm_chains[].elbow_bend_axis`, "
            "which this contract declares as local Z with opposite "
            "signs per side. The elbow itself does not move when the "
            "elbow bends, so the witnesses are the wrist and hand."
        ),
    ),
    "elbow_deep": PoseSpec(
        id="elbow_deep",
        label="deep elbow",
        kind="arm",
        subject="body",
        source="arm.elbow_135",
        channels=(Channel("lower", "FLEXION", 135.0),),
        witness=_WRIST_WITNESS,
        why=(
            "The deep end of the flexion range arm_sweep already "
            "drives. At 135 degrees the wrist approaches the "
            "81.174 mm anatomical minimum the two segment lengths "
            "allow, which is where a chain that folds through itself "
            "shows up."
        ),
    ),
    "pronation": PoseSpec(
        id="pronation",
        label="pronation",
        kind="arm",
        subject="body",
        source="arm.pronation",
        channels=(Channel("lower", "Y", 80.0),),
        witness=_TWIST_WITNESS,
        why=(
            "A TWIST, AND THE REASON THIS MODULE SEPARATES DRIVEN "
            "BONES FROM WITNESSES. Local Y is the forearm's own "
            "length: the contract records that plus or minus Y does "
            "not move the wrist at all. Both the elbow and the wrist "
            "head lie on the axis of rotation and stay exactly "
            "still, so a positional proof taken on either of them "
            "reports NOT_APPLIED for a pronation that worked. The "
            "witnesses are off-axis: the hand's tail and a digit tip."
        ),
    ),
    "supination": PoseSpec(
        id="supination",
        label="supination",
        kind="arm",
        subject="body",
        source="arm.supination",
        channels=(Channel("lower", "Y", -80.0),),
        witness=_TWIST_WITNESS,
        why="The opposite twist; same witness reasoning as pronation.",
    ),
    "wrist_flexion": PoseSpec(
        id="wrist_flexion",
        label="wrist flexion",
        kind="wrist",
        subject="body",
        source="wrist.flex",
        channels=(Channel("hand", "X", -60.0),),
        witness=("middle_tip", "hand_tail"),
        why=(
            "The hand's own head is at the wrist joint and does not "
            "move when the wrist bends, so it is not a witness."
        ),
    ),
    "wrist_extension": PoseSpec(
        id="wrist_extension",
        label="wrist extension",
        kind="wrist",
        subject="body",
        source="wrist.extend",
        channels=(Channel("hand", "X", 60.0),),
        witness=("middle_tip", "hand_tail"),
        why="The opposite bend; same witnesses as wrist flexion.",
    ),
    "open_hand": PoseSpec(
        id="open_hand",
        label="open hand",
        kind="gesture",
        subject="hand",
        source="hand.gestures",
        channels=(),
        witness=(),
        rest_equivalent=True,
        why=(
            "`sweep.GESTURE_CLOSED_POSITIONS['open']` closes no "
            "digits, so an open hand is the rest hand. Declared, for "
            "the same reason `tpose` is."
        ),
    ),
    "fist": PoseSpec(
        id="fist",
        label="fist",
        kind="gesture",
        subject="hand",
        source="hand.gestures",
        channels=(Channel("digit:*", "CURL", 90.0),),
        witness=("thumb_tip", "index_tip", "middle_tip",
                 "little_tip"),
        why=(
            "Every declared digit closes, so every declared digit's "
            "tip is a witness. `digit:*` expands against the anatomy "
            "contract's digit list rather than a typed list of four, "
            "so a hand with three digits or six is the same code."
        ),
    ),
    "point": PoseSpec(
        id="point",
        label="point",
        kind="gesture",
        subject="hand",
        source="hand.gestures",
        channels=(Channel("digit:closed", "CURL", 90.0),),
        witness=("thumb_tip", "middle_tip", "little_tip"),
        why=(
            "`GESTURE_CLOSED_DIGITS['point']` closes Thumb, Middle "
            "and Little and leaves Index out. The Index tip is "
            "deliberately NOT a witness and is checked the other way "
            "by `unmoved_witness`: a point in which the index also "
            "curled is a fist with the wrong caption, and only the "
            "negative check can see that."
        ),
        notes=("unmoved witness: index_tip",),
    ),
    "pinch": PoseSpec(
        id="pinch",
        label="pinch",
        kind="opposition",
        subject="hand",
        source="hand.opposition",
        channels=(Channel("digit:Index", "CURL", 60.0),
                  Channel("digit:Thumb", "OPPOSE", 45.0)),
        witness=("thumb_tip", "index_tip"),
        why=(
            "REFUSES ON THIS RIG, AND THE REFUSAL IS THE POINT. "
            "`hands.digits[Thumb].opposability_evidence.opposable` is "
            "FALSE with a measurement behind it, and no contract "
            "declares an opposition axis. `poseboards.POSE_VOCABULARY` "
            "nonetheless carries a `pinch` row, and `sweep`'s own "
            "docstring records that the pinch 'was rendered to "
            "twenty-seven PNGs and never scored'. This spec is "
            "written so that the moment a contract declares the axis "
            "the pose resolves with no code change, and until then "
            "the frame cannot be labelled."
        ),
        notes=("resolves through contract: "
               "hands.digits[].opposition_axis",),
    ),
    "opposition": PoseSpec(
        id="opposition",
        label="opposition",
        kind="opposition",
        subject="hand",
        source="hand.opposition",
        channels=(Channel("digit:Thumb", "OPPOSE", 60.0),),
        witness=("thumb_tip",),
        why=(
            "Thumb-to-palm opposition on its own. Refuses for the "
            "same reason as `pinch`. Whether this hand SHOULD oppose "
            "is a live question elsewhere in this wave and is not "
            "settled here; this module only reports that the axis is "
            "undeclared and therefore unstrikeable."
        ),
        notes=("resolves through contract: "
               "hands.digits[].opposition_axis",),
    ),
}

#: The seventeen the brief names, in the brief's order, so a reader can
#: check the cover without reading the table.
BRIEF_COVER = (
    "arms_down", "tpose", "abduction_90", "overhead", "forward_raise",
    "cross_body", "elbow_90", "elbow_deep", "pronation", "supination",
    "wrist_flexion", "wrist_extension", "open_hand", "fist", "point",
    "pinch", "opposition",
)

#: Poses whose caption asserts that some digit stayed OUT of the
#: gesture. A positive-only proof cannot see a point that curled the
#: index too, so these are checked in the negative as well.
UNMOVED_WITNESS = {
    "point": ("index_tip",),
}


def resolve_pose(pose_id: str) -> PoseSpec:
    """One spec, or a hard error. A harness that silently skipped an
    unknown pose id is a harness whose board is missing a row nobody
    noticed."""
    try:
        return POSE_SPECS[pose_id]
    except KeyError:
        raise KeyError(
            f"unknown pose {pose_id!r}; known: {sorted(POSE_SPECS)}"
        ) from None


# --------------------------------------------------------------------
# Resolving an axis
# --------------------------------------------------------------------

def _axis_block(chain: dict | None, key: str):
    if not chain:
        return None
    return chain.get(key)


def _elected_entry(value):
    """Split a supplied elected axis into (vector, basis).

    ONE SHAPE SERVES BOTH BRANCHES, AND THAT IS THE FIX.
    `digit_axis.elect_closing_axis` returns a `ClosingAxis` carrying
    BOTH the axis and the objective it was elected under, so the
    canonical entry is that pair: `{"axis": (x, y, z), "basis":
    ClosingAxis.basis}`.

    Before this, CURL took a BARE VECTOR and OPPOSE took the DICT, and
    one `digit_axes` mapping could not serve both. `fist` expands
    `digit:*` over all four digits including the Thumb, so on the same
    hand the dict form raised an uncaught `ValueError` from inside a
    resolver whose whole design is to refuse rather than guess --
    `tuple(float(v) for v in vector)` iterating a dict's KEYS -- while
    the bare form left OPPOSE with no basis to assert against.

    A bare vector is still accepted here and yields `basis=None`. That
    is not the same as accepting it quietly: both branches REFUSE a
    `None` basis wherever the contract names a `required_basis`,
    because an axis that cannot say which objective produced it has
    not satisfied an assertion about that objective.
    """
    if isinstance(value, dict):
        return value.get("axis"), value.get("basis")
    return value, None


def _no_basis_refusal(name: str, role: str, basis, required):
    """Refuse an elected axis that cannot answer the basis assertion.

    ABSENT IS A REFUSAL, NOT A PASS. The OPPOSE branch below reads
    `basis is not None and basis != required`, so a caller who
    supplied the bare-vector form -- the form the CURL branch used to
    demand, and the only form that could serve `fist` before this lane
    -- skipped the check the opposition contract calls "an assertion,
    not a hope" and got `resolved: True` for an axis elected under any
    objective at all. A skipped assertion is indistinguishable from a
    satisfied one in every artefact downstream, which is the failure
    mode this whole module exists to prevent.

    Returns a refusal dict, or None when there IS a basis to check, or
    nothing declared to check it against.
    """
    if required is None or basis is not None:
        return None
    return {
        "resolved": False,
        "axis": name,
        "why": (f"the elected axis for {role!r} was supplied as a "
                f"bare vector and carries no basis, so the contract's "
                f"required_basis {required!r} cannot be asserted; "
                f"supply {{'axis': ..., 'basis': ClosingAxis.basis}} "
                f"instead"),
        "cite": CONTRACT_AXES[name]["cite"],
    }


def resolve_axis(channel: Channel, side: str, *, arm_chain=None,
                 curl_axes=None,
                 digit_axes=None, opposition_axes=None) -> dict:
    """Turn one authored channel into a local axis VECTOR, or refuse.

    Returns a dict with `resolved`, and when resolved an `axis_vector`
    (unit, local to the driven bone) and `degrees` carrying the
    declared sign. When it cannot resolve, `resolved` is False and
    `why` names the contract key that is missing — never a fallback
    axis, because `arm_sweep` already learned what a guessed flexion
    axis costs: four sweeps named `elbow` were bending something that
    is not the elbow.
    """
    name = channel.axis
    if name in CARDINAL:
        vector = [0.0, 0.0, 0.0]
        vector[CARDINAL[name]] = 1.0
        return {
            "resolved": True,
            "axis": name,
            "axis_vector": vector,
            "degrees": float(channel.degrees),
            "from": "local cardinal axis",
        }

    if name == "FLEXION":
        block = _axis_block(arm_chain, "elbow_bend_axis")
        if not block or not block.get("local_axis"):
            return {
                "resolved": False,
                "axis": name,
                "why": (f"no elbow_bend_axis declared for side "
                        f"{side!r} in arm_chains[]"),
                "cite": CONTRACT_AXES[name]["cite"],
            }
        local = block["local_axis"]
        if local not in CARDINAL:
            return {
                "resolved": False,
                "axis": name,
                "why": (f"elbow_bend_axis.local_axis is {local!r}, "
                        f"which is not one of X/Y/Z"),
                "cite": CONTRACT_AXES[name]["cite"],
            }
        vector = [0.0, 0.0, 0.0]
        vector[CARDINAL[local]] = 1.0
        # THE SIGN IS THE CONTRACT'S, NEVER THE TABLE'S. The table says
        # "bend the elbow 90 degrees"; which way that is on this side
        # is a property of the armature and the contract declares it
        # per side, with the two sides deliberately opposite. Applying
        # the table's raw sign to both sides is how one eyelid opened
        # while the other closed.
        positive = bool(block.get("positive_is_flexion"))
        degrees = float(channel.degrees) * (1.0 if positive else -1.0)
        return {
            "resolved": True,
            "axis": name,
            "local_axis": local,
            "axis_vector": vector,
            "degrees": degrees,
            "positive_is_flexion": positive,
            "from": "arm_chains[].elbow_bend_axis",
        }

    if name == "CURL":
        # TWO THINGS ARE REQUIRED, EXACTLY AS FOR OPPOSE, AND NEITHER
        # SUBSTITUTES FOR THE OTHER. `declared` is the anatomy
        # contract's hands.digits[].curl_axis: it says WHICH OBJECTIVE
        # this digit closes under, which is a design choice and may
        # never be the caller's. `vector` is the axis elected under
        # that objective by digit_axis.elect_closing_axis, which needs
        # bone heads and tails this resolver does not have.
        #
        # Until this key existed CONTRACT_AXES["CURL"] cited a
        # FUNCTION, so a caller could hand in an axis elected under the
        # fingers' palm-plane objective for a THUMB and nothing in the
        # tree would say a word. On Lord Zyvrax the two candidates are
        # 56.391 degrees apart and `fist` and `point` both drive one.
        declared = (curl_axes or {}).get(channel.role)
        if declared is None:
            return {
                "resolved": False,
                "axis": name,
                "why": (f"no curl axis is declared for "
                        f"{channel.role!r}; the objective a digit "
                        f"closes under is a design choice and is not "
                        f"the caller's to pick, so it must come from "
                        f"hands.digits[].curl_axis"),
                "cite": CONTRACT_AXES[name]["cite"],
            }
        supplied = (digit_axes or {}).get(channel.role)
        if supplied is None:
            return {
                "resolved": False,
                "axis": name,
                "why": (f"a curl axis is declared for "
                        f"{channel.role!r} but none was elected from "
                        f"it; call digit_axis.elect_closing_axis "
                        f"under objective "
                        f"{declared.get('objective')!r} and pass the "
                        f"result in as digit_axes"),
                "cite": CONTRACT_AXES[name]["cite"],
            }
        vector, basis = _elected_entry(supplied)
        required = (declared.get("derivation") or {}).get("required_basis")
        refusal = _no_basis_refusal(name, channel.role, basis, required)
        if refusal is not None:
            return refusal
        if required is not None and basis != required:
            return {
                "resolved": False,
                "axis": name,
                "why": (f"the elected axis for {channel.role!r} has "
                        f"basis {basis!r}, but the contract requires "
                        f"{required!r}: the declared objective did "
                        f"not apply, so this is not a curl axis"),
                "cite": CONTRACT_AXES[name]["cite"],
            }
        unit = digit_axis.unit(tuple(float(v) for v in vector))
        return {
            "resolved": True,
            "axis": name,
            "axis_vector": [float(v) for v in unit],
            "degrees": float(channel.degrees),
            "from": "digit_axis.elect_closing_axis",
            "objective": declared.get("objective"),
            "target": (declared.get("target") or {}).get("point"),
            "declared_by": "hands.digits[].curl_axis",
        }

    if name == "ABDUCTION":
        return {
            "resolved": False,
            "axis": name,
            "why": ("no abduction axis is declared anywhere in "
                    "contracts/anatomy/, and it cannot be inferred "
                    "from arm_sweep.POSES: the upper arm's local Z is "
                    "used for BOTH arm.overhead (+90) and "
                    "arm.cross_body (-75), which one axis cannot do"),
            "cite": CONTRACT_AXES[name]["cite"],
        }

    if name == "OPPOSE":
        # TWO THINGS ARE REQUIRED, AND NEITHER SUBSTITUTES FOR THE
        # OTHER. `declared` is the anatomy contract's
        # hands.digits[].opposition_axis: it says WHAT the thumb aims
        # at, which is a design choice and may never be the caller's.
        # `vector` is the axis elected from that target by
        # digit_axis.elect_closing_axis, which needs bone heads and
        # tails this resolver does not have -- the same division of
        # labour CURL already uses.
        #
        # A vector with no declaration is precisely the failure this
        # contract key exists to prevent: an axis authored by whoever
        # typed the table. It refuses.
        declared = (opposition_axes or {}).get(channel.role)
        if declared is None:
            return {
                "resolved": False,
                "axis": name,
                "why": ("no opposition axis is declared for "
                        f"{channel.role!r}; the anatomy contract's "
                        "opposability_evidence records what the rig "
                        "MEASURES and is not a target to build "
                        "against"),
                "cite": CONTRACT_AXES[name]["cite"],
            }
        vector = (digit_axes or {}).get(channel.role)
        if vector is None:
            return {
                "resolved": False,
                "axis": name,
                "why": (f"an opposition axis is declared for "
                        f"{channel.role!r} but none was elected from "
                        f"it; call digit_axis.elect_closing_axis with "
                        f"target={declared.get('target', {}).get('point')!r} "
                        f"and normal=None, and pass the result in as "
                        f"digit_axes"),
                "cite": CONTRACT_AXES[name]["cite"],
            }
        # AND AN ABSENT BASIS IS A REFUSAL, NOT A PASS. The check
        # immediately below reads `basis is not None and basis !=
        # required`, so a caller who passed the bare-vector form --
        # the form the CURL branch used to demand, and the only form
        # that could serve `fist` before this lane -- skipped the
        # assertion entirely and resolved. It is INSERTED here rather
        # than folded into that check because
        # tests/unit/motion/test_opposition_axis.py re-applies lane
        # z11's stored unified diff to this file at test time and
        # short-circuits only while every line that diff added is
        # still present verbatim.
        _, _supplied_basis = _elected_entry(vector)
        _refusal = _no_basis_refusal(
            name, channel.role, _supplied_basis,
            (declared.get("derivation") or {}).get("required_basis"))
        if _refusal is not None:
            return _refusal
        # THE BASIS IS AN ASSERTION, NOT A HOPE. `palm-plane-flexion`
        # and `chain-bend-plane` both mean the AIM objective did not
        # apply, and an axis produced under the fingers' objective must
        # not be driven under this declaration. The contract requires
        # `tip-to-target` and this is where that requirement bites.
        required = (declared.get("derivation") or {}).get("required_basis")
        basis = None
        if isinstance(vector, dict):
            basis = vector.get("basis")
            vector = vector.get("axis")
        if required is not None and basis is not None and basis != required:
            return {
                "resolved": False,
                "axis": name,
                "why": (f"the elected axis for {channel.role!r} has "
                        f"basis {basis!r}, but the contract requires "
                        f"{required!r}: the aim objective did not "
                        f"apply, so this is not an opposition axis"),
                "cite": CONTRACT_AXES[name]["cite"],
            }
        unit = digit_axis.unit(tuple(float(v) for v in vector))
        return {
            "resolved": True,
            "axis": name,
            "axis_vector": [float(v) for v in unit],
            "degrees": float(channel.degrees),
            "from": "digit_axis.elect_closing_axis",
            "target": (declared.get("target") or {}).get("point"),
            "declared_by": "hands.digits[].opposition_axis",
        }

    return {
        "resolved": False,
        "axis": name,
        "why": f"unknown axis name {name!r}",
        "cite": None,
    }


def expand_channels(spec: PoseSpec, digits: Sequence[str],
                    closed: Sequence[str] = ()) -> list:
    """Expand `digit:*` and `digit:closed` against the real digit list.

    A gesture channel is written once and expands per digit, so a hand
    with three digits or six drives the same table. `digit:closed`
    takes the gesture's closed set from the caller — `poseboards
    .gesture_closed_digits` is the one that knows it — rather than
    re-deriving it here and giving the board and the proof two
    different opinions about what a `point` closes.
    """
    out = []
    for channel in spec.channels:
        role = channel.role
        if role == "digit:*":
            names = list(digits)
        elif role == "digit:closed":
            names = [d for d in closed if d in digits]
        elif role.startswith("digit:"):
            wanted = role.split(":", 1)[1]
            names = [d for d in digits if d == wanted]
            if not names:
                # A named digit this hand does not have is a REFUSAL,
                # not an empty expansion: silently dropping it is how a
                # pinch renders on a hand with no thumb.
                out.append(Channel(role, channel.axis, channel.degrees))
                continue
        else:
            out.append(channel)
            continue
        for name in names:
            out.append(Channel(f"digit:{name}", channel.axis,
                               channel.degrees))
    return out


def resolve_spec(spec: PoseSpec, side: str, *, arm_chain=None,
                 digits: Sequence[str] = (), closed: Sequence[str] = (),
                 curl_axes=None,
                 digit_axes=None, opposition_axes=None) -> dict:
    """A spec plus a rig, resolved into applicable rotations or a
    refusal. Deterministic: same spec and same rig, same result, and
    `resolved_digest` proves it."""
    channels = expand_channels(spec, digits, closed)
    resolved = []
    unresolved = []
    for channel in channels:
        answer = resolve_axis(channel, side, arm_chain=arm_chain,
                              curl_axes=curl_axes,
                              digit_axes=digit_axes,
                              opposition_axes=opposition_axes)
        entry = dict(answer, role=channel.role,
                     declared_degrees=float(channel.degrees))
        if answer["resolved"]:
            resolved.append(entry)
        else:
            unresolved.append(entry)
    return {
        "pose": spec.id,
        "side": side,
        "rest_equivalent": bool(spec.rest_equivalent),
        "channels": resolved,
        "unresolved": unresolved,
        "applicable": bool(resolved) and not unresolved,
        "refused": bool(unresolved),
    }


# --------------------------------------------------------------------
# Digests
# --------------------------------------------------------------------

def _canonical(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def pose_digest(spec: PoseSpec) -> str:
    """The digest of the DECLARED spec.

    Over declared names and degrees only — no measured floats — so it
    is byte-identical on any machine and any Blender build. This is
    the number a board records to prove the row it rendered is the row
    this table declares.
    """
    return hashlib.sha256(
        _canonical(spec.as_dict()).encode("utf-8")).hexdigest()


def resolved_digest(resolution: dict) -> str:
    """The digest of a RESOLVED pose, including the axis vectors.

    Vectors are rounded to AXIS_DECIMALS first. A digest taken on raw
    float64 derived from float32 rest matrices is not reproducible
    across a rebuild that changes nothing anybody cares about, and a
    digest that moves for no reason gets ignored, which is worse than
    not having one.
    """
    payload = {
        "pose": resolution["pose"],
        "side": resolution["side"],
        "channels": [
            {
                "role": c["role"],
                "axis": c["axis"],
                "degrees": round(float(c["degrees"]), AXIS_DECIMALS),
                "axis_vector": [round(float(v), AXIS_DECIMALS)
                                for v in c["axis_vector"]],
            }
            for c in resolution["channels"]
        ],
        "unresolved": [c["axis"] for c in resolution["unresolved"]],
    }
    return hashlib.sha256(
        _canonical(payload).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------
# Mirroring
# --------------------------------------------------------------------

def mirror_resolution(resolution: dict, rest_matrices: dict,
                      mirror_axis: int = 0) -> dict:
    """The opposite side's rotations, DERIVED from the rest skeleton.

    Delegates each channel to `sweep.mirror_pose`, which returns the
    reflected axis vector and the NEGATED angle, because a rotation is
    a pseudo-vector: reflecting R gives a rotation about the reflected
    axis by minus the angle. Driving both sides with the same local
    axis and the same sign swung one arm forward and the other back on
    this very rig, at 862.167 mm, and opened one eyelid while closing
    the other on another.

    `rest_matrices` maps a channel role to `(left_rest, right_rest)`
    3x3 armature-space rest matrices. A role with no entry cannot be
    mirrored and comes back in `unmirrored` rather than being passed
    through with its sign unchanged.
    """
    mirrored = []
    unmirrored = []
    for channel in resolution["channels"]:
        pair = rest_matrices.get(channel["role"])
        if not pair:
            unmirrored.append(dict(
                channel,
                why=f"no rest matrix pair for role {channel['role']!r}"))
            continue
        left_rest, right_rest = pair
        vector = channel["axis_vector"]
        # mirror_pose takes an axis INDEX because it mirrors a cardinal
        # local axis; a general vector is the same operation applied
        # column-wise, so the correspondence matrix is used directly.
        correspondence = sweep_mod.mirror_correspondence(
            left_rest, right_rest, mirror_axis)
        if correspondence is None:
            unmirrored.append(dict(
                channel,
                why=("rest matrices for role "
                     f"{channel['role']!r} are not invertible")))
            continue
        axis = [sum(correspondence[row][col] * float(vector[col])
                    for col in range(3)) for row in range(3)]
        mirrored.append({
            "role": channel["role"],
            "axis": channel["axis"],
            "axis_vector": axis,
            "degrees": -float(channel["degrees"]),
            "from": "sweep.mirror_correspondence",
            "cleanly_mirrored": sweep_mod.is_cleanly_mirrored(
                correspondence),
        })
    return {
        "pose": resolution["pose"],
        "side": "mirror",
        "rest_equivalent": resolution["rest_equivalent"],
        "channels": mirrored,
        "unresolved": list(resolution["unresolved"]),
        "unmirrored": unmirrored,
        "applicable": bool(mirrored) and not resolution["unresolved"]
        and not unmirrored,
        "refused": bool(resolution["unresolved"]) or bool(unmirrored),
    }


def sides_disagree_on_sign(left_chain: dict, right_chain: dict) -> dict:
    """Do the two elbows declare OPPOSITE flexion signs?

    They must. A correctly mirrored rig reflects a rotation to a
    rotation about the reflected axis by the opposite angle, so two
    sides that declare the SAME sign about the same local axis are the
    finding — not two that differ. This is asserted per side rather
    than derived from one side and copied, which is the mistake that
    produced the eyelid defect.
    """
    left = _axis_block(left_chain, "elbow_bend_axis") or {}
    right = _axis_block(right_chain, "elbow_bend_axis") or {}
    if not left or not right:
        return {"comparable": False,
                "why": "one or both sides declare no elbow_bend_axis"}
    same_axis = left.get("local_axis") == right.get("local_axis")
    left_sign = bool(left.get("positive_is_flexion"))
    right_sign = bool(right.get("positive_is_flexion"))
    return {
        "comparable": True,
        "same_local_axis": same_axis,
        "left_positive_is_flexion": left_sign,
        "right_positive_is_flexion": right_sign,
        "opposite": left_sign != right_sign,
        "ok": same_axis and left_sign != right_sign,
        "why": ("about the same local axis the two sides must declare "
                "opposite flexion signs; agreement is the defect"),
    }


# --------------------------------------------------------------------
# The proof
# --------------------------------------------------------------------

def _vec(value):
    return tuple(float(v) for v in value)


def _distance_mm(a, b) -> float:
    return 1000.0 * math.sqrt(
        sum((x - y) ** 2 for x, y in zip(_vec(a), _vec(b))))


def _quat_angle_deg(a, b) -> float:
    """The angle between two unit quaternions, in degrees.

    `abs` on the dot product because q and -q are the same rotation;
    without it a perfectly still bone can report 360 degrees.
    """
    a = _vec(a)
    b = _vec(b)
    dot = abs(sum(x * y for x, y in zip(a, b)))
    dot = max(-1.0, min(1.0, dot))
    return 2.0 * math.degrees(math.acos(dot))


def baseline(samples) -> dict:
    """Index a rest read by bone name.

    `samples` are dicts with `bone`, `head`, `tail`, optionally
    `quaternion`, plus `source` and `evaluation`. The source and the
    evaluation travel WITH each sample rather than being asserted once
    for the run: a harness that read three bones off the pose and the
    fourth off the rest data would otherwise pass a single top-level
    check.
    """
    out = {}
    for sample in samples:
        out[str(sample["bone"])] = {
            "head": _vec(sample["head"]),
            "tail": _vec(sample["tail"]),
            "quaternion": _vec(sample.get("quaternion")
                               or (1.0, 0.0, 0.0, 0.0)),
            "source": sample.get("source"),
            "evaluation": sample.get("evaluation"),
        }
    return out


def _source_refusals(frame: dict) -> list:
    bad = []
    for name, sample in sorted(frame.items()):
        if sample.get("source") not in ACCEPTED_SOURCES:
            bad.append({"bone": name, "source": sample.get("source"),
                        "verdict": REFUSED_REST_SOURCE})
        elif sample.get("evaluation") != REQUIRED_EVALUATION:
            bad.append({"bone": name,
                        "evaluation": sample.get("evaluation"),
                        "verdict": REFUSED_UNEVALUATED})
    return bad


def displacement(rest: dict, posed: dict, bone: str) -> dict | None:
    """How far one bone's head and tail travelled, in millimetres."""
    before = rest.get(bone)
    after = posed.get(bone)
    if before is None or after is None:
        return None
    head_mm = _distance_mm(before["head"], after["head"])
    tail_mm = _distance_mm(before["tail"], after["tail"])
    return {
        "bone": bone,
        "head_mm": head_mm,
        "tail_mm": tail_mm,
        "max_mm": max(head_mm, tail_mm),
        "moved": max(head_mm, tail_mm) >= MOVED_MM,
        "rotation_deg": _quat_angle_deg(before["quaternion"],
                                        after["quaternion"]),
    }


def frame_proof(spec: PoseSpec, rest: dict, posed: dict, *,
                driven_bones: Sequence[str] = (),
                witness_bones: Sequence[str] = (),
                unmoved_bones: Sequence[str] = ()) -> dict:
    """Did this frame actually strike this pose?

    `driven_bones` are the rig bones the resolved channels rotate;
    `witness_bones` are the rig bones the spec says cannot fail to
    move. Both are supplied by the caller, because turning a role into
    a bone name is the anatomy contract's job and not this function's.

    THE VERDICT NEEDS BOTH HALVES. Every driven bone must have rotated
    at least ROTATED_DEG and every witness must have travelled at least
    MOVED_MM. Rotation alone passes a bone whose child is parented
    somewhere else; displacement alone fails every twist.
    """
    refusals = _source_refusals(rest) + _source_refusals(posed)
    if refusals:
        return {
            "pose": spec.id,
            "verdict": refusals[0]["verdict"],
            "refusals": refusals,
            "why": ("a pose proof read off rest data, or off an "
                    "unevaluated rig, proves nothing about the frame "
                    "that was rendered"),
            "labellable": False,
            "proves_posing": False,
        }

    driven = []
    missing = []
    for bone in driven_bones:
        entry = displacement(rest, posed, bone)
        if entry is None:
            missing.append(bone)
            continue
        entry["rotated"] = entry["rotation_deg"] >= ROTATED_DEG
        driven.append(entry)

    witnesses = []
    for bone in witness_bones:
        entry = displacement(rest, posed, bone)
        if entry is None:
            missing.append(bone)
            continue
        witnesses.append(entry)

    held = []
    for bone in unmoved_bones:
        entry = displacement(rest, posed, bone)
        if entry is None:
            missing.append(bone)
            continue
        entry["held_still"] = not entry["moved"]
        held.append(entry)

    if missing:
        return {
            "pose": spec.id,
            "verdict": REFUSED_MISSING_BONE,
            "missing_bones": sorted(set(missing)),
            "why": ("a bone the spec names is absent from the frame; "
                    "an absent measurement is never a pass"),
            "labellable": False,
            "proves_posing": False,
        }

    moved = [w for w in witnesses if w["moved"]]
    still = [w for w in witnesses if not w["moved"]]
    unrotated = [d for d in driven if not d["rotated"]]
    broke_hold = [h for h in held if not h["held_still"]]

    if spec.rest_equivalent:
        # A DECLARED REST-EQUIVALENT POSE IS ALLOWED TO MOVE NOTHING —
        # and is not allowed to move something. If a T-pose row moved a
        # bone, the rig was posed by something nobody declared, and
        # that is a defect wearing a legitimate caption.
        stray = [w for w in witnesses if w["moved"]] + \
            [d for d in driven if d["rotated"]]
        if stray:
            verdict = PARTIAL
            why = ("declared rest-equivalent, but bones moved: the "
                   "frame is not the rest frame it claims to be")
        else:
            verdict = REST_BY_DECLARATION
            why = spec.why
        return {
            "pose": spec.id,
            "verdict": verdict,
            "driven": driven,
            "witnesses": witnesses,
            "held": held,
            "moved_mm_threshold": MOVED_MM,
            "rotated_deg_threshold": ROTATED_DEG,
            "why": why,
            "labellable": verdict in LABELLABLE,
            "proves_posing": False,
        }

    if not witnesses and not driven:
        return {
            "pose": spec.id,
            "verdict": NOT_APPLIED,
            "why": ("the spec drives nothing and witnesses nothing "
                    "and is not declared rest-equivalent; an empty "
                    "channel list renders the rest frame under this "
                    "pose's caption"),
            "labellable": False,
            "proves_posing": False,
        }

    if not moved and not [d for d in driven if d["rotated"]]:
        verdict = NOT_APPLIED
        why = ("nothing moved and nothing rotated: this frame is the "
               "rest pose wearing this pose's caption")
    elif still or unrotated or broke_hold:
        verdict = PARTIAL
        reasons = []
        if unrotated:
            reasons.append(
                f"{[d['bone'] for d in unrotated]} did not rotate")
        if still:
            reasons.append(
                f"{[w['bone'] for w in still]} did not move")
        if broke_hold:
            reasons.append(
                f"{[h['bone'] for h in broke_hold]} moved and should "
                f"not have")
        why = "; ".join(reasons)
    else:
        verdict = APPLIED
        why = (f"every driven bone rotated >= {ROTATED_DEG} deg and "
               f"every witness travelled >= {MOVED_MM} mm")

    return {
        "pose": spec.id,
        "verdict": verdict,
        "driven": driven,
        "witnesses": witnesses,
        "held": held,
        "moved_mm_threshold": MOVED_MM,
        "rotated_deg_threshold": ROTATED_DEG,
        "why": why,
        "labellable": verdict in LABELLABLE,
        "proves_posing": verdict == APPLIED,
    }


def refusal(spec: PoseSpec, resolution: dict) -> dict:
    """The verdict for a pose that could not be resolved at all.

    Produced BEFORE any rendering, so the frame is never taken. A pose
    that cannot resolve its axis must not be rendered and then judged —
    rendering it produces exactly the mislabelled rest frame.
    """
    return {
        "pose": spec.id,
        "verdict": REFUSED_UNRESOLVED_AXIS,
        "unresolved": [
            {"role": c["role"], "axis": c["axis"], "why": c["why"],
             "cite": c.get("cite")}
            for c in resolution["unresolved"]
        ],
        "why": spec.why,
        "labellable": False,
        "proves_posing": False,
    }


def accept_frame(proof: dict) -> bool:
    """May this frame carry its pose label? The single question the
    board must ask before it writes a caption."""
    return bool(proof.get("labellable"))


# --------------------------------------------------------------------
# Apply, evaluate, render, REVERT
# --------------------------------------------------------------------

APPLY_PROTOCOL = ("clear", "apply", "evaluate", "sample", "render",
                  "revert", "verify_revert")

#: How much drift the revert check tolerates. Zero would be wrong: the
#: round trip goes through quaternion normalisation and a depsgraph
#: evaluation, so a bone can come back a float ulp away. 0.001 mm is
#: a tenth of the rig's own declared mirror tolerance and eleven
#: thousand times smaller than the smallest displacement any pose here
#: produces.
REVERT_TOLERANCE_MM = 0.001


def revert_proof(rest: dict, after: dict) -> dict:
    """Did the scene come back?

    A probe that leaves the avatar posed ships its own measurement into
    the build — `arm_sweep`'s docstring says so in as many words. This
    is the check that says it did not, and it compares against the rest
    baseline taken BEFORE the pose rather than against a fresh read,
    which would only prove the rig is self-consistent.
    """
    drift = []
    for bone, before in sorted(rest.items()):
        entry = displacement(rest, after, bone)
        if entry is None:
            drift.append({"bone": bone, "why": "absent after revert"})
            continue
        if entry["max_mm"] > REVERT_TOLERANCE_MM:
            drift.append(entry)
    return {
        "verdict": NOT_REVERTED if drift else "REVERTED",
        "tolerance_mm": REVERT_TOLERANCE_MM,
        "drift": drift,
        "ok": not drift,
        "why": ("the pose is applied, evaluated, sampled, rendered and "
                "then reverted; it is never saved into the file"),
    }


# --------------------------------------------------------------------
# What the Blender half must do
# --------------------------------------------------------------------
#
# NO BLENDER IN THIS WAVE. Z3 holds the capacity-1 lease, so the driver
# is specified here as data and the bpy half is written against it when
# the lease frees. Specifying it as data is not a consolation prize:
# `harness_plan` is what the unit suite checks, so the guard rails are
# pinned before the script that must obey them exists.

def expected_outputs(pose_ids: Sequence[str], out_dir: str) -> list:
    """The files a SUCCESSFUL run writes, for `--expect-output`.

    THIS IS THE GUARD AGAINST A SILENT CRASH. `blender --background
    --python` exits 0 when the script raises: a probe that crashed and
    wrote nothing was once recorded PASSED. `tools/af/runner.py` takes
    `--expect-output` and fails the run when a named file is absent, so
    the list has to be produced up front and it has to name a file per
    pose rather than one summary — a run that struck three poses and
    died on the fourth writes a summary for nothing and would pass a
    single-file check.
    """
    base = str(out_dir).rstrip("/\\")
    files = [f"{base}/pose-proof.json", f"{base}/revert-proof.json"]
    for pose_id in pose_ids:
        files.append(f"{base}/frames/{pose_id}.json")
    return files


def harness_plan(pose_ids: Sequence[str], out_dir: str, *,
                 blend: str = "<candidate.blend>",
                 avatar_id: str = "lord-zyvrax") -> dict:
    """The contract the bpy driver must satisfy, as data."""
    poses = [resolve_pose(pose_id) for pose_id in pose_ids]
    outputs = expected_outputs(pose_ids, out_dir)
    return {
        "schema_version": SCHEMA_VERSION,
        "avatar_id": avatar_id,
        "blend": blend,
        "protocol": list(APPLY_PROTOCOL),
        "sample_source": SOURCE_POSED,
        "forbidden_sample_source": SOURCE_REST_DATA,
        "evaluation": REQUIRED_EVALUATION,
        "poses": [p.id for p in poses],
        "expected_output": outputs,
        "exit": {
            "how": "os._exit",
            "why": ("Blender's own teardown can swallow a non-zero "
                    "status and can raise on the way out; os._exit "
                    "hands the status straight to the parent"),
        },
        "runner": {
            "tool": "tools/af/runner.py",
            "tail": 0,
            "why": ("runner.py prints its tail BEFORE returning the "
                    "producer's status, so a UnicodeEncodeError there "
                    "replaces the real exit code with its own 1; pass "
                    "--tail 0 and read the record file"),
            "expect_output_flags": [
                arg for path in outputs
                for arg in ("--expect-output", path)
            ],
        },
        "why_expect_output": (
            "blender --background --python exits 0 when the script "
            "raises. Without a named-output guard a crashed probe that "
            "wrote nothing records as PASSED, which has happened in "
            "this repository."
        ),
        "never": [
            "do not save the posed file",
            "do not read data.bones[...].head_local for a posed sample",
            "do not apply the same local axis and sign to both sides",
            "do not render a pose whose axis did not resolve",
        ],
    }


def abduction_probe_plan() -> dict:
    """How to MEASURE the abduction axis, since nobody declared it.

    Modelled on `arm_sweep.elbow_flexion_probe`, which settled the same
    class of question for the elbow and recorded in the contract what
    it found. Written down here so the Lead can hand it straight to
    whoever next holds the Blender lease.

    ONE SAMPLE ANSWERS THIS WRONG, exactly as it did for the elbow: the
    probe must sweep a range and keep the direction that goes on
    lowering the wrist, not the one that leads at a single angle.
    """
    return {
        "question": ("which local axis of the upper arm, and which "
                     "sign, lowers the arm from the T-pose rest to "
                     "the side of the body"),
        "why_it_is_open": (
            "arm_sweep.POSES drives the upper arm's local Z at +90 for "
            "arm.overhead and at -75 for arm.cross_body. A single "
            "local axis sweeps a single plane, so those two names "
            "cannot both be right, and no contract declares which "
            "plane local Z sweeps."
        ),
        "candidates": ["+X", "-X", "+Z", "-Z"],
        "degrees": [30.0, 60.0, 90.0, 120.0],
        "objective": ("minimise the wrist's world Z while keeping its "
                      "displacement along the body's forward axis "
                      "small; the abduction axis is the one that goes "
                      "on lowering the wrist across the whole sweep"),
        "excluded": ["+Y", "-Y"],
        "why_excluded": ("local Y is the bone's own length; the "
                         "contract records that it does not move the "
                         "wrist at all"),
        "records_into": "contracts/anatomy/<avatar>.json: "
                        "arm_chains[].abduction_axis",
        "unblocks": ["arms_down"],
        "settles": ["whether arm.overhead or arm.cross_body is the "
                    "mislabelled one"],
    }


# --------------------------------------------------------------------
# The document
# --------------------------------------------------------------------

def coverage(pose_ids: Sequence[str] = BRIEF_COVER) -> dict:
    """Which of the brief's poses can be struck, and which cannot."""
    strikeable = []
    rest_equivalent = []
    blocked = []
    for pose_id in pose_ids:
        spec = resolve_pose(pose_id)
        needs = [c.axis for c in spec.channels
                 if c.axis in ("ABDUCTION", "OPPOSE")]
        if needs:
            blocked.append({"pose": pose_id,
                            "needs": sorted(set(needs)),
                            "cite": CONTRACT_AXES[needs[0]]["cite"]})
        elif spec.rest_equivalent:
            rest_equivalent.append(pose_id)
        else:
            strikeable.append(pose_id)
    return {
        "requested": list(pose_ids),
        "strikeable": strikeable,
        "rest_equivalent": rest_equivalent,
        "blocked": blocked,
        "counts": {
            "requested": len(pose_ids),
            "strikeable": len(strikeable),
            "rest_equivalent": len(rest_equivalent),
            "blocked": len(blocked),
        },
    }


def pose_proof_document() -> dict:
    """The artifact the Lead consumes."""
    return {
        "schema_version": SCHEMA_VERSION,
        "purpose": (
            "A render labelled with a pose must prove the armature "
            "transforms changed from the rest baseline. This document "
            "declares the poses, the proof, and the three poses that "
            "refuse."
        ),
        "poses": [POSE_SPECS[pose_id].as_dict()
                  for pose_id in BRIEF_COVER],
        "digests": {pose_id: pose_digest(POSE_SPECS[pose_id])
                    for pose_id in BRIEF_COVER},
        "coverage": coverage(),
        "thresholds": {
            "moved_mm": MOVED_MM,
            "rotated_deg": ROTATED_DEG,
            "revert_tolerance_mm": REVERT_TOLERANCE_MM,
            "axis_decimals": AXIS_DECIMALS,
        },
        "verdicts": {
            APPLIED: "driven bones rotated and witnesses moved",
            NOT_APPLIED: "the rest frame wearing a pose's caption",
            PARTIAL: "some of the pose landed and some did not",
            REST_BY_DECLARATION:
                "legitimately identical to rest; not proof of posing",
            REFUSED_UNRESOLVED_AXIS:
                "the pose needs an axis no contract declares",
            REFUSED_REST_SOURCE:
                "a sample was read off data.bones[].head_local",
            REFUSED_UNEVALUATED:
                "a sample was read without a depsgraph evaluation",
            REFUSED_MISSING_BONE:
                "a bone the spec names is absent from the frame",
            NOT_REVERTED: "the scene did not come back to rest",
        },
        "labellable": list(LABELLABLE),
        "protocol": list(APPLY_PROTOCOL),
        "abduction_probe": abduction_probe_plan(),
        "reuse": {
            "mirror": "factory.motion.sweep.mirror_correspondence",
            "closing_axis": "factory.motion.digit_axis"
                            ".elect_closing_axis",
            "render_vocabulary": "factory.motion.poseboards",
            "pose_application":
                "blender_scripts/authoring/motion/arm_sweep.py",
            "runner": "tools/af/runner.py",
        },
        "approves": (
            "Nothing about how an avatar LOOKS. This proves a frame "
            "was posed, never that the pose is attractive or correct. "
            "Gary is the visual gate."
        ),
    }
