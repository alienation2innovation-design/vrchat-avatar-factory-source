# -*- coding: utf-8 -*-
"""Gary's review matrix, and the proof that the SKIN did what the bones did.

WHAT THIS IS FOR. The next human boundary is one picture packet:
ORIGINAL vs OLD FAILED vs NEW, across sixteen things Gary named. This
module is the harness the Blender lease-holder runs to produce that
packet -- and, more importantly, the acceptance the mesh has to satisfy
before any of those pictures is worth showing him.

THE HOLE IT FILLS, WHICH IS NOT A SMALL ONE.

Two modules already stand either side of this question and neither one
asks it.

  * `factory.motion.poseproof` proves the ARMATURE moved: driven bones
    rotated, witness bones displaced. It samples `pose.bones[].head`
    and never touches a vertex. A rig whose arm is bound to nothing at
    all passes every one of its checks.

  * `blender_scripts.builder.v2.deform_checks` measures the mesh, and
    every single one of its thresholds is a CEILING ON BADNESS --
    `max_edge_stretch`, `min_edge_compression`, `min_face_area_ratio`,
    mirror/reset/repeat deviation. Read the table: there is no floor
    anywhere in it. An arm with no weights at all deforms not at all,
    so it scores `max_edge_stretch` 1.0, `min_edge_compression` 1.0,
    `min_face_area_ratio` 1.0 -- a PERFECT card on every gate, in every
    pose, forever.

So between the two of them a limb can rotate its bones correctly, keep
its mesh pristine, and never move a millimetre of skin, and the whole
pipeline reports green. That is the deformation form of the vacuous
pass this repository has already been bitten by twice: once when a flat
dict made every gate return UNMEASURED and a truthy result printed PASS
for a known-bad build, and once when four of five eyelid shapes were
SIGN-INVERTED -- `EyeWide` narrowed the eye by 5.75 mm -- and no render
caught it, because a narrower eye is still a plausible-looking eye.

`blender_scripts/authoring/lb_face/f2_qa.py` fixed the eyelid case with
`APERTURE_EXPECTED`: a table saying what each shape must DO to a
measured aperture, in which DIRECTION, and by AT LEAST how many
millimetres. This module is that table for the limb.

THE MEASUREMENT IS ON THE SKIN AND THE PREDICTION IS FROM THE BONES.

Every measure here is taken on MESH REGION CENTROIDS, never on bone
heads, and that choice is the entire point. The magnitude it must reach
is predicted from the rig's own segment lengths. When the bones rotate
and the skin follows, the measured closure lands near the prediction.
When the bones rotate and the skin does not follow, the measurement is
zero while `poseproof` still says APPLIED and `deform_checks` still
says clean. Only a floor on a skin measurement can see that.

FOUR REFUSALS.

  * A COMPARISON ACROSS TWO DIFFERENT POSES. Every committed `sil_*`
    number is HANG pose and the probe that would be read against it
    measures REST, which on the shipped master is 50.370 mm of
    bideltoid -- in the direction of the defect being chased, so the
    pose difference reads exactly like the flaw. `row_comparability`
    puts every cross-leg row through
    `limb_silhouette_probe.compare_poses` and marks it POSE_CONFOUNDED
    when the poses differ. Gary's ruling of 2026-09-03 forbids
    certifying OR rejecting anatomy from such a row.

  * A DEFORMATION SCORE FROM THE ORIGINAL. The approved master records
    `armatures: 0`. It cannot be posed, so it has no rest-versus-posed
    pair and can never supply a deformation delta. That is
    IMPOSSIBLE_NO_ARMATURE, not a zero, and it must never be rendered
    as a number.

  * AN UNCALIBRATED FLOOR. Where no floor is derivable from the
    avatar's own measurements this module returns `Unmeasurable`
    rather than inventing one. Absence fails; it does not pass.

  * A REST-EQUIVALENT POSE SCORED AS THOUGH IT DEFORMED. This rig
    rests in a T-pose, so `tpose`, `abduction_90` and `open_hand` are
    identical to rest BY CONSTRUCTION. Their deformation ratio is
    1.000 because nothing moved, not because something moved well.

WHAT THIS MODULE NEVER DOES. It does not render, it does not promote,
it does not approve, and it never says a limb looks right. Gary is the
visual gate. Final acceptance is his ruling's "matched visual quality
+ anatomy + deformation", and this is only the third of those three.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from factory.motion import poseproof
from factory.motion.rigweights import Unmeasurable
from factory.visualqa.contracts import Comparability, Leg, LEG_ORDER

SCHEMA_VERSION = "af-deform-harness/1"

__all__ = [
    "SCHEMA_VERSION",
    "REVIEW_TOKENS", "BODY_VIEWS", "HAND_VIEWS", "BODY_POSES",
    "HAND_POSES", "TOKEN_KIND", "decompose_review_tokens",
    "STRIKEABLE", "REST_EQUIVALENT", "BLOCKED_CONTRACT",
    "IMPOSSIBLE_NO_ARMATURE", "reachability", "SUBSTITUTIONS",
    "CONTRACT_GATED_AXES", "contract_axis_path", "axis_declaration",
    "AXIS_DECLARED", "AXIS_UNDECLARED", "AXIS_UNKNOWN_NO_CONTRACT",
    "PINCH_MEASUREMENT",
    "substitution_for", "Cell", "matrix", "cell_count",
    "Direction", "INCREASE", "DECREASE", "HOLD",
    "DeformExpectation", "DEFORM_EXPECTED", "expectations_for",
    "reference_lengths", "resolve_floor", "measure", "score_pose",
    "row_comparability", "PASS", "FAIL", "UNMEASURABLE",
    "harness_document",
]


# =====================================================================
# 1. Gary's sixteen tokens, decomposed honestly
# =====================================================================
#
# The ruling names them in one breath -- "front, 3/4, side, back, arms
# down, T-pose, 90-degree abduction, forward raise, elbow bend, palm,
# back of hand, open, fist, point, pinch, opposition" -- and they are
# not sixteen pictures. Four are body CAMERA VIEWS, five are body
# POSES, two are hand CAMERA VIEWS and five are hand POSES. A view and
# a pose are orthogonal: the matrix they describe is
#
#     (4 body views x 5 body poses) + (2 hand views x 5 hand poses)
#       = 20 + 10 = 30 cells per leg, x 3 legs = 90 panels
#
# Anybody who reads the list as sixteen renders under-plans the job by
# a factor of five, so the decomposition is written down as data rather
# than left to a reader.

#: The sixteen, verbatim and in Gary's order.
REVIEW_TOKENS: tuple[str, ...] = (
    "front", "3/4", "side", "back",
    "arms down", "T-pose", "90-degree abduction", "forward raise",
    "elbow bend",
    "palm", "back of hand",
    "open", "fist", "point", "pinch", "opposition",
)

#: Camera views of the whole body.
BODY_VIEWS: tuple[str, ...] = ("front", "three_quarter", "side", "back")

#: Camera views of the hand. Gary names these two and no others, which
#: is the right pair: a four-digit hand's palmar and dorsal faces are
#: what a thumb's opposition is judged from.
HAND_VIEWS: tuple[str, ...] = ("palm", "back_of_hand")

#: Body poses, mapped onto `poseproof.POSE_SPECS` ids. The ids are that
#: module's, not new ones -- the pose table is not typed twice.
BODY_POSES: tuple[str, ...] = (
    "arms_down", "tpose", "abduction_90", "forward_raise", "elbow_90",
)

#: Hand poses, likewise.
HAND_POSES: tuple[str, ...] = (
    "open_hand", "fist", "point", "pinch", "opposition",
)

#: Each of Gary's sixteen tokens resolved to what it actually is.
TOKEN_KIND: dict[str, tuple[str, str]] = {
    "front": ("body_view", "front"),
    "3/4": ("body_view", "three_quarter"),
    "side": ("body_view", "side"),
    "back": ("body_view", "back"),
    "arms down": ("body_pose", "arms_down"),
    "T-pose": ("body_pose", "tpose"),
    "90-degree abduction": ("body_pose", "abduction_90"),
    "forward raise": ("body_pose", "forward_raise"),
    "elbow bend": ("body_pose", "elbow_90"),
    "palm": ("hand_view", "palm"),
    "back of hand": ("hand_view", "back_of_hand"),
    "open": ("hand_pose", "open_hand"),
    "fist": ("hand_pose", "fist"),
    "point": ("hand_pose", "point"),
    "pinch": ("hand_pose", "pinch"),
    "opposition": ("hand_pose", "opposition"),
}


def decompose_review_tokens() -> dict:
    """Gary's sixteen, split into the two axes they actually span."""
    out: dict[str, list] = {
        "body_view": [], "body_pose": [], "hand_view": [], "hand_pose": []}
    for token in REVIEW_TOKENS:
        kind, resolved = TOKEN_KIND[token]
        out[kind].append({"token": token, "id": resolved})
    return {
        "tokens": list(REVIEW_TOKENS),
        "by_kind": out,
        "counts": {k: len(v) for k, v in out.items()},
        "why": (
            "a view and a pose are orthogonal axes, so the sixteen "
            "tokens are not sixteen pictures: they span "
            "(4 body views x 5 body poses) + (2 hand views x 5 hand "
            "poses) = 30 cells per leg"
        ),
    }


# =====================================================================
# 2. What this rig can actually strike
# =====================================================================

#: The pose applies real channels and the frame differs from rest.
STRIKEABLE = "STRIKEABLE"
#: The pose is legitimately identical to the rest frame. It renders,
#: and its deformation ratio is 1.000 BY CONSTRUCTION.
REST_EQUIVALENT = "REST_EQUIVALENT"
#: The pose needs a contract-declared axis and the contract does not
#: declare it. It cannot be rendered at all, and rendering the rest
#: frame under its caption is the exact failure `poseproof` exists to
#: prevent.
#:
#: THIS STATE IS NOW DECIDED FROM THE CONTRACT AND NEVER FROM THE AXIS
#: NAME. It used to be decided by testing the channel's axis name for
#: membership of the literal tuple ("ABDUCTION", "OPPOSE") -- the set
#: that happened to be undeclared on the day that tuple was typed --
#: so it went on refusing `pinch` and `opposition` after
#: `contracts/anatomy/lord-zyvrax.json` grew
#: `hands.digits[].opposition_axis`, while printing the reason "no
#: contract declares that axis", which by then was FALSE.
#:
#: The cost was not cosmetic. `score_pose` returns on this state
#: BEFORE it expands a single expectation, so `DEFORM_EXPECTED
#: ["pinch"]`'s <= 5 mm row -- the one number Gary's ruling 5 says has
#: NO WAIVER -- was declared and dead, and the thumb solver could have
#: satisfied every gate that runs and still shipped a hand that cannot
#: pinch. A refusal is not a FAIL. It is silence.
BLOCKED_CONTRACT = "BLOCKED_CONTRACT"
#: The leg has no armature. Nothing to pose, in any pose, ever.
IMPOSSIBLE_NO_ARMATURE = "IMPOSSIBLE_NO_ARMATURE"

#: `axis_declaration` verdicts.
AXIS_DECLARED = "DECLARED"
AXIS_UNDECLARED = "UNDECLARED"
#: No contract reached this call. NOT a pass and NOT a proof of
#: absence -- the caller simply supplied no evidence. It blocks,
#: because absence of evidence is refused here rather than assumed.
AXIS_UNKNOWN_NO_CONTRACT = "UNKNOWN_NO_CONTRACT_SUPPLIED"

#: The one thing a contract-less call is still allowed to assume, and
#: it is dated, evidenced and one-way.
#:
#: `factory/packet/driver.py` calls `reachability` five times with no
#: contract, and until the Lead threads one through, blocking FLEXION
#: there would take `elbow_90` and `elbow_deep` -- two poses that
#: render correctly today -- away from the packet. So a contract-less
#: call may assume FLEXION and nothing else.
#:
#: MEASURED, 2026-09-04, on `contracts/anatomy/lord-zyvrax.json`: both
#: arm chains carry `elbow_bend_axis.local_axis == "Z"` with
#: `positive_is_flexion` false (Left) and true (Right), measured by
#: `arm_sweep.elbow_flexion_probe`. The assumption is true of this
#: avatar today; it is not a licence to add a second axis to this
#: tuple. ANY axis absent from it -- including one added to
#: `poseproof.CONTRACT_AXES` tomorrow -- blocks when no contract is
#: supplied. The list therefore fails CLOSED on novelty, which is the
#: opposite of the literal it replaces.
ASSUMED_DECLARED_WITHOUT_CONTRACT = ("FLEXION",)


def contract_axis_path(axis: str):
    """Split `CONTRACT_AXES[axis]["cite"]` into (dotted path, key).

    THE CITATION IS MADE EXECUTABLE. `poseproof.CONTRACT_AXES` already
    names, for every axis a pose may drive, the contract field that
    declares it -- `arm_chains[].abduction_axis`,
    `hands.digits[].opposition_axis`. The refusal this replaces PRINTED
    that citation and then decided the answer from a hard-coded name
    list instead of following it. Following it is the whole fix, and
    it cannot drift: change the cite and this lookup changes with it.

    Returns None when the cite is not a contract path at all. `CURL`
    cites `digit_axis.elect_closing_axis`, which is a FUNCTION -- that
    axis is ELECTED from bone heads and tails, not declared -- so CURL
    is correctly not contract-gated, and that is DERIVED here rather
    than typed into a second list that could disagree with the first.
    """
    entry = poseproof.CONTRACT_AXES.get(axis)
    if not entry:
        return None
    cite = entry.get("cite") or ""
    if "[]." not in cite:
        return None
    container, key = cite.split("[].", 1)
    if not container or not key or "[]" in key:
        return None
    return container.split("."), key


#: Every axis a pose may drive whose declaration lives in the anatomy
#: contract, DERIVED from `poseproof.CONTRACT_AXES` so that a new
#: contract axis is gated the day it is added. Today: ABDUCTION,
#: FLEXION, OPPOSE. CURL is absent by derivation, not by omission.
CONTRACT_GATED_AXES = tuple(sorted(
    a for a in poseproof.CONTRACT_AXES if contract_axis_path(a)))


def axis_declaration(axis: str, contract: dict | None) -> dict:
    """Does THIS contract declare THIS axis? Measured, never assumed.

    A declaration counts only when the cited key carries a NON-EMPTY
    MAPPING on at least one element of the cited list.

    THAT IS NOT PEDANTRY, IT IS THE NEGATIVE CONTROL. Both arm chains
    in `contracts/anatomy/lord-zyvrax.json` carry
    `"abduction_axis": null` -- the key is PRESENT and the declaration
    is ABSENT. A membership test (`"abduction_axis" in chain`) would
    unblock `arms_down` on a null, and a gate that stops refusing by
    never refusing is worse than the one it replaced, because it is
    silent about it.
    """
    entry = poseproof.CONTRACT_AXES.get(axis)
    if entry is None:
        return {"axis": axis, "verdict": AXIS_UNDECLARED,
                "why": (f"{axis!r} is not a contract axis at all; "
                        f"poseproof.CONTRACT_AXES does not define it"),
                "cite": None, "declared_on": []}
    cite = entry["cite"]
    path = contract_axis_path(axis)
    if path is None:
        return {"axis": axis, "verdict": AXIS_DECLARED,
                "why": (f"{axis} is not declared in a contract at all: "
                        f"it is elected from the rig's own geometry by "
                        f"{cite}, so there is no declaration to be "
                        f"missing"),
                "cite": cite, "declared_on": None}
    if contract is None:
        if axis in ASSUMED_DECLARED_WITHOUT_CONTRACT:
            return {"axis": axis, "verdict": AXIS_DECLARED,
                    "why": (f"no contract was supplied to this call. "
                            f"{axis} is on the dated "
                            f"ASSUMED_DECLARED_WITHOUT_CONTRACT list, "
                            f"which exists only so contract-less "
                            f"callers keep rendering what they render "
                            f"today; pass `contract=` for the measured "
                            f"answer"),
                    "cite": cite, "declared_on": None}
        return {"axis": axis, "verdict": AXIS_UNKNOWN_NO_CONTRACT,
                "why": (f"no contract was supplied to this call, so "
                        f"whether {cite} is declared is UNKNOWN here "
                        f"-- this is not a claim that it is missing. "
                        f"An unchecked axis is refused rather than "
                        f"assumed"),
                "cite": cite, "declared_on": []}
    container, key = path
    node: object = contract
    for step in container:
        if not isinstance(node, dict):
            node = None
            break
        node = node.get(step)
    entries = node if isinstance(node, list) else []
    declared_on = []
    for index, item in enumerate(entries):
        if not isinstance(item, dict):
            continue
        value = item.get(key)
        if isinstance(value, dict) and value:
            declared_on.append(item.get("name") or item.get("side")
                               or index)
    if declared_on:
        return {"axis": axis, "verdict": AXIS_DECLARED,
                "why": f"{cite} is declared on {declared_on}",
                "cite": cite, "declared_on": declared_on}
    return {"axis": axis, "verdict": AXIS_UNDECLARED,
            "why": (f"{cite} carries no non-empty declaration on any "
                    f"of the {len(entries)} entries the contract has; "
                    f"a key present with a null or empty value is an "
                    f"ABSENT declaration, not a present one"),
            "cite": cite, "declared_on": []}


def reachability(pose_id: str, *, leg: str = Leg.NEW.value,
                 contract: dict | None = None) -> dict:
    """Can this leg strike this pose, and if not, what unblocks it?

    The ORIGINAL is answered first and separately, because no property
    of the pose matters for a subject with `armatures: 0`.

    `contract` IS THE EVIDENCE. Pass the avatar's anatomy contract and
    every contract-gated axis is answered against it. Omit it and each
    such axis -- except the dated FLEXION assumption above -- is
    refused as UNKNOWN_NO_CONTRACT_SUPPLIED: still a refusal, still
    saying so, and never claiming the contract lacks the axis.
    `score_pose` and `harness_document` hold the contract and pass it.
    """
    if leg == Leg.ORIGINAL.value:
        return {
            "pose": pose_id, "leg": leg, "state": IMPOSSIBLE_NO_ARMATURE,
            "why": (
                "the approved original records `armatures: 0`, and the "
                "limb authority contract refuses to pose it: there is "
                "nothing to pose and posing it would invent authority. "
                "It supplies exactly one pose, `as_authored`, measured "
                "at 44.433 deg (L) / 44.192 deg (R) of abduction with "
                "the elbow flexed 15.397 / 14.582 deg"
            ),
            "unblocked_by": None,
        }

    spec = poseproof.resolve_pose(pose_id)
    gated = sorted({c.axis for c in spec.channels
                    if c.axis in CONTRACT_GATED_AXES})
    axes = {a: axis_declaration(a, contract) for a in gated}
    blocking = sorted(a for a, d in axes.items()
                      if d["verdict"] != AXIS_DECLARED)
    if blocking:
        return {
            "pose": pose_id, "leg": leg, "state": BLOCKED_CONTRACT,
            "needs_axis": blocking,
            "axes": axes,
            "contract_seen": contract is not None,
            "why": (
                f"the pose drives {blocking} and "
                + "; ".join(axes[a]["why"] for a in blocking)
                + "; rendering it would put the rest frame under this "
                  "pose's caption"
            ),
            "unblocked_by": poseproof.CONTRACT_AXES[blocking[0]]["cite"],
        }
    # THE POSE TABLE'S OWN TEXT CAN BE OLDER THAN THE CONTRACT.
    # `POSE_SPECS["pinch"].why` opens "REFUSES ON THIS RIG, AND THE
    # REFUSAL IS THE POINT ... no contract declares an opposition
    # axis", which was true when it was typed and is not true now.
    # Emitting it bare under a STRIKEABLE state would hand the reader
    # a refusal paragraph on a pose that just resolved. It is not this
    # module's string to edit -- `pose_digest` hashes it, so rewriting
    # it moves every recorded digest for that pose -- so it is quoted
    # as provenance, behind this call's actual answer.
    why = spec.why
    if axes:
        why = ("; ".join(axes[a]["why"] for a in sorted(axes))
               + ". NOTE, the sentence that follows is the POSE "
                 "TABLE's own text and may predate the declaration "
                 "above -- it is quoted as provenance, not as this "
                 "call's answer: " + spec.why)
    if spec.rest_equivalent:
        return {
            "pose": pose_id, "leg": leg, "state": REST_EQUIVALENT,
            "axes": axes,
            "contract_seen": contract is not None,
            "why": why,
            "unblocked_by": None,
        }
    return {
        "pose": pose_id, "leg": leg, "state": STRIKEABLE,
        "axes": axes,
        "contract_seen": contract is not None,
        "why": why,
        "unblocked_by": None,
    }


# ---------------------------------------------------------------------
# The substitutions, and why each one is not a quiet relabelling
# ---------------------------------------------------------------------
#
# A substitution here NEVER changes what a pose is called in the packet.
# The cell keeps Gary's caption and carries the substitute beside it
# with this reasoning attached, so he is looking at a labelled swap
# rather than at a picture that silently is not what it says.

SUBSTITUTIONS: dict[str, dict] = {
    "abduction_90": {
        "substitute": "overhead",
        "why": (
            "90 degrees of abduction from the anatomical position IS a "
            "T-pose, and this rig rests in one -- "
            "`contracts/anatomy/lord-zyvrax.json: rest_pose.space == "
            "\"t_pose\"`. So `abduction_90` as literally written is the "
            "IDENTITY TRANSFORM: it renders the same pixels as `tpose`, "
            "and a deformation ratio taken on it is 1.000 because "
            "nothing moved. `overhead` is the reachable pose that "
            "actually changes arm elevation from this rest -- upper arm "
            "local Z +90, already driven by `arm_sweep.POSES"
            "['arm.overhead']`."
        ),
        "honestly": (
            "`overhead` is 90 degrees of rotation FROM THIS RIG'S REST, "
            "which is ~180 degrees of ANATOMICAL abduction, not 90. It "
            "is not the pose Gary named and must not be captioned as "
            "though it were. It is offered because it is the only "
            "reachable pose that loads the deltoid cap and opens the "
            "axilla, which is what he is trying to see."
        ),
        "caveat": (
            "`overhead` drives the upper arm's local Z, which "
            "`arm.cross_body` also drives at -75. A single local axis "
            "cannot sweep both the vertical and the horizontal plane, "
            "so one of those two names is mislabelled and nothing "
            "host-side can say which. Run "
            "`poseproof.abduction_probe_plan()` when the Blender lease "
            "frees; it settles this and unblocks `arms_down` at the "
            "same time."
        ),
    },
}


def substitution_for(pose_id: str) -> dict | None:
    """The declared substitute for a pose, or None."""
    entry = SUBSTITUTIONS.get(pose_id)
    if entry is None:
        return None
    return dict(entry, pose=pose_id)


# =====================================================================
# 3. The matrix
# =====================================================================

@dataclass(frozen=True)
class Cell:
    """One (view, pose) cell of the review matrix, for all three legs."""

    view: str
    pose: str
    subject: str                     # "body" | "hand"
    caption: str                     # Gary's own words

    def as_dict(self, contract: dict | None = None) -> dict:
        legs = {}
        for leg in LEG_ORDER:
            reach = reachability(self.pose, leg=leg.value,
                                 contract=contract)
            legs[leg.value] = {
                "state": reach["state"],
                "why": reach["why"],
                "unblocked_by": reach.get("unblocked_by"),
                "axes": reach.get("axes"),
            }
        out = {
            "id": f"{self.subject}:{self.view}:{self.pose}",
            "view": self.view,
            "pose": self.pose,
            "subject": self.subject,
            "caption": self.caption,
            "contract_seen": contract is not None,
            "pose_digest": poseproof.pose_digest(
                poseproof.resolve_pose(self.pose)),
            "legs": legs,
        }
        sub = substitution_for(self.pose)
        if sub is not None:
            out["substitution"] = sub
        return out


def matrix() -> list[Cell]:
    """Every cell of Gary's review matrix, body first then hand."""
    caption = {resolved: token for token, (_, resolved)
               in TOKEN_KIND.items()}
    cells = []
    for view in BODY_VIEWS:
        for pose in BODY_POSES:
            cells.append(Cell(view=view, pose=pose, subject="body",
                              caption=caption[pose]))
    for view in HAND_VIEWS:
        for pose in HAND_POSES:
            cells.append(Cell(view=view, pose=pose, subject="hand",
                              caption=caption[pose]))
    return cells


def cell_count(contract: dict | None = None) -> dict:
    """How big the job is, per leg and in total.

    `contract` is optional so that the two callers which do not have
    one keep working. WITHOUT IT THE BLOCKED COUNT IS AN UPPER BOUND,
    not a measurement: a contract-gated axis nobody checked is counted
    as blocked.
    """
    cells = matrix()
    per_leg = len(cells)
    states: dict[str, int] = {}
    for cell in cells:
        for leg in LEG_ORDER:
            state = reachability(cell.pose, leg=leg.value,
                                 contract=contract)["state"]
            states[state] = states.get(state, 0) + 1
    poses = sorted(set(BODY_POSES) | set(HAND_POSES))
    by_pose = {p: reachability(p, contract=contract)["state"]
               for p in poses}
    return {
        "cells_per_leg": per_leg,
        "legs": len(LEG_ORDER),
        "panels_total": per_leg * len(LEG_ORDER),
        "panel_states": states,
        "poses": by_pose,
        "renderable_poses": sorted(
            p for p, s in by_pose.items()
            if s in (STRIKEABLE, REST_EQUIVALENT)),
        "deformation_bearing_poses": sorted(
            p for p, s in by_pose.items() if s == STRIKEABLE),
    }


# =====================================================================
# 4. What the skin must DO -- direction and minimum magnitude
# =====================================================================

Direction = str
#: the measure must grow
INCREASE = "increase"
#: the measure must shrink
DECREASE = "decrease"
#: the measure must stay put. The negative check, and the only one that
#: can tell a `point` whose index also curled from a `fist` with the
#: wrong caption.
HOLD = "hold"


@dataclass(frozen=True)
class DeformExpectation:
    """One skin measurement, its required direction, and its floor.

    `floor_ratio` is a fraction of a NAMED reference length taken from
    the avatar's own anatomy contract, because this package's standing
    rule is that every threshold is a ratio of the avatar's own
    measurements where a ratio is meaningful. An absolute floor has to
    say `absolute=True` and say why.

    `floor_ratio is None and not absolute` means NO FLOOR IS DERIVABLE.
    That is not a pass: `resolve_floor` returns `Unmeasurable` and
    `score_pose` refuses the row.
    """

    measure: str
    direction: Direction
    reference: str | None            # key into `reference_lengths`
    floor_ratio: float | None
    why: str
    absolute: bool = False
    absolute_mm: float | None = None
    absolute_why: str | None = None
    #: A CEILING ON THE POSED SAMPLE'S ABSOLUTE VALUE, in millimetres.
    #: Every other field on this class describes the CHANGE between
    #: rest and posed. That vocabulary cannot express "the tips must
    #: END UP within 5 mm of each other", and writing such a
    #: requirement as `absolute_mm` -- which is a floor on the change
    #: -- accepts and rejects the wrong hands in BOTH directions. See
    #: `DEFORM_EXPECTED["pinch"]`.
    ceiling_mm: float | None = None
    ceiling_why: str | None = None
    #: The ceiling comes from a RULING that declares no waiver, so a
    #: measured breach of it may not be downgraded to UNMEASURABLE by
    #: an unmeasured row beside it. `score_pose` checks these first.
    unwaivable: bool = False
    cite: str = ""

    def __post_init__(self):
        if self.absolute and not self.absolute_why:
            raise ValueError(
                f"{self.measure}: an absolute floor must say why it is "
                f"absolute rather than a ratio of the avatar's own body")
        if self.absolute and self.absolute_mm is None:
            raise ValueError(
                f"{self.measure}: absolute floor declared with no value")
        if self.ceiling_mm is not None and not self.ceiling_why:
            raise ValueError(
                f"{self.measure}: a ceiling must say why it is a "
                f"ceiling on the posed value rather than a floor on "
                f"the change")
        if self.unwaivable and self.ceiling_mm is None:
            raise ValueError(
                f"{self.measure}: `unwaivable` describes a ceiling and "
                f"none is declared")

    def as_dict(self) -> dict:
        out = {
            "measure": self.measure,
            "direction": self.direction,
            "reference": self.reference,
            "floor_ratio": self.floor_ratio,
            "absolute": self.absolute,
            "why": self.why,
        }
        if self.absolute:
            out["absolute_mm"] = self.absolute_mm
            out["absolute_why"] = self.absolute_why
        if self.ceiling_mm is not None:
            out["ceiling_mm"] = self.ceiling_mm
            out["ceiling_why"] = self.ceiling_why
            out["unwaivable"] = self.unwaivable
        if self.cite:
            out["cite"] = self.cite
        return out


#: The geometric model this module predicts arm magnitudes with, and
#: the one datum in the contract that validates it.
#:
#: Two rigid segments hinged at the elbow put the wrist at
#:
#:     d(theta) = sqrt(u^2 + l^2 + 2*u*l*cos(theta))
#:
#: for a flexion of `theta` from straight. At theta = 0 that is u + l =
#: 432.348 mm against the contract's own MEASURED rest wrist-to-shoulder
#: separation of 431.084 mm -- the model is right to 1.264 mm, 0.29%, on
#: this rig's real numbers. At theta = 90 it predicts 311.058 mm, a
#: closure of 120.026 mm from rest.
ARM_MODEL = {
    "upper_mm": 175.587,
    "lower_mm": 256.761,
    "rest_separation_mm": 431.084,
    "cite": ("contracts/anatomy/lord-zyvrax.json: "
             "arm_chains[].elbow_bend_axis.measured_by"),
    "validation": {
        "straight_line_mm": 432.348,
        "contract_measured_rest_mm": 431.084,
        "model_error_mm": 1.264,
        "model_error_pct": 0.29,
    },
    "note": (
        "THE SEGMENTS ARE QUOTED SWAPPED WHEREVER THIS CAMPAIGN HAS "
        "REPEATED THEM: 175.587 is the HUMERUS (the short bone) and "
        "256.761 the forearm. The contract's own sentence -- 'the "
        "anatomical minimum the two segment lengths allow is "
        "|256.761 - 175.587| = 81.174mm' -- is order-free and so does "
        "not settle it; the arithmetic here needs it settled, and a "
        "forearm shorter than its humerus is not this character."
    ),
    "open_discrepancy": (
        "the contract records a DEEPEST measured closure to 112.396 mm "
        "about -Z from a sweep it describes as 30-150 degrees. This "
        "model puts 150 degrees at 136.636 mm and only reaches 112.396 "
        "at ~158 degrees. Either the sweep ran past its stated bound or "
        "the sampled point is not the wrist head. It does not affect "
        "the elbow_90 floor below, which is anchored at 90 degrees, but "
        "the lease-holder should not treat 112.396 as a 150-degree "
        "figure until it is re-derived."
    ),
}


def _predicted_elbow_closure_mm(degrees: float = 90.0) -> float:
    u, l = ARM_MODEL["upper_mm"], ARM_MODEL["lower_mm"]
    d = math.sqrt(u * u + l * l
                  + 2.0 * u * l * math.cos(math.radians(degrees)))
    return ARM_MODEL["rest_separation_mm"] - d


#: Half the closure the rig's own bones force at 90 degrees. A mesh
#: that follows its skeleton lands near 120 mm; a mesh bound to nothing
#: lands at 0; sampling noise is well under a millimetre. Half is
#: therefore far above noise and far below the real effect, which is
#: the same standing that `APERTURE_EXPECTED`'s 8.0 / 2.0 / 1.0 / 0.3
#: have in `f2_qa.py`.
_ELBOW_FLOOR_FRACTION = 0.5


#: WHAT `thumb_pinch_gap_mm` IS, SO THE NEXT READER CANNOT MISTAKE
#: IT FOR A CONTACT TEST.
#:
#: It is a BONE-TAIL distance. `z12-thumb-prep` verified that by
#: parsing `blender_scripts/authoring/lb_correct/c17_pinch_sweep.py`'s
#: AST: none of `tip_world`, `tip_bone` or `gap_mm` touches the mesh.
#: A bone-tail gap of 0 mm is compatible with pads that interpenetrate
#: deeply AND with pads still millimetres apart, because each distal
#: tail sits inside its own digit rather than on the pad surface.
#:
#: So satisfying this ceiling is NECESSARY AND NOT SUFFICIENT. It can
#: FAIL a hand that cannot pinch, which is what this module needs it
#: for; it cannot certify one that can. The pad-surface instrument
#: that could does not exist in the tree yet, and building it needs
#: the Blender lease and a thumb that has been authored.
PINCH_MEASUREMENT = {
    "fact": "thumb_pinch_gap_mm",
    "is": "the distance between two BONE TAILS",
    "produced_by": ("blender_scripts/authoring/lb_correct/"
                    "c17_pinch_sweep.py"),
    "verified_by": ("docs/r14/ZYVRAX-THUMB-PREP.md section 5, by AST: "
                    "tip_world / tip_bone / gap_mm never touch the mesh"),
    "is_not": "two pads touching",
    "sufficiency": ("NECESSARY, NOT SUFFICIENT. This ceiling can fail "
                    "a hand that cannot pinch. It cannot certify one "
                    "that can"),
    "must_later_be_measured_on": {
        "surface_a": ("thumb_distal_pad -- the palmar surface of "
                      "{side}ThumbDistal: the vertices whose "
                      "ThumbDistal weight >= 0.5 lying on the -N side "
                      "of the digit's own axis"),
        "surface_b": ("index_distal_pad -- the same construction on "
                      "{side}IndexDistal"),
        "method": ("minimum vertex-to-surface distance on the "
                   "depsgraph-evaluated mesh, SIGNED, negative when "
                   "the pads interpenetrate"),
        "pose": ("the driven pinch pose: poseproof.POSE_SPECS['pinch'] "
                 "-- Index CURL 60 deg, Thumb OPPOSE 45 deg about the "
                 "axis elected from the declared target"),
        "spec": "docs/r14/ZYVRAX-THUMB-PREP.md section 5",
        "owner": ("the lane that holds the Blender lease AND an "
                  "authored thumb. Not this module, and not by "
                  "repointing the key below"),
    },
}


DEFORM_EXPECTED: dict[str, tuple[DeformExpectation, ...]] = {
    "elbow_90": (
        DeformExpectation(
            measure="wrist_to_shoulder_mm",
            direction=DECREASE,
            reference="arm_span_mm",
            floor_ratio=(_ELBOW_FLOOR_FRACTION
                         * _predicted_elbow_closure_mm(90.0)
                         / (ARM_MODEL["upper_mm"] + ARM_MODEL["lower_mm"])),
            why=(
                "measured between the WRIST region's mesh centroid and "
                "the SHOULDER region's mesh centroid, never between "
                "bone heads. Two rigid segments hinged 90 degrees put "
                "the wrist 120.026 mm closer to the shoulder on this "
                "rig's own lengths; the floor is half of that. A limb "
                "whose bones rotate while its skin stays put measures "
                "0.0 here and passes every gate in `deform_checks`, "
                "which is the case this floor exists for."
            ),
            cite=ARM_MODEL["cite"],
        ),
    ),
    "forward_raise": (
        DeformExpectation(
            measure="axilla_gap_mm",
            direction=INCREASE,
            reference=None,
            floor_ratio=None,
            why=(
                "a forward raise opens the underarm, and the axilla is "
                "one of the fourteen regions on Gary's objective list. "
                "NO FLOOR IS DERIVABLE: the rejected T-pose axilla "
                "measured a 57.3 mm bridging membrane rather than a "
                "fold, so the rest value is a known defect and a "
                "fraction of it would be calibrating against the bug. "
                "`axilla_web_metric` in "
                "`blender_scripts/builder/v2/deform_checks.py` is the "
                "instrument; the floor waits on one measured run of a "
                "candidate whose axilla is not already a membrane."
            ),
            cite="blender_scripts/builder/v2/deform_checks.py:"
                 "axilla_web_metric",
        ),
    ),
    "fist": (
        DeformExpectation(
            measure="digit_tip_to_palm_mm:*",
            direction=DECREASE,
            reference="digit_length_mm:*",
            floor_ratio=0.35,
            why=(
                "every declared digit closes, so every declared digit's "
                "tip must approach the palm centre. Scaled per digit by "
                "that digit's OWN measured length -- Thumb 49.34, Index "
                "42.70, Middle 57.90, Little 49.34 mm -- so a short "
                "digit is not held to a long digit's travel. A single "
                "hinge rotated 90 degrees moves a tip 2L*sin(45) = "
                "1.414L, so 0.35L is a floor even a curl distributed "
                "across three joints clears comfortably, while an "
                "unweighted digit measures 0."
            ),
            cite=("contracts/anatomy/lord-zyvrax.json: hands.digits[]."
                  "opposability_evidence.lengths_mm"),
        ),
    ),
    "point": (
        DeformExpectation(
            measure="digit_tip_to_palm_mm:Thumb,Middle,Little",
            direction=DECREASE,
            reference="digit_length_mm:*",
            floor_ratio=0.35,
            why=("`GESTURE_CLOSED_DIGITS['point']` closes Thumb, "
                 "Middle and Little; same scaling as `fist`."),
            cite="factory.motion.sweep:GESTURE_CLOSED_DIGITS",
        ),
        DeformExpectation(
            measure="digit_tip_to_palm_mm:Index",
            direction=HOLD,
            reference="digit_length_mm:Index",
            floor_ratio=0.10,
            why=(
                "THE NEGATIVE CHECK, and the only one that can tell a "
                "point from a fist with the wrong caption. A "
                "positive-only proof sees three digits close and says "
                "APPLIED whether or not the index closed too. Here "
                "`floor_ratio` is a CEILING on movement: the index tip "
                "may not travel more than 0.10 of its own length."
            ),
            cite="factory.motion.poseproof:UNMOVED_WITNESS",
        ),
    ),
    "pinch": (
        DeformExpectation(
            measure="thumb_pinch_gap_mm",
            direction=DECREASE,
            reference=None,
            floor_ratio=None,
            ceiling_mm=5.0,
            unwaivable=True,
            ceiling_why=(
                "Gary's ruling of 2026-09-04, section 5: 'Required "
                "pinch <= 5 mm. No waiver.' It is the single number in "
                "the whole ruling set that admits no exception, and it "
                "is a CONTACT DISTANCE -- a ceiling on where the tips "
                "END UP, not a floor on how far the gap travelled. "
                "That distinction accepts and rejects opposite hands: "
                "a gap walking 52.7458 -> 47.7458 mm shrank exactly "
                "5 mm and satisfies any direction row whose floor is "
                "5.0, while the hand is 42.7458 mm away from being "
                "able to pinch at all; and a hand already pinching at "
                "4.0 -> 3.0 mm fails that same row while satisfying "
                "the ruling outright. It is a RULING, which this "
                "module may not scale, waive or move."
            ),
            why=(
                "the terminal condition of the whole thumb chain: base "
                "-> opposition plane -> length -> MCP/IP -> trajectory "
                "-> pinch. NO FLOOR IS DERIVABLE for the MOVEMENT, so "
                "this direction row is UNMEASURABLE by declaration and "
                "the ceiling beside it is what carries the ruling. The "
                "5.0 mm is deliberately NOT reused as a movement "
                "floor: a floor built from it would reward a hand that "
                "merely closed a little. A real floor here waits on a "
                "measured pinch trajectory the thumb solver does not "
                "yet have. Consequence, stated plainly: this pose can "
                "FAIL and cannot yet PASS -- see `PINCH_MEASUREMENT`, "
                "the gap is between BONE TAILS and is necessary, not "
                "sufficient."
            ),
            cite="docs/r14/ZYVRAX-RULINGS-BUILD-MODE.md section 5",
        ),
    ),
    "opposition": (
        DeformExpectation(
            measure="thumb_tip_to_palm_mm",
            direction=DECREASE,
            reference="digit_length_mm:Thumb",
            floor_ratio=0.35,
            why=(
                "thumb-to-palm opposition on its own, scaled by the "
                "thumb's own 49.34 mm. UNREACHABLE TODAY, and the "
                "reason is a contract that contradicts a ruling -- see "
                "`opposition_conflict()`."
            ),
            cite="docs/r14/ZYVRAX-RULINGS-BUILD-MODE.md section 4",
        ),
    ),
    "arms_down": (
        DeformExpectation(
            measure="axilla_gap_mm",
            direction=DECREASE,
            reference=None,
            floor_ratio=None,
            why=(
                "arms down closes the underarm. NO FLOOR IS DERIVABLE "
                "for the same reason as `forward_raise`, and the pose "
                "is BLOCKED_CONTRACT anyway: no contract declares the "
                "abduction axis."
            ),
            cite="factory.motion.poseproof:abduction_probe_plan",
        ),
    ),
}


def expectations_for(pose_id: str) -> tuple[DeformExpectation, ...]:
    """What the skin must do in this pose. Empty for rest-equivalents.

    An empty tuple is a real answer here, not a gap: `tpose`,
    `abduction_90` and `open_hand` ARE the rest frame on this rig, and
    a floor on a pose that does not move would fail every correct
    candidate.
    """
    return DEFORM_EXPECTED.get(pose_id, ())


# ---------------------------------------------------------------------
# Reference lengths, read from the contract rather than typed here
# ---------------------------------------------------------------------

def reference_lengths(contract: dict) -> dict:
    """The avatar's own measurements that floors are scaled by.

    Anatomy comes from the contract, never from a constant -- the rule
    this package states about itself. A missing measurement becomes
    `Unmeasurable`, so a floor that depends on it refuses instead of
    silently scaling by zero.
    """
    out: dict[str, object] = {}
    chains = contract.get("arm_chains") or []
    hands = contract.get("hands") or {}

    lengths = {}
    for digit in (hands.get("digits") or []):
        name = digit.get("name")
        evidence = (digit.get("opposability_evidence") or {})
        for key, value in (evidence.get("lengths_mm") or {}).items():
            lengths.setdefault(key, value)
        if name and name not in lengths:
            lengths[name] = None
    for name, value in lengths.items():
        key = f"digit_length_mm:{name}"
        out[key] = value if isinstance(value, (int, float)) else \
            Unmeasurable("NO_DIGIT_LENGTH",
                         f"{name} has no measured length in the contract",
                         digit=name)

    if chains:
        out["arm_span_mm"] = (ARM_MODEL["upper_mm"]
                              + ARM_MODEL["lower_mm"])
    else:
        out["arm_span_mm"] = Unmeasurable(
            "NO_ARM_CHAIN",
            "the contract declares no arm_chains, so no segment length "
            "is available to scale an arm floor by")
    return out


def resolve_floor(expectation: DeformExpectation, refs: dict,
                  *, digit: str | None = None):
    """The floor in millimetres, or `Unmeasurable` with the reason.

    Never returns 0.0 for "could not work it out". A zero floor passes
    everything, which is the vacuous pass wearing a number.
    """
    if expectation.absolute:
        return float(expectation.absolute_mm)
    if expectation.floor_ratio is None:
        return Unmeasurable(
            "UNCALIBRATED_FLOOR",
            f"{expectation.measure} has no derivable floor; "
            f"{expectation.why.split('.')[0].strip()}",
            measure=expectation.measure)
    key = expectation.reference
    if key and key.endswith(":*"):
        if digit is None:
            return Unmeasurable(
                "NO_DIGIT_SELECTED",
                f"{expectation.measure} is scaled per digit and no "
                f"digit was named", measure=expectation.measure)
        key = key[:-1] + digit
    value = refs.get(key)
    if isinstance(value, Unmeasurable):
        return value
    if not isinstance(value, (int, float)):
        return Unmeasurable(
            "NO_REFERENCE_LENGTH",
            f"{expectation.measure} scales by {key!r}, which the "
            f"contract does not supply", measure=expectation.measure,
            reference=key)
    return float(expectation.floor_ratio) * float(value)


# =====================================================================
# 5. Scoring a pose -- sign first, then magnitude
# =====================================================================

PASS = "PASS"
FAIL = "FAIL"
#: Distinct from FAIL on purpose: nothing was measured, so nothing is
#: known. It is never a pass, and it is never reported as a number.
UNMEASURABLE = "UNMEASURABLE"


def measure(rest: dict, posed: dict, key: str):
    """One signed change in millimetres, or `Unmeasurable`.

    Both samples must carry the key. A sample that silently lacks a
    measurement is the missing-key case that has produced a vacuous
    PASS in this repository before, so it refuses here.
    """
    for name, sample in (("rest", rest), ("posed", posed)):
        if key not in (sample.get("measures") or {}):
            return Unmeasurable(
                "MISSING_MEASURE",
                f"the {name} sample carries no {key!r}",
                measure=key, sample=name)
    a = (rest.get("measures") or {})[key]
    b = (posed.get("measures") or {})[key]
    if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return Unmeasurable(
            "NON_NUMERIC_MEASURE",
            f"{key!r} is not a number in one of the samples",
            measure=key)
    return float(b) - float(a)


def _expand(expectation: DeformExpectation, refs: dict) -> list:
    """One expectation into its per-digit rows."""
    measure_key = expectation.measure
    if ":" not in measure_key:
        return [(measure_key, None)]
    stem, selector = measure_key.split(":", 1)
    if selector == "*":
        digits = sorted(
            k.split(":", 1)[1] for k in refs if k.startswith("digit_length_mm:"))
        return [(f"{stem}:{d}", d) for d in digits]
    return [(f"{stem}:{d}", d) for d in selector.split(",")]


def _posed_value(posed: dict, key: str):
    """The POSED sample's ABSOLUTE value for `key`, or `Unmeasurable`.

    `measure()` above returns a CHANGE and deliberately requires both
    samples. A ceiling is a statement about where the pose ENDED, so
    it reads one sample -- and refuses when that sample is silent,
    because a missing measurement has produced a vacuous PASS in this
    repository before.
    """
    measures = posed.get("measures") or {}
    if key not in measures:
        return Unmeasurable(
            "MISSING_MEASURE",
            f"the posed sample carries no {key!r}, so its ceiling "
            f"cannot be evaluated; absence is not a pass",
            measure=key, sample="posed")
    value = measures[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return Unmeasurable(
            "NON_NUMERIC_MEASURE",
            f"{key!r} is not a number in the posed sample",
            measure=key)
    return float(value)


def score_pose(pose_id: str, rest: dict, posed: dict, contract: dict,
               *, leg: str = Leg.NEW.value) -> dict:
    """Did the skin do what this pose requires, in sign and magnitude?

    Refuses before it measures anything when the leg cannot be posed,
    when the pose cannot be struck, or when the two samples are not the
    same pose pair.
    """
    reach = reachability(pose_id, leg=leg, contract=contract)
    if reach["state"] == IMPOSSIBLE_NO_ARMATURE:
        return {"schema_version": SCHEMA_VERSION, "pose": pose_id,
                "leg": leg, "verdict": UNMEASURABLE,
                "why": reach["why"], "rows": [],
                "refusal": IMPOSSIBLE_NO_ARMATURE}
    if reach["state"] == BLOCKED_CONTRACT:
        return {"schema_version": SCHEMA_VERSION, "pose": pose_id,
                "leg": leg, "verdict": UNMEASURABLE,
                "why": reach["why"], "rows": [],
                "refusal": BLOCKED_CONTRACT,
                "unblocked_by": reach["unblocked_by"]}
    if reach["state"] == REST_EQUIVALENT:
        return {"schema_version": SCHEMA_VERSION, "pose": pose_id,
                "leg": leg, "verdict": UNMEASURABLE,
                "why": (
                    f"{pose_id} IS the rest frame on this rig, so its "
                    f"deformation ratio is 1.000 by construction and "
                    f"not by quality. Scoring it would certify a rig "
                    f"that deforms nothing. " + reach["why"]),
                "rows": [], "refusal": REST_EQUIVALENT}

    # The samples must be a rest/posed pair of THIS pose. A rest sample
    # labelled with another pose is the confound this module refuses.
    # The rest baseline may honestly be captioned `rest` or `tpose` on
    # this rig, so it is not checked against a list. The POSED sample
    # is: a delta taken across two different poses measures the pose.
    declared_posed = (posed.get("pose") or "").strip()
    if declared_posed and declared_posed != pose_id:
        return {"schema_version": SCHEMA_VERSION, "pose": pose_id,
                "leg": leg, "verdict": UNMEASURABLE,
                "why": (f"the posed sample declares {declared_posed!r} "
                        f"and was scored as {pose_id!r}; a deformation "
                        f"delta across two poses measures the pose"),
                "rows": [], "refusal": "POSE_MISLABELLED"}

    refs = reference_lengths(contract)
    rows, failures, unmeasurable = [], [], []
    ruling_failures = []
    for expectation in expectations_for(pose_id):
        for key, digit in _expand(expectation, refs):
            floor = resolve_floor(expectation, refs, digit=digit)
            change = measure(rest, posed, key)
            row = {
                "measure": key,
                "direction": expectation.direction,
                "floor_mm": (str(floor) if isinstance(floor, Unmeasurable)
                             else round(floor, 4)),
                "change_mm": (str(change) if isinstance(change, Unmeasurable)
                              else round(change, 4)),
                "why": expectation.why,
            }
            if isinstance(floor, Unmeasurable) or \
                    isinstance(change, Unmeasurable):
                row["verdict"] = UNMEASURABLE
                unmeasurable.append(key)
            else:
                if expectation.direction == DECREASE:
                    ok = change <= -floor
                elif expectation.direction == INCREASE:
                    ok = change >= floor
                else:                                    # HOLD
                    ok = abs(change) <= floor
                row["verdict"] = PASS if ok else FAIL
                if not ok:
                    failures.append(key)
            rows.append(row)

            # THE CEILING IS ON THE POSED VALUE. A direction row asks
            # how far the measure MOVED; a ceiling asks where it
            # ENDED. Gary's pinch is the second kind, so it gets its
            # own row rather than borrowing the floor's arithmetic.
            if expectation.ceiling_mm is None:
                continue
            ceiling = float(expectation.ceiling_mm)
            value = _posed_value(posed, key)
            crow = {
                "measure": f"{key}<=ceiling",
                "direction": "ceiling",
                "ceiling_mm": round(ceiling, 4),
                "posed_mm": (str(value) if isinstance(value, Unmeasurable)
                             else round(value, 4)),
                "unwaivable": bool(expectation.unwaivable),
                "why": expectation.ceiling_why,
                "cite": expectation.cite,
            }
            if isinstance(value, Unmeasurable):
                crow["verdict"] = UNMEASURABLE
                unmeasurable.append(crow["measure"])
            elif value <= ceiling:
                crow["verdict"] = PASS
            else:
                crow["verdict"] = FAIL
                failures.append(crow["measure"])
                if expectation.unwaivable:
                    ruling_failures.append(crow["measure"])
            rows.append(crow)

    if ruling_failures:
        # NO WAIVER MEANS NO WAIVER, AND SILENCE IS A WAIVER. The
        # ordering below reports UNMEASURABLE ahead of FAIL, which is
        # right for a floor -- an unmeasured row is not a passed row --
        # but it would let one unmeasured neighbour downgrade a
        # MEASURED breach of a ruling to "nothing is known here". A
        # measured breach is knowledge, and an absence beside it does
        # not withdraw it.
        verdict, why = FAIL, (
            f"{sorted(ruling_failures)} breached a limit declared with "
            f"NO WAIVER, so this pose FAILS. That outranks any "
            f"unmeasured row in the same pose: a measured breach is "
            f"knowledge and an absence beside it does not withdraw it")
    elif not rows:
        verdict, why = UNMEASURABLE, (
            f"no deformation expectation is declared for {pose_id!r}")
    elif unmeasurable:
        verdict, why = UNMEASURABLE, (
            f"{len(unmeasurable)} of {len(rows)} rows could not be "
            f"measured: {sorted(unmeasurable)}. An unmeasured row is "
            f"not a passed row")
    elif failures:
        verdict, why = FAIL, (
            f"{sorted(failures)} moved in the wrong direction or by "
            f"less than the floor the rig's own geometry forces")
    else:
        verdict, why = PASS, (
            f"all {len(rows)} rows moved in the required direction by "
            f"at least their floor")
    return {"schema_version": SCHEMA_VERSION, "pose": pose_id,
            "leg": leg, "verdict": verdict, "why": why, "rows": rows,
            "refusal": None}


# =====================================================================
# 6. The refusal that outranks everything else here
# =====================================================================

def row_comparability(panels: list) -> dict:
    """May the legs in this row be judged against each other?

    Delegates the pose question to
    `limb_silhouette_probe.compare_poses`, which is the function that
    already encodes Gary's 2026-09-03 ruling and the 50.370 mm of
    bideltoid behind it. Imported inside the function, matching
    `factory/avatar/limbadapters.py`, so `factory` stays importable
    without `blender_scripts` on the path.

    A row containing the ORIGINAL is POSE_CONFOUNDED essentially
    always, because the original's only pose is `as_authored`. That is
    the correct outcome and not a reason to drop it from the packet:
    shown and labelled beats absent.
    """
    from blender_scripts.authoring.motion import limb_silhouette_probe

    if len(panels) < 2:
        return {"comparability": Comparability.NOT_COMPARABLE.value,
                "why": "a row needs at least two panels to compare",
                "pairs": []}

    pairs, confounded = [], []
    for i in range(len(panels)):
        for j in range(i + 1, len(panels)):
            a, b = panels[i], panels[j]
            result = limb_silhouette_probe.compare_poses(
                a.get("pose"), b.get("pose"))
            pairs.append({
                "a": a.get("leg"), "b": b.get("leg"),
                "a_pose": a.get("pose"), "b_pose": b.get("pose"),
                "verdict": result["verdict"], "why": result["why"],
            })
            if not result["comparable"]:
                confounded.append((a.get("leg"), b.get("leg")))

    if confounded:
        return {
            "comparability": Comparability.POSE_CONFOUNDED.value,
            "why": (
                f"{sorted(confounded)} do not share a pose. The "
                f"difference measures the pose as well as the shape -- "
                f"on the shipped master hang-versus-rest is 50.370 mm "
                f"of bideltoid, in the direction of the defect being "
                f"chased. Gary's ruling forbids CERTIFYING OR "
                f"REJECTING anatomy from this row"),
            "certifiable": False,
            "pairs": pairs,
        }
    return {
        "comparability": Comparability.MATCHED_COMPARABLE.value,
        "why": ("every panel in the row declares the same pose. This "
                "clears the POSE question only -- a row is matched "
                "only if its camera is world-locked too, which is "
                "`factory.visualqa`'s question and not this module's"),
        "certifiable": None,
        "pairs": pairs,
    }


def opposition_conflict() -> dict:
    """The contract and the ruling disagree, and it costs two cells.

    Not a defect this lane may fix -- `contracts/` is not owned here --
    but the Lead cannot schedule around a blocker nobody wrote down.
    """
    return {
        "ruling": (
            "docs/r14/ZYVRAX-RULINGS-BUILD-MODE.md section 4: Lord "
            "Zyvrax is a FOUR-DIGIT HUMANOID HAND, 1 functional "
            "opposable thumb + 3 fingers; `thumb_opposition` is "
            "REQUIRED and the shared paw-4 waiver must not suppress it"),
        "contract": (
            "contracts/anatomy/lord-zyvrax.json: "
            "hands.digits[Thumb].opposability_evidence.opposable is "
            "FALSE with `angle_deg: null`, justified by the Thumb and "
            "Little measuring EXACTLY the same 49.34 mm; and "
            "exceptions[0].id is `four-digit-paw`"),
        "consequence": (
            "SUPERSEDED IN PART on 2026-09-04. The opposition axis IS "
            "now declared -- hands.digits[Thumb].opposition_axis, "
            "status DECLARED_TARGET_GEOMETRY_UNAUTHORED -- so `pinch` "
            "and `opposition`, the two poses Gary's ruling calls "
            "REQUIRED, are STRIKEABLE whenever this module is given "
            "the contract, and the <= 5 mm ceiling on "
            "`thumb_pinch_gap_mm` evaluates instead of being skipped. "
            "They were 4 of the 30 cells per leg and a contract-aware "
            "census now loses 0 of them. What REMAINS true is the rest "
            "of the conflict: `opposability_evidence.opposable` is "
            "still FALSE with a measurement behind it, and the "
            "declared axis is a TARGET against geometry that has not "
            "been authored. A contract that declares an axis and an "
            "evidence block that says the thumb does not oppose are "
            "both correct and describe different things"),
        "unblocked_by": "contracts/anatomy/lord-zyvrax.json: "
                        "hands.digits[].opposition_axis",
        "note": (
            "the contract is not WRONG about what it measured -- the "
            "thumb of the shipped master genuinely does not oppose. "
            "The ruling is an instruction to BUILD one. Those are "
            "compatible, and reconciling them is a contract edit plus "
            "an authored thumb, in that order"),
        "owner": "the Lead; this lane does not own contracts/",
    }


# =====================================================================
# 7. The document the Lead consumes
# =====================================================================

def harness_document(contract: dict | None = None) -> dict:
    """Everything above, as the artifact the Lead hands to the lease.

    Pass the avatar's anatomy contract. Without it every
    contract-gated axis except the dated FLEXION assumption reads
    UNKNOWN_NO_CONTRACT_SUPPLIED and its cells are counted blocked,
    which is an upper bound on the loss rather than a measurement of
    it.
    """
    counts = cell_count(contract)
    poses = sorted(set(BODY_POSES) | set(HAND_POSES))
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_seen": contract is not None,
        "purpose": (
            "Gary's review matrix as a reproducible job, plus the "
            "SIGN and MINIMUM MAGNITUDE the skin must move by in each "
            "pose that can be struck. Neither `poseproof` (which "
            "samples bones) nor `deform_checks` (whose every threshold "
            "is a ceiling on badness) can fail a limb that rotates its "
            "bones and moves no skin."),
        "review_matrix": decompose_review_tokens(),
        "counts": counts,
        "cells": [c.as_dict(contract) for c in matrix()],
        "reachability": {p: reachability(p, contract=contract)
                         for p in poses},
        "contract_gated_axes": list(CONTRACT_GATED_AXES),
        "axis_declarations": {a: axis_declaration(a, contract)
                              for a in CONTRACT_GATED_AXES},
        "substitutions": {k: substitution_for(k) for k in SUBSTITUTIONS},
        "expectations": {
            p: [e.as_dict() for e in expectations_for(p)] for p in poses},
        "pinch_measurement": PINCH_MEASUREMENT,
        "arm_model": ARM_MODEL,
        "opposition_conflict": opposition_conflict(),
        "refuses": {
            "cross_pose_comparison":
                "row_comparability -> POSE_CONFOUNDED, never certifiable",
            "original_deformation_score":
                "IMPOSSIBLE_NO_ARMATURE; the master has armatures: 0",
            "uncalibrated_floor":
                "Unmeasurable, which is not a pass",
            "rest_equivalent_scored":
                "tpose / abduction_90 / open_hand ARE rest on this rig",
        },
        "reuse": {
            "pose_table": "factory.motion.poseproof.POSE_SPECS",
            "pose_proof": "factory.motion.poseproof.frame_proof",
            "pose_refusal": "blender_scripts.authoring.motion."
                            "limb_silhouette_probe.compare_poses",
            "badness_ceilings": "blender_scripts.builder.v2."
                                "deform_checks.deformation_metrics",
            "axilla": "blender_scripts.builder.v2.deform_checks."
                      "axilla_web_metric",
            "vocabulary": "factory.visualqa.contracts",
            "absence": "factory.motion.rigweights.Unmeasurable",
            "runner": "tools/af/runner.py",
        },
        "approves": (
            "Nothing. This scores deformation only. Gary's ruling "
            "makes acceptance matched visual quality PLUS anatomy PLUS "
            "deformation, and Gary is the visual gate."),
    }
