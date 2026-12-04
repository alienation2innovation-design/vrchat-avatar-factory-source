"""Before you ask whether the skin follows the bones: DID THE BONES MOVE?

WHY THIS EXISTS, ONE LEVEL ABOVE `poseproof`.

`factory/motion/poseproof.py` asks whether a rendered frame was posed.
`factory/motion/deformharness.py` asks whether the skin followed. Both
sit on an assumption neither of them states: that the pose, once
resolved, actually drives the armature. Nothing in this repository has
ever measured that.

The cost of the gap is exact. `z10-deform-harness` established that all
nine `deform_checks` thresholds are CEILINGS on badness, so an arm bound
to nothing scores 1.000/1.000/1.000; and `poseproof.frame_proof` reports
APPLIED off bone HEADS, never a vertex. A pose that silently applies
nothing therefore produces a render that is the rest frame, every
downstream comparison reports "no deformation", and that reading is
INDISTINGUISHABLE, in every artefact this pipeline produces, from a rig
that deforms badly. Two opposite defects, one picture.

So this module answers four questions per pose, MEASURED and not
declared:

  1. Does applying it change any bone matrix? By how much, on which
     bones -- head, tail AND FRAME, because a twist moves neither the
     head nor the tail and `poseproof`'s own docstring says so.
  2. If nothing changed, is that REST_EQUIVALENT or a SILENT_NO_OP?
     These are OPPOSITE VERDICTS. On this rig the rest pose IS the
     T-pose, so `tpose`, `abduction_90` and `open_hand` legitimately
     move nothing; a pose that moves nothing because its channels
     failed to resolve, or because somebody typed an empty channel
     list, renders that identical frame under a caption that lies.
     They never share a value here, and `test_pose_executability.py`
     drives both through the same code path to prove it.
  3. Which bones does it REQUIRE to exist? Named, and asserted. This is
     not pedantry: `arm_sweep` once carried four sweeps called `elbow`
     that bent something which is not the elbow, so `elbow_joint_check`
     asserts that the bone a FLEXION channel drives is the bone whose
     HEAD is the elbow -- coincident with the upper arm's tail, and
     stationary while the wrist swings.
  4. Is the applied pose REPRODUCIBLE? Two applications from the same
     rest must give the same matrices to the last bit. A pose that
     drifts makes every comparison taken across it meaningless.

WHAT A PASS HERE IS EVIDENCE OF, AND WHAT IT IS NOT.

THIS IS AN ARMATURE MEASUREMENT. `EXECUTABLE_MOVES_ARMATURE` says the
resolved channels turn bone matrices. IT SAYS NOTHING ABOUT SKIN. A
caller that reads it as deformation evidence has made exactly the
mistake `z10` documented, one level up. Every record carries
`proves_about_skin: false` so the claim cannot be picked up by
accident, and `deform_checks` remains the only thing that speaks about
vertices.

IT IS ALSO NOT A BLENDER RUN. `z11-hand-shell` holds the capacity-1
Blender lease. The kinematics here are pure Python over a MEASURED rest
table -- `digit_axis.rotate_rest`, the same rigid propagation the
deformation bisect already trusts -- so what is proved is that the pose
TABLE plus the rig TOPOLOGY compose to a non-identity transform. The
bpy half must still run; `blender_half_plan()` states what it has to
show, and `poseproof.harness_plan` already specifies the protocol.

EVERY NUMBER THIS MODULE PRODUCES IS A POSE DIFFERENCE. That is its
purpose and it is also a hazard: `limb_silhouette_probe.compare_poses`
exists because every committed `sil_*` record is a HANG pose while the
probes measure REST, 50.370 mm of bideltoid apart and in the direction
of the defect this campaign is chasing. So each record here is stamped
POSE_CONFOUNDED against rest and carries `certifiable_anatomy: false`.
These displacements measure that a pose was struck. They may never be
read as anatomy.

NOTHING HERE IS A NEW THRESHOLD. `MOVED_MM` and `ROTATED_DEG` are
`poseproof`'s, imported rather than restated, so the two modules cannot
drift apart. The reproducibility tolerance is a numerical identity
check, not a tuned allowance: pure-Python arithmetic repeated on the
same inputs is expected to return EXACTLY zero, and the constant exists
only so that a float comparison has a name.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Sequence

from factory.motion import deformharness
from factory.motion import digit_axis as da
from factory.motion import poseproof as pp

SCHEMA_VERSION = "af-pose-exec/1"

# --------------------------------------------------------------------
# Thresholds -- BORROWED, never restated
# --------------------------------------------------------------------

#: A bone's head or tail counts as MOVED at this distance. Imported
#: from `poseproof` rather than re-typed: two modules that answer
#: adjacent questions with two copies of the same number drift, and the
#: first anybody hears of it is a pose that passes one and fails the
#: other.
MOVED_MM = pp.MOVED_MM

#: A bone's FRAME counts as TURNED at this angle. Same source.
TURNED_DEG = pp.ROTATED_DEG

#: Reproducibility is an IDENTITY check, not an allowance. The
#: kinematics here are deterministic float64 arithmetic over the same
#: inputs, so a second application must return bit-identical matrices
#: and the measured drift is expected to be exactly 0.0. This constant
#: names the comparison; it does not buy any slack. It is deliberately
#: eleven orders of magnitude below `MOVED_MM`, so it can never be
#: mistaken for a movement threshold or quietly widened into one.
REPRODUCIBLE_MM = 1.0e-11
REPRODUCIBLE_DEG = 1.0e-9

#: How close two joints must sit to be called the same joint. The rig
#: declares `hands.mirror_tolerance_mm: 0.01` and the fixture rounds
#: positions to 1e-6 m, so 0.01 mm is the rig's own smallest declared
#: distance and nothing here needs a looser one.
JOINT_COINCIDENT_MM = 0.01

# --------------------------------------------------------------------
# Verdicts -- and the two that must never share a value
# --------------------------------------------------------------------

#: The pose resolves, and applying it turns bone matrices.
EXECUTABLE = "EXECUTABLE_MOVES_ARMATURE"

#: The pose resolves to nothing AND the spec declares it rest-
#: equivalent. On a rig that rests in a T-pose this is the CORRECT
#: answer for `tpose`, `abduction_90` and `open_hand`. It is not a pass
#: -- it proves nothing about posing -- and it is not a failure.
REST_EQUIVALENT = "REST_EQUIVALENT"

#: The pose moves nothing and NOBODY DECLARED THAT. This is the defect
#: the module exists to name: the frame rendered under this caption is
#: the rest frame, and it is pixel-identical to `REST_EQUIVALENT`.
SILENT_NO_OP = "SILENT_NO_OP"

#: Declared rest-equivalent, and yet bones moved. The opposite defect,
#: and it also renders plausibly: something posed the rig that nobody
#: wrote down.
DECLARED_REST_BUT_MOVED = "DECLARED_REST_BUT_MOVED"

#: A channel needs an axis no contract declares. Reused verbatim from
#: `poseproof` so a reader does not have to learn two vocabularies.
REFUSED_UNRESOLVED_AXIS = pp.REFUSED_UNRESOLVED_AXIS

#: A bone the pose requires is absent from the rig.
REFUSED_MISSING_BONE = pp.REFUSED_MISSING_BONE

#: Two applications of the same pose to the same rest disagreed.
NOT_REPRODUCIBLE = "NOT_REPRODUCIBLE"

#: No rest table was supplied, so nothing was measured. An absent
#: measurement is never a pass and never a failure -- it is the honest
#: third thing, and it is what a gate reads when it has no evidence.
UNMEASURED = "UNMEASURED"

#: Every verdict this module can return, so a reader can check the set
#: is closed and a test can check nothing else leaks out.
VERDICTS = (
    EXECUTABLE, REST_EQUIVALENT, SILENT_NO_OP, DECLARED_REST_BUT_MOVED,
    REFUSED_UNRESOLVED_AXIS, REFUSED_MISSING_BONE, NOT_REPRODUCIBLE,
    UNMEASURED,
)

#: Verdicts under which a pose may be handed to a renderer at all. A
#: pose that refuses must never be rendered and then judged: rendering
#: it produces the mislabelled rest frame, which is the whole failure.
#:
#: REST_EQUIVALENT IS RENDERABLE AND IS NOT EVIDENCE. Same rule
#: `poseproof.LABELLABLE` already applies one level down.
RENDERABLE = (EXECUTABLE, REST_EQUIVALENT)

#: Verdicts that prove the ARMATURE moves. Exactly one, and it is not
#: `REST_EQUIVALENT`.
PROVES_ARMATURE_MOVES = (EXECUTABLE,)

# --------------------------------------------------------------------
# The ten
# --------------------------------------------------------------------
#
# Taken from `deformharness.BODY_POSES + HAND_POSES`, which are in turn
# `poseproof.POSE_SPECS` ids. THE POSE TABLE IS NOT TYPED A THIRD TIME.

BODY_POSES = tuple(deformharness.BODY_POSES)
HAND_POSES = tuple(deformharness.HAND_POSES)

#: The ten the brief names, body first, in the brief's order.
THE_TEN = BODY_POSES + HAND_POSES

#: The three that ARE the rest frame on this rig, per the specs' own
#: `rest_equivalent` flag. Derived, not typed, so a spec that stops
#: declaring itself rest-equivalent moves out of this set by itself.
REST_EQUIVALENT_POSES = tuple(
    pose_id for pose_id in THE_TEN
    if pp.resolve_pose(pose_id).rest_equivalent)


# --------------------------------------------------------------------
# A rig, as a rest table
# --------------------------------------------------------------------

@dataclass(frozen=True)
class RestRig:
    """Bones in ARMATURE space, with the parent graph.

    `bones` maps name -> `digit_axis.BoneRest`. `parents` maps name ->
    parent name or None. A bone whose parent is not in the table is a
    ROOT OF THIS TABLE and not a root of the rig; the fixture this
    module is exercised on dumps one arm and one hand, not a skeleton,
    and pretending otherwise would invent a hierarchy.
    """

    bones: dict
    parents: dict

    def __contains__(self, name) -> bool:
        return name in self.bones

    def children(self, name: str) -> tuple:
        return tuple(sorted(child for child, parent in self.parents.items()
                            if parent == name))

    def descendants(self, name: str) -> tuple:
        """Every bone that must follow this one, transitively.

        A pose rotates a bone and its whole subtree. Getting this
        wrong in the cheap direction -- rotating the driven bone alone
        -- makes every witness read NOT MOVED and turns a working pose
        into a reported no-op, which is the exact confusion this
        module exists to remove.
        """
        out = []
        frontier = [name]
        while frontier:
            current = frontier.pop()
            for child in self.children(current):
                if child in out:
                    continue
                out.append(child)
                frontier.append(child)
        return tuple(sorted(out))

    def subtree(self, name: str) -> tuple:
        return (name,) + self.descendants(name)


def rig_from_bone_table(table: dict) -> RestRig:
    """Build a `RestRig` from a dump of `{name: {head, tail, frame}}`.

    `frame` is the bone's rest matrix as three COLUMNS in armature
    space, which is `digit_axis.BoneRest`'s convention and Blender's.
    """
    bones = {}
    parents = {}
    for name, record in table.items():
        bones[name] = da.BoneRest(
            name,
            tuple(float(v) for v in record["head"]),
            tuple(float(v) for v in record["tail"]),
            tuple(tuple(float(v) for v in column)
                  for column in record["frame"]))
        parent = record.get("parent")
        parents[name] = parent if parent in table else None
    return RestRig(bones=bones, parents=parents)


# --------------------------------------------------------------------
# Applying a pose, and measuring the change
# --------------------------------------------------------------------

@dataclass(frozen=True)
class Motion:
    """One resolved rotation, ready to apply.

    `bone` is a RIG BONE NAME, not a role -- the role has already been
    resolved through the anatomy contract by then, and carrying a role
    this far is how a channel called `elbow` ends up on something that
    is not the elbow.

    `axis` is in ARMATURE space. A local axis is converted at
    resolution time using the bone's own rest frame, so the caller
    never has to know which convention a given channel was written in.
    """

    bone: str
    axis: tuple
    degrees: float
    pivot: str
    why: str = ""

    def as_dict(self) -> dict:
        return {"bone": self.bone,
                "axis": [round(float(v), pp.AXIS_DECIMALS)
                         for v in self.axis],
                "degrees": float(self.degrees),
                "pivot": self.pivot,
                "why": self.why}


def apply_motions(rig: RestRig, motions: Sequence[Motion]) -> RestRig:
    """Apply rotations in order and return a NEW rig. Never mutates.

    Each motion rotates its bone and that bone's entire subtree about
    an axis through the pivot bone's HEAD, which is where a joint is.
    `carry_roll=False`: the honest rigid motion, every frame turning
    with the bones. `carry_roll=True` is `c12_arm_structure`'s
    behaviour and is a DEFECT MODEL, not a pose.

    THE POSE IS NEVER SAVED. This returns a value; nothing here writes
    a file, and the caller's rest rig is unchanged, which is what makes
    `reproducibility` a real question rather than a formality.
    """
    bones = dict(rig.bones)
    for motion in motions:
        if motion.bone not in bones:
            raise KeyError(
                f"cannot apply a motion to {motion.bone!r}: no such "
                f"bone in this rig. A missing bone is a refusal, "
                f"never a skipped rotation.")
        if motion.pivot not in bones:
            raise KeyError(
                f"pivot bone {motion.pivot!r} is absent from this rig")
        pivot = bones[motion.pivot].head
        rotation = da.rotation_about(motion.axis,
                                     math.radians(motion.degrees))
        moving = [bones[name] for name in rig.subtree(motion.bone)]
        bones.update(da.rotate_rest(moving, pivot, rotation,
                                    carry_roll=False))
    return RestRig(bones=bones, parents=dict(rig.parents))


def _frame_angle_deg(before, after) -> float:
    """How far a bone's rest FRAME turned, in degrees.

    The rotation carrying `before` onto `after` is `after @ before^T`
    for orthonormal frames. THIS IS THE HALF `poseproof` CANNOT SEE: it
    samples heads, so a pure twist about a bone's own length -- which
    moves neither head nor tail -- reads as NOT_APPLIED there and reads
    correctly here.

    THE OBVIOUS IMPLEMENTATION OF THIS FUNCTION IS WRONG AND THIS LANE
    SHIPPED IT FOR AN HOUR. `acos((trace - 1) / 2)` is the textbook
    angle and it is catastrophically ill-conditioned at zero: acos has
    infinite slope at 1, so a perturbation of eps in the matrix comes
    back as sqrt(eps) of angle. Rest frames recovered from a dump that
    rounds to 1e-6 are off SO(3) by 1.6e-6, and the trace form turns
    that into **0.104 degrees of rotation on a bone that did not move**
    -- a fifth of `poseproof`'s own 0.5 degree ROTATED_DEG threshold,
    manufactured out of rounding. Every pose measured NOT_REPRODUCIBLE.

    `atan2(||R - R^T||_F / sqrt(2), trace - 1)` is the same angle and
    is well conditioned everywhere: for a true rotation the numerator
    is 2 sin(theta) and the denominator 2 cos(theta), and near zero the
    numerator is LINEAR in the error rather than square-root. On
    identical frames it returns exactly 0.0, because R is then bitwise
    symmetric and the numerator is exactly zero.

    The lesson generalises past this module: a threshold widened to
    absorb 0.104 degrees would have hidden a real 0.104 degree
    rotation, and tuning the instrument is how that ends.
    """
    rotation = da.mat_mul(after, da.mat_transpose(before))
    trace = rotation[0][0] + rotation[1][1] + rotation[2][2]
    off_diagonal = math.sqrt(sum(
        (rotation[i][j] - rotation[j][i]) ** 2
        for i in range(3) for j in range(3)))
    return math.degrees(
        math.atan2(off_diagonal / math.sqrt(2.0), trace - 1.0))


def bone_change(rest: RestRig, posed: RestRig, name: str) -> dict:
    """Everything that changed about one bone's matrix.

    Head, tail AND frame. `changed` is the disjunction, because a bone
    can change in any one of the three and a check that watched only
    positions has already been shipped here once.
    """
    before = rest.bones.get(name)
    after = posed.bones.get(name)
    if before is None or after is None:
        return {"bone": name, "present": False,
                "why": "absent from the rest table or the posed table"}
    head_mm = 1000.0 * da.length(da.sub(after.head, before.head))
    tail_mm = 1000.0 * da.length(da.sub(after.tail, before.tail))
    frame_deg = _frame_angle_deg(before.frame, after.frame)
    return {
        "bone": name,
        "present": True,
        "head_mm": head_mm,
        "tail_mm": tail_mm,
        "max_mm": max(head_mm, tail_mm),
        "frame_deg": frame_deg,
        "moved": max(head_mm, tail_mm) >= MOVED_MM,
        "turned": frame_deg >= TURNED_DEG,
        "changed": (max(head_mm, tail_mm) >= MOVED_MM
                    or frame_deg >= TURNED_DEG),
    }


def matrix_change(rest: RestRig, posed: RestRig,
                  bones: Sequence[str] = ()) -> dict:
    """Which bone matrices changed, over the WHOLE rig by default.

    Defaulting to every bone is deliberate. Asking only about the
    bones a pose claims to drive cannot see a pose that moved
    something else -- and `DECLARED_REST_BUT_MOVED` is precisely that
    finding.
    """
    names = list(bones) if bones else sorted(rest.bones)
    entries = [bone_change(rest, posed, name) for name in names]
    present = [e for e in entries if e.get("present")]
    changed = [e for e in present if e["changed"]]
    changed.sort(key=lambda e: (-e["max_mm"], e["bone"]))
    return {
        "examined": len(present),
        "changed_count": len(changed),
        "changed": changed,
        "unchanged": sorted(e["bone"] for e in present
                            if not e["changed"]),
        "absent": sorted(e["bone"] for e in entries
                         if not e.get("present")),
        "max_mm": max((e["max_mm"] for e in present), default=0.0),
        "max_frame_deg": max((e["frame_deg"] for e in present),
                             default=0.0),
        "any_changed": bool(changed),
        "moved_mm_threshold": MOVED_MM,
        "turned_deg_threshold": TURNED_DEG,
    }


def reproducibility(rig: RestRig, motions: Sequence[Motion]) -> dict:
    """Apply the same pose twice from the same rest. Do they agree?

    Compared bone by bone against each other, not against rest: two
    runs that both silently did nothing agree perfectly and must still
    report agreement, because that is a true statement about
    determinism and a separate question from whether the pose applied.
    """
    first = apply_motions(rig, motions)
    second = apply_motions(rig, motions)
    worst_mm = 0.0
    worst_deg = 0.0
    disagreed = []
    for name in sorted(rig.bones):
        entry = bone_change(first, second, name)
        if not entry.get("present"):
            disagreed.append({"bone": name, "why": "absent in one run"})
            continue
        worst_mm = max(worst_mm, entry["max_mm"])
        worst_deg = max(worst_deg, entry["frame_deg"])
        if (entry["max_mm"] > REPRODUCIBLE_MM
                or entry["frame_deg"] > REPRODUCIBLE_DEG):
            disagreed.append(entry)
    return {
        "reproducible": not disagreed,
        "max_drift_mm": worst_mm,
        "max_drift_deg": worst_deg,
        "tolerance_mm": REPRODUCIBLE_MM,
        "tolerance_deg": REPRODUCIBLE_DEG,
        "disagreed": disagreed,
        "why": ("two applications of one pose to one rest must give "
                "the same matrices; a pose that drifts makes every "
                "comparison taken across it meaningless"),
    }


# --------------------------------------------------------------------
# Roles -> bone names. NAMED, AND ASSERTED.
# --------------------------------------------------------------------
#
# `arm_sweep` once carried four sweeps called `elbow` that bent
# something which is not the elbow. Every role below resolves through
# the anatomy contract and carries the key it came from, so a reader
# can check the name rather than trust the caption.

#: Witness tokens `poseproof.PoseSpec.witness` uses, and what part of
#: the rig each one names.
WITNESS_TOKENS = {
    "hand_head": ("arm_chain", "hand", "head"),
    "hand_tail": ("arm_chain", "hand", "tail"),
    "thumb_tip": ("digit_tip", "Thumb", "tail"),
    "index_tip": ("digit_tip", "Index", "tail"),
    "middle_tip": ("digit_tip", "Middle", "tail"),
    "little_tip": ("digit_tip", "Little", "tail"),
}


def digit_bone(contract, side: str, digit: str, joint: str) -> str:
    """One digit joint's rig bone name, off the contract's template."""
    spec = contract.digit_spec(digit)
    template = spec.get("bone_name") or "{side}{name}{joint}"
    return template.format(side=side, name=digit, joint=joint)


def digit_tip_bone(contract, side: str, digit: str) -> str:
    """The DISTAL-most joint, taken as the last of the declared list.

    Not hard-coded to `Distal`: the contract declares the joints and
    their order, and a digit with two joints is a real thing this rig
    could grow. Four digits is owner-permanent; three joints is not.
    """
    return digit_bone(contract, side, digit, contract.joints(digit)[-1])


def role_bone(role: str, contract, side: str) -> dict:
    """A `poseproof` channel role, resolved to a rig bone AND a cite.

    The cite is not decoration. It is what lets a reviewer check that
    the bone a channel drives is the bone the anatomy contract says
    that role is, without reading this function.
    """
    if role.startswith("digit:"):
        digit = role.split(":", 1)[1]
        joints = contract.joints(digit)
        return {
            "role": role,
            "bone": digit_bone(contract, side, digit, joints[0]),
            "cite": "hands.digits[].bone_name, joints[0]",
            "why": ("a digit's curl or opposition pivots at its "
                    "PROXIMAL joint; the rest of the chain follows as "
                    "descendants rather than being driven separately, "
                    "which would author a per-joint distribution this "
                    "lane has no authority to invent"),
        }
    chain = contract.arm_chain(side)
    if role in ("shoulder", "upper", "lower", "hand"):
        return {
            "role": role,
            "bone": chain[role],
            "cite": f"arm_chains[side={side!r}].{role}",
            "why": "declared by the anatomy contract, not inferred",
        }
    raise KeyError(
        f"unknown channel role {role!r}; this module resolves "
        f"shoulder/upper/lower/hand and digit:<Name>")


def witness_bone(token: str, contract, side: str) -> dict:
    """One `poseproof` witness token, resolved to a rig bone."""
    try:
        kind, which, _end = WITNESS_TOKENS[token]
    except KeyError:
        raise KeyError(
            f"unknown witness token {token!r}; known: "
            f"{sorted(WITNESS_TOKENS)}") from None
    if kind == "arm_chain":
        return {"witness": token, "bone": contract.arm_chain(side)[which],
                "cite": f"arm_chains[side={side!r}].{which}"}
    return {"witness": token, "bone": digit_tip_bone(contract, side, which),
            "cite": f"hands.digits[{which}].bone_name, joints[-1]"}


def required_bones(spec, contract, side: str, *,
                   digits: Sequence[str] = (),
                   closed: Sequence[str] = ()) -> dict:
    """Every rig bone this pose requires, and WHY each one is required.

    Driven bones come from the expanded channels; witnesses come from
    the spec's own witness list; held bones come from
    `poseproof.UNMOVED_WITNESS`, which is how a `point` that also
    curled the index is caught.
    """
    channels = pp.expand_channels(spec, list(digits), list(closed))
    driven = []
    for channel in channels:
        try:
            driven.append(dict(role_bone(channel.role, contract, side),
                               axis=channel.axis,
                               degrees=float(channel.degrees)))
        except KeyError as error:
            # A role this contract cannot resolve is RECORDED, not
            # dropped. A channel that silently vanishes from the
            # requirements list is a bone nobody checks for.
            driven.append({"role": channel.role, "bone": None,
                           "axis": channel.axis,
                           "unresolvable": str(error)})
    witnesses = [witness_bone(token, contract, side)
                 for token in spec.witness]
    held = [witness_bone(token, contract, side)
            for token in pp.UNMOVED_WITNESS.get(spec.id, ())]
    return {
        "pose": spec.id,
        "side": side,
        "driven": driven,
        "witness": witnesses,
        "held": held,
        "all": sorted({entry["bone"] for entry in
                       driven + witnesses + held if entry.get("bone")}),
    }


def assert_bones_exist(rig: RestRig, names: Sequence[str]) -> dict:
    """Which required bones the rig actually has. Absence is a refusal.

    `poseproof` already refuses a frame naming an absent bone. The
    difference here is that this runs BEFORE anything is applied, so a
    pose that needs a bone this rig does not have never gets rendered
    at all.
    """
    missing = sorted({name for name in names if name not in rig})
    return {"required": sorted(set(names)), "missing": missing,
            "ok": not missing,
            "why": ("a bone a pose names and the rig does not have "
                    "makes the pose unstrikeable; an absent "
                    "measurement is never a pass")}


def elbow_joint_check(contract, side: str, rig: RestRig) -> dict:
    """Is the bone a FLEXION channel drives actually the elbow?

    THIS IS THE CHECK `arm_sweep` DID NOT HAVE. Four of its sweeps were
    called `elbow` and bent something that is not one. The name is a
    caption; these are the two facts that make it true:

      * the driven bone's HEAD is coincident with the upper arm's
        TAIL, which is what "this joint is the elbow" means on a chain
        armature; and
      * the driven bone is the contract's `lower`, cited, not the bone
        whose name happens to contain a word.

    A third fact is measured by `execute_pose` rather than here: when
    the elbow bends, the elbow itself does not move. That falls out of
    rotating about an axis through the driven bone's own head and is
    asserted on the applied result, where it is a measurement instead
    of an argument.
    """
    chain = contract.arm_chain(side)
    upper, lower = chain["upper"], chain["lower"]
    if upper not in rig or lower not in rig:
        return {"comparable": False, "ok": False,
                "upper": upper, "lower": lower,
                "why": "one of the two arm bones is absent from the rig"}
    gap_mm = 1000.0 * da.length(
        da.sub(rig.bones[lower].head, rig.bones[upper].tail))
    axis = (contract.arm_chain(side).get("elbow_bend_axis") or {})
    return {
        "comparable": True,
        "upper": upper,
        "lower": lower,
        "driven_by_flexion": lower,
        "cite": f"arm_chains[side={side!r}].lower and .elbow_bend_axis",
        "joint_gap_mm": gap_mm,
        "tolerance_mm": JOINT_COINCIDENT_MM,
        "ok": gap_mm <= JOINT_COINCIDENT_MM,
        "declared_local_axis": axis.get("local_axis"),
        "positive_is_flexion": axis.get("positive_is_flexion"),
        "why": ("the bone a FLEXION channel drives must be the bone "
                "whose HEAD is the elbow -- coincident with the upper "
                "arm's tail. arm_sweep once had four sweeps named "
                "'elbow' bending something that is not the elbow."),
    }


# --------------------------------------------------------------------
# Resolution -> motions
# --------------------------------------------------------------------

def motions_for(spec, side: str, resolution: dict, contract,
                rig: RestRig) -> list:
    """Turn a resolved `poseproof` channel list into applicable motions.

    An axis arrives from `poseproof.resolve_axis` in one of two frames
    and the difference is not cosmetic:

      * a CARDINAL or FLEXION axis is LOCAL to the driven bone, so it
        is carried into armature space through that bone's own rest
        frame. Applying a local triple as though it were a world
        direction is a silent wrong-plane rotation that still produces
        a plausible picture.
      * a CURL or OPPOSE axis is ALREADY in armature space --
        `digit_axis.elect_closing_axis` builds it from heads, tails and
        a target point and never touches a bone frame, which is the
        whole reason that function exists.
    """
    out = []
    for channel in resolution["channels"]:
        entry = role_bone(channel["role"], contract, side)
        bone = entry["bone"]
        if bone not in rig:
            raise KeyError(f"{bone!r} is absent from this rig")
        vector = tuple(float(v) for v in channel["axis_vector"])
        if channel["axis"] in ("CURL", "OPPOSE"):
            axis = vector
            frame = "armature (elected from positions only)"
        else:
            axis = da.mat_apply(rig.bones[bone].frame, vector)
            frame = f"local to {bone}, carried through its rest frame"
        out.append(Motion(bone=bone, axis=da.unit(axis),
                          degrees=float(channel["degrees"]),
                          pivot=bone,
                          why=f"{channel['axis']} channel, {frame}"))
    return out


# --------------------------------------------------------------------
# The verdict
# --------------------------------------------------------------------

def _pose_confounded(pose_id: str) -> dict:
    """Stamp every measurement here as unusable for anatomy.

    Delegates to `limb_silhouette_probe.compare_poses`, the function
    that already encodes Gary's 2026-09-03 ruling and the 50.370 mm of
    bideltoid behind it. Imported inside the function, matching
    `deformharness.row_comparability` and `limbadapters`, so `factory`
    stays importable without `blender_scripts` on the path.
    """
    from blender_scripts.authoring.motion import limb_silhouette_probe

    result = limb_silhouette_probe.compare_poses(
        limb_silhouette_probe.POSE, pose_id)
    return {
        "baseline_pose": limb_silhouette_probe.POSE,
        "posed_pose": pose_id,
        "verdict": result["verdict"],
        "comparable_as_anatomy": bool(result["comparable"]),
        "certifiable_anatomy": False,
        "why": ("every displacement in this record is the difference "
                "between two poses, which is what it is FOR. It is "
                "therefore the one thing that may never be read as a "
                "shape difference: anatomy is never certified or "
                "rejected from a pose-confounded comparison."),
    }


def curl_axes_from(contract, digits: Sequence[str]) -> dict:
    """The per-digit CURL declarations, read off the anatomy contract.

    THE DECLARATION IS NOT THE CALLER'S TO SUPPLY, WHICH IS WHY IT IS
    LOOKED UP HERE. `poseproof.resolve_axis` needs
    `hands.digits[].curl_axis` to assert which objective an elected
    axis was produced under, and `poseproof` deliberately holds no
    contract. This module does. A caller may still pass `curl_axes`
    explicitly -- a negative control has to be able to drive a digit
    whose axis is undeclared -- but the default is the contract's own
    answer, so no caller has to remember to fetch it and none can
    quietly substitute a different one.

    A digit with no `curl_axis` block is OMITTED, not defaulted. It
    then refuses in `resolve_axis`, which is the same treatment
    `arms_down` gets for its undeclared abduction axis.
    """
    out = {}
    for digit in digits:
        block = contract.digit_spec(digit).get("curl_axis")
        if block is not None:
            out["digit:" + digit] = block
    return out


def execute_pose(pose_id: str, side: str, contract, rig: RestRig, *,
                 digits: Sequence[str] = (), closed: Sequence[str] = (),
                 digit_axes=None, opposition_axes=None, curl_axes=None,
                 spec=None) -> dict:
    """The whole question, for one pose, on one side, MEASURED.

    Order matters and is not arbitrary. Resolve first, because a pose
    whose axis is undeclared must refuse BEFORE anything is applied.
    Then check the bones exist, because an absent bone is a refusal
    and not a rotation that quietly did not happen. Only then apply,
    and only then compare.

    `spec` overrides the table lookup and exists for ONE reason: the
    difference between `REST_EQUIVALENT` and `SILENT_NO_OP` can only be
    demonstrated by running a spec that is NOT in the shipped table,
    and a test that got there by mutating `poseproof.POSE_SPECS` would
    be reaching into a shared module's global state. This repository
    has already had five suites rewrite state they did not own.
    """
    spec = spec if spec is not None else pp.resolve_pose(pose_id)
    if curl_axes is None:
        curl_axes = curl_axes_from(contract, list(digits))
    resolution = pp.resolve_spec(
        spec, side, arm_chain=contract.arm_chain(side),
        digits=list(digits), closed=list(closed),
        digit_axes=digit_axes, opposition_axes=opposition_axes,
        curl_axes=curl_axes)

    record = {
        "schema_version": SCHEMA_VERSION,
        "pose": pose_id,
        "side": side,
        "declared_rest_equivalent": bool(spec.rest_equivalent),
        "pose_digest": pp.pose_digest(spec),
        "resolution": {
            "applicable": resolution["applicable"],
            "refused": resolution["refused"],
            "channels": [
                {"role": c["role"], "axis": c["axis"],
                 "degrees": c["degrees"], "from": c.get("from")}
                for c in resolution["channels"]],
            "unresolved": [
                {"role": c["role"], "axis": c["axis"], "why": c["why"],
                 "cite": c.get("cite")}
                for c in resolution["unresolved"]],
        },
        "requires": required_bones(spec, contract, side,
                                   digits=digits, closed=closed),
        "proves_about_skin": False,
        "proves_about_blender": False,
        "anatomy_comparability": _pose_confounded(pose_id),
    }

    if resolution["unresolved"]:
        record["verdict"] = REFUSED_UNRESOLVED_AXIS
        record["why"] = (
            "this pose needs an axis no contract declares, so it "
            "cannot be applied and must not be rendered. Rendering it "
            "produces the rest frame under this pose's caption, which "
            "is the failure this module exists to name.")
        record["renderable"] = False
        record["proves_armature_moves"] = False
        return record

    presence = assert_bones_exist(rig, record["requires"]["all"])
    record["bones_present"] = presence
    if not presence["ok"]:
        record["verdict"] = REFUSED_MISSING_BONE
        record["why"] = (
            f"the rig lacks {presence['missing']}, which this pose "
            f"names. An absent bone is a refusal, never a rotation "
            f"that quietly did not happen.")
        record["renderable"] = False
        record["proves_armature_moves"] = False
        return record

    motions = motions_for(spec, side, resolution, contract, rig)
    record["motions"] = [m.as_dict() for m in motions]

    posed = apply_motions(rig, motions)
    change = matrix_change(rig, posed)
    record["change"] = change
    record["repeat"] = reproducibility(rig, motions)

    driven_names = [entry["bone"] for entry in record["requires"]["driven"]
                    if entry.get("bone")]
    witness_names = [entry["bone"] for entry in record["requires"]["witness"]]
    held_names = [entry["bone"] for entry in record["requires"]["held"]]
    record["driven_change"] = [bone_change(rig, posed, name)
                               for name in driven_names]
    record["witness_change"] = [bone_change(rig, posed, name)
                                for name in witness_names]
    record["held_change"] = [bone_change(rig, posed, name)
                             for name in held_names]

    if not record["repeat"]["reproducible"]:
        record["verdict"] = NOT_REPRODUCIBLE
        record["why"] = ("two applications of this pose to the same "
                         "rest gave different matrices; every "
                         "comparison taken across it is meaningless")
        record["renderable"] = False
        record["proves_armature_moves"] = False
        return record

    if spec.rest_equivalent:
        if change["any_changed"]:
            record["verdict"] = DECLARED_REST_BUT_MOVED
            record["why"] = (
                f"declared rest-equivalent and yet "
                f"{change['changed_count']} bone matrices changed "
                f"(max {change['max_mm']:.4f} mm). Something posed "
                f"this rig that nobody declared.")
            record["renderable"] = False
        else:
            record["verdict"] = REST_EQUIVALENT
            record["why"] = (
                "this rig rests in a T-pose "
                "(rest_pose.space == 't_pose'), so 'the armature did "
                "not move' is the CORRECT answer for this pose. It is "
                "not a pass and it is not a failure: the frame is "
                "real, legitimately identical to rest, and proves "
                "nothing about whether posing works. " + spec.why)
            record["renderable"] = True
        record["proves_armature_moves"] = False
        return record

    if not change["any_changed"]:
        record["verdict"] = SILENT_NO_OP
        record["why"] = (
            "this pose resolves, applies, and moves NOTHING, and no "
            "spec declares it rest-equivalent. The frame rendered "
            "under this caption is the rest frame, and it is pixel-"
            "identical to a legitimate REST_EQUIVALENT frame. That is "
            "the confusion this module exists to break: the two "
            "verdicts never share a value.")
        record["renderable"] = False
        record["proves_armature_moves"] = False
        return record

    record["verdict"] = EXECUTABLE
    record["why"] = (
        f"{change['changed_count']} bone matrices changed, worst "
        f"{change['max_mm']:.3f} mm / {change['max_frame_deg']:.3f} "
        f"deg. THIS IS AN ARMATURE RESULT: it says the pose drives "
        f"the bones, and says nothing whatever about whether the skin "
        f"follows them.")
    record["renderable"] = True
    record["proves_armature_moves"] = True
    return record


def executability(pose_ids: Sequence[str], side: str, contract,
                  rig: RestRig, **kwargs) -> dict:
    """The ten, or any subset, with one verdict each."""
    records = [execute_pose(pose_id, side, contract, rig, **kwargs)
               for pose_id in pose_ids]
    by_verdict = {}
    for record in records:
        by_verdict.setdefault(record["verdict"], []).append(record["pose"])
    return {
        "schema_version": SCHEMA_VERSION,
        "side": side,
        "requested": list(pose_ids),
        "records": records,
        "by_verdict": {k: sorted(v) for k, v in sorted(by_verdict.items())},
        "counts": {k: len(v) for k, v in sorted(by_verdict.items())},
        "executable": sorted(r["pose"] for r in records
                             if r["verdict"] == EXECUTABLE),
        "rest_equivalent": sorted(r["pose"] for r in records
                                  if r["verdict"] == REST_EQUIVALENT),
        "silent_no_op": sorted(r["pose"] for r in records
                               if r["verdict"] == SILENT_NO_OP),
        "refused": sorted(r["pose"] for r in records
                          if r["verdict"] in (REFUSED_UNRESOLVED_AXIS,
                                              REFUSED_MISSING_BONE)),
        "proves_about_skin": False,
        "why_not_skin": (
            "every verdict here is about BONE MATRICES. z10 proved the "
            "nine deform_checks thresholds are ceilings on badness, so "
            "an unbound arm scores 1.000/1.000/1.000; this module does "
            "not touch that question and a caller must not read "
            "EXECUTABLE_MOVES_ARMATURE as deformation evidence."),
    }


def unmeasured(pose_ids: Sequence[str], why: str) -> dict:
    """The answer when no rest table was supplied.

    A separate function rather than a default, because the difference
    between "measured and it moves nothing" and "nobody measured" is
    the entire subject of this module and must not be reachable by
    forgetting an argument.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "requested": list(pose_ids),
        "records": [{"pose": pose_id, "verdict": UNMEASURED, "why": why,
                     "renderable": False,
                     "proves_armature_moves": False}
                    for pose_id in pose_ids],
        "counts": {UNMEASURED: len(list(pose_ids))},
        "why": why,
    }


# --------------------------------------------------------------------
# What the Blender half still has to show
# --------------------------------------------------------------------

def blender_half_plan(pose_ids: Sequence[str] = THE_TEN) -> dict:
    """What this module CANNOT prove, stated so nobody assumes it did.

    Host-side kinematics prove the pose table and the rig topology
    compose to a non-identity transform. They cannot prove that `bpy`
    applies it: a constraint, a driver, a locked rotation channel or a
    bone whose child is parented elsewhere all live in Blender and
    none of them is visible here.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "host_side_proves": [
            "the resolved channels compose to a non-identity transform "
            "on the measured rest topology",
            "which bones each pose requires, by name, from the contract",
            "that applying the pose twice gives identical matrices",
            "that the three declared rest-equivalent poses move nothing "
            "and that this is a different verdict from moving nothing "
            "by accident",
        ],
        "host_side_cannot_prove": [
            "that bpy applies the rotation at all -- a locked rotation "
            "channel, a constraint or a driver overrides it and none "
            "is visible from a rest table",
            "that the bone's child is parented where the rest table "
            "says; poseproof's witness half exists for exactly this",
            "that the depsgraph evaluation matches the render",
            "anything whatever about vertices",
        ],
        "protocol": list(pp.APPLY_PROTOCOL),
        "already_specified_by": "poseproof.harness_plan",
        "poses": list(pose_ids),
        "lease": ("Blender is capacity 1 and held by z11-hand-shell. "
                  "This plan is data; it is not a run."),
    }


# --------------------------------------------------------------------
# Digests and the document
# --------------------------------------------------------------------

def _canonical(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def digest(data) -> str:
    return hashlib.sha256(_canonical(data).encode("utf-8")).hexdigest()


def verdict_glossary() -> dict:
    """Every verdict and what it means. The first two lines are the
    point of the module."""
    return {
        REST_EQUIVALENT:
            "measured to move nothing, and the spec DECLARES that is "
            "correct. This rig rests in a T-pose. Not a pass.",
        SILENT_NO_OP:
            "measured to move nothing, and nobody declared it. The "
            "rest frame under a caption that lies. A DEFECT.",
        EXECUTABLE:
            "bone matrices changed. An ARMATURE fact; says nothing "
            "about skin.",
        DECLARED_REST_BUT_MOVED:
            "declared rest-equivalent and yet bones moved; something "
            "posed the rig that nobody wrote down.",
        REFUSED_UNRESOLVED_AXIS:
            "needs an axis no contract declares; must not be rendered.",
        REFUSED_MISSING_BONE:
            "names a bone this rig does not have.",
        NOT_REPRODUCIBLE:
            "two applications disagreed; comparisons across it are "
            "meaningless.",
        UNMEASURED:
            "no rest table was supplied. Never a pass, never a "
            "failure.",
    }


def executability_document(report: dict | None = None) -> dict:
    """The artifact the Lead consumes."""
    out = {
        "schema_version": SCHEMA_VERSION,
        "purpose": (
            "Prove that each of the ten review poses actually moves "
            "the armature, one level above the deformation question. "
            "A pose that silently applies nothing renders as a rest "
            "frame, and every downstream comparison then reports 'no "
            "deformation' for a subject that was never posed."),
        "the_ten": list(THE_TEN),
        "body": list(BODY_POSES),
        "hand": list(HAND_POSES),
        "declared_rest_equivalent": list(REST_EQUIVALENT_POSES),
        "verdicts": verdict_glossary(),
        "renderable": list(RENDERABLE),
        "proves_armature_moves": list(PROVES_ARMATURE_MOVES),
        "thresholds": {
            "moved_mm": MOVED_MM,
            "turned_deg": TURNED_DEG,
            "reproducible_mm": REPRODUCIBLE_MM,
            "reproducible_deg": REPRODUCIBLE_DEG,
            "joint_coincident_mm": JOINT_COINCIDENT_MM,
            "borrowed_from": "factory.motion.poseproof",
        },
        "blender_half": blender_half_plan(),
        "approves": (
            "Nothing about how an avatar LOOKS, and nothing about "
            "skin. Gary is the visual gate."),
    }
    if report is not None:
        out["report"] = report
        out["report_digest"] = digest(report)
    return out
