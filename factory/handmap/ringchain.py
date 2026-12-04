"""Digit bone chains from a VALIDATED landmark record, with rolls CARRIED
from the Hand frame -- host-side, no Blender.

PROPOSED for factory/handmap/ringchain.py (lane L2b; namespace copy
under builds/_lead/p1-ringchain/ until the Lead moves it).

WHERE THE BONES COME FROM. Every one of the 30 digit bones (5 digits x
3 segments x 2 sides) is head = one measured landmark, tail = the next
measured landmark of the same digit, in the contract's joint order
(CMC, MCP, IP, TIP on the thumb; MCP, PIP, DIP, TIP on a finger --
factory/handmap/contracts.py:22-23). Nothing here splits a length:
`lb_rig/skeleton.py:93-112` `finger_bones` distributes ONE vector by
`FINGER_SPLIT (0.42, 0.33, 0.25)` (`:23`) and is the deliberate
departure named in L2 §1.1; and `g1_armature.py:65-66` silently
extends a zero-length bone by 1 cm, which this module refuses instead.

Names are Unity Mecanim's `{Side}{Digit}{Segment}` (skeleton.py:3-5,
FINGER_SEGMENTS at :21), parenting follows g1_armature.py:163-168:
Proximal parents to `{Side}Hand` unconnected, Intermediate and Distal
parent to the previous segment connected. The Hand bone's own head and
tail are NOT touched here (L2 §1.6).

ROLL. An edit bone's rest frame is (head, tail, roll) and `roll` is a
scalar against a global reference: Blender rebuilds the frame with
`vec_roll_to_mat3`, which swings +Y onto the bone vector by the
shortest arc and then twists by `roll`; that construction is not
equivariant under rotation (c12_arm_structure.py:279-312, measured
twice). So a chain built on a rotated hand may not copy or negate a
roll scalar (`g1_armature.py:189-196` does `Right.roll = -Left.roll`;
L2 §1.5 forbids it). It aligns each bone's local +Z to
`z_ref = {side}Hand.matrix.to_3x3() @ (0,0,1)` -- the CARRIED Hand
frame -- and proves two things beside it: a rigid rotation carried
with `carried_roll` leaves `frame_carry_error_deg` at zero (the
roll-scalar-only control does not), and the Ring chain's twist
against its neighbours' twist is within RING_NEIGHBOUR_GATE_DEG.

`vec_roll_to_mat3` and `roll_to_z_ref` below reproduce Blender's
`vec_roll_to_mat3_normalized` and `ED_armature_ebone_roll_to_vector`
(source/blender/blenkernel/intern/armature.cc and
editors/armature/armature_utils.cc; column i of the matrix is the
bone's local axis i in armature space). They exist so the roll
contract can be tested without Blender; the Blender step must still
read back `bone.matrix` and compare, because a numpy model of
Blender is a claim about Blender until Blender confirms it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
SEGMENTS = ("Proximal", "Intermediate", "Distal")   # skeleton.py:21
MIN_BONE_LENGTH_M = 1.0e-5                            # g1_armature.py:65 extends below this; we refuse
RING_NEIGHBOUR_GATE_DEG = 1.0                         # L2 §1.5
RIGID_CARRY_TOLERANCE_DEG = 1.0e-6
ROLL_ALIGNMENT_FLOOR = 1.0e-9                         # |z_ref x bone| below this: no roll is defined

# Blender's singularity guards (armature.cc, vec_roll_to_mat3_normalized)
_SAFE_THRESHOLD = 6.1e-3
_CRITICAL_THRESHOLD = 2.5e-4


class RingChainRaise(ValueError):
    """A bone or a roll cannot be derived. Never a fallback."""

    def __init__(self, message, measurement=None):
        super().__init__(message)
        self.measurement = dict(measurement or {})


@dataclass(frozen=True)
class RigNaming:
    """How the rig spells its bones. MECANIM is the only naming this
    avatar uses (skeleton.py:3-5); the parameter exists so a test can
    prove the names come from the naming, not from a literal."""
    hand: str = "{side}Hand"
    digit: str = "{side}{digit}{segment}"
    segments: tuple = SEGMENTS

    def hand_name(self, side):
        return self.hand.format(side=side)

    def bone_name(self, side, digit, segment):
        return self.digit.format(side=side, digit=digit, segment=segment)


MECANIM = RigNaming()


@dataclass(frozen=True)
class DigitBone:
    name: str
    head: tuple
    tail: tuple
    parent: str
    connect: bool
    side: str
    digit: str
    segment: str
    head_landmark: str
    tail_landmark: str

    def as_tuple(self):
        return (self.name, self.head, self.tail, self.parent, self.connect)


# ---------------------------------------------------------------- bones
def _landmarks_by_id(record, side):
    try:
        rows = record["sides"][side]["landmarks"]
    except (KeyError, TypeError):
        raise RingChainRaise("record has no %s side" % side)
    return {row["id"]: row for row in rows}


def digit_bones_from_record(record, side, rig_naming=MECANIM, *, contract):
    """All fifteen digit bones of one side, from the record ONLY.

    The record is validated by `factory.handmap.contracts.require_valid_record`
    first (the validator refuses substituted, borrowed and undeclared
    mirrored landmarks); an invalid record raises HandMapError before a
    single bone exists. Returns DigitBone rows; `.as_tuple()` is the
    (name, head, tail, parent, connect) the Blender step consumes.
    """
    from factory.handmap.contracts import require_valid_record
    require_valid_record(record, contract)
    if side not in ("Left", "Right"):
        raise ValueError("side must be Left or Right, got %r" % (side,))
    rows = _landmarks_by_id(record, side)
    bones = []
    for digit in DIGITS:
        joints = contract.digit_joints[digit]
        if len(joints) != len(rig_naming.segments) + 1:
            raise RingChainRaise(
                "%s declares %d joints for %d segments" % (digit, len(joints),
                                                           len(rig_naming.segments)))
        ids = [f"{side}.digit.{digit}.{joint}" for joint in joints]
        positions = [np.asarray(rows[i]["position_m"], dtype=np.float64) for i in ids]
        previous = rig_naming.hand_name(side)
        for k, segment in enumerate(rig_naming.segments):
            head, tail = positions[k], positions[k + 1]
            length = float(np.linalg.norm(tail - head))
            if length < MIN_BONE_LENGTH_M:
                raise RingChainRaise(
                    "%s %s %s: head and tail %.3e m apart (%s -> %s); a "
                    "zero-length bone is not extended, it is refused"
                    % (side, digit, segment, length, ids[k], ids[k + 1]),
                    {"head_landmark": ids[k], "tail_landmark": ids[k + 1],
                     "length_m": length})
            name = rig_naming.bone_name(side, digit, segment)
            bones.append(DigitBone(
                name=name, head=tuple(float(c) for c in head),
                tail=tuple(float(c) for c in tail), parent=previous,
                connect=k > 0, side=side, digit=digit, segment=segment,
                head_landmark=ids[k], tail_landmark=ids[k + 1]))
            previous = name
    return bones


# ---------------------------------------------------------------- frames
def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise RingChainRaise("cannot normalise a zero vector")
    return v / n


def axis_angle(axis, angle):
    a = unit(axis)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = a
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


def vec_roll_to_mat3(vec, roll):
    """Blender's bone frame: column 1 is the bone direction, columns 0
    and 2 the local X and Z after the shortest-arc swing from +Y and a
    twist of `roll` about the bone."""
    nor = unit(vec)
    x, y, z = (float(c) for c in nor)
    theta = 1.0 + y
    theta_alt = x * x + z * z
    if theta > _SAFE_THRESHOLD or theta_alt > _CRITICAL_THRESHOLD ** 2:
        if theta <= _SAFE_THRESHOLD:
            theta = theta_alt * 0.5 + theta_alt * theta_alt * 0.125
        # Blender stores m[col][row]; written here as M[row, col].
        b = np.array([
            [1.0 - x * x / theta, x, -x * z / theta],
            [-x, y, -z],
            [-x * z / theta, z, 1.0 - z * z / theta],
        ])
    else:
        b = np.diag([-1.0, -1.0, 1.0])
    return axis_angle(nor, roll) @ b


def roll_to_z_ref(vec, z_ref):
    """The roll that points a bone's local +Z along `z_ref` projected
    perpendicular to the bone (Blender's `align_roll`). RAISES when
    `z_ref` is parallel to the bone: Blender returns 0 there, which
    is a fallback this module does not have."""
    nor = unit(vec)
    z = np.asarray(z_ref, dtype=np.float64)
    proj = z - nor * float(z @ nor)
    if float(np.linalg.norm(proj)) < ROLL_ALIGNMENT_FLOOR:
        raise RingChainRaise("z_ref is parallel to the bone: no roll is defined",
                             {"bone_direction": nor.tolist(), "z_ref": z.tolist()})
    proj = proj / float(np.linalg.norm(proj))
    m0 = vec_roll_to_mat3(nor, 0.0)
    return math.atan2(float(proj @ m0[:, 0]), float(proj @ m0[:, 2]))


def bone_matrix(head, tail, roll):
    return vec_roll_to_mat3(np.asarray(tail, dtype=np.float64)
                            - np.asarray(head, dtype=np.float64), roll)


def carried_z_ref(hand_matrix):
    """`{side}Hand.matrix.to_3x3() @ (0, 0, 1)` -- the Hand's local +Z in
    armature space, from the CARRIED frame (L2 §1.5). Accepts a 3x3 or
    4x4 matrix."""
    m = np.asarray(hand_matrix, dtype=np.float64)
    r = m[:3, :3]
    if abs(float(np.linalg.det(r)) - 1.0) > 1e-6:
        raise RingChainRaise("hand matrix is not a proper rotation (det %.9f)"
                             % float(np.linalg.det(r)))
    return r @ np.array([0.0, 0.0, 1.0])


def align_roll_z_ref(bones, hand_matrix):
    """Roll and frame for every bone, all aligned to the carried Hand
    +Z. Returns {name: {"z_ref", "roll", "matrix"}}."""
    z_ref = carried_z_ref(hand_matrix)
    out = {}
    for bone in bones:
        roll = roll_to_z_ref(np.asarray(bone.tail) - np.asarray(bone.head), z_ref)
        out[bone.name] = {"z_ref": z_ref.tolist(), "roll": roll,
                          "matrix": bone_matrix(bone.head, bone.tail, roll)}
    return out


def carried_roll(head, tail, roll, rotation):
    """The roll a bone needs AFTER a rigid rotation so its whole frame is
    `rotation @ frame` (c12_arm_structure.py:314-326, `carry_roll=True`):
    align_roll(R @ z_before)."""
    r = np.asarray(rotation, dtype=np.float64)
    z_before = bone_matrix(head, tail, roll)[:, 2]
    vec_after = r @ (np.asarray(tail, dtype=np.float64) - np.asarray(head, dtype=np.float64))
    return roll_to_z_ref(vec_after, r @ z_before)


def frame_angle_deg(a, b):
    """Angle of the rotation taking frame `a` to frame `b`.

    c12_arm_structure.py:342-345 uses acos((trace - 1) / 2), whose
    floor near zero is ~1e-6 deg (acos is ill-conditioned at 1;
    measured 1.2e-6 deg on an exact carry). atan2 of the rotation's
    antisymmetric part against its trace resolves a true zero.
    """
    error = np.asarray(a).T @ np.asarray(b)
    sine = 0.5 * math.sqrt((error[2, 1] - error[1, 2]) ** 2
                           + (error[0, 2] - error[2, 0]) ** 2
                           + (error[1, 0] - error[0, 1]) ** 2)
    cosine = (float(np.trace(error)) - 1.0) / 2.0
    return math.degrees(math.atan2(sine, cosine))


def frame_carry_error_deg(before, after, rotation):
    """Per bone, how far the rest FRAME is from the rigid carry
    (c12_arm_structure.py:329-352). Zero is a rigid rotation."""
    r = np.asarray(rotation, dtype=np.float64)
    per_bone = {name: frame_angle_deg(r @ before[name], after[name])
                for name in before if name in after}
    worst = max(per_bone.values()) if per_bone else 0.0
    return {"worst_deg": worst,
            "worst_bone": max(per_bone, key=per_bone.get) if per_bone else None,
            "per_bone_deg": per_bone}


def rigid_rotation_control(bones, rolls, rotation, pivot, carry):
    """Rotate heads and tails about `pivot`; carry the roll (the fix) or
    keep the scalar (the `1adac0e51dc2` failure). Returns the frame
    carry error so a test can assert 0 for one and > 0 for the other."""
    r = np.asarray(rotation, dtype=np.float64)
    pivot = np.asarray(pivot, dtype=np.float64)
    before, after = {}, {}
    for bone in bones:
        head = np.asarray(bone.head)
        tail = np.asarray(bone.tail)
        before[bone.name] = bone_matrix(head, tail, rolls[bone.name])
        head2 = pivot + r @ (head - pivot)
        tail2 = pivot + r @ (tail - pivot)
        roll2 = carried_roll(head, tail, rolls[bone.name], r) if carry \
            else rolls[bone.name]
        after[bone.name] = bone_matrix(head2, tail2, roll2)
    return frame_carry_error_deg(before, after, r)


def twist_about_bone_deg(frame, z_ref):
    """Signed angle about the bone from `z_ref` (projected) to the
    bone's local +Z. Zero for a bone aligned to `z_ref`."""
    m = np.asarray(frame, dtype=np.float64)
    y, z = m[:, 1], m[:, 2]
    ref = np.asarray(z_ref, dtype=np.float64)
    proj = ref - y * float(ref @ y)
    if float(np.linalg.norm(proj)) < ROLL_ALIGNMENT_FLOOR:
        raise RingChainRaise("z_ref is parallel to the bone: twist undefined")
    proj = proj / float(np.linalg.norm(proj))
    return math.degrees(math.atan2(float(np.cross(proj, z) @ y), float(proj @ z)))


def ring_frame_vs_neighbours_deg(frames, side, hand_matrix, rig_naming=MECANIM,
                                 gate_deg=RING_NEIGHBOUR_GATE_DEG):
    """The Ring chain's twist against Middle's and Little's, per segment,
    all measured about each bone against the SAME carried Hand +Z, so
    finger splay does not enter. Returns the report; `pass` is the
    gate verdict and the caller decides what a FAIL means."""
    z_ref = carried_z_ref(hand_matrix)
    rows = {}
    worst = 0.0
    for segment in rig_naming.segments:
        ring = rig_naming.bone_name(side, "Ring", segment)
        twist_ring = twist_about_bone_deg(frames[ring], z_ref)
        for neighbour in ("Middle", "Little"):
            name = rig_naming.bone_name(side, neighbour, segment)
            twist_n = twist_about_bone_deg(frames[name], z_ref)
            diff = abs((twist_ring - twist_n + 180.0) % 360.0 - 180.0)
            rows[f"{ring} vs {name}"] = {"ring_twist_deg": twist_ring,
                                         "neighbour_twist_deg": twist_n,
                                         "difference_deg": diff}
            worst = max(worst, diff)
    return {"gate_deg": gate_deg, "worst_deg": worst, "pass": worst <= gate_deg,
            "rows": rows, "z_ref": z_ref.tolist()}
