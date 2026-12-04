"""Which way a digit closes — derived from geometry, not searched.

THE DEFECT THIS EXISTS TO REMOVE.
`docs/ARM-HAND-DEFORMATION-BISECT.md` closes on `c12_arm_structure`'s
wrist sub-operation: a rigid rotation that brings the Hand into line
with its own forearm and takes `wrist_rest_deviation_deg` from 15.462
to 0. That rotation is CORRECT and is not in question here. What it
did was silently re-elect the Little finger's closing axis from Z to
X, after which Little closed ACROSS the palm into Middle — the
tightest rest pair on the rig at 2.35 mm — and two surfaces occupied
the same space.

WHY A ROTATION COULD DO THAT. `hand_sweep.measure_bend` picks the
closing axis by trying +/-45 degrees about each of the proximal bone's
LOCAL CARDINAL AXES and keeping whichever brings the fingertip closest
to the palm. The objective is sound. The candidate set is not: it is
six directions read off the bone's own rest frame, and a rest frame
has a roll.

`c12_arm_structure._rotate_about` rotates head and tail and leaves
each edit bone's `roll` NUMBER untouched. Blender rebuilds a bone's
matrix from (head, tail, roll), and roll is measured against a global
reference, so an unchanged roll number on a moved bone is a DIFFERENT
frame: the bone twists about its own length. Measured on Lord Zyvrax
the twist is 5.697 degrees at LeftLittleProximal for an 11.840 degree
wrist rotation, and 4.886 to 7.658 degrees across the four digits. The anatomical hinge did not move; the cardinal axes
it was being quantised onto did, and the winner changed.

A fully rigid rotation — one that carries the roll — does NOT flip the
election, and `tests/unit/motion/test_digit_axis.py` pins that as the
control. The frame dependence is entirely the quantisation.

WHAT REPLACES IT. `elect_closing_axis` builds the hinge out of bone
HEADS and TAILS, which a rest-frame twist does not move:

    a finger flexes:   axis = unit( finger_direction x palm_normal )
    an opposable digit aims:
                       axis = unit( (tip - pivot) x (target - pivot) )

and `palm_normal` is itself two knuckle heads crossed with the palm
bone. No bone frame, no roll, no cardinal axes anywhere. Rotate the
hand rest frame however you like and the axis follows the hand
rigidly, which is the invariant a closing axis is supposed to have.

THE TWO OBJECTIVES ARE NOT INTERCHANGEABLE, and this module found that
out the expensive way. Aiming every digit at the palm head is the
exact optimum of the objective the old search was scoring, and it is
still wrong for a finger: the three finger axes then spread 76.6
degrees apart and converge on one point instead of curling alongside
each other. Driven through `hand.opposition` the REPAIRED MASTER --
the reference zero of the whole bisection -- scored 44 cross-digit
crossings against its own 0. The flexion hinge reproduces that
master's elected axes to within 2.1 degrees per finger instead. Which
digit gets which objective is not guessed: the anatomy contract
declares `opposable` per digit and `hand_sweep.is_opposable` already
reads it.

The elected axis is reported in armature space AND resolved into each
joint's own rest frame, because a poser has to drive bones. Resolving
it per joint is the point: when the rest frame twists, the LOCAL
components change by exactly enough to leave the world hinge — and so
the curl — where it was.

PURE. No `bpy`, no `mathutils`, no Blender types: plain tuples and
floats, so the property that matters can be tested on the host. The
Blender-side callers in `blender_scripts/authoring/motion/hand_sweep.py`
convert and delegate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Below this, two directions are parallel and their cross product is
#: noise rather than an axis.
_DEGENERATE = 1.0e-9

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


# --- vectors ---------------------------------------------------------

def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def length(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = length(a)
    if n <= _DEGENERATE:
        raise ValueError("cannot normalise a zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def angle_between(a, b):
    """Radians, unsigned, numerically safe at the ends."""
    d = dot(unit(a), unit(b))
    return math.acos(max(-1.0, min(1.0, d)))


# --- rotations, held as column triples -------------------------------

def mat_apply(m, v):
    return tuple(m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2]
                 for i in range(3))


def mat_mul(a, b):
    return tuple(mat_apply(a, b[j]) for j in range(3))


def mat_transpose(m):
    return tuple(tuple(m[i][j] for i in range(3)) for j in range(3))


def rotation_about(axis, radians):
    """Right-handed rotation about `axis` (normalised here)."""
    x, y, z = unit(axis)
    c = math.cos(radians)
    s = math.sin(radians)
    t = 1.0 - c
    return ((t * x * x + c, t * x * y + s * z, t * x * z - s * y),
            (t * x * y - s * z, t * y * y + c, t * y * z + s * x),
            (t * x * z + s * y, t * y * z - s * x, t * z * z + c))


def rotation_between(a, b):
    """The MINIMAL rotation taking `a` onto `b`.

    Same choice Blender's `Vector.rotation_difference` makes, which is
    what `c12_arm_structure` uses to build the wrist correction.
    """
    a = unit(a)
    b = unit(b)
    d = dot(a, b)
    if d > 1.0 - 1.0e-15:
        return IDENTITY
    axis = cross(a, b)
    if length(axis) <= _DEGENERATE:
        # Antiparallel: any perpendicular axis, chosen deterministically.
        seed = (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)
        axis = cross(a, seed)
    return rotation_about(axis, math.acos(max(-1.0, min(1.0, d))))


# --- Blender's bone frame, reproduced --------------------------------

def roll_reference_frame(direction):
    """Blender's `vec_roll_to_mat3_normalized` at roll = 0.

    The minimal rotation taking +Y onto the bone direction. Blender
    measures a bone's roll against THIS frame, so anything that models
    "the head and tail moved and the roll number did not" has to agree
    with it or the twist it predicts is wrong.
    """
    x, y, z = unit(direction)
    theta = 1.0 + y
    if theta > 1.0e-9:
        return ((1.0 - x * x / theta, -x, -x * z / theta),
                (x, y, z),
                (-x * z / theta, -z, 1.0 - z * z / theta))
    # Direction is -Y: Blender's documented symmetry by the Z axis.
    return ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))


def frame_from_roll(direction, roll):
    """A bone's rest frame from its direction and its roll."""
    d = unit(direction)
    return mat_mul(rotation_about(d, roll), roll_reference_frame(d))


def roll_of(frame):
    """The roll number Blender would store for this rest frame."""
    d = unit(frame[1])
    reference = roll_reference_frame(d)[0]
    x_axis = unit(frame[0])
    return math.atan2(dot(cross(reference, x_axis), d), dot(reference, x_axis))


# --- one bone, one digit ---------------------------------------------

@dataclass(frozen=True)
class BoneRest:
    """One bone's rest state in armature space.

    `frame` holds the three COLUMNS of the bone's rest matrix; column 1
    runs from head to tail, which is Blender's convention and not a
    choice this module is free to make.
    """

    name: str
    head: tuple
    tail: tuple
    frame: tuple

    @property
    def direction(self):
        return unit(sub(self.tail, self.head))

    @property
    def length(self):
        return length(sub(self.tail, self.head))

    @property
    def roll(self):
        return roll_of(self.frame)


@dataclass(frozen=True)
class DigitRest:
    """One digit's bone chain, proximal first, tip last."""

    name: str
    bones: tuple

    @property
    def proximal(self):
        return self.bones[0]

    @property
    def tip(self):
        return self.bones[-1]


@dataclass(frozen=True)
class ClosingAxis:
    """Which way one digit closes.

    `axis` is in ARMATURE space and is the invariant: rotate the hand
    rest frame by R and this comes back as R @ axis, whatever R does to
    the bones' rolls.

    `axis_local` is the same direction in each joint's own rest frame,
    which is what a poser needs. Those components are SUPPOSED to move
    when the rest frame twists — that is how the world hinge stays put.

    `cardinal` and `sign` reproduce the old report shape so existing
    readers (`axes_*.json`, the boards) keep working. They are a
    REPORT. `cardinal_error_deg` says how far the nearest cardinal axis
    actually is from the derived one, and on Lord Zyvrax's Little
    finger it is large enough that quantising to it was the defect.
    """

    digit: str
    axis: tuple
    axis_local: dict
    angle_deg: float
    basis: str
    cardinal: str
    sign: float
    cardinal_error_deg: float


# --- the derivation ---------------------------------------------------

def _resolve_local(digit, axis):
    return {bone.name: mat_apply(mat_transpose(bone.frame), axis)
            for bone in digit.bones}


def _nearest_cardinal(local):
    """The closest of +/-X, +/-Y, +/-Z, and how far off it is."""
    index = max(range(3), key=lambda i: abs(local[i]))
    sign = 1.0 if local[index] >= 0.0 else -1.0
    cardinal = [0.0, 0.0, 0.0]
    cardinal[index] = sign
    error = math.degrees(angle_between(local, cardinal))
    return "XYZ"[index], sign, error


def _chain_normal(digit):
    """The normal of the plane this digit's own bone chain bends in."""
    total = (0.0, 0.0, 0.0)
    directions = [b.direction for b in digit.bones]
    for a, b in zip(directions, directions[1:]):
        total = add(total, cross(a, b))
    return total


def palm_normal(knuckle_a, knuckle_b, palm_head, palm_tail):
    """The normal of the plane the fingers flex in, from POSITIONS only.

    Two knuckles give the transverse line across the hand; the palm
    bone gives the long axis. Their cross product is the palm's own
    normal, and every input is a head or a tail, so no bone roll enters
    and a rotation of the hand carries the result rigidly.
    """
    across = sub(knuckle_b, knuckle_a)
    along = sub(palm_tail, palm_head)
    normal = cross(across, along)
    if length(normal) <= _DEGENERATE:
        return None
    return unit(normal)


def elect_closing_axis(digit, target, normal=None):
    """The hinge this digit closes about.

    Two objectives, because a hand has two kinds of digit and the
    anatomy contract already declares which is which:

    A FINGER FLEXES. Its hinge is perpendicular to its own direction
    and lies in the palm plane, so the finger sweeps toward the palm
    and its neighbours sweep alongside it. Pass `normal` (from
    `palm_normal`) and that is what you get. On Lord Zyvrax this
    reproduces the repaired master's elected axes to within 2.1
    degrees per finger, and the three fingers stay 6.4 degrees of each
    other — the master's own spread is 5.8.

    AN OPPOSABLE DIGIT AIMS. A thumb does not fold to the wrist, it
    travels across the palm to MEET something, so its hinge is the one
    that carries its tip at `target`: the cross product of (tip -
    knuckle) with (target - knuckle). Leave `normal` out for that.

    AIMING IS WRONG FOR A FINGER, and it is wrong in a way that reads
    as plausible. Each finger then converges on one point instead of
    curling alongside its neighbours: the three axes spread 76.6
    degrees apart, and driven through the opposition sweep the
    repaired master — the reference zero of the whole bisection —
    scored 44 cross-digit crossings instead of 0. That is measured,
    and it is why `normal` is not optional in spirit.

    Either way the axis is built from bone heads and tails and the
    target point, never from a bone frame, so it cannot be re-elected
    by a rest-frame twist.
    """
    pivot = digit.proximal.head
    reach = sub(digit.tip.tail, pivot)
    toward = sub(target, pivot)

    if normal is not None:
        direction = digit.proximal.direction
        axis_raw = cross(direction, normal)
        basis = "palm-plane-flexion"
        if length(axis_raw) <= 1.0e-6:
            # The digit runs along the palm normal; it has no flexion
            # plane of its own. Aim instead.
            axis_raw = cross(reach, toward)
            basis = "tip-to-target"
    else:
        axis_raw = cross(reach, toward)
        basis = "tip-to-target"

    if length(axis_raw) <= _DEGENERATE * max(1.0, length(reach) * length(toward)):
        # The tip already points at the target: no closing rotation is
        # implied by the objective. Fall back to the digit's own bend
        # plane, which is a property of the chain and equally frame-free.
        axis_raw = _chain_normal(digit)
        basis = "chain-bend-plane"
    if length(axis_raw) <= _DEGENERATE:
        # A straight chain pointing at its own target. Nothing in this
        # digit's geometry names a closing direction; say so rather
        # than invent one.
        raise ValueError(
            f"{digit.name}: no closing axis is determined by this rest "
            "pose (the tip already points at the target and the chain "
            "is straight)")

    axis = unit(axis_raw)
    axis = _oriented_toward(axis, pivot, reach, target)
    angle = (math.degrees(angle_between(reach, toward))
             if basis == "tip-to-target" else _closure_angle(axis, reach, toward))
    local = _resolve_local(digit, axis)
    cardinal, sign, error = _nearest_cardinal(local[digit.proximal.name])
    return ClosingAxis(digit=digit.name, axis=axis, axis_local=local,
                       angle_deg=angle, basis=basis, cardinal=cardinal,
                       sign=sign, cardinal_error_deg=error)


def _oriented_toward(axis, pivot, reach, target):
    """Point the axis so that a POSITIVE rotation closes the digit.

    A hinge is a line; which of its two directions counts as closing
    is decided by trying a degree of it and keeping the one that
    shortens the distance to the target. Positions only, so it turns
    with the hand like everything else here.
    """
    step = math.radians(1.0)
    forward = add(pivot, mat_apply(rotation_about(axis, step), reach))
    backward = add(pivot, mat_apply(rotation_about(axis, -step), reach))
    if length(sub(backward, target)) < length(sub(forward, target)):
        return scale(axis, -1.0)
    return axis


def _closure_angle(axis, reach, toward):
    """How far about `axis` the tip can travel toward the target.

    Rotating about a hinge sweeps a cone; the best it can do is bring
    the tip's projection onto the hinge plane in line with the
    target's. That angle, not the raw angle between the two vectors,
    is what a flexion hinge can actually deliver.
    """
    a = sub(reach, scale(axis, dot(reach, axis)))
    b = sub(toward, scale(axis, dot(toward, axis)))
    if length(a) <= _DEGENERATE or length(b) <= _DEGENERATE:
        return 0.0
    return abs(math.degrees(_signed_angle_about(unit(a), unit(b), axis)))


# --- the derivation this replaces, ported so it can be measured ------

def elect_closing_axis_by_search(digit, target, probe_deg=45.0):
    """A faithful, pure port of `hand_sweep.measure_bend`.

    Tries `probe_deg` in both directions about each of the proximal
    bone's local cardinal axes, rotating the whole digit rigidly about
    the proximal head the way posing one bone does, and keeps whichever
    lands the tip nearest `target`.

    Kept because the property test has to be able to demonstrate the
    frame dependence, not merely assert that it was removed. It
    reproduces the real Blender probe's elections and its millimetre
    readings; `tests/unit/motion/test_digit_axis.py` pins that against
    three measured blends.
    """
    pivot = digit.proximal.head
    frame = digit.proximal.frame
    inverse = mat_transpose(frame)
    tip = digit.tip.tail
    best = None
    for index, name in enumerate("XYZ"):
        for sign in (1.0, -1.0):
            local_axis = [0.0, 0.0, 0.0]
            local_axis[index] = 1.0
            world = mat_mul(frame, mat_mul(
                rotation_about(local_axis, math.radians(probe_deg) * sign),
                inverse))
            moved = add(pivot, mat_apply(world, sub(tip, pivot)))
            distance = length(sub(moved, target))
            if best is None or distance < best[0]:
                best = (distance, name, sign,
                        mat_apply(frame, scale(local_axis, sign)))
    _, cardinal, sign, axis = best
    local_axis = [0.0, 0.0, 0.0]
    local_axis["XYZ".index(cardinal)] = sign
    return ClosingAxis(
        digit=digit.name, axis=unit(axis),
        axis_local={bone.name: tuple(local_axis) for bone in digit.bones},
        angle_deg=probe_deg, basis="cardinal-search",
        cardinal=cardinal, sign=sign, cardinal_error_deg=0.0)


def search_distance_mm(digit, target, probe_deg=45.0):
    """The winning `curled_tip_to_palm_mm` the search would report."""
    elected = elect_closing_axis_by_search(digit, target, probe_deg)
    local_axis = [0.0, 0.0, 0.0]
    local_axis["XYZ".index(elected.cardinal)] = 1.0
    pivot = digit.proximal.head
    frame = digit.proximal.frame
    world = mat_mul(frame, mat_mul(
        rotation_about(local_axis, math.radians(probe_deg) * elected.sign),
        mat_transpose(frame)))
    moved = add(pivot, mat_apply(world, sub(digit.tip.tail, pivot)))
    return length(sub(moved, target)) * 1000.0


# --- what a rest-frame change actually does --------------------------

def rotate_rest(bones, pivot, rotation, carry_roll=False):
    """Rotate a set of rest bones about `pivot`.

    `carry_roll=False` is the honest rigid motion: every frame turns
    with the bones.

    `carry_roll=True` is what `c12_arm_structure._rotate_about` does —
    it writes new head and tail positions and leaves each bone's roll
    NUMBER alone, so Blender rebuilds the frame from the new direction
    and the old roll and the bone comes back twisted about its own
    length. That twist is the whole mechanism behind the Little/Middle
    interpenetration, so it has to be modelled, not assumed away.
    """
    out = {}
    for bone in bones:
        head = add(pivot, mat_apply(rotation, sub(bone.head, pivot)))
        tail = add(pivot, mat_apply(rotation, sub(bone.tail, pivot)))
        if carry_roll:
            frame = frame_from_roll(unit(sub(tail, head)), bone.roll)
        else:
            frame = tuple(mat_apply(rotation, column)
                          for column in bone.frame)
        out[bone.name] = BoneRest(bone.name, head, tail, frame)
    return out


def solve_parent_roll(parent_direction, child_local_direction,
                      child_direction):
    """The parent's roll, read off a child whose direction is known.

    A bone's rest frame is `frame_from_roll(direction, roll)`, and a
    child's armature-space direction is the parent's frame applied to
    the child's parent-space direction. One unknown, one cone, one
    answer — and with several children it is over-determined, which is
    how the fixture proves it recovered the rig rather than fitted it.
    """
    d = unit(parent_direction)
    seeded = mat_apply(roll_reference_frame(d), unit(child_local_direction))
    return _signed_angle_about(seeded, unit(child_direction), d)


def _signed_angle_about(a, b, axis):
    ap = unit(sub(a, scale(axis, dot(a, axis))))
    bp = unit(sub(b, scale(axis, dot(b, axis))))
    return math.atan2(dot(cross(ap, bp), axis), dot(ap, bp))
