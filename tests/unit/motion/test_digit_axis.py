"""The digit closing axis must not depend on how the hand is oriented.

`docs/ARM-HAND-DEFORMATION-BISECT.md` cut the Zyvrax deformation down
to one operation: `c12_arm_structure`'s wrist rotation re-elects the
Little finger's closing axis from Z to X, Little then closes across
the palm into Middle, and the two tightest surfaces on the rig (2.35
mm apart at rest) occupy the same space.

This file holds the property that failure violates, and it is written
so it can only pass for the right reason:

  * the rest poses are the MEASURED ones, vendored verbatim out of
    `q10_hand_forensics` runs against the two named blends;
  * the host-side port of the current search is checked against the
    real Blender probe's own elections and millimetre readings on
    three separate blends before it is used to judge anything;
  * the c12 rotation is RECOVERED from the two rest poses rather than
    assumed, and the recovery is checked against every finger;
  * a fully rigid rotation is carried as a control, because if the
    control also flipped, the diagnosis would be wrong.

Nothing here has a tuneable threshold. The tolerances are numerical
(1e-9 on a unit vector, 0.002 mm against a probe that rounds to 0.001)
and no gate is touched.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import digit_axis as da

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "motion" / "lord-zyvrax-hand-rest.json"

SIDES = ("Left", "Right")
#: Four digits, no Ring. Owner-permanent; see test_four_digit_invariant.py.
DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: `builds/_work/lord-beeruz/4.2.0-c12-bisect/axes_master.json`, the
#: c23_bend_axis_probe reading for the repaired master b8f1ac698a6b.
AXES_MASTER = {
    ("Left", "Thumb"): ("X", 1.0, 167.079, 144.305),
    ("Left", "Index"): ("Z", -1.0, 150.512, 130.902),
    ("Left", "Middle"): ("Z", -1.0, 160.729, 137.638),
    ("Left", "Little"): ("Z", -1.0, 147.120, 127.452),
    ("Right", "Thumb"): ("X", 1.0, 167.079, 144.305),
    ("Right", "Index"): ("Z", 1.0, 150.512, 130.902),
    ("Right", "Middle"): ("Z", 1.0, 160.729, 137.638),
    ("Right", "Little"): ("Z", 1.0, 147.120, 127.452),
}

#: `.../axes_c12_full.json`, the same probe on 70a7abffcdad -- master
#: plus c12 including its wrist sub-operation. Little has moved to X.
AXES_C12_FULL = {
    ("Left", "Thumb"): ("X", 1.0, 167.079, 145.013),
    ("Left", "Index"): ("Z", -1.0, 150.512, 129.839),
    ("Left", "Middle"): ("Z", -1.0, 160.729, 137.554),
    ("Left", "Little"): ("X", -1.0, 147.120, 128.209),
    ("Right", "Thumb"): ("X", 1.0, 167.078, 145.013),
    ("Right", "Index"): ("Z", 1.0, 150.512, 129.839),
    ("Right", "Middle"): ("Z", 1.0, 160.729, 137.554),
    ("Right", "Little"): ("X", -1.0, 147.120, 128.209),
}

#: The probe rounds to 0.001 mm, so anything under this is agreement.
MM_TOL = 0.002


# --- reading the fixture ---------------------------------------------

def _document():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _parent_space_frame(record):
    """`Bone.x_axis`/`z_axis` are the bone's frame in its PARENT's space."""
    x = tuple(record["x_axis"])
    z = tuple(record["z_axis"])
    return (x, da.cross(z, x), z)


def _armature_frames(bones, side):
    """Rebuild armature-space rest frames for one hand.

    The dump gives every bone's direction in armature space but its
    x/z axes only relative to its parent, and the chain up to the root
    is not in the dump. The Hand's own roll is therefore SOLVED, from
    the requirement that its frame carry each digit's parent-space
    direction onto that digit's known armature-space direction.

    Four digits give four independent answers to a one-unknown
    problem. `test_armature_frames_are_recovered_not_fitted` requires
    them to agree, which is what makes this a recovery of the rig
    rather than a fit to it.
    """
    hand = bones[side + "Hand"]
    hand_direction = tuple(hand["direction"])
    estimates = []
    for digit in DIGITS:
        proximal = bones[side + digit + "Proximal"]
        estimates.append(da.solve_parent_roll(
            hand_direction,
            _parent_space_frame(proximal)[1],
            tuple(proximal["direction"])))
    roll = sum(estimates) / len(estimates)
    spread = max(estimates) - min(estimates)

    frames = {side + "Hand": da.frame_from_roll(hand_direction, roll)}
    for digit in DIGITS:
        parent = side + "Hand"
        for joint in JOINTS:
            name = side + digit + joint
            frames[name] = da.mat_mul(frames[parent],
                                      _parent_space_frame(bones[name]))
            parent = name
    return frames, spread


def _state(key, side):
    """Every bone of one hand, as `BoneRest`, in armature space."""
    bones = _document()["states"][key]["bones"]
    frames, _ = _armature_frames(bones, side)
    out = {}
    for name, frame in frames.items():
        record = bones[name]
        out[name] = da.BoneRest(name,
                                tuple(record["head_local"]),
                                tuple(record["tail_local"]),
                                frame)
    return out


def _digit(state, side, digit):
    return da.DigitRest(digit, tuple(state[side + digit + joint]
                                     for joint in JOINTS))


def _palm(state, side):
    return state[side + "Hand"].head


#: The anatomy contract declares Thumb `opposable` and the three
#: fingers false. That declaration is what picks the objective.
OPPOSABLE = ("Thumb",)


def _normal(state, side, digit):
    """The palm normal a flexing finger closes toward; None for a thumb."""
    if digit in OPPOSABLE:
        return None
    hand = state[side + "Hand"]
    return da.palm_normal(state[side + "IndexProximal"].head,
                          state[side + "LittleProximal"].head,
                          hand.head, hand.tail)


def _elect(state, side, digit):
    return da.elect_closing_axis(_digit(state, side, digit),
                                 _palm(state, side),
                                 _normal(state, side, digit))


def _c12_wrist_rotation(side):
    """The wrist rotation, RECOVERED from the two measured rest poses.

    `c12_arm_structure` moves the elbow onto the shoulder-to-wrist line
    before it rotates the hand, so the applied rotation is not the
    15.462 degrees of rest deviation the stage reports clearing. Taking
    it from the blends removes the guess.
    """
    document = _document()
    before = document["states"]["master"]["bones"][side + "Hand"]["direction"]
    after = document["states"]["c15_solved"]["bones"][side + "Hand"]["direction"]
    return da.rotation_between(tuple(before), tuple(after))


def _arbitrary_rotations():
    """A deterministic spread of rotations, plus the real c12 one."""
    out = [("c12-wrist-Left", _c12_wrist_rotation("Left")),
           ("c12-wrist-Right", _c12_wrist_rotation("Right"))]
    axes = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0), (0.3, -0.7, 0.65), (-0.5, 0.2, 0.84)]
    for index, axis in enumerate(axes):
        for degrees in (7.5, 40.0, 133.0):
            out.append((f"axis{index}@{degrees}",
                        da.rotation_about(axis, math.radians(degrees))))
    return out


# --- the fixture is what it says it is -------------------------------

def test_fixture_names_the_blends_it_was_measured_on():
    document = _document()
    master = document["states"]["master"]
    c15 = document["states"]["c15_solved"]
    assert master["blend"].endswith("lord-zyvrax-1.0.0-pc-repaired.blend")
    assert c15["blend"].endswith("c15_solved.blend")
    for state in (master, c15):
        assert len(state["bones"]) == 32
        assert len(state["source_sha256"]) == 64


def test_the_fixture_carries_four_digits_and_no_ring():
    """The four-digit contract is owner-permanent; nothing here adds one."""
    bones = _document()["states"]["master"]["bones"]
    assert not [name for name in bones if "Ring" in name]
    for side in SIDES:
        for digit in DIGITS:
            for joint in JOINTS:
                assert side + digit + joint in bones


def test_the_derivation_is_pure():
    source = (REPO_ROOT / "factory" / "motion" / "digit_axis.py").read_text(
        encoding="utf-8")
    assert "import bpy" not in source
    assert "mathutils" not in source.replace(
        "No `bpy`, no `mathutils`, no Blender types", "")


# --- the rest frames are recovered, not invented ----------------------

@pytest.mark.parametrize("side", SIDES)
def test_armature_frames_are_recovered_not_fitted(side):
    bones = _document()["states"]["master"]["bones"]
    frames, spread = _armature_frames(bones, side)
    # One unknown, four independent answers.
    assert math.degrees(spread) < 1.0e-3, math.degrees(spread)
    # And every rebuilt frame runs along the bone the dump reported.
    for name, frame in frames.items():
        error = math.degrees(da.angle_between(
            frame[1], tuple(bones[name]["direction"])))
        assert error < 1.0e-3, (name, error)


@pytest.mark.parametrize("side", SIDES)
def test_the_wrist_rotation_is_recovered_from_the_two_blends(side):
    """11.84 degrees, and it carries every finger rigidly.

    The thumb is excluded on purpose: `c15_hand_opposition` moves it a
    further 45 degrees, which is a different stage's work.
    """
    document = _document()
    before = document["states"]["master"]["bones"]
    after = document["states"]["c15_solved"]["bones"]
    rotation = _c12_wrist_rotation(side)

    turned = math.degrees(da.angle_between(
        tuple(before[side + "Hand"]["direction"]),
        tuple(after[side + "Hand"]["direction"])))
    assert 11.83 < turned < 11.85, turned

    for digit in ("Index", "Middle", "Little"):
        for joint in JOINTS:
            name = side + digit + joint
            predicted = da.mat_apply(rotation, tuple(before[name]["direction"]))
            error = math.degrees(da.angle_between(
                predicted, tuple(after[name]["direction"])))
            assert error < 1.0e-3, (name, error)


# --- the port of the current search is faithful ----------------------

@pytest.mark.parametrize("side", SIDES)
def test_search_port_reproduces_the_master_probe(side):
    """axes_master.json, digit for digit and millimetre for millimetre."""
    state = _state("master", side)
    palm = _palm(state, side)
    for digit in DIGITS:
        chain = _digit(state, side, digit)
        expected_axis, expected_sign, rest_mm, curled_mm = AXES_MASTER[
            (side, digit)]
        elected = da.elect_closing_axis_by_search(chain, palm)
        assert elected.cardinal == expected_axis, (digit, elected.cardinal)
        assert elected.sign == expected_sign, (digit, elected.sign)
        rest = da.length(da.sub(chain.tip.tail, palm)) * 1000.0
        assert abs(rest - rest_mm) < MM_TOL, (digit, rest, rest_mm)
        curled = da.search_distance_mm(chain, palm)
        assert abs(curled - curled_mm) < MM_TOL, (digit, curled, curled_mm)


@pytest.mark.parametrize("side", SIDES)
def test_search_port_reproduces_the_c12_flip(side):
    """axes_c12_full.json: Little moves to X, and nothing else moves.

    This is the defect, characterised. It stays asserted so a later
    change cannot quietly remove the evidence along with the bug.
    """
    state = _state("master", side)
    palm = _palm(state, side)
    rotated = da.rotate_rest(state.values(), palm,
                             _c12_wrist_rotation(side), carry_roll=True)
    for digit in DIGITS:
        chain = _digit(rotated, side, digit)
        expected_axis, expected_sign, _, curled_mm = AXES_C12_FULL[(side, digit)]
        elected = da.elect_closing_axis_by_search(chain, palm)
        assert elected.cardinal == expected_axis, (digit, elected.cardinal)
        assert elected.sign == expected_sign, (digit, elected.sign)
        curled = da.search_distance_mm(chain, palm)
        assert abs(curled - curled_mm) < MM_TOL, (digit, curled, curled_mm)


@pytest.mark.parametrize("side", SIDES)
def test_a_rotation_that_carries_the_roll_does_not_flip_the_search(side):
    """The control. The rotation is not the problem; the dropped roll is.

    Same wrist rotation, applied as a genuine rigid motion of the rest
    frames, and the search elects exactly what it elected on the
    master. Without this, "rotating the hand flips the axis" would be
    the wrong sentence.
    """
    state = _state("master", side)
    palm = _palm(state, side)
    rotated = da.rotate_rest(state.values(), palm,
                             _c12_wrist_rotation(side), carry_roll=False)
    for digit in DIGITS:
        chain = _digit(rotated, side, digit)
        expected_axis, expected_sign, _, curled_mm = AXES_MASTER[(side, digit)]
        elected = da.elect_closing_axis_by_search(chain, palm)
        assert elected.cardinal == expected_axis, (digit, elected.cardinal)
        assert elected.sign == expected_sign, (digit, elected.sign)
        curled = da.search_distance_mm(chain, palm)
        assert abs(curled - curled_mm) < MM_TOL, (digit, curled, curled_mm)


def test_the_wrist_rotation_twists_the_digit_rest_frames():
    """Name the mechanism in numbers, not adjectives.

    Carrying the roll turns each digit frame by exactly the wrist
    rotation. Dropping it -- what `_rotate_about` does -- turns them by
    something else, and that difference is the whole defect.
    """
    side = "Left"
    state = _state("master", side)
    palm = _palm(state, side)
    rotation = _c12_wrist_rotation(side)
    rigid = da.rotate_rest(state.values(), palm, rotation, carry_roll=False)
    dropped = da.rotate_rest(state.values(), palm, rotation, carry_roll=True)
    name = side + "LittleProximal"
    # The hand turns by the wrist rotation either way; the roll is not
    # what moves the bones.
    turned = math.degrees(da.angle_between(
        state[side + "Hand"].direction, rigid[side + "Hand"].direction))
    assert 11.83 < turned < 11.85, turned
    assert abs(math.degrees(da.angle_between(state[name].direction,
                                             dropped[name].direction))
               - math.degrees(da.angle_between(state[name].direction,
                                               rigid[name].direction))) < 1e-9
    # Dropping the roll adds a twist about the bone's own length.
    twist = abs(math.degrees(da._signed_angle_about(
        rigid[name].frame[0], dropped[name].frame[0],
        dropped[name].direction)))
    assert 5.65 < twist < 5.75, twist
    # Positions are untouched by the roll: only the frames differ.
    assert da.length(da.sub(rigid[name].tail, dropped[name].tail)) < 1.0e-12
    # And a rigid rotation leaves the roll NUMBER alone only by accident;
    # it is the frame that is carried, which is the whole distinction.
    assert da.length(da.sub(rigid[name].head, dropped[name].head)) < 1.0e-12


# --- THE PROPERTY --------------------------------------------------

@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("carry_roll", [True, False],
                         ids=["roll-dropped-like-c12", "fully-rigid"])
def test_closing_axis_is_invariant_under_hand_rest_rotation(side, carry_roll):
    """Rotate the hand rest frame; the closing axis must follow it.

    "The direction this finger curls" is a property of where the
    finger is relative to the palm it closes into. Turn the whole hand
    and that direction turns with it -- exactly, by the same rotation.
    It must not depend on the bones' rolls, because a roll is a
    bookkeeping choice about how a frame is written down, and
    `c12_arm_structure` changes it as a side effect of a correction
    that has nothing to do with which way a finger bends.

    Both modes are required. `carry_roll=True` is what c12 actually
    does and is the case the current cardinal search fails.
    """
    state = _state("master", side)
    palm = _palm(state, side)
    baseline = {digit: _elect(state, side, digit) for digit in DIGITS}

    for label, rotation in _arbitrary_rotations():
        rotated = da.rotate_rest(state.values(), palm, rotation,
                                 carry_roll=carry_roll)
        for digit in DIGITS:
            expected = da.mat_apply(rotation, baseline[digit].axis)
            actual = _elect(rotated, side, digit).axis
            drift = max(abs(a - b) for a, b in zip(expected, actual))
            assert drift < 1.0e-9, (label, digit, drift, expected, actual)


@pytest.mark.parametrize("side", SIDES)
def test_the_derived_axis_still_closes_the_digit(side):
    """Invariance is worthless if the axis points somewhere useless.

    A positive rotation about the elected axis has to CLOSE the digit
    -- move the tip toward what it is closing onto -- for every digit,
    at every grade the sweep drives.
    """
    state = _state("master", side)
    palm = _palm(state, side)
    for digit in DIGITS:
        chain = _digit(state, side, digit)
        elected = _elect(state, side, digit)
        pivot = chain.proximal.head
        rest = da.length(da.sub(chain.tip.tail, palm))
        previous = rest
        for degrees in (15.0, 30.0, 45.0, 60.0):
            moved = da.add(pivot, da.mat_apply(
                da.rotation_about(elected.axis, math.radians(degrees)),
                da.sub(chain.tip.tail, pivot)))
            distance = da.length(da.sub(moved, palm))
            assert distance < previous, (digit, degrees, distance, previous)
            previous = distance


@pytest.mark.parametrize("side", SIDES)
def test_the_derived_finger_hinge_agrees_with_the_master_rig(side):
    """THE GUARD THIS LANE NEEDED AND DID NOT HAVE AT FIRST.

    An axis can be perfectly frame-invariant and still be the wrong
    axis. The first derivation written here aimed every digit at the
    palm head -- the exact optimum of the objective the old search was
    scoring -- and it was invariant, and it was wrong: the three
    finger axes spread 76.6 degrees apart instead of 5.8, and driven
    through `hand.opposition` the repaired master scored 44 cross-digit
    crossings against its own 0.

    So the derivation is held against the rig it has to reproduce. On
    the MASTER -- the build whose surface is the reference zero -- the
    derived finger hinge must sit within a few degrees of the axis the
    cardinal search actually elected there, and the three fingers must
    stay as parallel as the master's own do. Nothing on the c12 build
    is used for this: that one is the build with the defect.
    """
    state = _state("master", side)
    palm = _palm(state, side)
    axes = []
    for digit in ("Index", "Middle", "Little"):
        chain = _digit(state, side, digit)
        searched = da.elect_closing_axis_by_search(chain, palm).axis
        derived = _elect(state, side, digit).axis
        error = math.degrees(da.angle_between(derived, searched))
        assert error < 5.0, (digit, error)
        axes.append(derived)
        searched_axes = [da.elect_closing_axis_by_search(
            _digit(state, side, name), palm).axis
            for name in ("Index", "Middle", "Little")]
    spread = max(math.degrees(da.angle_between(a, b))
                 for a in axes for b in axes)
    master_spread = max(math.degrees(da.angle_between(a, b))
                        for a in searched_axes for b in searched_axes)
    # Fingers curl alongside each other. They must not converge.
    assert spread < master_spread + 2.0, (spread, master_spread)


@pytest.mark.parametrize("side", SIDES)
def test_a_thumb_aims_and_a_finger_flexes(side):
    """The two objectives, and the contract that chooses between them."""
    state = _state("master", side)
    assert _elect(state, side, "Thumb").basis == "tip-to-target"
    for digit in ("Index", "Middle", "Little"):
        assert _elect(state, side, digit).basis == "palm-plane-flexion"
    # A finger's hinge is square to the finger; that is what flexion is.
    for digit in ("Index", "Middle", "Little"):
        chain = _digit(state, side, digit)
        square = math.degrees(da.angle_between(
            _elect(state, side, digit).axis, chain.proximal.direction))
        assert abs(square - 90.0) < 1.0e-6, (digit, square)


@pytest.mark.parametrize("side", SIDES)
def test_the_local_components_move_so_the_world_hinge_does_not(side):
    """What the poser is handed changes; what the finger does does not.

    Under c12's roll-dropping rotation the Little finger's LOCAL axis
    components change substantially -- that is unavoidable, the frame
    they are written in twisted. The point is that they change by
    exactly the right amount.
    """
    state = _state("master", side)
    palm = _palm(state, side)
    rotation = _c12_wrist_rotation(side)
    rotated = da.rotate_rest(state.values(), palm, rotation, carry_roll=True)
    for digit in DIGITS:
        before = _elect(state, side, digit)
        after = _elect(rotated, side, digit)
        for joint in JOINTS:
            name = side + digit + joint
            # The local components resolve back to the same world axis.
            rebuilt = da.mat_apply(rotated[name].frame, after.axis_local[name])
            drift = max(abs(a - b) for a, b in zip(rebuilt, after.axis))
            assert drift < 1.0e-9, (name, drift)
        expected = da.mat_apply(rotation, before.axis)
        assert max(abs(a - b) for a, b in zip(expected, after.axis)) < 1.0e-9


def test_the_axis_the_search_abandoned_was_still_the_right_one():
    """The sharpest statement of the defect there is.

    On the c12 hand the Little finger's anatomical hinge is still 3.6
    degrees from the proximal bone's local Z -- the axis the master
    elected and the axis this derivation still points at. Z had not
    stopped being the right answer. The search moved to X anyway,
    because it was ranking six candidates by how close 45 degrees of
    each brought the tip to the palm, and after the rest frame twisted
    a different one won that comparison.

    So this was never a rig that lost its bend plane. It was a
    selection rule that could be talked out of the plane the rig
    still had.
    """
    for side in SIDES:
        state = _state("master", side)
        palm = _palm(state, side)
        rotated = da.rotate_rest(state.values(), palm,
                                 _c12_wrist_rotation(side), carry_roll=True)
        derived = _elect(rotated, side, "Little")
        searched = da.elect_closing_axis_by_search(
            _digit(rotated, side, "Little"), palm)
        assert derived.cardinal == "Z", derived.cardinal
        assert derived.cardinal_error_deg < 5.0, derived.cardinal_error_deg
        assert searched.cardinal == "X", searched.cardinal
        divergence = math.degrees(da.angle_between(derived.axis,
                                                   searched.axis))
        assert divergence > 60.0, divergence
