"""The axis the CONTRACT declares vs the axis the DRIVER executes.

THE DEFECT THIS PINS.

`contracts/anatomy/lord-zyvrax.json` declares the Thumb's hinge twice --
`hands.digits[Thumb].curl_axis` and `hands.digits[Thumb].opposition_axis`
-- and both declare the same thing: a TARGET (`{side}IndexDistal.tail`)
plus a DERIVATION (`factory.motion.digit_axis.elect_closing_axis`, normal
omitted, required basis `tip-to-target`). The result is a FREE unit
vector in armature space.

The driver cannot express it. `blender_scripts/authoring/motion/
hand_sweep.py:measure_bend_toward` (:135-190) brute-probes the proximal
bone's six LOCAL CARDINAL directions and keeps whichever lands the tip
nearest the target; `_pose_digit` (:203-226) and `_pose_digit_table`
(:450-473) then write that ONE Euler component on every joint of the
chain. Six directions, read off a rest frame that has a roll.
`blender_scripts/authoring/lb_correct/c19_thumb_solver.py:206-258`
carries a second, independent copy of the same probe.

SO THE TWO DISAGREE, AND NOT IN THE WAY THE LANE BRIEF PREDICTED. The
brief expected the probe to elect a DIFFERENT cardinal from the declared
one on some joint or some side, and called agreement "a redundant
implementation, not a defect". Measured, the cardinal LABEL agrees on the
thumb everywhere -- both sides, all three joints, both recorded rest
states. The defect is QUANTISATION, not mis-election: the declared axis
is never a cardinal, so agreeing about which cardinal is NEAREST is not
agreeing about the axis. The residual is `ClosingAxis.cardinal_error_deg`
and it is 34.15 degrees on the `master` state and 11.26 on `c15_solved`.

That the label can also disagree outright is shown here too, on the
LITTLE finger of `c15_solved`: declared nearest `Z`, probed `X`. That is
the c12 wrist-roll flip `factory/motion/digit_axis.py` was written to
remove, still observable in the recorded table on both hands.

WHAT THESE TESTS ARE. The reconciliation is a proposal
(`builds/_agents/z15-driver-axis/proposed/`) because `blender_scripts/`
is owned elsewhere, so nothing here can assert against a patched driver.
What is asserted instead is the property the patch must preserve and the
defect it must remove, both on the committed rest table:

  * the declared hinge round-trips through each joint's own rest frame
    (this is what a patched driver drives, and it is where a transposed
    frame or a componentwise mirror would break);
  * the cardinal the driver executes today does NOT (the defect, with
    its size);
  * feeding the cardinal to the same guard FAILS it (negative control --
    the guard is known to be able to fail);
  * the declaration is frame-free and the cardinal is not.

NO BLENDER. Every figure comes from `tests/fixtures/motion/
lord-zyvrax-hand-rest.json`, the measured rest poses vendored with their
provenance, driven through `factory.motion.digit_axis`. The reconstructed
axes reproduce the ones the anatomy contract records under
`opposition_axis.derivation_exercised_on` to 1e-5, which is what makes
this a recovery of the rig rather than a fit to it.

LINEAGE. This fixture carries the 0.9.0 (`master`) and 1.7.0
(`c15_solved`) rest poses. It is NOT the shipped 8.4.0 lineage, and no
number here may be read as a pinch result on the candidate. The
independent Blender-side reading on the current lineage lives in
`blender_scripts/authoring/thumb/thumbaxis.py`, which measures the same
11.263948 degrees, and in `contracts/hand-reference/
zyvrax-hinge-measurements.json`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import digit_axis as da

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
           / "lord-zyvrax-hand-rest.json")
CONTRACT = REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json"

SIDES = ("Left", "Right")
#: Four digits, no Ring. Owner-permanent; see test_four_digit_invariant.py.
DIGITS = ("Thumb", "Index", "Middle", "Little")
FINGERS = ("Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")
STATES = ("master", "c15_solved")

#: The hinge error the driver's quantisation costs, per state, measured
#: here and reproduced independently by `thumbaxis.py` for c15_solved.
#: Sides are recorded separately because a pseudo-vector bug shows up as
#: an asymmetry and averaging the two would hide exactly that.
HINGE_ERROR_DEG = {
    ("master", "Left"): 34.1507,
    ("master", "Right"): 34.1494,
    ("c15_solved", "Left"): 11.2639,
    ("c15_solved", "Right"): 11.2642,
}

#: The fixture rounds its dumped components, so the rebuilt axes agree
#: with the contract's recorded ones to about this. Not a threshold on
#: anything physical -- a numerical tolerance against a rounded input.
UNIT_TOL = 2.0e-5

#: An axis resolved into a joint's rest frame and carried back out.
#: MEASURED residual: 9.507e-06 deg on `master` and up to 3.244e-05 on
#: `c15_solved`, both sides. It is NOT float64 noise -- it is the
#: fixture's rounding. The rest frames are rebuilt from dumped `x_axis`
#: and `z_axis` components, so they are orthonormal only to 8.2e-07
#: (master) and 1.2e-06 (c15_solved), and `_resolve_local` inverts a
#: frame by TRANSPOSING it, which is the exact inverse only of an exactly
#: orthonormal matrix. The bound is set an order of magnitude above the
#: worst measured residual and four orders BELOW the defect it has to
#: separate from, so it discriminates the two without pretending to a
#: precision the fixture does not carry.
EXACT_DEG = 1.0e-4


# --- reading the fixture ---------------------------------------------

def _document():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _parent_space_frame(record):
    """`Bone.x_axis`/`z_axis` are the bone's frame in its PARENT's space."""
    x = tuple(record["x_axis"])
    z = tuple(record["z_axis"])
    return (x, da.cross(z, x), z)


def _armature_frames(bones, side):
    """Armature-space rest frames for one hand.

    The Hand's own roll is SOLVED from the requirement that its frame
    carry each digit's parent-space direction onto that digit's known
    armature-space direction. Four digits, one unknown; the agreement
    is what makes this a recovery rather than a fit, and
    `test_the_reconstruction_is_over_determined` checks it.
    """
    hand_direction = tuple(bones[side + "Hand"]["direction"])
    estimates = [
        da.solve_parent_roll(
            hand_direction,
            _parent_space_frame(bones[side + digit + "Proximal"])[1],
            tuple(bones[side + digit + "Proximal"]["direction"]))
        for digit in DIGITS]
    roll = sum(estimates) / len(estimates)

    frames = {side + "Hand": da.frame_from_roll(hand_direction, roll)}
    for digit in DIGITS:
        parent = side + "Hand"
        for joint in JOINTS:
            name = side + digit + joint
            frames[name] = da.mat_mul(frames[parent],
                                      _parent_space_frame(bones[name]))
            parent = name
    return frames, max(estimates) - min(estimates)


def _state(key, side):
    bones = _document()["states"][key]["bones"]
    frames, _ = _armature_frames(bones, side)
    return {name: da.BoneRest(name,
                              tuple(bones[name]["head_local"]),
                              tuple(bones[name]["tail_local"]),
                              frame)
            for name, frame in frames.items()}


def _digit(state, side, digit):
    return da.DigitRest(digit, tuple(state[side + digit + joint]
                                     for joint in JOINTS))


def _declared_target(state, side):
    """`{side}IndexDistal.tail` -- what BOTH thumb axis blocks declare."""
    return state[side + "IndexDistal"].tail


def _declared_thumb_hinge(state, side):
    """The contract's derivation, called exactly as it is declared:
    aim the Thumb at the Index tip, `normal` OMITTED."""
    return da.elect_closing_axis(_digit(state, side, "Thumb"),
                                 _declared_target(state, side), None)


def _probed_thumb_hinge(state, side):
    """What `measure_bend_toward` elects: the best of six cardinals,
    scored on the same objective. `elect_closing_axis_by_search` is the
    committed pure port of that probe and takes the target it is given."""
    return da.elect_closing_axis_by_search(_digit(state, side, "Thumb"),
                                           _declared_target(state, side))


def _executed_world(bone, local_axis):
    """The armature-space hinge a driver writing `local_axis` on this
    bone actually turns it about."""
    return da.unit(da.mat_apply(bone.frame, tuple(local_axis)))


def _cardinal_local(elected):
    local = [0.0, 0.0, 0.0]
    local["XYZ".index(elected.cardinal)] = elected.sign
    return tuple(local)


def _guard(digit, declared_axis, local_axis_for):
    """THE GUARD ITSELF, as one function so the negative control drives
    the same code the positive case does.

    Returns the worst per-joint angle, in degrees, between the hinge the
    driver would execute and the hinge the contract declares. A patched
    driver must score 0; today's driver must not.
    """
    return max(math.degrees(da.angle_between(
        _executed_world(bone, local_axis_for(bone)), declared_axis))
        for bone in digit.bones)


# --- the reconstruction is trustworthy -------------------------------

@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_the_reconstruction_is_over_determined(state_key, side):
    """Four digits answer a one-unknown problem and must agree."""
    bones = _document()["states"][state_key]["bones"]
    _, spread = _armature_frames(bones, side)
    assert math.degrees(spread) < 0.05, (
        f"{state_key}/{side}: the four digits disagree about the Hand's "
        f"roll by {math.degrees(spread):.4f} deg, so the frames were "
        "fitted rather than recovered and nothing below is measuring "
        "this rig")


@pytest.mark.parametrize("state_key", STATES)
def test_rebuilt_axes_reproduce_the_contracts_recorded_ones(state_key):
    """The contract records what this derivation produced on both
    states. Reproducing it is what proves the host-side rebuild is the
    same measurement, not a lookalike."""
    recorded = json.loads(CONTRACT.read_text(encoding="utf-8"))
    block = ([d for d in recorded["hands"]["digits"]
              if d["name"] == "Thumb"][0]
             ["opposition_axis"]["derivation_exercised_on"][state_key])
    for side in SIDES:
        expected = tuple(block["axis_" + side])
        got = _declared_thumb_hinge(_state(state_key, side), side).axis
        for a, b in zip(got, expected):
            assert abs(a - b) < UNIT_TOL, (
                f"{state_key}/{side}: rebuilt {got} against the "
                f"contract's recorded {expected}")


# --- what the contract declares --------------------------------------

@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_the_declared_thumb_hinge_uses_the_aim_objective(state_key, side):
    """`required_basis` is `tip-to-target`. The other two values
    `ClosingAxis.basis` can take both mean the aim objective did not
    apply, and an axis produced under a different objective must not be
    driven under this declaration."""
    elected = _declared_thumb_hinge(_state(state_key, side), side)
    assert elected.basis == "tip-to-target", (
        f"{state_key}/{side}: basis {elected.basis!r}, so the thumb was "
        "not aimed and the declaration was not honoured")


@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_the_declared_hinge_is_a_pseudovector(state_key, side):
    """reflect_X(axis_Right) == -axis_Left, where reflect_X negates the
    X COMPONENT (a mirror in the YZ plane -- this rig's sagittal plane).

    Componentwise equality is FALSE, and that is the point: a vector
    typed once and mirrored componentwise drives one thumb across the
    palm and the other away from it. This repository has already shipped
    that failure once, on eyelids.
    """
    left = _declared_thumb_hinge(_state(state_key, "Left"), "Left").axis
    right = _declared_thumb_hinge(_state(state_key, "Right"), "Right").axis
    reflected = (-right[0], right[1], right[2])
    for a, b in zip(reflected, da.scale(left, -1.0)):
        assert abs(a - b) < UNIT_TOL, (
            f"{state_key}: reflect_X(Right)={reflected} is not -Left="
            f"{da.scale(left, -1.0)}; the two sides are not mirror "
            "rotations and one of them opposes backwards")
    assert max(abs(a - b) for a, b in zip(left, right)) > 0.1, (
        f"{state_key}: the two sides are componentwise EQUAL, which for "
        "a pseudo-vector means one of them was mirrored the wrong way")


# --- THE DEFECT ------------------------------------------------------

@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_the_probe_agrees_about_the_cardinal_LABEL_on_the_thumb(
        state_key, side):
    """The brief predicted a mis-election here. There is none, and
    saying so is the point: agreement about which cardinal is NEAREST is
    what makes the next test's divergence easy to miss."""
    state = _state(state_key, side)
    declared = _declared_thumb_hinge(state, side)
    probed = _probed_thumb_hinge(state, side)
    assert (probed.cardinal, probed.sign) == (declared.cardinal,
                                              declared.sign), (
        f"{state_key}/{side}: probe elected {probed.cardinal}"
        f"{probed.sign:+.0f} where the declared hinge's nearest cardinal "
        f"is {declared.cardinal}{declared.sign:+.0f}. That is a MIS-"
        "ELECTION on top of the quantisation, and it is a different and "
        "larger defect than the one this file pins")


@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_the_declared_hinge_is_not_a_local_cardinal(state_key, side):
    """THE DEFECT, WITH ITS SIZE. The driver can only ever turn a bone
    about one of six local cardinals. The declared hinge is not one of
    them on either side of either recorded state, so every pose the
    sweep has ever driven turned the thumb about a hinge this far from
    the declared one."""
    state = _state(state_key, side)
    declared = _declared_thumb_hinge(state, side)
    expected = HINGE_ERROR_DEG[(state_key, side)]
    assert declared.cardinal_error_deg == pytest.approx(expected,
                                                        abs=5.0e-4), (
        f"{state_key}/{side}: hinge error {declared.cardinal_error_deg} "
        f"deg against the recorded {expected}. If this MOVED, the rest "
        "frames changed and every driven pose in this lineage needs "
        "re-measuring; if it went to zero, say which edit aligned the "
        "cardinal and do not silently retire this test")
    assert declared.cardinal_error_deg > 1.0, (
        f"{state_key}/{side}: the declared hinge is within 1 degree of a "
        "cardinal, so the quantisation this file exists for is no longer "
        "the defect and the reconciliation needs re-deciding")


@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_todays_driver_does_not_execute_the_declared_hinge(state_key, side):
    """The guard, applied to what the driver drives TODAY. It must fail
    the guard on every joint -- that is the defect stated as the
    property the patch has to change."""
    state = _state(state_key, side)
    thumb = _digit(state, side, "Thumb")
    declared = _declared_thumb_hinge(state, side)
    cardinal = _cardinal_local(_probed_thumb_hinge(state, side))

    worst = _guard(thumb, declared.axis, lambda bone: cardinal)
    assert worst == pytest.approx(HINGE_ERROR_DEG[(state_key, side)],
                                  abs=5.0e-4), (
        f"{state_key}/{side}: today's driver turns the thumb {worst} deg "
        "off the declared hinge")
    assert worst > 1.0


# --- THE GUARD, and that it can fail ---------------------------------

@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_the_reconciled_driver_executes_the_declared_hinge(state_key, side):
    """WHAT THE PATCH MUST SATISFY.

    A driver handed `ClosingAxis.axis_local` writes, at each joint, the
    declared hinge resolved into THAT joint's own rest frame. Carried
    back out through the same frame it must reproduce the one armature-
    space hinge, on every joint of the chain and on both hands.

    This is not a tautology. It is the round trip a transposed frame
    gets wrong, and it is the round trip a componentwise mirror gets
    wrong on exactly one side.
    """
    state = _state(state_key, side)
    thumb = _digit(state, side, "Thumb")
    declared = _declared_thumb_hinge(state, side)

    worst = _guard(thumb, declared.axis,
                   lambda bone: declared.axis_local[bone.name])
    assert worst < EXACT_DEG, (
        f"{state_key}/{side}: the declared hinge does not survive its "
        f"own per-joint resolution -- worst joint {worst} deg")


@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_the_guard_rejects_the_cardinal_NEGATIVE_CONTROL(state_key, side):
    """THE GUARD DRIVEN TO FAILURE.

    A guard that has never failed has never been tested. The same
    `_guard` call that passes above is handed the cardinal the driver
    executes today, and it must reject it by more than the tolerance the
    passing case is held to -- by four orders of magnitude, in fact.
    """
    state = _state(state_key, side)
    thumb = _digit(state, side, "Thumb")
    declared = _declared_thumb_hinge(state, side)

    passing = _guard(thumb, declared.axis,
                     lambda bone: declared.axis_local[bone.name])
    failing = _guard(thumb, declared.axis,
                     lambda bone: _cardinal_local(
                         _probed_thumb_hinge(state, side)))

    assert passing < EXACT_DEG
    assert failing > 1.0, (
        "the guard accepted the cardinal driver, so it cannot detect the "
        "defect it exists for")
    assert failing > passing * 1.0e4


# --- which of the two is the accident --------------------------------

@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
def test_the_declaration_is_frame_free_and_the_cardinal_is_not(
        state_key, side):
    """WHY THE DRIVER IS THE SIDE THAT MUST CHANGE.

    `c12_arm_structure._rotate_about` writes new head and tail positions
    and leaves each bone's roll NUMBER alone, so Blender rebuilds the
    frame twisted about the bone's own length. Under that motion the
    declared hinge follows the hand RIGIDLY -- it is built from heads,
    tails and the target point -- while the cardinal error changes,
    because the cardinals moved and the anatomy did not.

    A quantity that moves when nothing anatomical moved is an accident
    of the rest frame, and an accident must not outrank a declaration.
    """
    document = _document()
    before = document["states"]["master"]["bones"][side + "Hand"]["direction"]
    after = document["states"]["c15_solved"]["bones"][side + "Hand"]["direction"]
    wrist = da.rotation_between(tuple(before), tuple(after))

    state = _state(state_key, side)
    base = _declared_thumb_hinge(state, side)

    moved = da.rotate_rest(list(state.values()), state[side + "Hand"].head,
                           wrist, carry_roll=True)
    twisted = da.DigitRest("Thumb", tuple(moved[side + "Thumb" + j]
                                          for j in JOINTS))
    after_axis = da.elect_closing_axis(twisted,
                                       moved[side + "IndexDistal"].tail, None)

    rigid_image = da.mat_apply(wrist, base.axis)
    drift = math.degrees(da.angle_between(after_axis.axis, rigid_image))
    assert drift < 1.0e-4, (
        f"{state_key}/{side}: the declared hinge drifted {drift} deg from "
        "its own rigid image under a rotation that moved no anatomy, so "
        "it is not frame-free after all")

    assert abs(after_axis.cardinal_error_deg
               - base.cardinal_error_deg) > 1.0, (
        f"{state_key}/{side}: the cardinal error did not move under a "
        "roll-carrying rotation, so this control did not exercise the "
        "frame dependence it claims to")


def test_the_probe_mis_elects_outright_on_little_and_the_declaration_does_not():
    """WHAT THE PROBE WAS COMPENSATING FOR IS STILL LIVE.

    The brief forbids deleting the probe without establishing why it
    exists. It exists so the closing direction is READ OFF THE RIG
    rather than hard-coded, and that objective is still right -- it is
    what `elect_closing_axis` does, better.

    What must go is the candidate set. On `c15_solved` the six-cardinal
    search elects `X` on the Little finger of BOTH hands where the
    declared hinge's nearest cardinal is `Z`: the c12 wrist-roll flip,
    still in the recorded table. That is the probe's own documented
    failure mode, so a patch that keeps the search as an OVERRIDE keeps
    the defect.
    """
    flipped = []
    for side in SIDES:
        state = _state("c15_solved", side)
        hand = state[side + "Hand"]
        normal = da.palm_normal(state[side + "IndexProximal"].head,
                                state[side + "LittleProximal"].head,
                                hand.head, hand.tail)
        little = _digit(state, side, "Little")
        declared = da.elect_closing_axis(little, hand.head, normal)
        probed = da.elect_closing_axis_by_search(little, hand.head)
        if probed.cardinal != declared.cardinal:
            flipped.append((side, declared.cardinal, probed.cardinal))

    assert len(flipped) == 2, (
        "the Little-finger mis-election is the probe's documented "
        f"failure mode and it should be visible on both hands; saw "
        f"{flipped}")
    for side, declared_cardinal, probed_cardinal in flipped:
        assert (declared_cardinal, probed_cardinal) == ("Z", "X"), (
            f"{side}: expected the recorded Z->X flip, saw "
            f"{declared_cardinal}->{probed_cardinal}")


#: The same quantisation on the three fingers, which reach the driver
#: through `measure_bend` and the palm objective rather than through
#: `measure_bend_toward`. Recorded so the blast radius of a fix is a
#: measurement rather than an estimate.
FINGER_ERROR_DEG = {
    ("master", "Left", "Index"): 1.3796,
    ("master", "Left", "Middle"): 0.7894,
    ("master", "Left", "Little"): 2.0994,
    ("master", "Right", "Index"): 1.3796,
    ("master", "Right", "Middle"): 0.7893,
    ("master", "Right", "Little"): 2.0994,
    ("c15_solved", "Left", "Index"): 9.0387,
    ("c15_solved", "Left", "Middle"): 4.0972,
    ("c15_solved", "Left", "Little"): 3.5978,
    ("c15_solved", "Right", "Index"): 9.0400,
    ("c15_solved", "Right", "Middle"): 4.0971,
    ("c15_solved", "Right", "Little"): 3.5978,
}


def test_all_four_digits_declare_a_hinge_not_just_the_thumb():
    """THE BLAST RADIUS. The lane brief is about the thumb, and the
    thumb is not the only declaration the driver ignores.

    Every digit carries `curl_axis` with a target and an objective:
    the Thumb aims at `{side}IndexDistal.tail`, the three fingers flex
    toward `{side}Hand.head`. Four declarations, one cardinal driver.
    """
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    declared = {}
    for entry in contract["hands"]["digits"]:
        block = entry.get("curl_axis") or {}
        target = (block.get("target") or {}).get("point")
        declared[entry["name"]] = (block.get("objective"), target)

    assert set(declared) == set(DIGITS)
    assert declared["Thumb"] == ("tip-to-target", "{side}IndexDistal.tail")
    for finger in FINGERS:
        assert declared[finger] == ("palm-plane-flexion", "{side}Hand.head"), (
            f"{finger} no longer declares the palm objective; the finger "
            "half of this reconciliation was decided against a different "
            "contract and needs re-measuring")


@pytest.mark.parametrize("state_key", STATES)
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("finger", FINGERS)
def test_the_fingers_are_quantised_too(state_key, side, finger):
    """Smaller than the thumb's, and not zero. Recorded so a fix to the
    finger path can be told from a drift in the rig."""
    state = _state(state_key, side)
    hand = state[side + "Hand"]
    normal = da.palm_normal(state[side + "IndexProximal"].head,
                            state[side + "LittleProximal"].head,
                            hand.head, hand.tail)
    elected = da.elect_closing_axis(_digit(state, side, finger),
                                    hand.head, normal)
    assert elected.basis == "palm-plane-flexion"
    assert elected.cardinal_error_deg == pytest.approx(
        FINGER_ERROR_DEG[(state_key, side, finger)], abs=5.0e-4)


def test_the_fixture_is_not_the_shipped_lineage():
    """A LOAD-BEARING CAVEAT, ASSERTED.

    Every number in this file is measured on the 0.9.0 and 1.7.0 rest
    poses. The shipped candidate is 8.4.0-pc-thumb-flesh. Nothing here
    may be read as a pinch result, and this test fails the day someone
    repoints the fixture without revisiting that claim.
    """
    states = _document()["states"]
    assert set(states) == set(STATES)
    assert "0.9.0-pc-corrected" in states["master"]["blend"]
    assert "1.7.0-pc-wave3" in states["c15_solved"]["blend"]
