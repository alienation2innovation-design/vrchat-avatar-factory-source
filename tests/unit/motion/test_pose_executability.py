"""The ten review poses, and whether each one moves the armature.

WHAT THIS FILE IS FOR. `poseproof` asks whether a rendered frame was
posed; `deformharness` asks whether the skin followed. Neither measures
the step underneath both: that the resolved pose drives the bones at
all. A pose that silently applies nothing renders as a rest frame, and
every downstream comparison then reports "no deformation" for a subject
that was never posed -- which is indistinguishable, in every artefact
this pipeline produces, from a rig that deforms badly.

HOW IT IS WRITTEN SO IT CAN ONLY PASS FOR THE RIGHT REASON.

  * The rest rig is the MEASURED one, `tests/fixtures/motion/
    lord-zyvrax-hand-rest.json`, vendored verbatim with its provenance
    because `builds/` is gitignored and invisible from a worktree. No
    synthetic skeleton stands in for it in the positive tests.
  * The armature-space rest frames for the whole arm chain are
    RECOVERED from the dump and then CHECKED against a quantity the
    dump carries independently -- each bone's `direction`. The
    recovery is over-determined (four digits answer a one-unknown roll
    problem, and the arm chain is then solved upward through frames
    the digits already pinned), so `test_armature_frames_are_recovered
    _not_fitted` is what makes this a reading of the rig rather than a
    fit to it.
  * The two verdicts that matter -- REST_EQUIVALENT and SILENT_NO_OP
    -- are driven through the SAME code path on the SAME rig, and the
    test asserts both that they differ and that the frames they
    describe are identical. A test that only checked the happy one
    could not see the confusion.
  * Negative controls: a pose that resolves to nothing and is not
    declared rest-equivalent; a pose naming a bone the rig does not
    have; a rig whose driven bone has no descendants.

NOTHING HERE TUNES A THRESHOLD. `MOVED_MM` and `ROTATED_DEG` are
`poseproof`'s own and are imported. The frame-recovery tolerance is
numerical (the dump rounds to 1e-6, and the recovery agrees with it to
under 3e-4 degrees) and gates nothing.

THIS FILE MAKES NO CLAIM ABOUT SKIN AND NONE ABOUT BLENDER. It asserts
that the module says so, which is the only enforceable form of that.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import contracts as ct
from factory.motion import digit_axis as da
from factory.motion import poseexec as px
from factory.motion import poseproof as pp

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
           / "lord-zyvrax-hand-rest.json")

AVATAR = "lord-zyvrax"
SIDES = ("Left", "Right")

#: Four digits, no Ring. Owner-permanent; see test_four_digit_invariant.
DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: The arm chain the fixture carries, distal first. The dump stops at
#: the shoulder; there is no spine in it, and inventing one would be a
#: hierarchy nobody measured.
ARM_CHAIN_DISTAL_FIRST = ("Hand", "LowerArm", "UpperArm", "Shoulder")

#: MEASURED: the recovered frames agree with the dump's independently
#: recorded `direction` to within 0.004880 degrees, worst case
#: `master/Left/LeftIndexDistal`, over both sides of both states. The
#: hand's roll, solved four times over, agrees to 1.6e-4 degrees. The
#: bound below is set above the measured worst and rounded once; it is
#: a numerical agreement check on a fixture that rounds positions and
#: axes to 1e-6, it gates NOTHING, and no verdict in `poseexec` reads
#: it. The error grows down a digit because three parent-space frames
#: compose before the tip.
FRAME_RECOVERY_TOL_DEG = 0.01

#: MEASURED: the composed frames are off SO(3) by 1.65e-6 for the same
#: rounding reason, so a 45 degree twist reads 44.999992 rather than
#: exactly 45. This is the agreement bound for an angle that should be
#: exact; it gates nothing either.
FRAME_ANGLE_TOL_DEG = 1.0e-4


# --- building the rig from the measured fixture ----------------------

def _document():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _parent_space_frame(record):
    """`Bone.x_axis`/`z_axis` are the bone's frame in its PARENT's space.

    Same reading `test_digit_axis.py` uses, and the fixture's own
    `reading` field states it. `y = z x x` completes the right-handed
    triple.
    """
    x = tuple(record["x_axis"])
    z = tuple(record["z_axis"])
    return (x, da.cross(z, x), z)


def _armature_frames(bones, side):
    """Armature-space rest frames for one arm and one hand.

    TWO SOLVES, IN THIS ORDER, AND NEITHER IS A FIT.

    The hand's own roll is solved from the requirement that its frame
    carry each digit's parent-space direction onto that digit's known
    armature-space direction -- four digits, one unknown, so the answer
    is over-determined and the spread is returned for checking. This
    half is `test_digit_axis.py`'s, reproduced because that module's
    copy is private to its own file.

    The arm chain is then solved UPWARD from the hand: a child's
    armature frame is its parent's frame composed with its own
    parent-space frame, so the parent's frame is the child's composed
    with the inverse. The frames are orthonormal, so the inverse is the
    transpose. Every recovered frame is then checked against a quantity
    the dump records separately -- the bone's armature-space direction
    -- which is what turns this from arithmetic into a reading.
    """
    hand = bones[side + "Hand"]
    hand_direction = tuple(hand["direction"])
    estimates = [
        da.solve_parent_roll(
            hand_direction,
            _parent_space_frame(bones[side + digit + "Proximal"])[1],
            tuple(bones[side + digit + "Proximal"]["direction"]))
        for digit in DIGITS]
    roll = sum(estimates) / len(estimates)
    spread = max(estimates) - min(estimates)

    frames = {side + "Hand": da.frame_from_roll(hand_direction, roll)}
    for digit in DIGITS:
        parent = side + "Hand"
        for joint in JOINTS:
            name = side + digit + joint
            frames[name] = da.mat_mul(
                frames[parent], _parent_space_frame(bones[name]))
            parent = name

    chain = [side + part for part in ARM_CHAIN_DISTAL_FIRST]
    for child, parent in zip(chain, chain[1:]):
        frames[parent] = da.mat_mul(
            frames[child],
            da.mat_transpose(_parent_space_frame(bones[child])))
    return frames, spread


def _rig(state="master", side="Left"):
    bones = _document()["states"][state]["bones"]
    frames, _ = _armature_frames(bones, side)
    table = {}
    for name, frame in frames.items():
        record = bones[name]
        parent = record.get("parent")
        table[name] = {
            "head": record["head_local"],
            "tail": record["tail_local"],
            "frame": frame,
            "parent": parent,
        }
    return px.rig_from_bone_table(table)


def _contract():
    return ct.load_anatomy(REPO_ROOT, AVATAR)


def _digit_rest(rig, side, digit):
    return da.DigitRest(
        digit, tuple(rig.bones[side + digit + joint] for joint in JOINTS))


def _axes(rig, contract, side):
    """The elected axes a caller must supply, elected under the
    objective the CONTRACT declares for each digit.

    ONE SHAPE, ONE MAPPING, BOTH BRANCHES. `poseproof.resolve_axis`
    takes every elected axis as `{"axis": ..., "basis": ...}` -- the
    pair `digit_axis.elect_closing_axis` already returns -- so the same
    `digit_axes` serves `fist`, which expands `digit:*` over all four
    digits including the Thumb, and `opposition`, which drives the
    Thumb alone. Before lane z14 the two branches wanted different
    shapes and no single mapping could serve both: the dict form raised
    an uncaught `ValueError` inside CURL and the bare form left the
    OPPOSE basis assertion silently unfired.

    NOTHING HERE CHOOSES AN OBJECTIVE ANY MORE. Which of the elector's
    two objectives a digit closes under is read from
    `hands.digits[].curl_axis`, and the resolver asserts that the basis
    the elector comes back with is the declared one. This helper used
    to pick the fingers' palm-plane objective for the THUMB and record
    that as an assumption; on this rig that hinge is 56.391 degrees
    from the declared one and puts the `fist` thumb tip 86.971 mm
    elsewhere.

    The Thumb's CURL entry and its OPPOSE entry are IDENTICAL, and
    that is the declaration, not a shortcut: `curl_axis` and
    `opposition_axis` name the same target, pivot, reach and
    derivation, so they cannot help but derive the same hinge.
    """
    hand = rig.bones[side + "Hand"]
    normal = da.palm_normal(
        rig.bones[side + "IndexProximal"].head,
        rig.bones[side + "LittleProximal"].head,
        hand.head, hand.tail)

    def _point(template):
        bone, end = template.format(side=side).split(".")
        return getattr(rig.bones[bone], end)

    curl = {}
    elected = {}
    for digit in DIGITS:
        block = contract.digit_spec(digit)["curl_axis"]
        wants_normal = block["objective"] == "palm-plane-flexion"
        axis = da.elect_closing_axis(
            _digit_rest(rig, side, digit),
            _point(block["target"]["point"]),
            normal=normal if wants_normal else None)
        elected[digit] = axis
        curl["digit:" + digit] = {"axis": axis.axis, "basis": axis.basis}

    declared = contract.digit_spec("Thumb")["opposition_axis"]
    aimed = da.elect_closing_axis(
        _digit_rest(rig, side, "Thumb"),
        _point(declared["target"]["point"]), normal=None)
    oppose_curl = dict(curl)
    oppose_curl["digit:Thumb"] = {"axis": aimed.axis, "basis": aimed.basis}
    return {
        "curl": curl,
        "oppose": oppose_curl,
        "curl_axes": {"digit:" + d: contract.digit_spec(d)["curl_axis"]
                      for d in DIGITS},
        "opposition_axes": {"digit:Thumb": declared},
        "aimed": aimed,
        "elected": elected,
        "normal": normal,
    }


def _kwargs(rig, contract, side, pose_id):
    """Everything `execute_pose` needs for one pose on one side."""
    axes = _axes(rig, contract, side)
    spec = pp.resolve_pose(pose_id)
    wants_oppose = any(c.axis == "OPPOSE" for c in spec.channels)
    closed = (["Thumb", "Middle", "Little"] if pose_id == "point"
              else list(DIGITS))
    return {
        "digits": list(DIGITS),
        "closed": closed,
        "digit_axes": axes["oppose"] if wants_oppose else axes["curl"],
        "opposition_axes": axes["opposition_axes"],
    }


def _execute(pose_id, side="Left", state="master"):
    rig = _rig(state, side)
    contract = _contract()
    return px.execute_pose(pose_id, side, contract, rig,
                           **_kwargs(rig, contract, side, pose_id))


@pytest.fixture(scope="module")
def rig():
    return _rig()


@pytest.fixture(scope="module")
def contract():
    return _contract()


# =====================================================================
# 0. The rig this file measures on is READ, not fitted
# =====================================================================

def test_armature_frames_are_recovered_not_fitted():
    """Four digits answer a one-unknown roll problem; they must agree.

    And every recovered frame's second column -- the head-to-tail
    direction, Blender's convention -- must equal the bone's
    armature-space `direction`, which the dump records independently.
    If the recovery were a fit, this is the check it would fail.
    """
    document = _document()
    for state in document["states"]:
        bones = document["states"][state]["bones"]
        for side in SIDES:
            frames, spread = _armature_frames(bones, side)
            assert math.degrees(spread) < FRAME_RECOVERY_TOL_DEG, (
                f"{state}/{side}: four digits disagree about the "
                f"hand's roll by {math.degrees(spread)} degrees")
            for name, frame in frames.items():
                want = da.unit(da.sub(bones[name]["tail_local"],
                                      bones[name]["head_local"]))
                error = math.degrees(da.angle_between(want, frame[1]))
                assert error < FRAME_RECOVERY_TOL_DEG, (
                    f"{state}/{side}/{name}: recovered frame's Y column "
                    f"is {error} degrees off the dumped direction")


def test_the_rig_carries_the_whole_arm_chain_and_four_digits(rig):
    for part in ARM_CHAIN_DISTAL_FIRST:
        assert "Left" + part in rig
    for digit in DIGITS:
        for joint in JOINTS:
            assert "Left" + digit + joint in rig
    assert "LeftRingProximal" not in rig, (
        "four digits, no Ring, owner-permanent")


def test_descendants_follow_the_parent_graph(rig):
    """A pose rotates a bone AND its subtree. Getting this wrong in the
    cheap direction makes every witness read NOT MOVED and turns a
    working pose into a reported no-op."""
    hand = rig.descendants("LeftHand")
    assert len(hand) == len(DIGITS) * len(JOINTS)
    assert "LeftIndexDistal" in hand
    assert "LeftLowerArm" not in hand, "a parent is not a descendant"
    assert "LeftHand" in rig.descendants("LeftUpperArm")
    assert rig.descendants("LeftIndexDistal") == ()


# =====================================================================
# 1. The ten, and what the pose table says about them
# =====================================================================

def test_the_ten_are_the_deform_harness_ten_not_a_third_copy():
    from factory.motion import deformharness

    assert px.THE_TEN == tuple(deformharness.BODY_POSES) + tuple(
        deformharness.HAND_POSES)
    assert len(px.THE_TEN) == 10
    for pose_id in px.THE_TEN:
        pp.resolve_pose(pose_id)


def test_exactly_three_are_declared_rest_equivalent():
    """tpose, abduction_90 and open_hand ARE the rest frame on a rig
    that rests in a T-pose. Derived from the specs' own flag, so a spec
    that stops declaring it leaves this set by itself."""
    assert set(px.REST_EQUIVALENT_POSES) == {
        "tpose", "abduction_90", "open_hand"}


def test_the_rig_really_does_rest_in_a_t_pose(contract):
    """The premise the whole rest-equivalence verdict rests on. If this
    ever changes, three poses stop being rest-equivalent and the
    verdicts must change with it."""
    assert contract.data["rest_pose"]["space"] == "t_pose"


# =====================================================================
# 2. THE TWO VERDICTS THAT MUST NEVER SHARE A VALUE
# =====================================================================

def test_rest_equivalent_and_silent_no_op_are_different_verdicts():
    assert px.REST_EQUIVALENT != px.SILENT_NO_OP
    assert px.REST_EQUIVALENT in px.RENDERABLE
    assert px.SILENT_NO_OP not in px.RENDERABLE
    assert px.REST_EQUIVALENT not in px.PROVES_ARMATURE_MOVES
    assert px.SILENT_NO_OP not in px.PROVES_ARMATURE_MOVES
    assert len(set(px.VERDICTS)) == len(px.VERDICTS)


def test_a_declared_rest_pose_reports_rest_equivalent_not_a_pass():
    """`tpose` moves nothing and that is CORRECT. It must not be
    reported as proof that posing works, and it must not be reported as
    a failure."""
    record = _execute("tpose")
    assert record["verdict"] == px.REST_EQUIVALENT
    assert record["renderable"] is True
    assert record["proves_armature_moves"] is False
    assert record["change"]["any_changed"] is False
    assert record["change"]["max_mm"] == 0.0


def test_an_undeclared_pose_that_moves_nothing_is_a_silent_no_op(
        rig, contract):
    """THE NEGATIVE CONTROL, AND THE WHOLE POINT OF THE MODULE.

    An empty channel list on a spec that does NOT declare itself
    rest-equivalent renders the identical frame to `tpose` -- same
    bones, same zero displacement, same pixels -- and gets the
    OPPOSITE verdict. Built by taking the real `tpose` spec and
    clearing the one flag, so the two runs differ in nothing else.
    """
    honest = pp.resolve_pose("tpose")
    liar = pp.PoseSpec(
        id="tpose", label=honest.label, kind=honest.kind,
        subject=honest.subject, channels=(), witness=(),
        rest_equivalent=False,
        why="a caption with no channels behind it")
    lying = px.execute_pose("tpose", "Left", contract, rig, spec=liar,
                            digits=list(DIGITS), closed=list(DIGITS))
    truthful = _execute("tpose")

    assert lying["verdict"] == px.SILENT_NO_OP
    assert truthful["verdict"] == px.REST_EQUIVALENT
    assert lying["verdict"] != truthful["verdict"]

    # The frames they describe are IDENTICAL. That is why the verdicts
    # have to differ: nothing downstream of the picture can tell them
    # apart.
    assert lying["change"]["any_changed"] is False
    assert truthful["change"]["any_changed"] is False
    assert lying["change"]["max_mm"] == truthful["change"]["max_mm"] == 0.0
    assert lying["renderable"] is False
    assert truthful["renderable"] is True


def test_a_rest_equivalent_pose_that_moved_is_its_own_verdict(
        rig, contract):
    """The opposite defect: declared rest and yet something posed the
    rig. Also renders plausibly, so it also needs its own value."""
    moving = pp.PoseSpec(
        id="tpose", label="T-pose", kind="arm", subject="body",
        channels=(pp.Channel("lower", "FLEXION", 90.0),),
        witness=(), rest_equivalent=True,
        why="declared rest, drives an elbow")
    record = px.execute_pose("tpose", "Left", contract, rig, spec=moving,
                             digits=list(DIGITS), closed=list(DIGITS))
    assert record["verdict"] == px.DECLARED_REST_BUT_MOVED
    assert record["renderable"] is False
    assert record["proves_armature_moves"] is False


# =====================================================================
# 3. Question 1: does applying it change any bone matrix?
# =====================================================================

@pytest.mark.parametrize("pose_id", ["elbow_90", "forward_raise"])
def test_the_body_poses_that_can_move_do_move(pose_id):
    record = _execute(pose_id)
    assert record["verdict"] == px.EXECUTABLE, record.get("why")
    assert record["change"]["changed_count"] > 0
    assert record["proves_armature_moves"] is True
    # Named bones, not a count: the witness is the wrist and hand.
    changed = {entry["bone"] for entry in record["change"]["changed"]}
    assert "LeftHand" in changed
    for entry in record["witness_change"]:
        assert entry["moved"], f"{entry['bone']} did not move"


@pytest.mark.parametrize("pose_id", ["fist", "point"])
def test_the_hand_poses_that_can_move_do_move(pose_id):
    record = _execute(pose_id)
    assert record["verdict"] == px.EXECUTABLE, record.get("why")
    changed = {entry["bone"] for entry in record["change"]["changed"]}
    assert "LeftIndexDistal" in changed or "LeftMiddleDistal" in changed
    for entry in record["witness_change"]:
        assert entry["moved"], f"{entry['bone']} did not move"


def test_point_leaves_the_index_alone_and_fist_does_not():
    """`point` closes Thumb, Middle and Little. A point in which the
    index also curled is a fist with the wrong caption, and only the
    negative check can see it -- so the held bone is measured, not
    assumed."""
    point = _execute("point")
    held = {entry["bone"]: entry for entry in point["held_change"]}
    assert held, "point declares an unmoved witness and it must be measured"
    for bone, entry in held.items():
        assert not entry["moved"], (
            f"{bone} moved during a point; that is a fist")

    fist = _execute("fist")
    index_tip = px.digit_tip_bone(_contract(), "Left", "Index")
    fist_change = {e["bone"]: e for e in fist["change"]["changed"]}
    assert index_tip in fist_change, (
        "a fist must close the index; if it does not, `point` and "
        "`fist` are the same frame")


@pytest.mark.parametrize(
    "pose_id,expected",
    [("forward_raise", 15), ("elbow_90", 14), ("fist", 12),
     ("point", 9), ("pinch", 6), ("opposition", 3)])
def test_exactly_the_driven_subtrees_move_and_nothing_else(
        pose_id, expected, rig, contract):
    """WHICH bones moved, not how many -- checked as a SET.

    A count alone is satisfied by the wrong bones moving. The set that
    must change is exactly the union of the driven bones' subtrees:
    a rotation carries a bone and everything parented under it, and
    carries nothing else. This is what catches a pose that reached the
    right number of millimetres through the wrong joint, and it is the
    same class of error as four sweeps named `elbow` bending something
    that is not the elbow.

    The counts in the parameters are the arithmetic, written out so a
    reader can check them: the fixture holds 16 bones per side --
    Shoulder, UpperArm, LowerArm, Hand and four digits of three joints
    -- so `forward_raise` drives the upper arm and moves all but the
    shoulder, `fist` moves the twelve digit bones and not the hand,
    `point` three digits, `pinch` two, `opposition` one.
    """
    record = _execute(pose_id)
    changed = {entry["bone"] for entry in record["change"]["changed"]}
    driven = {entry["bone"] for entry in record["requires"]["driven"]
              if entry.get("bone")}
    want = set()
    for bone in driven:
        want.update(rig.subtree(bone))
    assert changed == want, (
        f"{pose_id}: moved {sorted(changed - want)} it should not have, "
        f"and failed to move {sorted(want - changed)}")
    assert len(changed) == expected
    assert len(rig.bones) == 16


def test_the_change_measurement_sees_a_twist_that_moves_no_position(
        rig, contract):
    """`poseproof` samples bone HEADS, so a rotation about a bone's own
    length reads NOT_APPLIED there. This module measures the FRAME too,
    which is the half that can see it.

    Driven on the distal-most bone of a digit, which has no
    descendants, so head and tail are the only positions in play and
    both sit on the axis.
    """
    bone = "LeftIndexDistal"
    assert rig.descendants(bone) == ()
    axis = rig.bones[bone].direction
    posed = px.apply_motions(
        rig, [px.Motion(bone=bone, axis=axis, degrees=45.0, pivot=bone,
                        why="a pure twist about the bone's own length")])
    entry = px.bone_change(rig, posed, bone)
    assert entry["head_mm"] < 1e-9
    assert entry["tail_mm"] < 1e-9
    assert entry["moved"] is False
    assert entry["turned"] is True
    assert entry["changed"] is True, (
        "a twist changes the bone matrix and a position-only check "
        "cannot see it")
    assert entry["frame_deg"] == pytest.approx(
        45.0, abs=FRAME_ANGLE_TOL_DEG)


def test_a_bone_that_did_not_move_reads_exactly_zero_degrees(rig):
    """THE INSTRUMENT DEFECT THIS LANE FOUND IN ITSELF, PINNED.

    `acos((trace - 1) / 2)` is the textbook frame angle and it is
    catastrophically ill-conditioned at zero. The rest frames recovered
    from this fixture are off SO(3) by 1.65e-6 because the dump rounds
    to 1e-6, and the trace form turns that into 0.104 degrees of
    rotation on a bone nobody touched -- a fifth of `poseproof`'s own
    0.5 degree threshold, manufactured out of rounding, and enough to
    make every pose here report NOT_REPRODUCIBLE.

    The atan2 form reads exactly 0.0. This test fails if anybody puts
    the textbook version back.
    """
    def trace_form(before, after):
        rotation = da.mat_mul(after, da.mat_transpose(before))
        trace = rotation[0][0] + rotation[1][1] + rotation[2][2]
        return math.degrees(
            math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))

    worst_trace = 0.0
    for name, bone in rig.bones.items():
        entry = px.bone_change(rig, rig, name)
        assert entry["frame_deg"] == 0.0, (
            f"{name} reads {entry['frame_deg']} degrees against itself")
        worst_trace = max(worst_trace,
                          trace_form(bone.frame, bone.frame))
    assert worst_trace > 0.1, (
        "the fixture is no longer rounding-limited, so this control "
        "no longer demonstrates anything; re-measure before deleting")
    assert worst_trace < px.TURNED_DEG, (
        "the phantom rotation now exceeds the TURNED threshold, which "
        "would make a stationary bone read as turned")


# =====================================================================
# 4. Question 3: which bones does it REQUIRE to exist?
# =====================================================================

def test_every_required_bone_is_named_and_cited(contract, rig):
    for pose_id in px.THE_TEN:
        spec = pp.resolve_pose(pose_id)
        closed = (["Thumb", "Middle", "Little"] if pose_id == "point"
                  else list(DIGITS))
        needs = px.required_bones(spec, contract, "Left",
                                  digits=list(DIGITS), closed=closed)
        for entry in needs["driven"] + needs["witness"] + needs["held"]:
            assert entry.get("bone"), f"{pose_id}: {entry}"
            assert entry.get("cite"), (
                f"{pose_id}: {entry['bone']} is named with no contract "
                f"key behind it")


def test_the_elbow_channel_drives_the_actual_elbow(contract, rig):
    """arm_sweep once had four sweeps named `elbow` bending something
    that is not the elbow. The bone is named, and the claim that it is
    the elbow is MEASURED: its head is coincident with the upper arm's
    tail."""
    for side in SIDES:
        check = px.elbow_joint_check(contract, side, _rig("master", side))
        assert check["comparable"] is True
        assert check["driven_by_flexion"] == side + "LowerArm"
        assert check["ok"], (
            f"{side}: {check['lower']}'s head is "
            f"{check['joint_gap_mm']} mm from {check['upper']}'s tail; "
            f"that joint is not the elbow")
        assert check["declared_local_axis"] == "Z"


def test_the_elbow_does_not_move_when_the_elbow_bends():
    """The measured half of the same claim, and the reason
    `poseproof` gives the elbow bend the WRIST as its witness: the
    driven bone's own head is useless there."""
    record = _execute("elbow_90")
    driven = {entry["bone"]: entry for entry in record["driven_change"]}
    elbow = driven["LeftLowerArm"]
    assert elbow["head_mm"] < 1e-9, (
        "the elbow moved while the elbow bent; the rotation is not "
        "about the joint")
    assert elbow["tail_mm"] > px.MOVED_MM
    assert elbow["turned"] is True


def test_the_two_sides_declare_opposite_flexion_signs(contract):
    """A correctly mirrored rig reflects a rotation to a rotation about
    the reflected axis by the OPPOSITE angle, so two sides agreeing is
    the finding. Delegated to poseproof, which owns the rule."""
    answer = pp.sides_disagree_on_sign(contract.arm_chain("Left"),
                                       contract.arm_chain("Right"))
    assert answer["comparable"] is True
    assert answer["ok"], answer


def test_a_missing_bone_is_a_refusal_and_never_a_pass(contract, rig):
    """An absent bone must refuse BEFORE anything is applied. A pose
    that quietly skipped a rotation for a bone the rig does not have
    renders the rest frame under a caption."""
    table = {}
    for name, bone in rig.bones.items():
        if name.startswith("LeftIndex"):
            continue
        table[name] = {"head": bone.head, "tail": bone.tail,
                       "frame": bone.frame, "parent": rig.parents[name]}
    maimed = px.rig_from_bone_table(table)
    record = px.execute_pose("fist", "Left", contract, maimed,
                             digits=list(DIGITS), closed=list(DIGITS),
                             digit_axes=_axes(rig, contract, "Left")["curl"])
    assert record["verdict"] == px.REFUSED_MISSING_BONE
    assert record["renderable"] is False
    assert record["proves_armature_moves"] is False
    assert "LeftIndexProximal" in record["bones_present"]["missing"]


# =====================================================================
# 5. Question 4: is the applied pose reproducible?
# =====================================================================

@pytest.mark.parametrize("pose_id", ["elbow_90", "forward_raise",
                                     "fist", "point"])
def test_applying_a_pose_twice_gives_identical_matrices(pose_id):
    record = _execute(pose_id)
    repeat = record["repeat"]
    assert repeat["reproducible"] is True, repeat["disagreed"]
    assert repeat["max_drift_mm"] == 0.0
    assert repeat["max_drift_deg"] == 0.0


def test_applying_a_pose_does_not_mutate_the_rest_rig(rig, contract):
    """A probe that leaves the avatar posed ships its own measurement
    into the build. Here the rest rig is a value and must come back
    untouched, which is what makes the repeat test meaningful."""
    before = {name: (bone.head, bone.tail, bone.frame)
              for name, bone in rig.bones.items()}
    px.execute_pose("elbow_90", "Left", contract, rig,
                    digits=list(DIGITS), closed=list(DIGITS))
    after = {name: (bone.head, bone.tail, bone.frame)
             for name, bone in rig.bones.items()}
    assert before == after


# =====================================================================
# 6. Question 2 for the three that refuse
# =====================================================================

def test_arms_down_refuses_on_an_undeclared_abduction_axis(contract):
    """The pose this rig cannot strike. Rest is a T-pose, so 'arms
    down' is a real rotation about an abduction axis, and no contract
    declares one. Rendering it anyway produces the T-pose frame under
    the caption 'arms down'."""
    record = _execute("arms_down")
    assert record["verdict"] == px.REFUSED_UNRESOLVED_AXIS
    assert record["renderable"] is False
    unresolved = record["resolution"]["unresolved"]
    assert [entry["axis"] for entry in unresolved] == ["ABDUCTION"]
    assert unresolved[0]["cite"] == "arm_chains[].abduction_axis"
    for chain in contract.data["arm_chains"]:
        assert "abduction_axis" not in chain, (
            "the contract now declares an abduction axis; arms_down "
            "must be re-measured and this test updated")


@pytest.mark.parametrize("pose_id", ["pinch", "opposition"])
def test_the_opposition_poses_are_no_longer_blocked(pose_id):
    """RE-CHECKED, AS THE BRIEF ASKS. `pinch` and `opposition` were
    BLOCKED_CONTRACT on a missing opposition axis. That axis is now
    DECLARED -- target `{side}IndexDistal.tail` plus a derivation --
    the schema accepts it, and `poseproof.resolve_axis` reads it. Both
    poses resolve and both move the armature.

    THIS IS NOT PROGRESS ON THE THUMB. The contract's own
    `what_this_does_not_establish` says so in as many words: the
    derivation is well conditioned on a hand whose
    `thumb_opposition_deg` is 0.00008. A renderable pose is not a
    working thumb.
    """
    record = _execute(pose_id)
    assert record["verdict"] == px.EXECUTABLE, record.get("why")
    assert record["resolution"]["unresolved"] == []
    assert record["change"]["changed_count"] > 0
    thumb_tip = px.digit_tip_bone(_contract(), "Left", "Thumb")
    changed = {entry["bone"] for entry in record["change"]["changed"]}
    assert thumb_tip in changed


def test_executability_says_nothing_about_whether_the_pinch_closes(rig):
    """MEASURED AND DELIBERATELY NOT GATED.

    `pinch` is EXECUTABLE -- the bones move, on both sides, and the
    frame it renders is not the rest frame. On the shipped master it
    also drives the thumb and index tips 12.56 mm FURTHER APART
    (32.684 mm at rest, 45.247 mm posed), and the contract's
    `opposition_axis.target.pose` says the opposite: that `pinch`
    "additionally curls the Index toward the thumb, so the two tips
    converge". Measured on this rest state, they diverge, and the
    result is identical whether the Index is oriented toward the palm
    head or toward the thumb tip.

    THAT NUMBER IS NOT THIS LANE'S TO GATE. It is `thumb_pinch_gap_mm`,
    it belongs to the thumb solver under ruling 5, and the geometry it
    is measured on is the shipped master rather than the candidate
    being authored. So it is reported, not asserted: this test locks
    only the thing this lane owns -- that an executability verdict is
    blind to it, and that no caller can read `EXECUTABLE_MOVES_ARMATURE`
    as evidence that a pinch closes.
    """
    record = _execute("pinch")
    assert record["verdict"] == px.EXECUTABLE
    assert record["proves_about_skin"] is False
    text = json.dumps(record, default=str)
    for forbidden in ("pinch_gap", "gap_mm", "opposition_deg",
                      "thumb_pinch"):
        assert forbidden not in text, (
            f"this module reports {forbidden!r}; an executability "
            f"record must not carry a number a gate could read as a "
            f"verdict about the hand")


def test_the_opposition_axis_is_declared_and_derived_not_typed(contract):
    """No components and no sign in the contract: a rotation axis is a
    PSEUDO-VECTOR and a vector typed once and mirrored componentwise
    drives one thumb across the palm and the other away from it."""
    declared = contract.digit_spec("Thumb")["opposition_axis"]
    assert declared["kind"] == "derived"
    assert declared["target"]["point"] == "{side}IndexDistal.tail"
    assert declared["derivation"]["required_basis"] == "tip-to-target"
    assert declared["derivation"]["pivot"] == "{side}ThumbProximal.head"
    assert "axis" not in declared
    assert "vector" not in declared


def test_the_declared_pivot_is_the_bone_the_oppose_channel_drives(
        contract, rig):
    """The contract names the pivot as `{side}ThumbProximal.head`. The
    bone this module drives an OPPOSE channel on must be that bone, or
    the pose turns about something the contract did not declare."""
    declared = contract.digit_spec("Thumb")["opposition_axis"]
    pivot_bone = declared["derivation"]["pivot"].format(
        side="Left").split(".")[0]
    record = _execute("opposition")
    oppose = [m for m in record["motions"] if "OPPOSE" in m["why"]]
    assert len(oppose) == 1
    assert oppose[0]["bone"] == pivot_bone
    assert oppose[0]["pivot"] == pivot_bone


def test_the_elected_opposition_axis_is_a_pseudovector(rig):
    """`reflect_X(Right) == -Left`, and componentwise equality is FALSE.

    THE MINUS SIGN IS THE WHOLE CONTENT. Reflecting an ordinary vector
    in the x = 0 plane negates its X component; a ROTATION AXIS
    reflected that way comes back as the negative of its mirror,
    because a rotation is a pseudo-vector. This module APPLIES that
    axis, so a componentwise mirror here would carry one thumb across
    the palm and the other away from it -- the eyelid defect, on a
    hand. Re-measured rather than quoted from the contract, because a
    quoted number cannot fail.

    The contract records agreement to 2e-5 against a fixture that
    rounds; the bound below is that, rounded once, and gates nothing.
    """
    contract = _contract()
    left = _axes(_rig("master", "Left"), contract, "Left")["aimed"].axis
    right = _axes(_rig("master", "Right"), contract, "Right")["aimed"].axis
    reflected = (-right[0], right[1], right[2])
    negated_left = tuple(-v for v in left)
    for got, want in zip(reflected, negated_left):
        assert abs(got - want) < 1.0e-4, (reflected, negated_left)
    assert max(abs(a - b) for a, b in zip(left, right)) > 1e-3, (
        "componentwise equality must be FALSE; that is what makes this "
        "a pseudo-vector")
    assert max(abs(a - b) for a, b in zip(reflected, left)) > 1e-3, (
        "reflect_X(Right) must equal MINUS Left, not Left; if it "
        "equalled Left the axis would be an ordinary vector and a "
        "componentwise mirror would be safe")


# =====================================================================
# 7. The shared-module trap this lane found
# =====================================================================

def test_one_digit_axes_mapping_serves_both_curl_and_oppose(rig):
    """THE SHAPE DEFECT LANE z14 CLOSED, PINNED IN THE DIRECTION THAT
    CAN STILL FAIL.

    `poseproof.resolve_axis` used to take an OPPOSE axis as a dict, so
    it could assert the contract's `required_basis`, and a CURL axis as
    a bare vector. `fist` expands `digit:*` over ALL FOUR digits
    including the Thumb, so ONE `digit_axes` mapping could not serve
    both `fist` and `opposition` on the same hand: the dict form raised
    an uncaught ValueError from inside a resolver whose entire design
    is to refuse rather than guess, and the bare form left the
    assertion the opposition contract calls "an assertion, not a hope"
    silently unfired.

    THE REFUSAL IS PRESERVED AND WIDENED. A bare vector is now refused
    by BOTH branches wherever the contract names a `required_basis`,
    because an axis that cannot say which objective produced it has not
    satisfied an assertion about that objective. A branch that skips
    was the failure mode; a branch that refuses is the fix.
    """
    contract = _contract()
    axes = _axes(rig, contract, "Left")
    entry = axes["curl"]["digit:Thumb"]
    assert set(entry) == {"axis", "basis"}

    # ONE mapping, both branches, no exception either way.
    curl = pp.resolve_axis(
        pp.Channel("digit:Thumb", "CURL", 90.0), "Left",
        curl_axes=axes["curl_axes"], digit_axes=axes["curl"])
    assert curl["resolved"] is True
    assert curl["declared_by"] == "hands.digits[].curl_axis"

    oppose = pp.resolve_axis(
        pp.Channel("digit:Thumb", "OPPOSE", 60.0), "Left",
        curl_axes=axes["curl_axes"], digit_axes=axes["curl"],
        opposition_axes=axes["opposition_axes"])
    assert oppose["resolved"] is True
    assert oppose["declared_by"] == "hands.digits[].opposition_axis"
    assert oppose["axis_vector"] == pytest.approx(curl["axis_vector"])

    # A BARE VECTOR IS A REFUSAL IN BOTH BRANCHES, never a skip.
    bare = {"digit:Thumb": entry["axis"]}
    for channel, extra in (
            (pp.Channel("digit:Thumb", "CURL", 90.0), {}),
            (pp.Channel("digit:Thumb", "OPPOSE", 60.0),
             {"opposition_axes": axes["opposition_axes"]})):
        answer = pp.resolve_axis(channel, "Left",
                                 curl_axes=axes["curl_axes"],
                                 digit_axes=bare, **extra)
        assert answer["resolved"] is False, channel.axis
        assert "carries no basis" in answer["why"], channel.axis

    # AND A WRONG BASIS IS STILL REFUSED, which is the assertion itself.
    wrong = {"digit:Thumb": {"axis": entry["axis"],
                             "basis": "palm-plane-flexion"}}
    for channel, extra in (
            (pp.Channel("digit:Thumb", "CURL", 90.0), {}),
            (pp.Channel("digit:Thumb", "OPPOSE", 60.0),
             {"opposition_axes": axes["opposition_axes"]})):
        strict = pp.resolve_axis(channel, "Left",
                                 curl_axes=axes["curl_axes"],
                                 digit_axes=wrong, **extra)
        assert strict["resolved"] is False, channel.axis
        assert "tip-to-target" in strict["why"], channel.axis


def test_the_thumb_curl_axis_is_declared_and_agrees_with_opposition(
        contract):
    """`fist` and `point` drive a CURL channel on the Thumb, and the
    contract now declares which objective that channel closes under.

    IT MUST AGREE WITH THE OPPOSITION AXIS EXACTLY. `opposition_axis`
    is a transitive input to every one of ruling 5's steps 3, 4, 5 and
    6, so no ordering exists in which a later step precedes it, and a
    curl declaration that differed from it would be a second and
    earlier authority over the same thumb. Same target, same pivot,
    same reach, same `normal=None`, so the two derive one hinge -- and
    the assertion is that they DO, which is only falsifiable because
    they are declared separately.

    AND IT MUST NOT BE THE FINGERS' HINGE. Ruling 4 makes this a
    functional opposable thumb, and a thumb that curls in the fingers'
    plane cannot oppose: on this rig the palm-plane candidate is
    56.391 degrees away.
    """
    thumb = contract.digit_spec("Thumb")
    assert "opposition_axis" in thumb
    assert pp.CONTRACT_AXES["CURL"]["cite"] == "hands.digits[].curl_axis"

    for digit in DIGITS:
        assert "curl_axis" in contract.digit_spec(digit), digit

    curl = thumb["curl_axis"]
    oppose = thumb["opposition_axis"]
    assert curl["kind"] == "derived"
    assert curl["objective"] == "tip-to-target"
    assert curl["derivation"]["required_basis"] == "tip-to-target"
    assert curl["target"]["point"] == oppose["target"]["point"]
    assert curl["derivation"]["pivot"] == oppose["derivation"]["pivot"]
    assert curl["derivation"]["reach"] == oppose["derivation"]["reach"]
    assert curl["derivation"]["function"] == oppose["derivation"]["function"]

    for side in SIDES:
        rig = _rig("master", side)
        axes = _axes(rig, contract, side)
        entry = axes["curl"]["digit:Thumb"]
        assert entry["basis"] == "tip-to-target"
        apart = math.degrees(
            da.angle_between(entry["axis"], axes["aimed"].axis))
        assert apart < 1.0e-6, (
            f"{side}: the curl declaration and the opposition "
            f"declaration derive hinges {apart} degrees apart; they "
            f"name one derivation and must produce one hinge")

        palm_plane = da.elect_closing_axis(
            _digit_rest(rig, side, "Thumb"),
            rig.bones[side + "Hand"].head, normal=axes["normal"])
        spread = math.degrees(
            da.angle_between(entry["axis"], palm_plane.axis))
        spread = min(spread, 180.0 - spread)
        assert spread > 45.0, (
            f"{side}: the declared thumb hinge is {spread} degrees "
            f"from the fingers' palm-plane hinge; a thumb that curls "
            f"in the fingers' plane cannot oppose")


# =====================================================================
# 8. What this module refuses to claim
# =====================================================================

def test_no_record_claims_anything_about_skin():
    for pose_id in px.THE_TEN:
        record = _execute(pose_id)
        assert record["proves_about_skin"] is False
        assert record["proves_about_blender"] is False


def test_every_measurement_is_stamped_pose_confounded():
    """Every displacement here is a difference between two poses. That
    is what it is for, and it is the one thing it may never be read as:
    hang-versus-rest is 50.370 mm of bideltoid on the shipped master,
    in the direction of the defect being chased."""
    for pose_id in px.THE_TEN:
        record = _execute(pose_id)
        stamp = record["anatomy_comparability"]
        assert stamp["verdict"] == "POSE_CONFOUNDED"
        assert stamp["comparable_as_anatomy"] is False
        assert stamp["certifiable_anatomy"] is False


def test_the_blender_half_is_still_owed():
    plan = px.blender_half_plan()
    assert plan["protocol"] == list(pp.APPLY_PROTOCOL)
    assert any("bpy applies" in line
               for line in plan["host_side_cannot_prove"])
    assert any("vertices" in line
               for line in plan["host_side_cannot_prove"])


def test_unmeasured_is_reachable_only_on_purpose():
    """"measured and it moves nothing" and "nobody measured" are
    different answers, and the second must not be reachable by
    forgetting an argument."""
    answer = px.unmeasured(px.THE_TEN, "no rest table supplied")
    assert answer["counts"] == {px.UNMEASURED: 10}
    for record in answer["records"]:
        assert record["renderable"] is False
        assert record["proves_armature_moves"] is False


# =====================================================================
# 9. The whole answer, both sides
# =====================================================================

@pytest.mark.parametrize("side", SIDES)
def test_the_ten_resolve_to_the_expected_verdicts(side):
    rig = _rig("master", side)
    contract = _contract()
    records = {}
    for pose_id in px.THE_TEN:
        records[pose_id] = px.execute_pose(
            pose_id, side, contract, rig,
            **_kwargs(rig, contract, side, pose_id))
    verdicts = {k: v["verdict"] for k, v in records.items()}
    assert verdicts == {
        "arms_down": px.REFUSED_UNRESOLVED_AXIS,
        "tpose": px.REST_EQUIVALENT,
        "abduction_90": px.REST_EQUIVALENT,
        "forward_raise": px.EXECUTABLE,
        "elbow_90": px.EXECUTABLE,
        "open_hand": px.REST_EQUIVALENT,
        "fist": px.EXECUTABLE,
        "point": px.EXECUTABLE,
        "pinch": px.EXECUTABLE,
        "opposition": px.EXECUTABLE,
    }, verdicts
    assert all(v in px.VERDICTS for v in verdicts.values())


def test_no_pose_reports_a_verdict_outside_the_declared_set():
    for pose_id in px.THE_TEN:
        assert _execute(pose_id)["verdict"] in px.VERDICTS


def test_the_document_names_the_ten_and_the_three():
    document = px.executability_document()
    assert document["the_ten"] == list(px.THE_TEN)
    assert document["declared_rest_equivalent"] == list(
        px.REST_EQUIVALENT_POSES)
    assert set(document["verdicts"]) == set(px.VERDICTS)
    assert document["renderable"] == list(px.RENDERABLE)
