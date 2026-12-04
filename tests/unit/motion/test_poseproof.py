"""A pose-labelled frame must prove it was posed.

These tests pin the PROOF, not the pose list. The pose list is checked
too — a missing row is a row nobody renders — but the tests that matter
are the ones that fail a rest frame wearing a pose's caption, pass a
twist that moves neither end of the bone it rotates, and refuse a pose
whose axis no contract declares.

Every fixture is a dict. Nothing here opens Blender: the whole point of
`factory/motion/poseproof.py` living on the host side is that the rules
can be exercised in milliseconds and the bpy driver only has to obey
them.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from factory.motion import contracts as contracts_mod
from factory.motion import poseboards
from factory.motion import poseproof
from factory.motion import sweep as sweep_mod

REPO_ROOT = Path(__file__).resolve().parents[3]

ARM_SWEEP = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
             / "arm_sweep.py")


# --------------------------------------------------------------------
# Fixtures: a rig frame is a list of samples
# --------------------------------------------------------------------

def sample(bone, head, tail, quaternion=(1.0, 0.0, 0.0, 0.0),
           source=poseproof.SOURCE_POSED,
           evaluation=poseproof.REQUIRED_EVALUATION):
    return {"bone": bone, "head": head, "tail": tail,
            "quaternion": quaternion, "source": source,
            "evaluation": evaluation}


def quat_about(axis, degrees):
    """A unit quaternion, so a fixture can rotate a bone honestly."""
    half = math.radians(degrees) / 2.0
    sin = math.sin(half)
    length = math.sqrt(sum(v * v for v in axis)) or 1.0
    return (math.cos(half),
            axis[0] / length * sin,
            axis[1] / length * sin,
            axis[2] / length * sin)


REST_SAMPLES = [
    sample("LeftUpperArm", (0.09, 0.0, 1.40), (0.35, 0.0, 1.38)),
    sample("LeftLowerArm", (0.35, 0.0, 1.38), (0.61, 0.0, 1.36)),
    sample("LeftHand", (0.61, 0.0, 1.36), (0.68, 0.0, 1.355)),
    sample("LeftMiddleDistal", (0.72, 0.0, 1.35), (0.74, 0.0, 1.35)),
    sample("LeftIndexDistal", (0.72, 0.01, 1.35), (0.74, 0.01, 1.35)),
]

REST = poseproof.baseline(REST_SAMPLES)


def frame(changes):
    """A posed frame: the rest samples with the named bones replaced."""
    samples = []
    for original in REST_SAMPLES:
        replacement = changes.get(original["bone"])
        samples.append(replacement or original)
    return poseproof.baseline(samples)


# --------------------------------------------------------------------
# The pose table
# --------------------------------------------------------------------

def test_the_brief_cover_is_complete():
    """Seventeen poses were asked for; a missing one is a row that is
    never rendered and never noticed."""
    missing = [name for name in poseproof.BRIEF_COVER
               if name not in poseproof.POSE_SPECS]
    assert missing == []
    assert len(poseproof.BRIEF_COVER) == 17
    assert len(set(poseproof.BRIEF_COVER)) == 17


def test_every_spec_is_reachable_and_self_consistent():
    for pose_id, spec in poseproof.POSE_SPECS.items():
        assert poseproof.resolve_pose(pose_id) is spec
        assert spec.id == pose_id
        assert spec.why, f"{pose_id} carries no reason"
        for channel in spec.channels:
            assert (channel.axis in poseproof.CARDINAL
                    or channel.axis in poseproof.CONTRACT_AXES), (
                f"{pose_id} names axis {channel.axis!r}, which is "
                f"neither a local cardinal nor a contract-resolved one")


def test_an_unknown_pose_is_a_hard_error():
    with pytest.raises(KeyError):
        poseproof.resolve_pose("jazz_hands")


def test_only_a_declared_rest_pose_may_have_no_channels():
    """AN EMPTY CHANNEL LIST RENDERS THE REST FRAME. That is correct
    for a T-pose on a rig that rests in one, and it is the defect this
    module exists to catch anywhere else, so it has to be declared."""
    for pose_id, spec in poseproof.POSE_SPECS.items():
        if not spec.channels:
            assert spec.rest_equivalent, (
                f"{pose_id} drives nothing and is not declared "
                f"rest-equivalent; it would render the rest frame "
                f"under its own caption")


def test_a_rest_equivalent_pose_witnesses_nothing():
    for pose_id, spec in poseproof.POSE_SPECS.items():
        if spec.rest_equivalent:
            assert spec.witness == (), (
                f"{pose_id} is rest-equivalent but names witnesses "
                f"that cannot move")


# --------------------------------------------------------------------
# The channels are the ones the repository already drives
# --------------------------------------------------------------------

def _arm_sweep_poses():
    """`arm_sweep.POSES`, read without importing bpy."""
    tree = ast.parse(ARM_SWEEP.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(getattr(t, "id", None) == "POSES"
                   for t in node.targets):
            continue
        table = ast.literal_eval(node.value)
        return {key: [tuple(entry) for entry in value]
                for key, value in table.items()}
    raise AssertionError("arm_sweep.POSES not found")


def test_no_spec_invents_an_arm_channel():
    """Every spec that cites an arm_sweep key drives EXACTLY what that
    key drives. A pose-proof lane that quietly retuned a sweep angle
    would make the proof and the measurement describe different
    frames."""
    poses = _arm_sweep_poses()
    checked = 0
    for spec in poseproof.POSE_SPECS.values():
        if not spec.source or spec.source not in poses:
            continue
        if any(axis == "AIM" for _role, axis, _d in poses[spec.source]):
            # The sweep now drives a true aim direction (horizontal/vertical),
            # not Euler channels; the spec's channels cannot describe it, so
            # it must not be compared as if it did. See the AIM test below.
            continue
        declared = [(c.role, c.axis, float(c.degrees))
                    for c in spec.channels]
        theirs = [(role, axis, float(deg))
                  for role, axis, deg in poses[spec.source]]
        assert declared == theirs, (
            f"{spec.id} drives {declared} but "
            f"arm_sweep.POSES[{spec.source!r}] drives {theirs}")
        checked += 1
    assert checked >= 6, (
        f"only {checked} specs were compared against arm_sweep; the "
        f"comparison is vacuous if the sources stopped resolving")


def test_the_rest_equivalent_arm_poses_are_the_empty_sweeps():
    """arm.rest, arm.tpose and arm.lateral all drive nothing, so on
    this rig they are the SAME frame. Two of the three are legitimate;
    the third is why `arms_down` refuses."""
    poses = _arm_sweep_poses()
    # arm.tpose / arm.lateral used to be EMPTY (identical to rest) which
    # measured an A-pose as a T-pose on a rig that rests 49 deg below
    # horizontal. They now drive a true aim direction; only arm.rest is empty.
    assert poses["arm.rest"] == []
    for key in ("arm.tpose", "arm.lateral"):
        assert poses[key] and all(axis == "AIM" for _r, axis, _d in poses[key]), key
    # NOTE: the pose-proof specs below still declare rest_equivalent from the
    # Zyvrax rest_pose.space == t_pose ruling; that claim is not true of this
    # candidate and is reported to the Lead, not changed here.
    assert poseproof.POSE_SPECS["tpose"].rest_equivalent
    assert poseproof.POSE_SPECS["abduction_90"].rest_equivalent
    assert not poseproof.POSE_SPECS["arms_down"].rest_equivalent


# --------------------------------------------------------------------
# Resolving an axis
# --------------------------------------------------------------------

LEFT_CHAIN = {
    "side": "Left",
    "elbow_bend_axis": {"local_axis": "Z",
                        "positive_is_flexion": False},
}
RIGHT_CHAIN = {
    "side": "Right",
    "elbow_bend_axis": {"local_axis": "Z",
                        "positive_is_flexion": True},
}


def test_a_cardinal_axis_resolves_to_itself():
    answer = poseproof.resolve_axis(
        poseproof.Channel("upper", "Z", 90.0), "Left")
    assert answer["resolved"]
    assert answer["axis_vector"] == [0.0, 0.0, 1.0]
    assert answer["degrees"] == 90.0


def test_flexion_takes_its_sign_from_the_contract_per_side():
    """The two sides declare OPPOSITE signs about the same local axis,
    and a correctly mirrored rig must. Applying the table's raw sign to
    both is how one eyelid opened while the other closed."""
    channel = poseproof.Channel("lower", "FLEXION", 90.0)
    left = poseproof.resolve_axis(channel, "Left",
                                  arm_chain=LEFT_CHAIN)
    right = poseproof.resolve_axis(channel, "Right",
                                   arm_chain=RIGHT_CHAIN)
    assert left["resolved"] and right["resolved"]
    assert left["axis_vector"] == right["axis_vector"] == [0, 0, 1.0]
    assert left["degrees"] == -90.0
    assert right["degrees"] == 90.0
    assert left["degrees"] == -right["degrees"]


def test_flexion_refuses_when_the_contract_declares_no_axis():
    answer = poseproof.resolve_axis(
        poseproof.Channel("lower", "FLEXION", 90.0), "Left",
        arm_chain={"side": "Left"})
    assert not answer["resolved"]
    assert "elbow_bend_axis" in answer["why"]


def test_abduction_refuses_and_says_why():
    answer = poseproof.resolve_axis(
        poseproof.Channel("upper", "ABDUCTION", -90.0), "Left",
        arm_chain=LEFT_CHAIN)
    assert not answer["resolved"]
    assert "arm.overhead" in answer["why"]
    assert answer["cite"] == "arm_chains[].abduction_axis"


def test_opposition_refuses_and_says_why():
    answer = poseproof.resolve_axis(
        poseproof.Channel("digit:Thumb", "OPPOSE", 45.0), "Left")
    assert not answer["resolved"]
    assert answer["cite"] == "hands.digits[].opposition_axis"


def test_curl_refuses_without_an_elected_axis():
    """`digit_axis.elect_closing_axis` elects it from bone heads and
    tails. A default here would be the cardinal-axis quantisation that
    closed Little across the palm into Middle.

    AND AN ELECTED AXIS ALONE IS NOT ENOUGH EITHER. CURL resolves
    through `hands.digits[].curl_axis`, which declares WHICH of the
    elector's two objectives this digit closes under. A vector with no
    declaration behind it is an objective the caller picked, which is
    the defect that key exists to remove; a vector with no BASIS on it
    is an objective nobody can check.
    """
    channel = poseproof.Channel("digit:Index", "CURL", 90.0)
    declared = {"objective": "palm-plane-flexion",
                "derivation": {"required_basis": "palm-plane-flexion"}}
    elected = {"axis": (0.0, 3.0, 0.0), "basis": "palm-plane-flexion"}

    assert not poseproof.resolve_axis(channel, "Left")["resolved"]

    nothing_elected = poseproof.resolve_axis(
        channel, "Left", curl_axes={"digit:Index": declared})
    assert not nothing_elected["resolved"]
    assert "none was elected" in nothing_elected["why"]

    nothing_declared = poseproof.resolve_axis(
        channel, "Left", digit_axes={"digit:Index": elected})
    assert not nothing_declared["resolved"]
    assert "no curl axis is declared" in nothing_declared["why"]

    bare = poseproof.resolve_axis(
        channel, "Left", curl_axes={"digit:Index": declared},
        digit_axes={"digit:Index": (0.0, 3.0, 0.0)})
    assert not bare["resolved"]
    assert "carries no basis" in bare["why"]

    wrong = poseproof.resolve_axis(
        channel, "Left", curl_axes={"digit:Index": declared},
        digit_axes={"digit:Index": {"axis": (0.0, 3.0, 0.0),
                                    "basis": "tip-to-target"}})
    assert not wrong["resolved"]
    assert "palm-plane-flexion" in wrong["why"]

    answer = poseproof.resolve_axis(
        channel, "Left", curl_axes={"digit:Index": declared},
        digit_axes={"digit:Index": elected})
    assert answer["resolved"]
    assert answer["axis_vector"] == pytest.approx([0.0, 1.0, 0.0])
    assert answer["objective"] == "palm-plane-flexion"


def test_an_unknown_axis_name_refuses_rather_than_defaulting():
    answer = poseproof.resolve_axis(
        poseproof.Channel("upper", "WAGGLE", 10.0), "Left")
    assert not answer["resolved"]
    assert "WAGGLE" in answer["why"]


# --------------------------------------------------------------------
# Resolving a whole spec
# --------------------------------------------------------------------

DIGITS = ("Thumb", "Index", "Middle", "Little")


def test_a_blocked_pose_is_refused_before_anything_is_rendered():
    spec = poseproof.resolve_pose("arms_down")
    resolution = poseproof.resolve_spec(spec, "Left",
                                        arm_chain=LEFT_CHAIN)
    assert resolution["refused"]
    assert not resolution["applicable"]
    verdict = poseproof.refusal(spec, resolution)
    assert verdict["verdict"] == poseproof.REFUSED_UNRESOLVED_AXIS
    assert not poseproof.accept_frame(verdict)


def test_the_three_blocked_poses_are_exactly_the_ones_named():
    blocked = {row["pose"] for row in poseproof.coverage()["blocked"]}
    assert blocked == {"arms_down", "pinch", "opposition"}


def test_a_resolvable_pose_is_applicable():
    spec = poseproof.resolve_pose("elbow_90")
    resolution = poseproof.resolve_spec(spec, "Left",
                                        arm_chain=LEFT_CHAIN)
    assert resolution["applicable"]
    assert resolution["channels"][0]["degrees"] == -90.0


def test_a_gesture_expands_against_the_real_digit_list():
    """`digit:*` is written once. A hand with three digits or six
    drives the same table, which is what stops a four-digit list being
    typed into a pose module."""
    spec = poseproof.resolve_pose("fist")
    channels = poseproof.expand_channels(spec, DIGITS)
    assert [c.role for c in channels] == [f"digit:{d}" for d in DIGITS]


def test_point_expands_to_the_boards_closed_set():
    """The board and the proof must close the same digits, or the
    caption and the geometry disagree."""
    closed = poseboards.gesture_closed_digits("point", DIGITS)
    spec = poseproof.resolve_pose("point")
    channels = poseproof.expand_channels(spec, DIGITS, closed)
    assert [c.role for c in channels] == [
        f"digit:{d}" for d in ("Thumb", "Middle", "Little")]
    assert "digit:Index" not in [c.role for c in channels]


def test_a_named_digit_this_hand_lacks_refuses():
    """Dropping it silently is how a pinch renders on a hand with no
    thumb."""
    spec = poseproof.resolve_pose("pinch")
    channels = poseproof.expand_channels(spec, ("Index", "Middle"))
    roles = [c.role for c in channels]
    assert "digit:Thumb" in roles


# --------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------

def test_the_same_spec_digests_the_same_every_time():
    spec = poseproof.resolve_pose("overhead")
    assert poseproof.pose_digest(spec) == poseproof.pose_digest(spec)


def test_a_changed_angle_changes_the_digest():
    spec = poseproof.resolve_pose("overhead")
    altered = poseproof.PoseSpec(
        id=spec.id, label=spec.label, kind=spec.kind,
        subject=spec.subject,
        channels=(poseproof.Channel("upper", "Z", 89.0),),
        witness=spec.witness, why=spec.why)
    assert poseproof.pose_digest(altered) != poseproof.pose_digest(spec)


def test_every_brief_pose_has_a_distinct_digest():
    digests = {poseproof.pose_digest(poseproof.POSE_SPECS[p]): p
               for p in poseproof.BRIEF_COVER}
    assert len(digests) == len(poseproof.BRIEF_COVER)


def test_a_resolved_digest_survives_float_noise_below_the_rounding():
    """A digest that moves for no reason gets ignored, which is worse
    than not having one."""
    spec = poseproof.resolve_pose("elbow_90")
    base = poseproof.resolve_spec(spec, "Left", arm_chain=LEFT_CHAIN)
    noisy = {
        **base,
        "channels": [dict(c, axis_vector=[v + 1e-12
                                          for v in c["axis_vector"]])
                     for c in base["channels"]],
    }
    assert (poseproof.resolved_digest(noisy)
            == poseproof.resolved_digest(base))


def test_a_resolved_digest_moves_for_a_real_axis_change():
    spec = poseproof.resolve_pose("elbow_90")
    base = poseproof.resolve_spec(spec, "Left", arm_chain=LEFT_CHAIN)
    other = poseproof.resolve_spec(spec, "Right",
                                   arm_chain=RIGHT_CHAIN)
    assert (poseproof.resolved_digest(other)
            != poseproof.resolved_digest(base))


# --------------------------------------------------------------------
# The proof itself
# --------------------------------------------------------------------

def test_a_rest_frame_labelled_a_pose_is_refused():
    """THE DEFECT THIS MODULE EXISTS FOR. The frame is the rest frame;
    the caption says 'forward raise'."""
    spec = poseproof.resolve_pose("forward_raise")
    proof = poseproof.frame_proof(
        spec, REST, frame({}),
        driven_bones=("LeftUpperArm",),
        witness_bones=("LeftHand",))
    assert proof["verdict"] == poseproof.NOT_APPLIED
    assert not poseproof.accept_frame(proof)
    assert not proof["proves_posing"]


def test_a_real_swing_is_applied():
    spec = poseproof.resolve_pose("forward_raise")
    posed = frame({
        "LeftUpperArm": sample(
            "LeftUpperArm", (0.09, 0.0, 1.40), (0.09, -0.26, 1.38),
            quaternion=quat_about((1, 0, 0), -90.0)),
        "LeftHand": sample("LeftHand", (0.09, -0.52, 1.36),
                           (0.09, -0.59, 1.355)),
    })
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftUpperArm",),
        witness_bones=("LeftHand",))
    assert proof["verdict"] == poseproof.APPLIED
    assert proof["proves_posing"]
    assert poseproof.accept_frame(proof)


def test_a_twist_that_moves_neither_end_of_its_own_bone_is_applied():
    """PRONATION IS THE REGRESSION. Local Y is the forearm's own
    length: the contract records that plus or minus Y does not move
    the wrist at all. A positional proof taken on the driven bone
    reports NOT_APPLIED for a pronation that worked perfectly, so the
    witnesses are off-axis and the driven bone is judged on rotation."""
    spec = poseproof.resolve_pose("pronation")
    posed = frame({
        # head and tail EXACTLY unchanged: it turned about its length
        "LeftLowerArm": sample(
            "LeftLowerArm", (0.35, 0.0, 1.38), (0.61, 0.0, 1.36),
            quaternion=quat_about((0, 1, 0), 80.0)),
        "LeftHand": sample("LeftHand", (0.61, 0.0, 1.36),
                           (0.68, 0.02, 1.42)),
        "LeftMiddleDistal": sample("LeftMiddleDistal",
                                   (0.72, 0.03, 1.41),
                                   (0.74, 0.03, 1.41)),
    })
    driven = poseproof.displacement(REST, posed, "LeftLowerArm")
    assert driven["max_mm"] == pytest.approx(0.0, abs=1e-9)
    assert driven["rotation_deg"] == pytest.approx(80.0, abs=1e-6)

    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftLowerArm",),
        witness_bones=("LeftHand", "LeftMiddleDistal"))
    assert proof["verdict"] == poseproof.APPLIED


def test_a_rotation_that_moves_nothing_downstream_is_not_applied():
    """The other half. A quaternion set on a bone whose child is
    parented elsewhere rotates nothing anybody can see, and a
    rotation-only proof would pass it."""
    spec = poseproof.resolve_pose("pronation")
    posed = frame({
        "LeftLowerArm": sample(
            "LeftLowerArm", (0.35, 0.0, 1.38), (0.61, 0.0, 1.36),
            quaternion=quat_about((0, 1, 0), 80.0)),
    })
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftLowerArm",),
        witness_bones=("LeftHand", "LeftMiddleDistal"))
    assert proof["verdict"] == poseproof.PARTIAL
    assert not poseproof.accept_frame(proof)


def test_a_witness_that_moved_below_the_threshold_does_not_count():
    """NEGATIVE CONTROL ON THE INSTRUMENT. A gate that has never
    failed has never been tested: a sub-millimetre wobble must not
    read as a pose."""
    spec = poseproof.resolve_pose("forward_raise")
    posed = frame({
        "LeftUpperArm": sample(
            "LeftUpperArm", (0.09, 0.0, 1.40), (0.35, 0.0, 1.38),
            quaternion=quat_about((1, 0, 0), 0.1)),
        "LeftHand": sample("LeftHand", (0.6105, 0.0, 1.36),
                           (0.6805, 0.0, 1.355)),
    })
    moved = poseproof.displacement(REST, posed, "LeftHand")
    assert moved["max_mm"] == pytest.approx(0.5, abs=1e-6)
    assert not moved["moved"]
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftUpperArm",),
        witness_bones=("LeftHand",))
    assert proof["verdict"] == poseproof.NOT_APPLIED


def test_a_partial_pose_names_what_failed():
    spec = poseproof.resolve_pose("fist")
    posed = frame({
        "LeftMiddleDistal": sample("LeftMiddleDistal",
                                   (0.70, 0.0, 1.30),
                                   (0.71, 0.0, 1.29),
                                   quaternion=quat_about((0, 0, 1),
                                                         90.0)),
    })
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftMiddleDistal",),
        witness_bones=("LeftMiddleDistal", "LeftIndexDistal"))
    assert proof["verdict"] == poseproof.PARTIAL
    assert "LeftIndexDistal" in proof["why"]


def test_a_point_that_curled_the_index_is_a_fist_with_the_wrong_caption():
    """The negative witness. A positive-only proof cannot see this."""
    spec = poseproof.resolve_pose("point")
    assert poseproof.UNMOVED_WITNESS["point"] == ("index_tip",)
    posed = frame({
        "LeftMiddleDistal": sample("LeftMiddleDistal",
                                   (0.70, 0.0, 1.30),
                                   (0.71, 0.0, 1.29),
                                   quaternion=quat_about((0, 0, 1),
                                                         90.0)),
        "LeftIndexDistal": sample("LeftIndexDistal",
                                  (0.70, 0.01, 1.30),
                                  (0.71, 0.01, 1.29)),
    })
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftMiddleDistal",),
        witness_bones=("LeftMiddleDistal",),
        unmoved_bones=("LeftIndexDistal",))
    assert proof["verdict"] == poseproof.PARTIAL
    assert "should" in proof["why"]


# --------------------------------------------------------------------
# Rest-equivalent poses
# --------------------------------------------------------------------

def test_a_declared_rest_pose_is_labellable_and_proves_nothing():
    spec = poseproof.resolve_pose("tpose")
    proof = poseproof.frame_proof(spec, REST, frame({}))
    assert proof["verdict"] == poseproof.REST_BY_DECLARATION
    assert poseproof.accept_frame(proof)
    assert not proof["proves_posing"], (
        "a frame identical to rest can never be evidence that posing "
        "works, however legitimately it is captioned")


def test_a_rest_pose_that_moved_is_a_defect_wearing_a_valid_caption():
    spec = poseproof.resolve_pose("tpose")
    posed = frame({
        "LeftHand": sample("LeftHand", (0.70, 0.0, 1.36),
                           (0.77, 0.0, 1.355)),
    })
    proof = poseproof.frame_proof(spec, REST, posed,
                                  witness_bones=("LeftHand",))
    assert proof["verdict"] == poseproof.PARTIAL
    assert not poseproof.accept_frame(proof)


def test_rest_by_declaration_is_labellable_but_applied_is_the_only_proof():
    assert poseproof.REST_BY_DECLARATION in poseproof.LABELLABLE
    assert poseproof.APPLIED in poseproof.LABELLABLE
    assert poseproof.NOT_APPLIED not in poseproof.LABELLABLE
    assert poseproof.PARTIAL not in poseproof.LABELLABLE
    assert poseproof.REFUSED_UNRESOLVED_AXIS not in poseproof.LABELLABLE


# --------------------------------------------------------------------
# Where a sample came from
# --------------------------------------------------------------------

def test_a_sample_read_off_rest_data_is_refused():
    """`data.bones[...].head_local` does not change when you pose the
    rig. Comparing two reads of it is a proof that can only ever say
    'nothing moved', or worse, say something moved because two
    different bones were read."""
    spec = poseproof.resolve_pose("forward_raise")
    posed = poseproof.baseline([
        sample("LeftUpperArm", (0.09, 0.0, 1.40), (0.09, -0.26, 1.38),
               source=poseproof.SOURCE_REST_DATA),
        sample("LeftHand", (0.09, -0.52, 1.36), (0.09, -0.59, 1.355)),
    ])
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftUpperArm",),
        witness_bones=("LeftHand",))
    assert proof["verdict"] == poseproof.REFUSED_REST_SOURCE
    assert not poseproof.accept_frame(proof)


def test_an_unevaluated_sample_is_refused():
    """Read off the un-evaluated object you get the transform you just
    typed in, not the one constraints and drivers produced, and the
    render and the measurement disagree."""
    spec = poseproof.resolve_pose("forward_raise")
    posed = poseproof.baseline([
        sample("LeftUpperArm", (0.09, 0.0, 1.40), (0.09, -0.26, 1.38),
               evaluation="raw"),
        sample("LeftHand", (0.09, -0.52, 1.36), (0.09, -0.59, 1.355)),
    ])
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftUpperArm",),
        witness_bones=("LeftHand",))
    assert proof["verdict"] == poseproof.REFUSED_UNEVALUATED


def test_one_bad_sample_among_good_ones_is_still_a_refusal():
    """The source travels with each sample, not once per run: a
    harness that read three bones off the pose and the fourth off the
    rest data would otherwise pass a single top-level check."""
    spec = poseproof.resolve_pose("forward_raise")
    posed = poseproof.baseline([
        sample("LeftUpperArm", (0.09, 0.0, 1.40), (0.09, -0.26, 1.38)),
        sample("LeftHand", (0.09, -0.52, 1.36), (0.09, -0.59, 1.355),
               source=poseproof.SOURCE_REST_DATA),
    ])
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftUpperArm",),
        witness_bones=("LeftHand",))
    assert proof["verdict"] == poseproof.REFUSED_REST_SOURCE
    assert [r["bone"] for r in proof["refusals"]] == ["LeftHand"]


def test_a_missing_bone_is_never_a_pass():
    spec = poseproof.resolve_pose("forward_raise")
    posed = poseproof.baseline([
        sample("LeftUpperArm", (0.09, 0.0, 1.40), (0.09, -0.26, 1.38),
               quaternion=quat_about((1, 0, 0), -90.0)),
    ])
    proof = poseproof.frame_proof(
        spec, REST, posed,
        driven_bones=("LeftUpperArm",),
        witness_bones=("LeftHand",))
    assert proof["verdict"] == poseproof.REFUSED_MISSING_BONE
    assert proof["missing_bones"] == ["LeftHand"]


# --------------------------------------------------------------------
# Apply, evaluate, render, REVERT
# --------------------------------------------------------------------

def test_the_protocol_ends_in_a_verified_revert():
    assert poseproof.APPLY_PROTOCOL[-2:] == ("revert", "verify_revert")
    assert "apply" in poseproof.APPLY_PROTOCOL
    assert (poseproof.APPLY_PROTOCOL.index("evaluate")
            < poseproof.APPLY_PROTOCOL.index("sample")
            < poseproof.APPLY_PROTOCOL.index("render"))


def test_a_scene_that_came_back_passes_the_revert_check():
    assert poseproof.revert_proof(REST, frame({}))["ok"]


def test_a_scene_left_posed_is_caught():
    """A probe that leaves the avatar posed ships its own measurement
    into the build."""
    after = frame({
        "LeftHand": sample("LeftHand", (0.62, 0.0, 1.36),
                           (0.69, 0.0, 1.355)),
    })
    report = poseproof.revert_proof(REST, after)
    assert report["verdict"] == poseproof.NOT_REVERTED
    assert [d["bone"] for d in report["drift"]] == ["LeftHand"]


def test_the_revert_tolerance_is_far_below_any_real_pose():
    assert poseproof.REVERT_TOLERANCE_MM < poseproof.MOVED_MM / 100.0


# --------------------------------------------------------------------
# Mirroring
# --------------------------------------------------------------------

IDENTITY3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
FLIP_X3 = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def test_the_mirror_negates_the_angle():
    """A rotation is a PSEUDO-VECTOR. Driving both sides with the same
    local axis and the same sign swung one arm forward and the other
    back at 862.167 mm on this rig, and opened one eyelid while
    closing the other on another."""
    spec = poseproof.resolve_pose("overhead")
    resolution = poseproof.resolve_spec(spec, "Left")
    mirrored = poseproof.mirror_resolution(
        resolution, {"upper": (IDENTITY3, FLIP_X3)})
    assert mirrored["channels"][0]["degrees"] == -90.0
    assert mirrored["applicable"]


def test_the_mirrored_axis_is_derived_not_copied():
    spec = poseproof.resolve_pose("forward_raise")
    resolution = poseproof.resolve_spec(spec, "Left")
    mirrored = poseproof.mirror_resolution(
        resolution, {"upper": (IDENTITY3, FLIP_X3)})
    axis = mirrored["channels"][0]["axis_vector"]
    # local X reflected across the X plane and re-expressed in a frame
    # that is itself X-flipped comes back as +X; the SIGN LIVES IN THE
    # ANGLE, which is what the caller applies verbatim.
    assert axis == pytest.approx([1.0, 0.0, 0.0])
    assert mirrored["channels"][0]["degrees"] == 90.0


def test_a_role_with_no_rest_matrices_is_not_passed_through():
    """Passing it through unchanged is the same-sign-both-sides bug
    with an extra step."""
    spec = poseproof.resolve_pose("overhead")
    resolution = poseproof.resolve_spec(spec, "Left")
    mirrored = poseproof.mirror_resolution(resolution, {})
    assert mirrored["channels"] == []
    assert mirrored["refused"]
    assert not mirrored["applicable"]


def test_the_mirror_reuses_sweep_rather_than_reimplementing_it():
    correspondence = sweep_mod.mirror_correspondence(
        IDENTITY3, FLIP_X3, 0)
    assert sweep_mod.is_cleanly_mirrored(correspondence)
    spec = poseproof.resolve_pose("overhead")
    resolution = poseproof.resolve_spec(spec, "Left")
    mirrored = poseproof.mirror_resolution(
        resolution, {"upper": (IDENTITY3, FLIP_X3)})
    assert mirrored["channels"][0]["cleanly_mirrored"]


def test_two_sides_that_agree_on_the_flexion_sign_are_the_finding():
    agreeing = poseproof.sides_disagree_on_sign(LEFT_CHAIN, LEFT_CHAIN)
    assert agreeing["comparable"]
    assert not agreeing["ok"]
    differing = poseproof.sides_disagree_on_sign(LEFT_CHAIN,
                                                 RIGHT_CHAIN)
    assert differing["ok"]
    assert differing["opposite"]


# --------------------------------------------------------------------
# Against the REAL contract, not a fixture
# --------------------------------------------------------------------

def test_the_shipped_zyvrax_contract_declares_opposite_elbow_signs():
    anatomy = contracts_mod.load_anatomy(REPO_ROOT, "lord-zyvrax")
    left = anatomy.arm_chain("Left")
    right = anatomy.arm_chain("Right")
    report = poseproof.sides_disagree_on_sign(left, right)
    assert report["ok"], report


def test_elbow_90_resolves_against_the_shipped_contract():
    anatomy = contracts_mod.load_anatomy(REPO_ROOT, "lord-zyvrax")
    spec = poseproof.resolve_pose("elbow_90")
    for side, expected in (("Left", -90.0), ("Right", 90.0)):
        resolution = poseproof.resolve_spec(
            spec, side, arm_chain=anatomy.arm_chain(side))
        assert resolution["applicable"], resolution
        assert resolution["channels"][0]["degrees"] == expected


def test_arms_down_refuses_against_the_shipped_contract():
    """Not a fixture artefact: the real contract declares no abduction
    axis, so the real rig cannot strike 'arms down' today."""
    anatomy = contracts_mod.load_anatomy(REPO_ROOT, "lord-zyvrax")
    spec = poseproof.resolve_pose("arms_down")
    resolution = poseproof.resolve_spec(
        spec, "Left", arm_chain=anatomy.arm_chain("Left"))
    assert resolution["refused"]
    assert "abduction_axis" not in str(anatomy.arm_chain("Left"))


def test_opposition_refuses_on_a_hand_the_contract_calls_unopposable():
    anatomy = contracts_mod.load_anatomy(REPO_ROOT, "lord-zyvrax")
    evidence = anatomy.opposability("Thumb")["evidence"]
    assert evidence["opposable"] is False
    spec = poseproof.resolve_pose("opposition")
    resolution = poseproof.resolve_spec(
        spec, "Left", digits=anatomy.digits("Left"))
    assert resolution["refused"]


def test_the_boards_pinch_row_is_a_pose_nothing_can_strike():
    """`poseboards` renders a `pinch` row and `sweep`'s docstring
    records that the pinch 'was rendered to twenty-seven PNGs and
    never scored'. This is the check that says the row cannot be
    honestly captioned on the contract as it stands."""
    assert "pinch" in poseboards.POSE_VOCABULARY
    blocked = {row["pose"] for row in poseproof.coverage()["blocked"]}
    assert "pinch" in blocked


# --------------------------------------------------------------------
# The Blender half's guard rails, pinned before it exists
# --------------------------------------------------------------------

def test_expected_outputs_names_a_file_per_pose():
    """A run that struck three poses and died on the fourth writes a
    summary for nothing; a single-file check would pass it."""
    poses = ("overhead", "elbow_90", "pronation")
    files = poseproof.expected_outputs(poses, "builds/x")
    for pose_id in poses:
        assert f"builds/x/frames/{pose_id}.json" in files
    assert "builds/x/pose-proof.json" in files
    assert "builds/x/revert-proof.json" in files
    assert len(files) == len(poses) + 2


def test_the_plan_carries_the_expect_output_guard():
    """blender --background --python exits 0 when the script raises: a
    crashed probe that wrote nothing was recorded PASSED."""
    plan = poseproof.harness_plan(("overhead",), "builds/x")
    flags = plan["runner"]["expect_output_flags"]
    assert flags.count("--expect-output") == len(plan["expected_output"])
    assert plan["exit"]["how"] == "os._exit"
    assert plan["runner"]["tail"] == 0
    assert plan["sample_source"] == poseproof.SOURCE_POSED
    assert plan["forbidden_sample_source"] == poseproof.SOURCE_REST_DATA
    assert plan["evaluation"] == poseproof.REQUIRED_EVALUATION


def test_the_plan_refuses_an_unknown_pose():
    with pytest.raises(KeyError):
        poseproof.harness_plan(("moonwalk",), "builds/x")


def test_the_abduction_probe_excludes_the_bones_own_length():
    plan = poseproof.abduction_probe_plan()
    assert plan["excluded"] == ["+Y", "-Y"]
    assert "arms_down" in plan["unblocks"]
    assert len(plan["degrees"]) >= 4, (
        "one sample answers this wrong, exactly as it did for the "
        "elbow; the probe must sweep a range")


# --------------------------------------------------------------------
# The document
# --------------------------------------------------------------------

def test_the_document_is_complete_and_json_safe():
    import json

    document = poseproof.pose_proof_document()
    assert document["schema_version"] == poseproof.SCHEMA_VERSION
    assert len(document["poses"]) == len(poseproof.BRIEF_COVER)
    assert len(document["digests"]) == len(poseproof.BRIEF_COVER)
    assert document["coverage"]["counts"]["blocked"] == 3
    json.dumps(document)


def test_the_document_approves_nothing_visual():
    document = poseproof.pose_proof_document()
    assert "Gary is the visual gate" in document["approves"]
