"""What pose Unity takes as this humanoid's T-pose reference.

Gary wore the published Quest build and the arms did not track. The
Blender side (`q10`) found a modelled A-pose -- UpperArm 23.084 degrees
below horizontal -- but that alone proves nothing about Unity, because
Unity's humanoid system is allowed to derive its own reference. The FBX
importer has an Enforce T-Pose step that does exactly that.

This factory does not use that path. `Assemble.BuildHumanoid` calls
`AvatarBuilder.BuildHumanAvatar` with a `HumanDescription.skeleton`
captured straight from the imported local transforms, and that call
runs no alignment of its own.

A PREMISE I GOT WRONG. The first version of this probe zeroed every
muscle and asserted the arms should come out horizontal. Measured
across the two rest poses this rig has actually had:

    rest -23.084 deg  ->  neutral -57.194   (offset 34.11)
    rest   0.000 deg  ->  neutral -37.192   (offset 37.19)

Unity's all-zero muscle pose is a RELAXED pose, not a T-pose: it tracks
the rest pose at a roughly fixed ~35 degree offset. "Neutral is
horizontal" was never the right question and would have failed every
correctly-configured avatar.

WHAT THOSE TWO ROWS DO ESTABLISH, and it is the point: the neutral
MOVED when the rest pose moved. Unity takes the supplied rest pose as
its T-pose reference, so an A-posed rig tells Unity a 23-degree droop
is the reference and every retargeted animation and IK solve is offset
by it.

So the gates are on the REST pose, and the twist is the sharpest of
them: a T-posed arm has spent none of its twist range and measures
0.0000. The published build measured -0.5268 -- over half of it gone
before any animation played, which is how the wrist arrived rotated,
and is a contributor to "the hands do not work" independent of the
thumb-slot finding in `test_hands.py`.
"""
import json
from pathlib import Path

import cshelpers
import pytest

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"
EVIDENCE = REPO / "builds" / "_avatar" / "lord-zyvrax"


def _from(path: Path) -> dict:
    if not path.is_file():
        pytest.skip(f"no measurement at {path.name} on this machine")
    report = json.loads(path.read_text(encoding="utf-8"))
    facts = report.get("rig_pose")
    if not facts or not facts.get("checked"):
        pytest.skip("the rig pose was not measured in this report")
    return facts


def _rig_pose(platform: str = "pc") -> dict:
    """The CURRENT build's measurement.

    PC is the default platform and its evidence carries no platform
    suffix -- `assemble-report.json`, not `assemble-pc-report.json`.
    Getting that wrong skipped every gate on the corrected build while
    still reporting green.
    """
    name = ("assemble-report.json" if platform == "pc"
            else f"assemble-{platform}-report.json")
    return _from(EVIDENCE / name)


def _published() -> dict:
    """THE PRESERVED DEFECT. The Android build Gary actually wore,
    kept beside the live report so the correction has something to be
    measured against. Re-running assemble overwrites the live file;
    this one is never regenerated."""
    return _from(EVIDENCE / "assemble-android-report.PRE-TPOSE.json")


def _worst_twist(facts: dict) -> float:
    twists = [abs(v) for k, v in facts["rest_arm_muscles"].items()
              if "Twist" in k]
    assert twists, facts["rest_arm_muscles"]
    return max(twists)


# --- the probe is honest about what it does --------------------------

def test_the_probe_asks_unity_for_its_own_neutral():
    """Zeroing every muscle is what exposed the offset. Reading the
    rest pose back alone would only report what the FBX already said."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "pose.muscles[i] = 0f" in code
    assert "SetHumanPose" in code and "GetHumanPose" in code


def test_the_probe_puts_the_scene_back():
    """A forensic probe that leaves the avatar posed would ship its own
    measurement into the build."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "savedPos" in code and "savedRot" in code
    assert "finally" in code


def test_the_probe_runs_on_every_assemble():
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    assert "RigPoseFacts(root" in code


def test_the_neutral_is_recorded_but_not_judged():
    """THE CORRECTED PREMISE. Unity's zero-muscle pose is relaxed, not
    a T-pose, so gating on it would fail correct avatars. It is kept as
    an observation because it is what proved the reference follows the
    rig."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "neutral_arm_from_horizontal_deg" in code
    assert "rest_is_t_pose" in code and "rest_twist_centred" in code
    assert "neutral_is_t_pose" not in code, (
        "gating on the neutral was the wrong test and must not return")


def test_the_thresholds_are_not_tuned_to_this_avatar():
    """T-pose versus this A-pose is 23 degrees apart, not 2. A tight
    tolerance here would fail avatars that are actually fine."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "RestArmToleranceDeg" in code
    assert "RestTwistTolerance" in code
    assert "57.194" not in code and "23.084" not in code


# --- the negative control: what shipped ------------------------------

def test_the_published_rig_did_not_rest_in_a_t_pose():
    """A gate that cannot fail on the known-bad build is not a gate."""
    rest = _published()["rest_arm_from_horizontal_deg"]
    assert abs(rest["LeftUpperArm"]) > 15.0, rest
    assert abs(rest["RightUpperArm"]) > 15.0, rest


def test_the_published_arm_twist_spent_over_half_its_range():
    assert _worst_twist(_published()) > 0.4


def test_the_published_defect_was_symmetric():
    """Left and right read identically, so what was wrong with the arms
    was the rig's pose -- not the asymmetric source mesh that carries
    the Middle-Little web."""
    facts = _published()
    rest = facts["rest_arm_from_horizontal_deg"]
    assert rest["LeftUpperArm"] == rest["RightUpperArm"], rest
    neutral = facts["neutral_arm_from_horizontal_deg"]
    assert neutral["LeftUpperArm"] == neutral["RightUpperArm"], neutral


def test_the_neutral_moved_when_the_rest_pose_moved():
    """THE MEASUREMENT THAT PROVES UNITY FOLLOWS THE RIG, and so that
    an A-posed rig really does mis-set the reference. -57.194 before,
    -37.192 after, for a 23.084-degree change in the rest pose."""
    before = _published()["neutral_arm_from_horizontal_deg"]
    after = _rig_pose()["neutral_arm_from_horizontal_deg"]
    moved = abs(after["LeftUpperArm"] - before["LeftUpperArm"])
    assert moved > 10.0, (before, after)


# --- the correction ---------------------------------------------------

def test_the_corrected_rig_rests_in_a_t_pose():
    """`c1_tpose` re-rests the rig at source and `c3_promote` makes it
    the master every downstream stage reads."""
    facts = _rig_pose()
    assert facts["rest_is_t_pose"] is True, facts[
        "rest_arm_from_horizontal_deg"]
    assert facts["rest_upper_arm_worst_deg"] < 5.0, facts


def test_the_corrected_arm_has_spent_none_of_its_twist():
    """-0.5268 before, 0.0000 after. This is the half of the arm
    finding that also reaches the hands."""
    facts = _rig_pose()
    assert facts["rest_twist_centred"] is True, facts["rest_arm_muscles"]
    assert _worst_twist(facts) < 0.1, facts["rest_arm_muscles"]


def test_down_up_and_front_back_are_not_expected_to_be_zero():
    """Unity's muscle origin is its RELAXED pose, so a correct T-pose
    sits ~0.4 / ~0.3 away from it. Asserting these to zero would be the
    same premise error as gating on the neutral."""
    facts = _rig_pose()
    muscles = facts["rest_arm_muscles"]
    assert any(abs(v) > 0.2 for k, v in muscles.items()
               if "Twist" not in k), muscles


# --- from rest-only to a sweep ---------------------------------------

def test_the_probe_drives_the_arms_through_their_range():
    """Everything else in this file is measured in ONE pose, and it is
    the pose the rig was modelled in. That is the same blind spot the
    source side had: the two vertices that flew 183.5mm and 163.4mm
    were perfectly still at rest, and only moved when the rest pose
    itself changed.
    """
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "ArmRangeSweep" in code
    assert "_worst_flexion_deg" in code


# --- the sweep that reported a constant and called it a range --------
#
# THE DEFECT THESE FOUR CONTROL. Five of the seven muscle groups
# reported EXACTLY +/-35.538 degrees of travel, and 35.538 is
# `neutral_offset_from_rest_deg` -- the gap between Unity's relaxed
# pose and the T-pose. So the elbow ("Forearm Stretch") and the wrist
# reported the same number as each other, and neither number was a
# range. `measured: true` the whole time.

def test_the_sweep_restores_the_rest_body_rotation():
    """`bodyRotation = Quaternion.identity` in the sweep threw away
    the T-pose baseline and injected a constant ~35 degrees into every
    group's reading."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "restBodyRotation" in code
    sweep = code[code.index("private static JsonObj ArmRangeSweep"):]
    assert "pose.bodyRotation = restBodyRotation;" in sweep
    assert "pose.bodyRotation = Quaternion.identity;" not in sweep, (
        "the sweep is posing from identity again")


def test_the_sweep_baseline_is_taken_from_the_rest_pose():
    """The neutral measurement leaves the transforms in Unity's
    relaxed pose. The sweep captured its `restAngles` afterwards and
    nothing had restored them, so every travel was measured from the
    wrong zero."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    sweep = code[code.index("private static JsonObj ArmRangeSweep"):]
    restored = sweep.index("handler.SetHumanPose(ref pose)")
    baseline = sweep.index("restAngles = ArmAngles(animator)")
    assert restored < baseline, (
        "the baseline is captured before the rest pose is restored")


def test_travel_is_reported_per_bone_and_never_maxed_across_the_arm():
    """`Mathf.Max` over all four arm bones meant a forearm-only group
    reported whatever the upper arm happened to be doing."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    sweep = code[code.index("private static JsonObj ArmRangeSweep"):]
    assert "_bones" in sweep
    assert "foreach (var bone in SweepBones)" in sweep
    assert "travel = Mathf.Max(travel" not in sweep


def test_the_sweep_measures_joint_flexion_and_axial_roll():
    """Angle-from-horizontal is a world-space scalar. It is nearly
    blind to twist -- a forearm rotating about its own length does not
    change height -- and to elbow bend in a T-pose, which happens IN
    the horizontal plane. Those are exactly the two joints that
    reported a constant."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "JointFlexionDeg" in code
    assert "AxialRollDeg" in code
    assert "Vector3.Angle(incoming, outgoing)" in code
    assert "flexion_deg" in code and "axial_roll_deg" in code


def test_the_wrist_is_actually_in_the_swept_set():
    """`Hand Down-Up` and `Hand In-Out` were being swept while the
    hand bones were not in the measured set at all, so those two rows
    could only ever report another bone's number."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    swept = code[code.index("SweepBones ="):]
    swept = swept[:swept.index("};")]
    assert "LeftHand" in swept and "RightHand" in swept


def test_the_sweep_measures_displacement_from_rest():
    """Unity's all-zero muscle pose is a RELAXED pose. Measuring
    against an assumed absolute is the premise error this file's own
    header already records once."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "restMuscleValues" in code
    assert "displacement FROM REST" in code


def test_the_rest_muscles_are_captured_before_anything_is_driven():
    """The neutral measurement zeroes every muscle IN PLACE, so a
    sweep reading `pose.muscles` afterwards would compare the rig
    against zero rather than against its own rest."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    captured = code.index("restMuscleValues = ")
    zeroed = code.index("pose.muscles[i] = 0f")
    assert captured < zeroed


def test_symmetry_is_measured_under_load_too():
    """The rest-pose mirror check has always passed at 0.00000 on this
    rig -- which is what proved the asymmetric spike could not be the
    skeleton -- and says nothing whatever about a posed arm."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "MirrorGap" in code
    assert "worst_mirror_gap_deg" in code


def test_a_muscle_group_this_unity_does_not_name_is_said_not_skipped():
    """Silence would read as a pass."""
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    assert "no muscle of this name exists in" in code


def test_the_sweep_restores_the_rest_pose_before_returning():
    code = cshelpers.code_only(BRIDGE / "RigPose.cs")
    tail = code[code.index("ArmRangeSweep("):]
    assert "pose.muscles[i] = restMuscles[i];" in tail
