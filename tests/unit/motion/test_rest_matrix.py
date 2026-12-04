"""limb-runtime-2: the REST MATRIX.

Gary's review of limb-runtime-1: "Do not call the existing bodyRotation-reset
sweep untouched neutral. Separate: imported bind; Get/SetHumanPose with
muscles, bodyPosition and bodyRotation preserved; zero-muscle neutral;
deliberately driven poses." On e98e90a6 the sweep's `unity.rest` step left
UpperArm 45.6 deg and LowerArm 61.3 deg from the imported bind about their own
axes, with the Hand unchanged, and nothing separated its ingredients.

The probe now applies four labelled cases and the reader
(`handprobe.rest_matrix`) reports, per arm bone per case, the rotation from
`bind.imported`, its axis against the bone's own axis, the head displacement
and the HumanPose applied. These tests drive the reader on a SYNTHETIC dump
with known answers, and pin the probe's side of the contract by text.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from factory.motion import handprobe as H

REPO = Path(__file__).resolve().parents[3]
PROBE_CS = REPO / "unity" / "bridge" / "MotionProbe.cs"

BONES = ["Hips", "LeftUpperArm", "LeftLowerArm", "LeftHand", "LeftMiddleProximal",
         "RightUpperArm", "RightLowerArm", "RightHand"]
# the left arm runs along +x, the right along -x, both at shoulder height
HEADS = {"Hips": (0.0, 1.0, 0.0),
         "LeftUpperArm": (0.20, 1.4, 0.0), "LeftLowerArm": (0.45, 1.4, 0.0), "LeftHand": (0.70, 1.4, 0.0),
         "LeftMiddleProximal": (0.78, 1.4, 0.0),
         "RightUpperArm": (-0.20, 1.4, 0.0), "RightLowerArm": (-0.45, 1.4, 0.0), "RightHand": (-0.70, 1.4, 0.0)}
IDENTITY = (0.0, 0.0, 0.0, 1.0)


def _about(axis, deg):
    h = math.radians(deg) / 2.0
    s = math.sin(h)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h))


def _row(source, rotations=None, shifts=None, **label):
    rotations, shifts = rotations or {}, shifts or {}
    T = []
    for b in BONES:
        p = HEADS[b]
        d = shifts.get(b, (0.0, 0.0, 0.0))
        q = rotations.get(b, IDENTITY)
        T.append([p[0] + d[0], p[1] + d[1], p[2] + d[2], q[0], q[1], q[2], q[3]])
    return dict(label, source=source, root=[0, 0, 0, 0, 0, 0, 1], transforms=T)


def _human_pose(**arm):
    muscles = {"%s %s" % (s, m): 0.0 for s in ("Left", "Right") for m in H.ARM_MUSCLE_SUFFIXES}
    muscles.update(arm)
    return {"body_position": [0, 0.98, 0.01], "body_rotation": "0,0,0,1", "muscle_count": 95,
            "arm_muscles": muscles}


X = (1.0, 0.0, 0.0)
Z = (0.0, 0.0, 1.0)
SLOTS = {s: s for s in H.ARM_CHAIN_SLOTS}


def _dump():
    """bind: identity everywhere. preserved: unchanged. bodyrotation_reset:
    UpperArm 45.6 and LowerArm 61.3 deg about x (the left arm's own axis), the
    LowerArm head 9 mm up, Hand unchanged. zero_muscles: UpperArm 30 deg about
    z (a pure bend). The sweep's unity.rest row equals case 3."""
    reset = {"rotations": {"LeftUpperArm": _about(X, 45.6), "LeftLowerArm": _about(X, 61.3)},
             "shifts": {"LeftLowerArm": (0.0, 0.009, 0.0)}}
    return {"schema": H.POSE_TRANSFORMS_SCHEMA, "probe_version": H.PROBE_VERSION,
            "bones": [{"name": b, "path": "Armature/" + b} for b in BONES],
            "poses": [
                _row("rest", case="bind.imported", what="as loaded"),
                _row("rest_matrix", case="roundtrip.preserved", order=2, what="get/set preserved",
                     human_pose_applied=_human_pose(**{"Left Arm Twist In-Out": -0.42}), arm_chain_slots=SLOTS),
                _row("rest_matrix", case="roundtrip.bodyrotation_reset", order=3, what="get, reset, set",
                     human_pose_applied=_human_pose(**{"Left Arm Twist In-Out": -0.42}), arm_chain_slots=SLOTS,
                     **reset),
                _row("rest_matrix", case="neutral.zero_muscles", order=4, what="get, zero, set",
                     human_pose_applied=_human_pose(), arm_chain_slots=SLOTS,
                     rotations={"LeftUpperArm": _about(Z, 30.0)}),
                _row("sweep", sweep="unity.rest", case="roundtrip.bodyrotation_reset", **reset),
                _row("sweep", sweep="arm.forward", case="driven.bodyrotation_reset",
                     rotations={"LeftUpperArm": _about(Z, 80.0)}),
            ]}


def test_the_reader_separates_the_four_cases_per_bone():
    m = H.rest_matrix(_dump())
    assert m["missing_cases"] == []
    assert m["cases_in_order"] == list(H.REST_MATRIX_CASES)
    c = m["cases"]
    # 1. the bind is the dump's rest row, zero against itself, no handler
    assert c["bind.imported"]["row"] == "rest" and c["bind.imported"]["handler_calls"] == 0
    assert all(b["delta_deg"] == 0.0 and b["head_moved_mm"] == 0.0 for b in c["bind.imported"]["bones"].values())
    # 2. the preserved round trip moved nothing
    assert all(b["delta_deg"] == 0.0 for b in c["roundtrip.preserved"]["bones"].values())
    # 3. the reset put the roll on UpperArm and LowerArm, about their own axes
    r = c["roundtrip.bodyrotation_reset"]["bones"]
    assert math.isclose(r["LeftUpperArm"]["delta_deg"], 45.6, abs_tol=1e-3)
    assert math.isclose(r["LeftLowerArm"]["delta_deg"], 61.3, abs_tol=1e-3)
    assert math.isclose(r["LeftUpperArm"]["roll_fraction"], 1.0, abs_tol=1e-6)
    assert math.isclose(r["LeftLowerArm"]["roll_fraction"], 1.0, abs_tol=1e-6)
    assert math.isclose(r["LeftLowerArm"]["head_moved_mm"], 9.0, abs_tol=1e-6)
    assert r["LeftHand"]["delta_deg"] == 0.0 and r["LeftHand"]["axis"] is None
    assert r["RightUpperArm"]["delta_deg"] == 0.0
    assert r["LeftUpperArm"]["bone_axis_source"] == "head -> LeftLowerArm head"
    assert r["LeftHand"]["bone_axis_source"] == "head -> LeftMiddleProximal head"
    # 4. the zero-muscle neutral bent the UpperArm: a rotation with NO roll
    z = c["neutral.zero_muscles"]["bones"]["LeftUpperArm"]
    assert math.isclose(z["delta_deg"], 30.0, abs_tol=1e-3) and math.isclose(z["roll_fraction"], 0.0, abs_tol=1e-6)


def test_the_recorded_human_pose_travels_with_each_case():
    c = H.rest_matrix(_dump())["cases"]
    assert c["roundtrip.preserved"]["human_pose"]["arm_muscles"]["Left Arm Twist In-Out"] == -0.42
    assert c["neutral.zero_muscles"]["human_pose"]["arm_muscles"]["Left Arm Twist In-Out"] == 0.0
    assert c["roundtrip.preserved"]["human_pose"]["body_rotation"] == "0,0,0,1"
    assert set(c["roundtrip.preserved"]["human_pose"]["arm_muscles"]) == {
        "%s %s" % (s, m) for s in ("Left", "Right") for m in H.ARM_MUSCLE_SUFFIXES}
    assert c["bind.imported"]["human_pose"] is None      # no handler existed: nothing is invented


def test_unity_rest_is_checked_against_case_3_not_assumed_to_be_it():
    d = _dump()
    m = H.rest_matrix(d)
    assert m["cases"]["sweep.unity.rest"]["labelled_case"] == "roundtrip.bodyrotation_reset"
    assert m["unity_rest_vs_bodyrotation_reset_max_deg"] == 0.0
    # a sweep whose rest step differed from the matrix's case 3 is reported, not hidden
    row = next(p for p in d["poses"] if p.get("sweep") == "unity.rest")
    i = BONES.index("LeftLowerArm")
    row["transforms"][i][3:7] = list(_about(X, 50.0))
    assert math.isclose(H.rest_matrix(d)["unity_rest_vs_bodyrotation_reset_max_deg"], 11.3, abs_tol=1e-3)


def test_an_older_dump_without_the_matrix_lists_the_missing_cases_and_measures_the_rest_step():
    d = _dump()
    d["poses"] = [p for p in d["poses"] if p["source"] != "rest_matrix"]
    m = H.rest_matrix(d)
    assert m["missing_cases"] == ["roundtrip.preserved", "roundtrip.bodyrotation_reset", "neutral.zero_muscles"]
    assert m["unity_rest_vs_bodyrotation_reset_max_deg"] is None
    # without the probe's slot mapping the slot names themselves are looked up
    assert m["arm_chain_slots"]["LeftLowerArm"] == "LeftLowerArm"
    assert math.isclose(m["cases"]["sweep.unity.rest"]["bones"]["LeftLowerArm"]["delta_deg"], 61.3, abs_tol=1e-3)


def test_a_bone_the_dump_lacks_is_unmeasured_and_a_hand_without_digits_takes_its_parent_axis():
    d = _dump()
    keep = [b for b in BONES if b not in ("LeftMiddleProximal", "RightHand")]
    idx = [BONES.index(b) for b in keep]
    d["bones"] = [d["bones"][i] for i in idx]
    for p in d["poses"]:
        p["transforms"] = [p["transforms"][i] for i in idx]
    r = H.rest_matrix(d)["cases"]["roundtrip.bodyrotation_reset"]["bones"]
    assert r["RightHand"]["status"] == "UNMEASURED"
    assert r["LeftHand"]["bone_axis_source"].startswith("LeftLowerArm head -> Hand head")


def test_rotation_delta_is_the_world_delta_with_the_shortest_angle():
    deg, axis = H.rotation_delta(IDENTITY, _about(X, 61.3))
    assert math.isclose(deg, 61.3, abs_tol=1e-9) and math.isclose(axis[0], 1.0, abs_tol=1e-9)
    # the same rotation written with the negated quaternion is the same rotation
    q = _about(X, 61.3)
    deg2, axis2 = H.rotation_delta(IDENTITY, tuple(-v for v in q))
    assert math.isclose(deg2, 61.3, abs_tol=1e-9) and math.isclose(axis2[0], 1.0, abs_tol=1e-9)
    # a bind that is itself rotated: the delta is measured FROM it, in world
    deg3, _ = H.rotation_delta(_about(Z, 20.0), _about(Z, 20.0))
    assert deg3 == 0.0
    deg4, axis4 = H.rotation_delta(_about(Z, 20.0), _about(Z, 50.0))
    assert math.isclose(deg4, 30.0, abs_tol=1e-9) and math.isclose(axis4[2], 1.0, abs_tol=1e-9)


@pytest.mark.parametrize("bad", [{"schema": "af-unity-runtime-mesh/1"}, {}, None])
def test_another_schema_is_refused(bad):
    with pytest.raises(H.HandPlanError):
        H.rest_matrix(bad)


def test_two_rest_rows_are_refused_rather_than_picked_between():
    d = _dump()
    d["poses"].append(_row("rest"))
    with pytest.raises(H.HandPlanError, match="2 `rest` rows"):
        H.rest_matrix(d)


def test_the_probe_applies_the_matrix_before_any_other_handler_and_labels_every_pose():
    code = PROBE_CS.read_text(encoding="utf-8")
    for case in H.REST_MATRIX_CASES:
        assert '"%s"' % case in code, case
    assert '"driven.bodyrotation_reset"' in code
    # the matrix runs right after the two rest rows and before PinchFacts, the
    # first other place a HumanPoseHandler is constructed
    order = [code.index("BeginRuntimeMesh(root, animator, plan);"),
             code.index('report.Set("rest_matrix", RestMatrixFacts(root, animator));'),
             code.index('report.Set("pinch", PinchFacts(')]
    assert order == sorted(order)
    # bind.imported is the rest row, referenced not duplicated
    assert re.search(r'\.Set\("source", "rest"\)\s*\.Set\("case", CaseBindImported\)', code)
    assert '.Set("duplicated", false)' in code
    # the sweep's rest step is labelled as case 3 and every sweep pose carries a case
    assert "driven == 0 ? CaseRoundtripBodyRotationReset" in code
    assert code.count('.Set("case", stepCase)') == 3          # both dumps and the report row
    # every case is restored to the bind before the next
    assert code.count("snapshot.Restore();") == 2             # after each case, and in finally
    # what the handler believes the bind is, and each case's own HumanPose
    for key in ("handler_reads_bind_as", "human_pose_applied", "human_pose_read_back", "body_position",
                "body_rotation", "arm_muscles"):
        assert '"%s"' % key in code, key
    for m in H.ARM_MUSCLE_SUFFIXES:
        assert '"%s"' % m in code, m
