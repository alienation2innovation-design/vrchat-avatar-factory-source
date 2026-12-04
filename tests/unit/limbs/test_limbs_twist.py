"""factory.limbs.twist: helper placement and skin split derived from the rig,
on any avatar's scale and facing."""
from __future__ import annotations

import numpy as np
import pytest

from factory.limbs import twist as T


def rig(scale=1.0, left_x=1.0, bend_deg=20.0):
    """An A-posed arm pair, Z up, facing -Y when left is +X."""
    heads = {}
    for side, s in (("Left", left_x), ("Right", -left_x)):
        sh = np.array([s * 0.05, 0, 1.40]) * scale
        u = sh + np.array([s * 0.12, 0, 0]) * scale
        drop = np.radians(30)
        elbow = u + np.array([s * np.cos(drop), 0, -np.sin(drop)]) * 0.28 * scale
        a = drop + np.radians(bend_deg)
        # the forearm bends FORWARD (-Y) as well as down
        f = np.array([s * np.cos(a), -np.sin(np.radians(bend_deg)) * 0.3, -np.sin(a)])
        hand = elbow + f / np.linalg.norm(f) * 0.26 * scale
        heads.update({side + "Shoulder": sh, side + "UpperArm": u, side + "LowerArm": elbow, side + "Hand": hand})
    return heads


def test_names_sort_after_every_humanoid_child():
    for side in ("Left", "Right"):
        for name in T.helper_names(side).values():
            assert sorted([name, side + "LowerArm", side + "Hand", side + "UpperArm"])[-1] == name


def test_forearm_up_object_lies_on_the_hinge_and_is_carried_by_the_upper_arm():
    h = rig()
    p = T.plan(h, "Left")
    up = p["bones"]["ZLeftLowerArmTwistUp"]
    assert up["parent"] == "LeftUpperArm" and up["deform"] is False
    d = np.array(up["head"]) - h["LeftLowerArm"]
    hinge = np.array(p["measured"]["hinge"])
    assert abs(abs(d @ hinge) / np.linalg.norm(d) - 1.0) < 1e-9
    f = h["LeftHand"] - h["LeftLowerArm"]
    assert abs(d @ f) / (np.linalg.norm(d) * np.linalg.norm(f)) < 1e-9      # perpendicular to the forearm


def test_the_upper_arm_helper_is_swing_only_on_the_shoulder_with_no_up_object():
    """A fixed up line flips a ball joint (175 deg at arm.overhead, 7988c601)."""
    h = rig()
    p = T.plan(h, "Right")
    b = p["bones"]["ZRightUpperArmTwist"]
    assert b["parent"] == "RightShoulder" and np.allclose(b["head"], h["RightUpperArm"])
    assert "ZRightUpperArmTwistUp" not in p["bones"]
    c = {x["bone"]: x for x in p["constraints"]}["ZRightUpperArmTwist"]
    assert c["world_up"] == "none" and "up_object" not in c


def test_left_is_measured_so_a_mirrored_facing_mirrors_the_plan():
    a = T.plan(rig(left_x=1.0), "Left")
    b = T.plan(rig(left_x=-1.0), "Left")
    for k in a["bones"]:
        pa, pb = np.array(a["bones"][k]["head"]), np.array(b["bones"][k]["head"])
        assert np.allclose(pa * [-1, 1, 1], pb)


def test_the_plan_scales_with_the_avatar_no_absolute_dimension():
    a = T.plan(rig(scale=1.0), "Left")
    b = T.plan(rig(scale=0.37), "Left")
    for k in a["bones"]:
        assert np.allclose(np.array(a["bones"][k]["head"]) * 0.37, b["bones"][k]["head"])


def test_a_straight_bind_elbow_refuses_rather_than_inventing_a_hinge():
    with pytest.raises(T.TwistPlanError, match="straight"):
        T.plan(rig(bend_deg=0.0), "Left")


def test_constraints_name_source_and_up_object():
    p = T.plan(rig(), "Left")
    c = {x["bone"]: x for x in p["constraints"]}
    assert c["ZLeftLowerArmTwist"]["source"] == "LeftHand"
    assert c["ZLeftLowerArmTwist"]["up_object"] == "ZLeftLowerArmTwistUp"
    assert c["ZLeftUpperArmTwist"]["source"] == "LeftLowerArm" and c["ZLeftUpperArmTwist"]["world_up"] == "none"
    assert all(x["kind"] == "aim" for x in p["constraints"])


def test_the_split_keeps_mass_and_runs_helper_to_bone():
    h, b = T.split([1.0, 0.8, 0.5, 0.0], [0.0, 0.5, 1.0, 0.3])
    assert np.allclose(h + b, [1.0, 0.8, 0.5, 0.0])
    assert h[0] == 1.0 and b[2] == 0.5 and h[2] == 0.0
    assert np.allclose(T.station([[0, 0, -1], [0, 0, 0.5], [0, 0, 2]], [0, 0, 0], [0, 0, 1]), [0, 0.5, 1])
