"""Frames: the hinge is derived and SIGNED, never assumed; straight
chains are refused; the palm frame is a declared convention."""
from __future__ import annotations

import math

import numpy as np
import pytest

from factory.limbs import frames


def bent_arm(side_sign=1.0, bend_deg=30.0):
    """Shoulder at origin, upper arm along -Z, forearm bent by bend_deg
    toward +X (elbow at (0,0,-300)); the hand continues the forearm.
    `side_sign` mirrors the whole chain across X."""
    a = math.radians(bend_deg)
    shoulder = np.array([0.0, 0.0, 0.0])
    elbow = np.array([0.0, 0.0, -300.0])
    fore = np.array([math.sin(a), 0.0, -math.cos(a)]) * 260.0
    wrist = elbow + fore
    hand_tail = wrist + fore / 260.0 * 80.0
    flip = np.array([side_sign, 1.0, 1.0])
    return {"UpperArm": (shoulder * flip, elbow * flip),
            "LowerArm": (elbow * flip, wrist * flip),
            "Hand": (wrist * flip, hand_tail * flip)}


def test_rig_hinge_closes_the_joint_on_both_sides():
    for sign in (1.0, -1.0):
        b = bent_arm(sign)
        fr = frames.from_rig(b, "upper_arm", "L" if sign > 0 else "R",
                             "UpperArm", ("UpperArm", "LowerArm"), "LowerArm")
        assert fr.flexion_source == frames.RIG_HINGE
        assert fr.length == pytest.approx(300.0)
        assert abs(float(np.dot(fr.axis, fr.flexion))) < 1e-12
        assert abs(float(np.dot(fr.axis, fr.depth))) < 1e-12
        # the sign test: +10 deg about the hinge brings the wrist closer
        # to the shoulder, whichever side the chain mirrors to
        elbow, wrist = b["LowerArm"]
        shoulder = b["UpperArm"][0]
        probe = frames.rotate_about(wrist - elbow, fr.flexion,
                                    math.radians(10.0)) + elbow
        assert np.linalg.norm(probe - shoulder) < np.linalg.norm(wrist - shoulder)


def test_left_and_right_hinges_are_mirror_images_not_componentwise_copies():
    L = frames.from_rig(bent_arm(1.0), "upper_arm", "L", "UpperArm",
                        ("UpperArm", "LowerArm"), "LowerArm")
    R = frames.from_rig(bent_arm(-1.0), "upper_arm", "R", "UpperArm",
                        ("UpperArm", "LowerArm"), "LowerArm")
    # the chain bends in the XZ plane so both hinges are +-Y, and
    # mirroring across X flips which sign closes the joint
    assert np.allclose(L.flexion, -R.flexion)


def test_straight_chain_is_refused():
    with pytest.raises(frames.FrameError, match="straight chain"):
        frames.from_rig(bent_arm(1.0, bend_deg=1.0), "upper_arm", "L",
                        "UpperArm", ("UpperArm", "LowerArm"), "LowerArm")


def test_missing_bone_is_refused_not_defaulted():
    b = bent_arm()
    del b["LowerArm"]
    with pytest.raises(frames.FrameError, match="LowerArm"):
        frames.from_rig(b, "upper_arm", "L", "UpperArm",
                        ("UpperArm", "LowerArm"), "LowerArm")
    with pytest.raises(frames.FrameError, match="no hinge"):
        frames.from_rig(bent_arm(), "upper_arm", "L", "UpperArm", None)


def test_station_fractions_walk_the_axis():
    fr = frames.from_rig(bent_arm(), "upper_arm", "L", "UpperArm",
                         ("UpperArm", "LowerArm"), "LowerArm")
    assert np.allclose(fr.station_point(0.0), [0, 0, 0])
    assert np.allclose(fr.station_point(1.0), [0, 0, -300])
    assert fr.station_fraction([0, 0, -75]) == pytest.approx(0.25)
    assert frames.station_fractions(3) == (0.25, 0.5, 0.75)
    with pytest.raises(frames.FrameError):
        frames.station_fractions(0)


def test_landmarks_bend_plane_hinge_matches_rig_hinge():
    b = bent_arm()
    rig = frames.from_rig(b, "upper_arm", "L", "UpperArm",
                          ("UpperArm", "LowerArm"), "LowerArm")
    lm = frames.from_landmarks("upper_arm", "L", b["UpperArm"][0],
                               b["LowerArm"][0], bend_point=b["LowerArm"][0],
                               bend_distal_end=b["LowerArm"][1])
    assert lm.flexion_source == frames.LANDMARK_BEND_PLANE
    assert np.allclose(lm.flexion, rig.flexion)
    assert np.allclose(lm.depth, rig.depth)


def test_landmarks_fall_back_to_section_minor_axis_and_say_so():
    lm = frames.from_landmarks("forearm", "L", [0, 0, 0], [0, 0, 260],
                               section_minor_axis=[0.0, 1.0, 0.2])
    assert lm.flexion_source == frames.SOURCE_SECTION_MINOR_AXIS
    assert "assumption" in lm.notes
    assert np.allclose(lm.flexion, [0, 1, 0])          # projected off the axis
    # straight chain + minor axis: the refusal is recorded, the minor
    # axis is used
    lm2 = frames.from_landmarks("forearm", "L", [0, 0, 0], [0, 0, 260],
                                bend_point=[0, 0, 260], bend_distal_end=[0, 0, 340],
                                section_minor_axis=[1, 0, 0])
    assert lm2.flexion_source == frames.SOURCE_SECTION_MINOR_AXIS
    assert "bend_plane_refused" in lm2.notes


def test_landmarks_with_nothing_to_derive_a_hinge_from_are_refused():
    with pytest.raises(frames.FrameError, match="no hinge"):
        frames.from_landmarks("forearm", "L", [0, 0, 0], [0, 0, 260])


def test_minor_axis_along_the_limb_is_refused():
    with pytest.raises(frames.FrameError, match="10 degrees"):
        frames.from_landmarks("forearm", "L", [0, 0, 0], [0, 0, 260],
                              section_minor_axis=[0.05, 0.0, 1.0])


def test_palm_frame_from_registration():
    wrist = np.array([0.0, 0.0, 0.0])
    mcp = {"Index": [-30.0, 5.0, 90.0], "Middle": [-10.0, 5.0, 95.0],
           "Ring": [10.0, 5.0, 92.0], "Little": [30.0, 5.0, 85.0]}
    fr = frames.from_hand_registration("R", wrist, mcp)
    assert fr.flexion_source == frames.HAND_REGISTRATION
    assert fr.notes["mcp_order"] == ["Index", "Middle", "Ring", "Little"]
    # axis: wrist -> MCP centroid
    centroid = np.mean(list(mcp.values()), axis=0)
    assert np.allclose(fr.axis, centroid / np.linalg.norm(centroid))
    # Right hand: row runs Index -> Little, i.e. +X-ish, perpendicular to the axis
    assert fr.flexion[0] > 0.9
    assert abs(float(np.dot(fr.flexion, fr.axis))) < 1e-12
    # palm normal = axis x row: a right-handed third axis
    assert np.allclose(fr.depth, np.cross(fr.axis, fr.flexion))
    assert fr.notes["palm_normal_points"] == "out_of_palm"
    # Left hand, SAME geometry: the row is reversed so the palm normal still
    # points out of the palm -- the two hands are mirror images, not copies
    fl = frames.from_hand_registration("L", wrist, mcp)
    assert fl.flexion[0] < -0.9
    assert np.allclose(fl.depth, -fr.depth)
    assert "reversed for a Left hand" in fl.notes["row_convention"]
    assert fr.notes["mcp_row_rms_off_line"] < 6.0
    with pytest.raises(frames.FrameError, match="two MCP"):
        frames.from_hand_registration("L", wrist, {"Index": mcp["Index"]})


def test_transformed_frame_is_the_rigid_image():
    fr = frames.from_rig(bent_arm(), "upper_arm", "L", "UpperArm",
                         ("UpperArm", "LowerArm"), "LowerArm")
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    t = np.array([5.0, 6.0, 7.0])
    g = fr.transformed(R, t)
    assert np.allclose(g.origin, R @ fr.origin + t)
    assert np.allclose(g.axis, R @ fr.axis)
    assert np.allclose(g.flexion, R @ fr.flexion)
    assert g.length == fr.length
    assert g.notes["transformed"] is True
    assert set(g.to_json()) >= {"origin", "axis", "flexion", "depth", "length",
                                "flexion_source"}


def test_hand_frame_from_rig_uses_mcp_heads_and_excludes_the_thumb():
    bones = {"Hand": ([0.0, 0.0, 0.0], [0.0, 0.0, 90.0]),
             "ThumbProximal": ([-40.0, -20.0, 30.0], [-55.0, -30.0, 50.0]),
             "IndexProximal": ([-30.0, 5.0, 90.0], [-32.0, 5.0, 130.0]),
             "MiddleProximal": ([-10.0, 5.0, 95.0], [-10.0, 5.0, 140.0]),
             "RingProximal": ([10.0, 5.0, 92.0], [10.0, 5.0, 135.0]),
             "LittleProximal": ([30.0, 5.0, 85.0], [32.0, 5.0, 120.0])}
    digits = {"Thumb": ("ThumbProximal",), "Index": ("IndexProximal",),
              "Middle": ("MiddleProximal",), "Ring": ("RingProximal",),
              "Little": ("LittleProximal",)}
    fr = frames.hand_frame_from_rig(bones, "L", "Hand", digits)
    assert fr.notes["mcp_order"] == ["Index", "Middle", "Ring", "Little"]
    assert fr.notes["excluded_digits"] == ["Thumb"]
    direct = frames.from_hand_registration(
        "L", [0, 0, 0], {k: bones[k + "Proximal"][0]
                         for k in ("Index", "Middle", "Ring", "Little")})
    assert np.allclose(fr.axis, direct.axis)
    assert np.allclose(fr.flexion, direct.flexion)
    with pytest.raises(frames.FrameError, match="missing MCP"):
        frames.hand_frame_from_rig({k: v for k, v in bones.items()
                                    if k != "RingProximal"}, "L", "Hand", digits)
