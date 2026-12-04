"""Anatomy: segments and joints come from the contract dict, per side,
with no character and no millimetre in the module."""
from __future__ import annotations

import pytest

from factory.limbs import anatomy


def contract(**over):
    c = {
        "schema": "af-anatomy-contract/1",
        "hands": {
            "sides": ["Left", "Right"],
            "palm_bone": "{side}Hand",
            "digits": [
                {"name": "Thumb", "joints": ["Proximal", "Intermediate", "Distal"],
                 "physical": True, "bone_name": "{side}{name}{joint}"},
                {"name": "Index", "joints": ["Proximal", "Intermediate", "Distal"],
                 "physical": True, "bone_name": "{side}{name}{joint}"},
                {"name": "Ghost", "joints": ["Proximal"], "physical": False},
            ],
        },
        "arm_chains": [
            {"side": "Left", "shoulder": "LeftShoulder", "upper": "LeftUpperArm",
             "lower": "LeftLowerArm", "hand": "LeftHand"},
            {"side": "Right", "shoulder": "RightShoulder", "upper": "RightUpperArm",
             "lower": "RightLowerArm", "hand": "RightHand"},
        ],
    }
    c.update(over)
    return c


def test_segments_and_joints_from_contract():
    a = anatomy.from_contract(contract(), "Left", stations=(0.25, 0.5, 0.75))
    limbs = {s.name: s for s in a.limb_segments()}
    assert set(limbs) == {"upper_arm", "forearm", "hand"}
    assert limbs["upper_arm"].axis_bone == "LeftUpperArm"
    assert limbs["upper_arm"].hinge_bones == ("LeftUpperArm", "LeftLowerArm")
    assert limbs["forearm"].hinge_bones == ("LeftUpperArm", "LeftLowerArm")
    assert limbs["upper_arm"].stations == (0.25, 0.5, 0.75)
    assert a.joints["elbow"].bone == "LeftLowerArm"
    assert a.joints["elbow"].parent_bone == "LeftUpperArm"
    assert a.joints["wrist"].bone == "LeftHand"


def test_digits_are_physical_only_and_chain_proximal_to_distal():
    a = anatomy.from_contract(contract(), "Right")
    assert set(a.digits) == {"Thumb", "Index"}
    assert a.digits["Index"] == ("RightIndexProximal", "RightIndexIntermediate",
                                 "RightIndexDistal")
    seg = a.segments["Index/Intermediate"]
    assert seg.kind == anatomy.DIGIT
    assert seg.proximal_joint == "Index/Intermediate"
    assert seg.distal_joint == "Index/Distal"
    assert seg.hinge_bones == ("RightIndexProximal", "RightIndexIntermediate")
    assert a.segments["Index/Distal"].distal_joint == "Index/tip"
    assert a.segments["Index/Proximal"].hinge_bones == ("RightHand",
                                                        "RightIndexProximal")
    assert len(a.digit_segments()) == 6


def test_humanoid_convention_used_when_contract_has_no_chains():
    c = contract()
    del c["arm_chains"]
    a = anatomy.from_contract(c, "Left")
    assert a.joints["shoulder"].bone == "LeftUpperArm"
    assert a.segments["forearm"].axis_bone == "LeftLowerArm"


def test_contract_chain_overrides_convention():
    c = contract(arm_chains=[{"side": "Left", "upper": "L_arm", "lower": "L_fore",
                              "hand": "L_hand", "shoulder": "L_clav"}])
    a = anatomy.from_contract(c, "Left")
    assert a.segments["upper_arm"].axis_bone == "L_arm"
    assert a.segments["forearm"].hinge_bones == ("L_arm", "L_fore")
    with pytest.raises(anatomy.AnatomyError):
        anatomy.from_contract(c, "Right")       # chains exist, none for Right


def test_bones_required_and_check_rig():
    a = anatomy.from_contract(contract(), "Left")
    need = a.bones_required()
    assert {"LeftUpperArm", "LeftLowerArm", "LeftHand", "LeftIndexDistal",
            "LeftThumbProximal"} <= need
    assert "LeftShoulder" not in need          # shoulder bone bounds nothing here
    rig = need - {"LeftIndexDistal"}
    assert anatomy.check_rig(a, rig) == ["LeftIndexDistal"]


def test_garment_interfaces_are_carried_and_validated():
    c = contract(garment_interfaces=[
        {"name": "cuff", "side": "Left", "segment": "forearm",
         "station_fraction": 0.6},
        {"name": "other", "side": "Right", "segment": "forearm",
         "station_fraction": 0.1}])
    a = anatomy.from_contract(c, "Left")
    assert [g.name for g in a.garment_interfaces] == ["cuff"]
    assert a.garment_interfaces[0].station_fraction == 0.6
    bad = contract(garment_interfaces=[{"name": "x", "side": "Left",
                                        "segment": "tail", "station_fraction": 0.5}])
    with pytest.raises(anatomy.AnatomyError, match="unknown segment"):
        anatomy.from_contract(bad, "Left")
    bad2 = contract(garment_interfaces=[{"name": "x", "side": "Left",
                                         "segment": "forearm",
                                         "station_fraction": 1.5}])
    with pytest.raises(anatomy.AnatomyError, match="outside"):
        anatomy.from_contract(bad2, "Left")


def test_unlisted_side_and_empty_digit_are_refused():
    c = contract()
    c["hands"]["sides"] = ["Left"]
    with pytest.raises(anatomy.AnatomyError, match="side"):
        anatomy.from_contract(c, "Right")
    c = contract()
    c["hands"]["digits"][0]["joints"] = []
    with pytest.raises(anatomy.AnatomyError, match="no joints"):
        anatomy.from_contract(c, "Left")
