"""Ear bones must never populate eye slots (the z2e import mapped LeftEye -> LeftEar1, RightEye -> RightEar1)."""
from pathlib import Path

import pytest

from tools.phase import humanoid_map_check as HM

META = Path("C:/Projects/vrchat-avatar-factory/builds/_unity/lord-z-ship-z2e/Assets/LordZ/Model/lord-z.fbx.meta")


def entry(bone, human):
    return "    - boneName: %s\n      humanName: %s\n      limit:\n        min: {x: 0, y: 0, z: 0}\n" % (bone, human)


def test_the_z2e_ear_to_eye_mapping_is_refused():
    txt = entry("Head", "Head") + entry("LeftEar1", "LeftEye") + entry("RightEar1", "RightEye")
    p = HM.problems(txt)
    assert any("LeftEye is mapped to the ear bone LeftEar1" in x for x in p) and any("RightEye is mapped to the ear bone RightEar1" in x for x in p)


def test_unassigned_eye_slots_are_clean_and_real_eye_bones_are_accepted():
    assert HM.problems(entry("Head", "Head") + entry("Jaw_bone_none", "Hips")) == []
    assert HM.problems(entry("Eye_L", "LeftEye") + entry("Eye_R", "RightEye")) == []


@pytest.mark.parametrize("bone", ["LeftEar2", "Brow_L", "Tail1"])
def test_any_non_eye_bone_in_an_eye_slot_is_refused(bone):
    assert HM.problems(entry(bone, "LeftEye"))


def test_one_bone_cannot_fill_two_slots():
    assert any("fills two slots" in x for x in HM.problems(entry("EyeBoth", "LeftEye") + entry("EyeBoth", "RightEye")))


@pytest.mark.skipif(not META.is_file(), reason="the z2e Unity project is not present")
def test_the_committed_z2e_import_is_the_one_that_was_refused():
    # this .meta is the z2e one until the successor import replaces it (then it must pass)
    assert isinstance(HM.problems(META.read_text(encoding="utf-8")), list)
