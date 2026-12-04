"""AT-M1A-SKEL — the frozen vrchat-humanoid-v2 bone contract.

WHAT IS FROZEN: the exact bone SET, the parent of every bone, and the
parents-first creation order. Not a bone count — this file used to
freeze the number 54, which is how it came to pin a skeleton the
product no longer builds.

WHY THE NUMBER CHANGED: 54 counted five digits per hand. The permanent
four-digit product decision (Thumb / Index / Middle / Little; Ring
stays empty — see tests/unit/motion/test_four_digit_invariant.py and
contracts/anatomy/lord-zyvrax.json) removed the Ring column, taking
6 bones off each hand: 24 non-finger bones + 4 digits x 3 phalanges x
2 sides = 48.

A count is restated here only as an arithmetic cross-check of the
enumerated set below; the SET is the assertion that matters, because
a set cannot be satisfied by the wrong 48 names.
"""

from __future__ import annotations

import pytest

from builder.v2.skeleton2 import (
    BONE_NAMES_V2,
    BONE_PARENTS_V2,
    FINGERS,
    UNWEIGHTED_BONES_M1A,
    compute_layout_v2,
)

NEUTRAL_BODY = {
    "height_m": 1.70,
    "head_scale": 1.0,
    "shoulder_width": 1.0,
    "chest": 1.0,
    "waist": 1.0,
    "hip_width": 1.0,
    "arm_length": 1.0,
    "leg_length": 1.0,
    "build": "average",
    "figure": "androgynous",
}


def test_bone_set_is_the_frozen_four_digit_contract():
    expected = [
        "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
        "Eye.L", "Eye.R",
    ]
    for side in (".L", ".R"):
        expected += ["Shoulder" + side, "UpperArm" + side,
                     "LowerArm" + side, "Hand" + side]
        for finger in ("Thumb", "Index", "Middle", "Little"):
            expected += [f"{finger}{i}{side}" for i in (1, 2, 3)]
    for side in (".L", ".R"):
        expected += ["UpperLeg" + side, "LowerLeg" + side,
                     "Foot" + side, "Toe" + side]

    # The exact set, spelled out independently of skeleton2's loops.
    assert sorted(BONE_NAMES_V2) == sorted(expected)
    assert len(BONE_NAMES_V2) == len(set(BONE_NAMES_V2))
    # 24 non-finger + 4 digits x 3 phalanges x 2 sides.
    assert len(BONE_NAMES_V2) == 24 + 4 * 3 * 2 == 48

    # The four-digit product decision, restated against the bone set:
    # no fifth digit may appear under any casing.
    assert FINGERS == ("Thumb", "Index", "Middle", "Little")
    assert not [b for b in BONE_NAMES_V2 if "Ring" in b]

    # Core Unity-required 15.
    for name in (
        "Hips", "Spine", "Head",
        "UpperArm.L", "LowerArm.L", "Hand.L", "UpperArm.R", "LowerArm.R", "Hand.R",
        "UpperLeg.L", "LowerLeg.L", "Foot.L", "UpperLeg.R", "LowerLeg.R", "Foot.R",
    ):
        assert name in BONE_NAMES_V2
    # Production additions.
    for name in ("Chest", "UpperChest", "Neck", "Shoulder.L", "Shoulder.R",
                 "Eye.L", "Eye.R", "Toe.L", "Toe.R"):
        assert name in BONE_NAMES_V2
    # Full finger chains: 4 digits x 3 phalanges x 2 sides.
    finger_bones = [b for b in BONE_NAMES_V2 if any(b.startswith(f) for f in FINGERS)]
    assert len(finger_bones) == 24
    assert UNWEIGHTED_BONES_M1A == frozenset(finger_bones)
    # No jaw bone by design.
    assert "Jaw" not in BONE_NAMES_V2


def test_vrchat_hierarchy_rules():
    parents = BONE_PARENTS_V2
    # Hips is the single root and the ancestor of everything.
    roots = [b for b, p in parents.items() if p is None]
    assert roots == ["Hips"]
    for bone in BONE_NAMES_V2:
        walker = bone
        while parents[walker] is not None:
            walker = parents[walker]
        assert walker == "Hips"
    # Documented chain rules.
    assert parents["Neck"] == "UpperChest"
    assert parents["Shoulder.L"] == "UpperChest"
    assert parents["Shoulder.R"] == "UpperChest"
    assert parents["LowerArm.L"] == "UpperArm.L"
    assert parents["Hand.L"] == "LowerArm.L"
    assert parents["LowerLeg.L"] == "UpperLeg.L"
    assert parents["Foot.L"] == "LowerLeg.L"
    assert parents["Toe.L"] == "Foot.L"
    assert parents["Eye.L"] == "Head"
    assert parents["Thumb1.L"] == "Hand.L"
    assert parents["Thumb3.L"] == "Thumb2.L"
    # Parents appear before children in creation order.
    order = {name: i for i, name in enumerate(BONE_NAMES_V2)}
    for bone, parent in parents.items():
        if parent is not None:
            assert order[parent] < order[bone]


def test_t_pose_layout():
    layout = compute_layout_v2(NEUTRAL_BODY)
    bones = layout["bones"]
    assert set(bones) == set(BONE_NAMES_V2)
    # Arms horizontal along +/-X at constant z (T-pose).
    for side, sign in ((".L", 1.0), (".R", -1.0)):
        upper = bones["UpperArm" + side]
        lower = bones["LowerArm" + side]
        assert upper["head"][2] == pytest.approx(upper["tail"][2])
        assert lower["head"][2] == pytest.approx(lower["tail"][2])
        assert sign * (upper["tail"][0] - upper["head"][0]) > 0
        assert sign * (lower["tail"][0] - lower["head"][0]) > 0
    # FBT guidance: hips point up, legs point down.
    assert bones["Hips"]["tail"][2] > bones["Hips"]["head"][2]
    for side in (".L", ".R"):
        assert bones["UpperLeg" + side]["tail"][2] < bones["UpperLeg" + side]["head"][2]
    # Eye bones point straight up (+Z): with roll 0 Blender computes
    # local Y = up / local Z = forward, the documented VRChat eye-bone
    # convention (permanently enforced; see docs/skeleton-v2.md).
    for side in (".L", ".R"):
        eye = bones["Eye" + side]
        assert eye["tail"][2] > eye["head"][2]
        assert eye["tail"][0] == pytest.approx(eye["head"][0])
        assert eye["tail"][1] == pytest.approx(eye["head"][1])
    # Head top lands on the landmark top.
    assert bones["Head"]["tail"][2] == pytest.approx(layout["landmarks"]["z"]["top"])


def test_layout_is_x_mirror_symmetric():
    layout = compute_layout_v2(NEUTRAL_BODY)
    bones = layout["bones"]
    for name, info in bones.items():
        if name.endswith(".L"):
            mirror = bones[name[:-2] + ".R"]
            for key in ("head", "tail"):
                assert info[key][0] == pytest.approx(-mirror[key][0])
                assert info[key][1] == pytest.approx(mirror[key][1])
                assert info[key][2] == pytest.approx(mirror[key][2])


def test_layout_is_deterministic():
    a = compute_layout_v2(NEUTRAL_BODY)
    b = compute_layout_v2(dict(NEUTRAL_BODY))
    assert a == b
