"""The Unity motion probe must not be able to measure nothing again.

WHAT HAPPENED. `unity/bridge/MotionProbe.cs` drove its two hand poses by
selecting every muscle whose Unity name contains the substring
``"Finger"``. Unity names its finger muscles per digit -- ``"Left Index 1
Stretched"``, ``"Left Thumb Spread"`` -- and **not one of the 95 contains
the word "Finger"**. So both hand steps selected the empty set, drove
nothing, left every landmark at the rest pose, and the probe returned
PASS with no errors and no warnings.

That is the campaign's central disease in its purest form: the only
instrument that could have seen a thumb move had never moved a finger,
and it said PASS every time it was asked.

These tests are read against COMMITTED EVIDENCE from a real Unity run
(`docs/r14/evidence/z15-unity-motion/hand-sweep.json`), not against a
stand-in. A stand-in cannot have this bug, which is exactly why the bug
survived: the failure lived in the names Unity actually uses.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = (REPO_ROOT / "docs" / "r14" / "evidence" / "z15-unity-motion"
            / "hand-sweep.json")
PROBE_CS = REPO_ROOT / "unity" / "bridge" / "MotionProbe.cs"

#: The digits Lord Zyvrax has. Ring is absent BY DESIGN.
FOUR_DIGITS = ("Thumb", "Index", "Middle", "Little")

#: The hand poses Gary requires the candidate to be checked in.
REQUIRED_HAND_POSES = ("hand.open", "hand.fist", "hand.point",
                       "hand.pinch", "hand.opposition")


@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_every_sweep_fragment_matches_at_least_one_real_unity_muscle(evidence):
    """The defect itself, as a test.

    A fragment that matches nothing is a step that measures nothing.
    """
    empty = [(step["sweep"], fragment)
             for step in evidence["steps"]
             for fragment in step["fragments"]
             if not any(fragment in name
                        for name in evidence["muscle_names"])]
    assert empty == [], (
        "these sweep fragments match none of the "
        f"{evidence['muscle_count']} muscles Unity defines, so their steps "
        f"drive nothing and their landmarks are the rest pose: {empty}")


def test_the_word_finger_is_not_a_unity_muscle_name(evidence):
    """Why the old fragment could never have worked.

    Pinned as a fact about Unity rather than about our code, so a future
    author who reaches for the obvious word is told why it is wrong.
    """
    assert evidence["muscle_count"] == 95
    assert [n for n in evidence["muscle_names"] if "Finger" in n] == []
    for digit in FOUR_DIGITS:
        assert any(digit in n for n in evidence["muscle_names"]), digit


def test_the_probe_source_no_longer_selects_muscles_by_the_word_finger():
    """The evidence proves the run; this proves the code that ran.

    Evidence can go stale. The source cannot regress silently past a
    test that reads it.
    """
    source = PROBE_CS.read_text(encoding="utf-8")
    assert 'MuscleContains = "Finger"' not in source, (
        "MotionProbe.cs is selecting hand muscles by a substring that "
        "matches zero of Unity's 95 muscle names")


def test_every_required_hand_pose_actually_drove_muscles(evidence):
    """Gary requires open, fist, point, pinch and opposition.

    A pose present in the table but driving zero muscles is a panel that
    silently disappeared, which is the packet failure mode in another
    costume.
    """
    driven = {p["sweep"]: p["muscles_driven"] for p in evidence["poses"]}
    missing = [p for p in REQUIRED_HAND_POSES if p not in driven]
    assert missing == [], f"hand poses absent from the sweep: {missing}"
    inert = [p for p in REQUIRED_HAND_POSES if driven[p] == 0]
    assert inert == [], f"hand poses that drove no muscle at all: {inert}"


def test_the_hand_poses_actually_moved_the_hand(evidence):
    """Driving muscles is not the same as moving the landmark.

    The thumb-to-index tip distance must differ between an open hand and
    a fist. If it does not, either the rig cannot articulate or the
    probe is looking at the wrong bone -- and both must be loud.
    """
    tip = {p["sweep"]: p["thumb_index_tip_left_m"] for p in evidence["poses"]}
    assert tip["hand.open"] > tip["hand.fist"], (
        "an open hand must put the thumb tip further from the index tip "
        f"than a fist does; measured open={tip['hand.open']} "
        f"fist={tip['hand.fist']}")
    assert abs(tip["hand.open"] - tip["hand.fist"]) > 0.01, (
        "less than 10mm of travel between open and fist is not an "
        "articulating hand")


def test_the_arm_steps_were_never_broken_and_stay_that_way(evidence):
    """A negative control on the fix.

    The arm half of this sweep always worked. If the repair had broken
    it, every hand assertion above would still pass.
    """
    for step in evidence["steps"]:
        if step["sweep"].startswith("arm.") or step["sweep"].startswith(
                "wrist."):
            assert step["matched_count"] == 2, (
                f"{step['sweep']} should drive one muscle per side, "
                f"matched {step['matched_count']}")


def test_ring_is_declared_absent_rather_than_merely_missing(evidence):
    """Four-digit anatomy, as Unity sees it.

    An empty slot nobody declared must never read as design, and a slot
    that is empty by design must never read as a defect.
    """
    humanoid = evidence["humanoid"]
    assert humanoid["is_human"] is True
    assert humanoid["avatar_valid"] is True
    assert humanoid["empty_but_not_declared"] == []
    assert humanoid["undeclared_empty_count"] == 0
    assert sorted(humanoid["declared_unmapped"]) == sorted([
        "LeftRingProximal", "LeftRingIntermediate", "LeftRingDistal",
        "RightRingProximal", "RightRingIntermediate", "RightRingDistal"])


def test_no_ring_muscle_is_ever_driven(evidence):
    """No Ring contamination, enforced rather than promised."""
    contaminated = [(step["sweep"], name)
                    for step in evidence["steps"]
                    for name in step["matched"]
                    if "Ring" in name]
    assert contaminated == [], (
        f"a sweep step drives a Ring muscle on a four-digit hand: "
        f"{contaminated}")


def test_the_tip_distance_is_not_confused_with_the_pad_gap(evidence):
    """Two distances, and one of them touches no mesh.

    `pad_gap_mm` is surface-to-surface on real vertices in Blender.
    `thumb_index_tip_*_m` is between two bone transforms. The campaign
    has already merged two figures once; this keeps the definitions
    committed beside the numbers.
    """
    definition = evidence["metric_definitions"]["thumb_index_tip_left_m"]
    assert "NOT pad_gap_mm" in definition
    assert "touches no mesh" in definition
