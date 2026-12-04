"""Source against Unity, and the three questions only Unity answers.

A divergence here is a finding about the IMPORT, not about the mesh.
That distinction is the point of the module and is asserted directly.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from factory.avatar import bridge as bridge_mod
from factory.motion import unity_parity

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"

# The C#-reading helper lives beside the other C# tests. Loaded by
# path rather than by name: it reads C# the way a compiler would,
# stripping comments first, because every scan of this bridge for a
# forbidden word has at least once matched the comment explaining why
# the word is forbidden.
_spec = importlib.util.spec_from_file_location(
    "cshelpers", REPO / "tests" / "unit" / "avatar" / "cshelpers.py")
cshelpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cshelpers)


def probe() -> str:
    return cshelpers.code_only(BRIDGE / "MotionProbe.cs")


def source(**over):
    base = {
        "poses": [
            {"sweep": "arm.lateral", "reach_m": 0.67838,
             "wrist_travel_m": 0.0, "mirror_delta_m": 0.0},
            {"sweep": "arm.forward", "reach_m": 0.431,
             "wrist_travel_m": 0.52, "mirror_delta_m": 0.0},
        ],
        "humanoid_slots": ["LeftIndexProximal", "LeftHand"],
        "bone_paths": ["Hips", "Spine", "LeftUpperArm", "LeftHand"],
    }
    base.update(over)
    return base


def unity(**over):
    base = {
        "poses": [
            {"sweep": "arm.lateral", "reach_m": 0.6784,
             "wrist_travel_m": 0.0, "mirror_delta_m": 0.0},
            {"sweep": "arm.forward", "reach_m": 0.4311,
             "wrist_travel_m": 0.5202, "mirror_delta_m": 0.0},
        ],
        "mapped": [{"slot": "LeftIndexProximal"}, {"slot": "LeftHand"}],
        "empty_slots": ["LeftRingProximal"],
        "bone_paths_in_order": ["Hips", "Hips/Spine",
                                "Hips/Spine/LeftUpperArm",
                                "Hips/Spine/LeftUpperArm/LeftHand"],
    }
    base.update(over)
    return base


# --------------------------------------------------------------------
# The comparison
# --------------------------------------------------------------------

def test_an_import_that_preserved_the_sweep_holds_parity():
    verdict = unity_parity.compare(
        source(), unity(), declared_unmapped=["LeftRingProximal"])
    assert verdict["parity_holds"] is True, verdict["findings"]


def test_a_divergence_is_reported_as_an_import_finding():
    """Not as a second opinion about the geometry: reporting it that
    way sends whoever reads it to the wrong file."""
    diverged = unity()
    diverged["poses"][1]["reach_m"] = 0.38
    verdict = unity_parity.compare(
        source(), diverged, declared_unmapped=["LeftRingProximal"])
    assert verdict["parity_holds"] is False
    assert any("about the IMPORT" in line
               for line in verdict["findings"])
    assert any("not about the" in line for line in verdict["findings"])


def test_a_sweep_only_one_side_ran_is_not_agreement():
    half = unity()
    half["poses"] = half["poses"][:1]
    verdict = unity_parity.compare(
        source(), half, declared_unmapped=["LeftRingProximal"])
    assert verdict["parity_holds"] is False
    assert verdict["one_sided"][0]["verdict"] == "SOURCE_ONLY"


def test_tolerances_are_looser_than_platform_parity_on_purpose():
    """Two float pipelines and two up-axes are not expected to agree
    to the micron, and a tolerance demanding it reports noise."""
    assert unity_parity.DEFAULT_TOLERANCES["reach_m"]["absolute"] \
        >= 0.001


# --------------------------------------------------------------------
# Which slots Unity ACTUALLY mapped
# --------------------------------------------------------------------

def test_a_slot_unity_silently_declined_is_a_finding():
    """The prefab still loads, the SDK is still happy, and the finger
    does not move."""
    declined = unity(mapped=[{"slot": "LeftHand"}],
                     empty_slots=["LeftIndexProximal",
                                  "LeftRingProximal"])
    verdict = unity_parity.compare(
        source(), declined, declared_unmapped=["LeftRingProximal"])
    assert verdict["parity_holds"] is False
    mapping = verdict["humanoid_mapping"]
    assert mapping["declined_by_unity"] == ["LeftIndexProximal"]
    assert any("will not be driven" in line
               for line in verdict["findings"])


def test_a_declared_unmapped_slot_is_design_and_not_a_defect():
    """Lord Zyvrax's six Ring slots are empty on purpose."""
    verdict = unity_parity.compare(
        source(), unity(), declared_unmapped=["LeftRingProximal"])
    mapping = verdict["humanoid_mapping"]
    assert mapping["declined_by_unity"] == []
    assert "LeftRingProximal" in mapping["declared_unmapped"]


def test_a_slot_that_should_be_empty_and_is_not_is_a_finding():
    """Either a bone was invented or the contract is out of date, and
    a human decides which."""
    grown = unity(mapped=[{"slot": "LeftIndexProximal"},
                          {"slot": "LeftHand"},
                          {"slot": "LeftRingProximal"}],
                  empty_slots=[])
    verdict = unity_parity.compare(
        source(), grown, declared_unmapped=["LeftRingProximal"])
    assert verdict["parity_holds"] is False
    assert verdict["humanoid_mapping"][
        "mapped_but_declared_unmapped"] == ["LeftRingProximal"]


# --------------------------------------------------------------------
# Bone ORDER
# --------------------------------------------------------------------

def test_the_same_bones_in_a_different_order_are_a_finding():
    """No name-based comparison can see this, and to the retargeter
    they are not the same rig."""
    reordered = unity(bone_paths_in_order=[
        "Hips", "Hips/Spine", "Hips/Spine/LeftHand",
        "Hips/Spine/LeftHand/LeftUpperArm"])
    verdict = unity_parity.compare(
        source(), reordered, declared_unmapped=["LeftRingProximal"])
    assert verdict["parity_holds"] is False
    order = verdict["bone_order"]
    assert order["same_order"] is False
    assert any("DIFFERENT ORDER" in line
               for line in verdict["findings"])


def test_the_order_comparison_uses_leaf_names_not_paths():
    """Unity records hierarchy paths and the source records bone
    names. Comparing the two literally would report every rig as
    completely different."""
    verdict = unity_parity.compare(
        source(), unity(), declared_unmapped=["LeftRingProximal"])
    assert verdict["bone_order"]["same_order"] is True
    assert verdict["bone_order"]["missing_in_unity"] == []


def test_order_recorded_on_only_one_side_is_reported_not_assumed():
    verdict = unity_parity.compare(
        source(bone_paths=[]), unity(),
        declared_unmapped=["LeftRingProximal"])
    assert verdict["bone_order"]["comparable"] is False
    assert verdict["parity_holds"] is False


# --------------------------------------------------------------------
# The probe itself
# --------------------------------------------------------------------

def test_the_motion_probe_verb_is_registered():
    assert bridge_mod.ENTRY_POINTS["motion-probe"] == \
        "AvatarFactory.Bridge.MotionProbe"


def test_the_probe_drives_the_retargeter_not_the_transforms():
    """The retargeter is the authority. Rotating transforms directly
    would measure something the played animation never does."""
    code = probe()
    assert "HumanPoseHandler" in code
    assert "SetHumanPose" in code
    assert "GetHumanPose" in code


def test_the_probe_records_bone_order_unsorted():
    code = probe()
    assert "bone_paths_in_order" in code
    assert "UNSORTED on purpose" in code


def test_the_probe_separates_declared_from_undeclared_empty_slots():
    code = probe()
    assert "declared_unmapped" in code
    assert "empty_but_not_declared" in code


def test_the_probe_measures_relative_to_rest():
    """Unity's all-zero muscle pose is a RELAXED pose. A comparison of
    absolute endpoints would report a divergence on every correctly
    configured avatar -- the correction `RigPose.cs` already records."""
    code = probe()
    assert "measured_relative_to" in code
    assert "relaxed pose, not a" in code
    assert "wrist_travel_left_m" in code


def test_the_probe_restores_the_scene_exactly():
    """A probe that leaves the avatar posed ships its own measurement
    into the build."""
    code = probe()
    assert "savedPos" in code and "savedRot" in code
    assert "finally" in code


def test_the_probe_uploads_and_saves_nothing():
    code = probe()
    for forbidden in ("BuildAndUpload", "AssetDatabase.SaveAssets",
                      "PrefabUtility.SaveAsPrefabAsset",
                      "EditorSceneManager.SaveScene"):
        assert forbidden not in code, forbidden


def test_the_probe_enumerates_slots_from_humantrait():
    """A slot Unity adds later must not go unmeasured because a list
    here was written before it existed."""
    code = probe()
    assert "HumanBodyBones.LastBone" in code
