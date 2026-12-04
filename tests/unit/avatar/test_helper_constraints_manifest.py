"""twist-helpers-1: `rig.helper_constraints` gains kind "aim" -- a twist helper
that aims at its source with its up vector toward an up object -- and the
rotation kind is unchanged. No axis vector is ever declared: the bridge
computes the axes on the imported rest pose (HelperConstraints.cs).

The schema states the shape per kind; manifest.py states what a schema cannot:
three distinct transforms per aim, one constraint per helper, and never a
constraint on a humanoid-mapped bone."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from factory.avatar import manifest as manifest_mod

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"


def write(tmp_path, data, name="lord-zyvrax.json"):
    (tmp_path / "schema").mkdir(exist_ok=True)
    (tmp_path / "schema" / manifest_mod.SCHEMA_FILE).write_bytes(
        (REPO / "schema" / manifest_mod.SCHEMA_FILE).read_bytes())
    (tmp_path / "manifests").mkdir(exist_ok=True)
    path = tmp_path / "manifests" / name
    path.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "builds/_unity/p/Assets").mkdir(parents=True, exist_ok=True)
    return path


def manifest(helpers):
    slots = ["Hips", "Spine", "Chest", "Neck", "Head"]
    for side in ("Left", "Right"):
        slots += [side + s for s in ("Shoulder", "UpperArm", "LowerArm", "Hand",
                                     "UpperLeg", "LowerLeg", "Foot")]
    return {"manifest_version": "0.1.0",
            "avatar": {"id": "lord-zyvrax", "name": "Lord Zyvrax"},
            "unity": {"project": "builds/_unity/p"},
            "rig": {"animation_type": "Humanoid",
                    "human_bones": [{"human": s, "bone": s} for s in slots],
                    "helper_constraints": helpers}}


def aim(side="Left", seg="LowerArm", **over):
    row = {"bone": "Z%s%sTwist" % (side, seg), "kind": "aim",
           "source": side + ("Hand" if seg == "LowerArm" else "LowerArm"),
           "up_object": "Z%s%sTwistUp" % (side, seg), "weight": 1.0,
           "why": "forearm twist: rolls with the up object carried by the hand"}
    row.update(over)
    return row


ROTATION = {"bone": "LeftElbowSupport", "kind": "rotation", "source": "LeftLowerArm",
            "weight": 0.5, "axes": "xyz", "local": True}


def problems(tmp_path, helpers):
    with pytest.raises(manifest_mod.ManifestError) as err:
        manifest_mod.load(write(tmp_path, manifest(helpers)), tmp_path)
    return err.value.problems


def test_aim_helpers_for_both_segments_both_sides_load_beside_a_rotation_helper(tmp_path):
    helpers = [aim(s, g) for s in ("Left", "Right") for g in ("LowerArm", "UpperArm")] + [ROTATION]
    helpers[1]["world_up"] = "object_rotation_up"
    data = manifest_mod.load(write(tmp_path, manifest(helpers)), tmp_path)
    assert [h["kind"] for h in data["rig"]["helper_constraints"]] == ["aim"] * 4 + ["rotation"]


def test_the_rotation_kind_is_unchanged(tmp_path):
    manifest_mod.load(write(tmp_path, manifest([ROTATION])), tmp_path)
    no_axes = dict(ROTATION)
    del no_axes["axes"]
    assert any("axes" in p for p in problems(tmp_path, [no_axes]))
    assert any("up_object" in p or "not" in p
               for p in problems(tmp_path, [dict(ROTATION, up_object="X")]))


def test_an_aim_without_an_up_object_is_refused_by_the_schema(tmp_path):
    row = aim()
    del row["up_object"]
    assert any("up_object" in p for p in problems(tmp_path, [row]))


@pytest.mark.parametrize("extra", [{"axes": "xyz"}, {"local": True}])
def test_an_aim_declares_no_axes_the_bridge_computes_them(tmp_path, extra):
    assert problems(tmp_path, [aim(**extra)])


@pytest.mark.parametrize("bad", [{"world_up": "scene_up"}, {"weight": 0}, {"weight": 1.5},
                                 {"kind": "position"}, {"aim_axis": [0, 1, 0]}])
def test_the_schema_refuses_a_malformed_aim(tmp_path, bad):
    assert problems(tmp_path, [aim(**bad)])


@pytest.mark.parametrize("over,needle", [
    ({"up_object": "LeftHand"}, "source and up_object are both 'LeftHand'"),
    ({"source": "ZLeftLowerArmTwist"}, "bone and source are both"),
    ({"up_object": "ZLeftLowerArmTwist"}, "bone and up_object are both"),
])
def test_an_aim_needs_three_distinct_transforms(tmp_path, over, needle):
    assert any(needle in p for p in problems(tmp_path, [aim(**over)]))


def test_one_constraint_per_helper_bone(tmp_path):
    assert any("already declared" in p for p in problems(tmp_path, [aim(), aim(weight=0.5)]))


def test_a_helper_bone_may_not_be_humanoid_mapped(tmp_path):
    ps = problems(tmp_path, [aim(bone="LeftLowerArm", source="LeftHand")])
    assert any("humanoid-mapped" in p and "'LeftLowerArm'" in p for p in ps)


def test_every_problem_is_reported_at_once(tmp_path):
    ps = problems(tmp_path, [aim(up_object="LeftHand"), aim(up_object="LeftHand"),
                             aim(bone="LeftHand", source="LeftLowerArm", up_object="X")])
    assert len([p for p in ps if "rig.helper_constraints" in p]) >= 4


# --- the bridge side, as text (Unity is not run here) ------------------------

def test_the_bridge_wires_a_vrc_aim_constraint_exactly_as_declared():
    code = (BRIDGE / "HelperConstraints.cs").read_text(encoding="utf-8")
    body = code[code.index("private static bool AddAimHelper"):code.index("private static JsonObj AimVecJson")]
    for needle in ("AddComponent<VRCAimConstraint>()", "constraint.AimAxis = ", "constraint.UpAxis = ",
                   "VRCConstraintBase.WorldUpType.ObjectRotationUp", "VRCConstraintBase.WorldUpType.ObjectUp",
                   "constraint.WorldUpTransform = up;", "constraint.AffectsRotationX = true;",
                   "constraint.AffectsRotationY = true;", "constraint.AffectsRotationZ = true;",
                   "constraint.SolveInLocalSpace = false;", "VRCConstraintBase.WorldUpType.None",
                   "world_up none must not name an up_object", "constraint.GlobalWeight = 1f;",
                   "SourceTransform = source,", "constraint.ActivateConstraint();",
                   "constraint.IsActive = true;", "constraint.Locked = true;",
                   '"aim_axis_local"', '"up_axis_local"', '"rotation_at_rest"', '"rotation_offset"',
                   '"up_object_path"'):
        assert needle in body, needle
    # a refusal is an Errors entry, never a skip
    assert body.count("Errors.Add(") >= 3
    # the axes come from the rest pose, not the manifest
    assert "AimAxesAtRest(" in body and "helper.aim_axis" not in code
    # the rotation path still reports its single component string
    assert '.Set("component", "VRC.SDK3.Dynamics.Constraint.Components."' in code
    assert '"components_by_kind"' in code


def test_the_manifest_class_carries_the_aim_fields():
    code = (BRIDGE / "Manifest.cs").read_text(encoding="utf-8")
    cls = code[code.index("public class MHelperConstraint"):code.index("public class MCorrectives")]
    assert re.search(r"public string up_object;", cls) and re.search(r"public string world_up;", cls)


def test_rigpose_records_the_twist_helper_positions_without_dropping_the_old_names():
    code = (BRIDGE / "RigPose.cs").read_text(encoding="utf-8")
    for name in ("LeftElbowSupport", "RightElbowSupport", "LeftLowerArmTwist", "RightLowerArmTwist"):
        assert '"%s"' % name in code
    for side in ("Left", "Right"):
        for seg in ("LowerArm", "UpperArm"):
            for suffix in ("Twist", "TwistUp"):
                assert '"Z%s%s%s"' % (side, seg, suffix) in code
