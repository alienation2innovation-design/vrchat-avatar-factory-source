"""twist-helpers-1: the hand plan carries AIM helpers to the probe, and the
probe reads them, resets, and measures what every helper moved.

The probe itself needs Unity; what is checked here is the plan the probe
reads and the probe's text for the contracts the mission states (Unity-side
behaviour is proved by the run's own reset_check and helper_influence)."""
from __future__ import annotations

import json
from pathlib import Path

from factory.motion import handprobe as H

REPO = Path(__file__).resolve().parents[3]
PROBE = (REPO / "unity" / "bridge" / "MotionProbe.cs").read_text(encoding="utf-8")


def _manifest(helpers):
    m = json.loads((REPO / "manifests" / "lord-z-replay-r1.json").read_text(encoding="utf-8"))
    m["rig"]["anatomy_contract"] = "contracts/anatomy/lord-z.json"
    m["rig"]["helper_constraints"] = helpers
    return m


def test_the_plan_carries_aim_helpers_and_leaves_rotation_rows_byte_identical():
    plan = H.hand_plan(REPO, _manifest([
        {"bone": "LeftElbowSupport", "kind": "rotation", "source": "LeftLowerArm", "weight": 0.5,
         "axes": "xyz", "local": True},
        {"bone": "ZLeftLowerArmTwist", "kind": "aim", "source": "LeftHand",
         "up_object": "ZLeftLowerArmTwistUp", "weight": 1.0},
        {"bone": "ZRightUpperArmTwist", "kind": "aim", "source": "RightLowerArm",
         "up_object": "ZRightUpperArmTwistUp", "weight": 1.0, "world_up": "object_rotation_up"},
        {"bone": "LeftThing", "kind": "position", "source": "LeftHand"},
    ]))
    helpers = plan["limb"]["helpers"]
    assert helpers[0] == {"bone": "LeftElbowSupport", "source": "LeftLowerArm", "weight": 0.5,
                          "axes": "xyz", "local": True}
    assert helpers[1] == {"bone": "ZLeftLowerArmTwist", "source": "LeftHand", "weight": 1.0, "axes": "xyz",
                          "local": False, "kind": "aim", "up_object": "ZLeftLowerArmTwistUp",
                          "world_up": "object_up"}
    assert helpers[2]["world_up"] == "object_rotation_up"
    assert [h["bone"] for h in helpers] == ["LeftElbowSupport", "ZLeftLowerArmTwist", "ZRightUpperArmTwist"]


def test_the_probe_reads_both_kinds_from_the_plan_and_the_manifest():
    body = PROBE[PROBE.index("private static List<HandPlanHelper> DeclaredHelpers"):]
    body = body[:body.index("private static List<RuntimeHelper> ResolveHelpers")]
    assert '(h.kind == "rotation" || h.kind == "aim")' in body
    assert 'if (string.IsNullOrEmpty(h.kind)) h.kind = "rotation";' in body     # pre-aim plans
    assert "up_object = h.up_object" in body
    cls = PROBE[PROBE.index("public class HandPlanHelper"):]
    cls = cls[:cls.index("}")]
    for field in ("public string kind;", "public string up_object;", "public string world_up;"):
        assert field in cls


def test_the_aim_row_measures_rolls_by_swing_twist_and_ratio_only_when_the_up_object_rolled():
    body = PROBE[PROBE.index("private static JsonObj AimTwistFacts"):]
    body = body[:body.index("private static float DriverDeltaDeg")]
    assert "AchTwistDeg(local, h.AimLocal)" in body
    assert "AchTwistDeg(upLocal, h.UpRollAxisLocal)" in body
    assert '"twist_follow", "UNMEASURED: up object did not roll"' in body
    assert "UpRollMinDeg = 5.0" in PROBE
    for key in ('"roll_about_aim_deg"', '"up_object_roll_deg"', '"up_object_delta_deg"'):
        assert key in body


def test_the_reset_compares_rest_before_and_after_per_bone_and_per_helper():
    assert 'ResetBeforeSweep = "unity.rest"' in PROBE and 'ResetAfterSweep = "unity.rest.after"' in PROBE
    assert 'facts.Set("reset_check", ResetCheck(resetBefore, resetAfter));' in PROBE
    body = PROBE[PROBE.index("private static JsonObj ResetCheck"):]
    body = body[:body.index("private static JsonObj AimTwistFacts")]
    for key in ('"rotation_deg"', '"max_vertex_mm"', '.SetObjects("bones", boneRows)',
                '.SetObjects("helpers", helperRows)'):
        assert key in body
    # the after step is commanded exactly like the rest step: it drives nothing
    assert "new SweepStep { Sweep = ResetAfterSweep,\n                                      MuscleContains = null, Value = 0f }" in PROBE


def test_helper_influence_holds_each_helper_at_its_rest_local_under_the_current_parent():
    body = PROBE[PROBE.index("private static List<JsonObj> HelperInfluence"):]
    body = body[:body.index("private static List<JsonObj> HelperInfluenceSummary")]
    assert "parent.localToWorldMatrix * Matrix4x4.TRS(h.RestLocalPos, h.RestLocalRot, h.RestLocalScale)" in body
    assert "held[bi] = restNow * r.Bind[bi];" in body
    assert '"weighted_vertex_count"' in body and '"max_mm"' in body and '"mean_mm"' in body
    assert "HelperInertMm = 0.5" in PROBE and "HelperDriverMovedDeg = 5f" in PROBE
    summary = PROBE[PROBE.index("private static List<JsonObj> HelperInfluenceSummary"):]
    summary = summary[:summary.index("// ====")]
    for status in ('"INERT"', '"NO_WEIGHTED_VERTICES"', '"NEVER_DRIVEN"', '"MOVES_VERTICES"'):
        assert status in summary
    assert "Warnings.Add(" in summary          # an inert helper is visible in the report too
    assert '.SetObjects("helper_influence", influence)' in PROBE


def test_the_pose_transforms_dump_carries_the_bones_the_achieved_angles_read():
    assert '.Set("humanoid_slots", _poseSlots)' in PROBE
    assert "foreach (var extra in AchievedAndHelperTransforms(root, plan))" in PROBE
    assert 'row.Set("achieved", AchievedJson(achievedNow));' in PROBE
