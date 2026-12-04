"""Signed reference-pose and knee-direction checks (factory.limbs.reference_pose_audit), and their place in the production chain.

The failing cases are the point: a hand on the wrong side, a hand turned over, sides that disagree, a knee that bends BACKWARD by the same unsigned angle a forward knee has,
a knee that goes sideways, an audit of another import.  Every fixture is a made-up skeleton: no number here is any avatar's."""
import json

import pytest

from factory.limbs import reference_pose_audit as RP
from tests.unit.phase.test_ship_finish_chain import _chain
from tools.phase import ship_finish_chain as SC

HUMAN = {"Hips": "Hips", "Spine": "Spine", "Chest": "Chest", "Neck": "Neck", "Head": "Head"}
for _s in ("Left", "Right"):
    for _n in ("UpperLeg", "LowerLeg", "Foot", "Toes", "Shoulder", "UpperArm", "LowerArm", "Hand"):
        HUMAN[_s + _n] = _s + _n
    for _f in ("Index", "Middle", "Little"):
        HUMAN["%s %s Proximal" % (_s, _f)] = "%s%sProximal" % (_s, _f)
PARENT = {"Hips": "Root", "Spine": "Hips", "Chest": "Spine", "Neck": "Chest", "Head": "Neck"}
for _s in ("Left", "Right"):
    PARENT.update({_s + "UpperLeg": "Hips", _s + "LowerLeg": _s + "UpperLeg", _s + "Foot": _s + "LowerLeg", _s + "Toes": _s + "Foot", _s + "Shoulder": "Chest",
                   _s + "UpperArm": _s + "Shoulder", _s + "LowerArm": _s + "UpperArm", _s + "Hand": _s + "LowerArm",
                   _s + "IndexProximal": _s + "Hand", _s + "MiddleProximal": _s + "Hand", _s + "LittleProximal": _s + "Hand"})
ORDER = ["Root", "Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes", "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes", "Spine", "Chest",
         "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand", "LeftIndexProximal", "LeftMiddleProximal", "LeftLittleProximal", "Neck", "Head",
         "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand", "RightIndexProximal", "RightMiddleProximal", "RightLittleProximal"]


def _world(knee_z=0.02, index_z=0.03, index_y=0.0, right_index_y=None):
    """A T-posed stick figure in Unity axes (x right, y up, z forward); the avatar's left is -x."""
    w = {"Root": (0, 0, 0), "Hips": (0, 0.9, 0), "Spine": (0, 1.0, 0), "Chest": (0, 1.15, 0), "Neck": (0, 1.4, 0), "Head": (0, 1.5, 0)}
    for s, sg in (("Left", -1.0), ("Right", 1.0)):
        iy = index_y if (s == "Left" or right_index_y is None) else right_index_y
        w.update({s + "UpperLeg": (sg * 0.1, 0.85, 0), s + "LowerLeg": (sg * 0.1, 0.45, knee_z), s + "Foot": (sg * 0.1, 0.08, 0), s + "Toes": (sg * 0.1, 0.0, 0.12),
                  s + "Shoulder": (sg * 0.05, 1.35, 0), s + "UpperArm": (sg * 0.18, 1.35, 0), s + "LowerArm": (sg * 0.45, 1.35, 0), s + "Hand": (sg * 0.7, 1.35, 0),
                  s + "IndexProximal": (sg * 0.79, 1.35 + iy, index_z), s + "MiddleProximal": (sg * 0.8, 1.35, 0.0), s + "LittleProximal": (sg * 0.78, 1.35 - iy, -index_z)})
    return w


def _meta(world, human=None):
    human = human or HUMAN
    lines = ["ModelImporter:", "  humanDescription:", "    serializedVersion: 3", "    human:"]
    for h, b in human.items():
        lines += ["    - boneName: " + b, "      humanName: " + h, "      limit:", "        useDefaultValues: 1"]
    lines.append("    skeleton:")
    for b in ORDER:
        p = world.get(PARENT.get(b), (0, 0, 0)) if b != "Root" else (0, 0, 0)
        x, y, z = (world[b][i] - p[i] for i in range(3))
        lines += ["    - name: " + b, "      parentName: ", "      position: {x: %r, y: %r, z: %r}" % (x, y, z), "      rotation: {x: 0, y: 0, z: 0, w: 1}", "      scale: {x: 1, y: 1, z: 1}"]
    lines += ["    armTwist: 0.5", "  animationType: 3"]
    return "\n".join(lines) + "\n"


def _audit(world, human=None, **kw):
    return RP.audit(RP.parse_meta(_meta(world, human)), **kw)


def _codes(rep, level=None):
    return [f["code"] for f in rep["findings"] if level is None or f["level"] == level]


def test_a_clean_reference_pose_passes_and_claims_nothing_about_runtime():
    rep = _audit(_world())
    assert rep["ok"] and rep["result"] == "PASS" and not _codes(rep, "FAIL")
    assert rep["sides"]["Left"]["palm_faces"] == "down" and rep["sides"]["Right"]["palm_faces"] == "down"
    assert rep["sides"]["Left"]["knee_forward_mm"] > 0 and abs(rep["sides"]["Left"]["palm_roll_deg"]) < 0.01
    assert rep["runtime_ik"].startswith("UNVERIFIED")


def test_hands_mapped_to_the_other_side_fail():
    swap = lambda b: ("Right" + b[4:]) if b.startswith("Left") else ("Left" + b[5:]) if b.startswith("Right") else b
    human = {h: (swap(b) if any(k in b for k in ("Shoulder", "Arm", "Hand", "Proximal")) else b) for h, b in HUMAN.items()}    # both whole arms mapped to the other side
    rep = _audit(_world(), human)
    assert not rep["ok"] and "side_mirrored" in _codes(rep, "FAIL")


def test_a_hand_turned_over_fails_even_though_it_lies_flat():
    rep = _audit(_world(index_z=-0.03))                                   # thumb side backward on both hands: palms up
    assert not rep["ok"] and _codes(rep, "FAIL").count("palm_faces_up") == 2


def test_sides_that_disagree_fail():
    rep = _audit(_world(index_y=0.0, right_index_y=0.02))                 # only the right hand is rolled
    assert not rep["ok"] and "left_right_differ" in _codes(rep, "FAIL")


def test_a_roll_is_reported_and_fails_only_against_a_limit_the_caller_measured():
    world = _world(index_y=0.01)                                          # both hands rolled alike, about 18 degrees
    rep = _audit(world)
    assert rep["ok"] and "palm_roll" in _codes(rep, "REVIEW") and 17 < rep["sides"]["Left"]["palm_roll_deg"] < 20
    assert rep["sides"]["Left"]["palm_roll_deg"] == pytest.approx(rep["sides"]["Right"]["palm_roll_deg"], abs=0.01)
    assert not _audit(world, limits={"palm_roll_deg": 10})["ok"]
    assert _audit(world, limits={"palm_roll_deg": 25})["ok"]


def test_a_knee_behind_the_leg_line_is_named_with_its_sign():
    fwd, back = _audit(_world(knee_z=0.02)), _audit(_world(knee_z=-0.02))
    assert fwd["sides"]["Left"]["knee_flexion_unsigned_deg"] == pytest.approx(back["sides"]["Left"]["knee_flexion_unsigned_deg"], abs=0.01)   # the unsigned angle cannot tell them apart
    assert "knee_behind_leg_line" not in _codes(fwd) and _codes(back, "REVIEW").count("knee_behind_leg_line") == 2
    assert back["sides"]["Right"]["knee_forward_mm"] == pytest.approx(-20.0, abs=1.0)
    assert not _audit(_world(knee_z=-0.02), limits={"knee_behind_mm": 5})["ok"]


def test_upperchest_mapping_is_reported_and_an_unmapped_rig_is_not_audited():
    world = _world()
    parsed = RP.parse_meta(_meta(world))
    parsed["human"]["UpperChest"] = "Neck"                                 # any distinct bone: the finding is about the slot being used
    assert "upperchest_mapped" in _codes(RP.audit(parsed, PARENT), "REVIEW")
    with pytest.raises(RP.AuditError, match="ancestor"):
        _audit(world, dict(HUMAN, UpperChest="Chest"))                    # two slots on one bone: refused, not looped
    with pytest.raises(RP.AuditError):
        _audit(world, {k: v for k, v in HUMAN.items() if k != "LeftHand"})
    with pytest.raises(RP.AuditError):
        RP.parse_meta("ModelImporter:\n  animationType: 2\n")


def test_an_audit_of_another_import_is_stale(tmp_path):
    meta = tmp_path / "m.fbx.meta"
    meta.write_text(_meta(_world()), encoding="utf-8")
    rec = RP.audit_meta_file(meta)
    assert RP.stale(rec, meta) == []
    meta.write_text(_meta(_world(knee_z=0.03)), encoding="utf-8")         # the rig changed
    assert RP.stale(rec, meta) and "changed" in RP.stale(rec, meta)[0]
    assert RP.stale(rec, tmp_path / "gone.meta")


# ---- posed legs ----
def _leg(knee, hip=(0.1, 0.85, 0.0), ankle=(0.1, 0.25, 0.0)):
    return {"hip_world_m": list(hip), "knee_world_m": list(knee), "ankle_world_m": list(ankle), "pelvis_rotation_world_xyzw": [0, 0, 0, 1]}


def _garment(*poses):
    return {"motion_source": "synthetic", "poses": [{"pose": n, "leg_motion": {"Left": _leg((-k[0], k[1], k[2]), (-0.1, 0.85, 0), (-0.1, 0.25, 0)), "Right": _leg(k)}} for n, k in poses]}


def test_a_forward_knee_passes_and_the_same_angle_backward_fails():
    good = RP.leg_directions(_garment(("crouch", (0.1, 0.55, 0.2))))
    bad = RP.leg_directions(_garment(("crouch", (0.1, 0.55, -0.2))))
    assert good["ok"] and all(r["verdict"] == "FORWARD" for r in good["rows"])
    assert good["rows"][0]["knee_flexion_unsigned_deg"] == pytest.approx(bad["rows"][0]["knee_flexion_unsigned_deg"], abs=0.01)
    assert not bad["ok"] and "BACKWARD" in bad["problems"][0]
    assert good["motion_source"] == "synthetic" and good["runtime_ik"].startswith("UNVERIFIED")


def test_a_knee_that_folds_sideways_fails_and_a_declared_bound_can_allow_it():
    side = _garment(("crouch", (0.3, 0.55, 0.03)))
    rep = RP.leg_directions(side)
    assert not rep["ok"] and "off forward" in rep["problems"][0] and rep["rows"][1]["knee_outward_mm"] > 0
    assert RP.leg_directions(side, max_azimuth_deg=85)["ok"]


def test_a_nearly_straight_backward_knee_is_noted_not_judged_and_a_pass_needs_a_flexed_pose():
    rep = RP.leg_directions(_garment(("rest", (0.1, 0.55, -0.02)), ("crouch", (0.1, 0.55, 0.2))))
    assert rep["ok"] and any("BACKWARD" in n for n in rep["notes"]) and rep["rows"][0]["verdict"] == "NOT_JUDGED_NEARLY_STRAIGHT"
    only_rest = RP.leg_directions(_garment(("rest", (0.1, 0.55, 0.01))))
    assert not only_rest["ok"] and "not exercised" in only_rest["problems"][0]
    assert not RP.leg_directions({"poses": [{"pose": "crouch", "leg_motion": {}}]})["ok"]
    assert not RP.leg_directions({})["ok"]


# ---- the production chain runs them ----
def _meta_path(ch):
    p = ch.proj / "Assets" / "LordZ" / "Model" / "lord-z.fbx.meta"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def test_the_chain_audits_the_import_it_built_and_stops_on_a_structural_failure(tmp_path):
    ch, *_ = _chain(tmp_path, "t1")
    _meta_path(ch).write_text(_meta(_world(knee_z=-0.02)), encoding="utf-8")
    rep = ch.reference_pose()
    saved = json.loads((ch.work / "reference-pose-audit.json").read_text(encoding="utf-8"))
    assert rep["result"] == "PASS" and saved["bound"]["meta_sha256"] and saved["avatar_id"] == ch.avatar_id
    assert any(f["code"] == "knee_behind_leg_line" for f in saved["findings"])
    _meta_path(ch).write_text(_meta(_world(index_z=-0.03)), encoding="utf-8")
    with pytest.raises(SC.ChainError, match="structurally wrong"):
        ch.reference_pose()
    assert json.loads((ch.work / "reference-pose-audit.json").read_text(encoding="utf-8"))["result"] == "FAIL"


def test_an_import_that_cannot_be_audited_is_recorded_unverified_not_passed(tmp_path):
    ch, *_ = _chain(tmp_path, "t1")
    _meta_path(ch).write_text("not a humanoid import", encoding="utf-8")
    assert ch.reference_pose()["result"] == "UNVERIFIED"
    assert json.loads((ch.work / "reference-pose-audit.json").read_text(encoding="utf-8"))["ok"] is False


def test_the_build_and_regression_stages_call_the_checks():
    import inspect
    assert "self.reference_pose()" in inspect.getsource(SC.Chain.build) and "self.leg_direction()" in inspect.getsource(SC.Chain.regression)


def test_the_chain_stops_when_a_flexed_knee_points_backward(tmp_path):
    ch, *_ = _chain(tmp_path, "t1")
    walk = ch.work / "regression" / "walk"
    walk.mkdir(parents=True)
    (walk / "garment.json").write_text(json.dumps(_garment(("crouch", (0.1, 0.55, 0.2)))), encoding="utf-8")
    assert ch.leg_direction()["ok"] and (walk / "leg-direction.json").is_file()
    (walk / "garment.json").write_text(json.dumps(_garment(("crouch", (0.1, 0.55, -0.2)))), encoding="utf-8")
    with pytest.raises(SC.ChainError, match="knee direction"):
        ch.leg_direction()


def test_the_documented_knee_requirement_is_judged_by_sign_and_dominance_not_by_a_tuned_number():
    """VRChat: the knee bend 'should be towards the front of the rig', 'dominantly', and the legs 'should not be buckled inward-outward'.  z4m, z4p and z4q all stored a knee
    about 25 mm BEHIND the line; the audit wrote a REVIEW note and passed."""
    ok = _audit(_world(knee_z=0.02))["leg_runtime_requirements"]
    assert ok["state"] == "PASS" and ok["ok"] and "factory's interpretation" in ok["judged_by"] and "VRChat states no number" in ok["judged_by"]
    assert "NOT VRChat runtime behaviour" in ok["pass_means"] and "NOT evidence that motion is repaired" in ok["pass_means"] and "NOT the IK Pose" in ok["pass_means"]
    assert ok["measures"].startswith("STORED REFERENCE pose only") and "does not establish" in ok["fail_means"]
    ikpose_z4q = RP.leg_runtime_requirements({"Left": {"knee_forward_mm": 16.8, "knee_outward_mm": 12.2}, "Right": {"knee_forward_mm": 17.1, "knee_outward_mm": 11.8}})
    assert ikpose_z4q["state"] == "PASS"            # z4q's SDK IK-Pose numbers pass the same predicate its stored reference fails: one does not imply the other
    assert _audit(_world(knee_z=0.0005))["leg_runtime_requirements"]["state"] == "PASS"            # 'the bend can be extremely small'
    back = _audit(_world(knee_z=-0.02))
    assert back["ok"] is True                                                                       # the structural verdict is unchanged: the candidate can still be built and observed
    assert back["leg_runtime_requirements"]["state"] == "FAIL" and len(back["leg_runtime_requirements"]["problems"]) == 2 and "BACKWARD" in back["leg_runtime_requirements"]["problems"][0]
    assert _audit(_world(knee_z=0.0))["leg_runtime_requirements"]["state"] == "FAIL"               # perfectly straight: no forward bend to read
    side = RP.leg_runtime_requirements({"Left": {"knee_forward_mm": 5.0, "knee_outward_mm": 14.0}, "Right": {"knee_forward_mm": 5.0, "knee_outward_mm": -14.0}})
    assert side["state"] == "FAIL" and "SIDEWAYS" in side["problems"][0] and "outward" in side["problems"][0] and "inward" in side["problems"][1]
    assert RP.leg_runtime_requirements({"Left": {"knee_forward_mm": 16.0, "knee_outward_mm": 12.0}, "Right": {"knee_forward_mm": 16.0, "knee_outward_mm": 12.0}})["state"] == "PASS"
    assert RP.leg_runtime_requirements({"Left": {"knee_forward_mm": 16.0, "knee_outward_mm": 2.0}})["state"] == "UNVERIFIED"      # a side that was not measured is not passed
    assert RP.leg_runtime_requirements(None)["state"] == "UNVERIFIED"


def _legs(hip, knee, ankle, scale=1.0, origin=0.0):
    P = {}
    for side, sg in (("Left", -1), ("Right", 1)):
        for bone, w, y in (("UpperLeg", hip, 0.86), ("LowerLeg", knee, 0.47), ("Foot", ankle, 0.09)):
            P[side + bone] = [origin + sg * w / 2 * scale, y * scale, 0.0]
    return P


def test_a_reference_that_stands_narrower_than_the_model_fails_and_one_that_keeps_the_modelled_stance_passes():
    """2026-11-21 known-bad and control, synthetic numbers shaped like the case: model built 212 / 261 / 300 (hip / knee / ankle separation)."""
    model = _legs(0.212, 0.261, 0.300)
    bad = RP.stance_against_model(_legs(0.212, 0.212, 0.212), model)                    # legs stored straight down under the hip joints
    assert bad["state"] == "FAIL" and len(bad["problems"]) == 2 and "ankles 29 percent narrower" in bad["problems"][1]
    assert RP.stance_against_model(_legs(0.212, 0.256, 0.300), model)["state"] == "PASS"
    assert RP.stance_against_model(_legs(0.212, 0.259, 0.257), model)["state"] == "FAIL"                # 14 percent narrow at the ankle
    wide = RP.stance_against_model(_legs(0.212, 0.300, 0.380), model)
    assert wide["state"] == "FAIL" and "wider" in wide["problems"][0]


def test_the_stance_comparison_needs_no_shared_unit_or_origin_and_missing_joints_are_unverified():
    model = _legs(0.212, 0.261, 0.300)
    assert RP.stance_against_model(_legs(0.212, 0.261, 0.300, scale=100.0, origin=7.0), model)["state"] == "PASS"
    ref = _legs(0.212, 0.261, 0.300); del ref["LeftFoot"]
    out = RP.stance_against_model(ref, model)
    assert out["state"] == "UNVERIFIED" and "LeftFoot" in out["why"]
    assert RP.stance_against_model_file("no-such.meta", "no-such.fbx")["state"] == "UNVERIFIED"
