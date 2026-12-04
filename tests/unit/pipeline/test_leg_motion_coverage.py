import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import coverage as C, finish as F
from factory.motion import leg_direction as L
from tests.unit.pipeline.test_finish_coverage import _repo, _status, A
from tests.unit.motion.test_leg_direction import capture, profile


def put(root, name, doc):
    p = root / name; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc), encoding="utf-8")
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def setup(root):
    _repo(root, [])
    p = root / "avatar-projects/p/coverage.json"
    d = json.loads(p.read_text())
    d["components"] = {"parts": [{"id": "robot-limbs", "selector": {"bones": ["LeftUpperLeg", "LeftLowerLeg", "LeftFoot"]}}]}
    p.write_text(json.dumps(d))
    return p


TOOLS_LOADED = {"AFGarment.cs": "1" * 64}
HINGE_REVIEW = {"Left": {"verdict": "ACCEPTED", "evidence": "fixture hinge review"}}


def controls(root):
    """Control captures solved WITHOUT the validator's signed formula, one per thing the check must catch, and one clean bend."""
    out = []
    for name, shin, expect, reason in (("reversed", [0, -1, 1], "FAIL", "reversed knee"), ("sideways", [1, -1, 0], "FAIL", "shin swings sideways, out of the hinge plane"),
                                       ("folded", [0, 1, 0], "FAIL", "bend beyond the declared range"), ("clean", [0, -1, -1], "PASS", "")):
        from tests.unit.motion.leg_twist_fixture import with_twist
        cap = with_twist({"knee_targets": "unsigned three-point angle", "capture_tools_loaded": TOOLS_LOADED, "poses": [{"pose": "c", "leg_motion": {"Left": {"frame": "pelvis_rotation_local_metres", "thigh_local": [0, -1, 0], "shin_local": shin}}}]})
        out.append({"name": name, "chain": "Left", "sample": "pose:c", "expect": expect, "expect_reason": reason, "capture": put(root, "control-%s.json" % name, cap)})
    return out


def evidence(root, conf):
    basis = put(root, "independent-reference.json", {"source": "test fixture anatomy"})
    pro = profile(); pro["basis"] = basis
    qual = put(root, "qualification.json", {"schema": L.QUALIFICATION_SCHEMA, "verdict": "QUALIFIED", "qualifier": "fixture-independent-reviewer",
                                             "profile_digest": L.profile_digest(pro), "controls": controls(root), "hinge_axis_review": HINGE_REVIEW})
    pro["qualification"] = {"state": "QUALIFIED", "record": qual}
    pref = put(root, "profile.json", pro)
    cap = put(root, "poses.json", capture())
    fbx = put(root, "project/model.fbx", {"fixture": "fbx"})
    export = put(root, "export.json", {"provenance_binding": {"candidate_blend": {"sha256": A}, "fbx": fbx}})
    run = put(root, "run.json", {"schema": "af-unity-run-manifest/1", "run_id": "fixture-run", "status": "COMPLETED", "project": str(root / "project"),
              "candidate_sha256_before": fbx["sha256"], "candidate_sha256_after": fbx["sha256"],
              "binding": {"status": "BOUND", "candidate_sha256": fbx["sha256"], "run_id": "fixture-run", "files": [cap]}})
    chain = put(root, "capture-chain.json", {"candidate_sha256": A, "images": [], "chain": {
        "candidate": {"path": str(root / "A.bin")}, "build_report": export["path"],
        "import": {"project": str(root / "project"), "asset": "model.fbx"}, "unity_run": run["path"], "configuration": conf}})
    oid = "leg_direction:robot-limbs|rig_movement"
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "configuration": conf,
           "subject": {"candidate_sha256": A, "imported_fbx_sha256": fbx["sha256"]},
           "covers": {oid: {"verdict": "PASS", "measured": {"leg_motion": {"capture": cap, "capture_run": chain, "run_manifest": run}}}}}
    return pref, doc, oid


def record(root, doc, oid, name="evidence.json"):
    return C.record(root, {"product": "p", "candidate_sha256": A, "obligation": oid, "evidence": put(root, name, doc)})


def test_declared_chain_adds_check_and_maps_to_component_for_any_product(tmp_path):
    setup(tmp_path)
    obs, _ = C.obligations(tmp_path, "p")
    assert any(o["id"] == "leg_direction:robot-limbs|rig_movement" for o in obs)
    assert C.obligation_parts(C.components(tmp_path, "p"), "leg_direction:robot-limbs|rig_movement") == ["robot-limbs"]
    assert _status(tmp_path)["state"] == F.NOT_COMPLETE


def test_a_garment_pass_cannot_clear_leg_motion(tmp_path):
    setup(tmp_path)
    oid = "leg_direction:robot-limbs|rig_movement"
    record(tmp_path, {"schema": "af-evidence/1", "type": "MEASUREMENT", "subject": {"candidate_sha256": A},
                     "covers": {oid: {"verdict": "PASS", "measured": {"burial": 0, "knee_angle": 45}}}}, oid)
    assert oid not in C.status(tmp_path, "p", A)["covered"]


def qualified(root):
    p = setup(root)
    conf = {"class_identity_version": 3, "classes": {"model": "m", "renderers": "r", "fx_controller": "fx"}}
    pref, doc, oid = evidence(root, conf)
    d = json.loads(p.read_text()); d["components"]["parts"][0]["leg_motion"] = {"profile": pref}
    p.write_text(json.dumps(d))
    return p, conf, doc, oid


def test_bound_raw_capture_covers_only_the_declared_direction_check(tmp_path):
    p, conf, doc, oid = qualified(tmp_path)
    record(tmp_path, doc, oid)
    assert C.status(tmp_path, "p", A, configuration=conf)["covered"] == [oid]
    assert oid not in C.status(tmp_path, "p", "b"*64, configuration=conf)["covered"]
    assert oid not in C.status(tmp_path, "p", A)["covered"]


@pytest.mark.parametrize("damage", ["profile", "source", "capture", "manifest", "foreign_fbx", "unstable_fbx", "undeclared_output", "changed_config", "garment_only", "later_bad_pose"])
def test_missing_changed_or_foreign_evidence_never_covers(tmp_path, damage):
    p, conf, doc, oid = qualified(tmp_path)
    refs = doc["covers"][oid]["measured"]["leg_motion"]
    if damage in ("profile", "source", "capture", "manifest"):
        name = {"profile":"profile.json", "source":"independent-reference.json", "capture":"poses.json", "manifest":"run.json"}[damage]
        (tmp_path/name).write_text("{}")
    elif damage == "foreign_fbx": doc["subject"]["imported_fbx_sha256"] = "f"*64
    elif damage == "unstable_fbx":
        r=json.loads((tmp_path/'run.json').read_text()); r['candidate_sha256_after']='f'*64
        refs['run_manifest']=put(tmp_path,'run.json',r)
    elif damage == "undeclared_output":
        r=json.loads((tmp_path/'run.json').read_text()); r['binding']['files']=[]
        refs['run_manifest']=put(tmp_path,'run.json',r)
    elif damage == "changed_config": conf = {**conf, "classes": {**conf["classes"], "fx_controller": "other"}}
    elif damage == "garment_only": refs['capture']=put(tmp_path,'poses.json',{"poses":[{"pose":"knee45","knee_angle":45}]})
    elif damage == "later_bad_pose":
        record(tmp_path, doc, oid, "old.json")
        # A newer unreadable claim cannot silently revive the old PASS.
        doc=copy.deepcopy(doc); doc['covers'][oid]['measured']['leg_motion']['capture']['sha256']='a'*64
    record(tmp_path, doc, oid)
    assert oid not in C.status(tmp_path, "p", A, configuration=conf)["covered"]


def test_profile_version_changes_invalidate_inheritance_declaration(tmp_path):
    p, conf, doc, oid = qualified(tmp_path)
    before = C.declaration_versions(tmp_path, "p", oid)
    d=json.loads(p.read_text()); d['components']['parts'][0]['leg_motion']['profile']['sha256']='f'*64; p.write_text(json.dumps(d))
    assert C.declaration_versions(tmp_path, "p", oid) != before


def test_newer_invalid_parent_result_blocks_carry_forward_and_existing_inheritance(tmp_path, monkeypatch):
    _, conf, doc, oid = qualified(tmp_path)
    record(tmp_path, doc, oid, "old.json")
    # Equivalence mechanics have their own tests. Isolate the newer-result rule.
    monkeypatch.setattr(C, "equivalence_problems", lambda *a: [])
    child = "b" * 64
    kept = C.carry_forward(tmp_path, "p", A, child, tmp_path / "proof", configuration=conf)
    assert len(kept["inherited"]) == 1
    assert oid in C.status(tmp_path, "p", child, configuration=conf)["covered"]
    doc = copy.deepcopy(doc)
    doc["covers"][oid]["measured"]["leg_motion"]["capture"]["sha256"] = "f" * 64
    record(tmp_path, doc, oid, "new-invalid.json")
    assert oid not in C.status(tmp_path, "p", child, configuration=conf)["covered"]
    again = C.carry_forward(tmp_path, "p", A, "c" * 64, tmp_path / "other", configuration=conf, record_rows=False)
    assert again["inherited"] == []


@pytest.mark.parametrize("basis_name", ["poses.json", "run.json", "capture-chain.json", "project/model.fbx", "A.bin"])
def test_reference_cannot_be_the_result_it_is_supposed_to_judge(tmp_path, basis_name):
    p, conf, doc, oid = qualified(tmp_path)
    pro = json.loads((tmp_path / "profile.json").read_text())
    basis = tmp_path / basis_name
    pro["basis"] = {"path": str(basis), "sha256": hashlib.sha256(basis.read_bytes()).hexdigest()}
    d = json.loads(p.read_text())
    d["components"]["parts"][0]["leg_motion"]["profile"] = put(tmp_path, "profile.json", pro)
    p.write_text(json.dumps(d))
    record(tmp_path, doc, oid)
    assert oid not in C.status(tmp_path, "p", A, configuration=conf)["covered"]


def test_mcp_context_exposes_missing_leg_check_without_launching(tmp_path):
    from tests.fixtures.finish_mission import toy
    from tools.mcp.factory_ops_server import Server
    t = toy.make(tmp_path, "different-avatar", [("leg-observation", "lower-limbs", "gap_mm")])
    p = tmp_path / "avatar-projects/different-avatar/coverage.json"
    d = json.loads(p.read_text())
    d["components"] = {"parts": [{"id": "lower-limbs", "selector": {"bones": ["LeftUpperLeg", "LeftLowerLeg", "LeftFoot"]}}]}
    p.write_text(json.dumps(d))
    response = Server(tmp_path, read_only=True).handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "context", "arguments": {"avatar": t["avatar_id"]}}})
    doc = response["result"]["structuredContent"]
    assert doc["state"] == "OK" and doc["stage"] == F.NOT_COMPLETE, json.dumps(doc)
    missing = next(u for u in doc["data"]["unverified_checks"] if u["id"] == "leg_direction:lower-limbs|rig_movement")
    assert "scalar knee angles are insufficient" in missing["why"]


def test_unsupported_leg_adapter_refuses_before_any_capture(tmp_path, monkeypatch):
    from tools.phase import function_adapters as FA
    def launch(*args):
        pytest.fail("leg evidence must not dispatch an unrelated face capture")
    monkeypatch.setattr(FA, "capture_shapes", launch)
    with pytest.raises(ValueError, match="independent profile"):
        FA.measure_rig_movement(tmp_path, {"defect_id": "leg_direction:limbs|rig_movement"}, {})
