"""Shared-foundation preparation files for Lord Z (assembly contract, BASE-v1 plan, material proposal, boundary library, part inventory).

They are declarations: none may claim an approval, a built BASE-v1, or a reference that was never cited.
"""
import json
from pathlib import Path

AP = Path(__file__).resolve().parents[3] / "avatar-projects" / "lord-z"
BASE = "b328e3823647d664a506a498e42eacf83237ebe5536e0608994bd9a02f170293"


def load(rel):
    return json.loads((AP / rel).read_text("utf-8"))


def test_assembly_contract_binds_no_unbuilt_base_and_no_approved_part():
    c = load("assembly/contract.json")
    assert c["binds_base"]["sha256"] is None and "NOT_BUILT" in c["binds_base"]["state"]
    assert c["budgets"]["status"] == "DECLARATION_REQUIRED"
    for p in c["parts"]:
        assert p["part_file_sha256"] is None and p["design_authority"] is None
        assert p["design_status"] in ("PENDING_GARY_DESIGN_APPROVAL", "NOT_PREPARED")
        assert p["construction_class"] in c["envelopes"]


def test_torso_and_leg_parts_wait_for_base_v1():
    c = load("assembly/contract.json")
    blocked = {p["id"] for p in c["parts"] if p["state"] == "BLOCKED_ON_BASE_V1"}
    assert {"vest_shoulders", "belt_medallion", "stole_panels", "trousers"} <= blocked


def test_cuffs_are_rigid_and_never_mirrored():
    c = load("assembly/contract.json")
    parts = {p["id"]: p for p in c["parts"]}
    assert parts["cuff_left"]["construction_class"] == "rigid_accessory"
    assert c["envelopes"]["rigid_accessory"]["physbones"] is False
    assert "never mirrored" in parts["cuff_right"]["interface"]


def test_base_v1_plan_is_unbuilt_and_gated_on_gary():
    p = load("base-v1/PLAN.json")
    assert p["status"] == "PLANNED_NOT_BUILT" and "PENDING_GARY_VISUAL_APPROVAL" in p["approval"]
    assert p["bound_body"]["sha256"] == BASE


def test_material_proposal_is_a_proposal_and_forbids_leaf():
    m = load("materials/shared-material-proposal.json")
    assert m["status"].startswith("PROPOSAL")
    assert m["appearance_authority"]["leaf"] == "forbidden everywhere"
    assert {"black_cloth", "black_leather", "gold_metal", "emerald_gem", "purple_skin", "trim_and_border"} <= set(m["materials"])


def test_boundary_library_marks_the_left_wrist_a_rig_proxy_and_others_unmeasured():
    b = load("boundaries/library.json")
    e = b["entries"]
    assert e["wrist_left"]["state"].startswith("MEASURED_RIG_PROXY")
    for k in ("wrist_right", "neck_collar", "ankles_feet", "waist_hips"):
        assert e[k]["state"].startswith("UNMEASURED")


def test_inventory_does_not_invent_references():
    inv = load("designs/inventory.json")
    for p in inv["parts"]:
        if not p["id"].startswith("cuff"):
            assert p["reference_evidence"].startswith("NOT YET CITED")
    assert "no entry is a design approval" in inv["status"]
