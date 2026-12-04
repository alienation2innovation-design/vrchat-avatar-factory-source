"""Foundation, component plan, package and assembly contracts.

Twelve components, one foundation, every plan pinned to the foundation's
loader-computed digest, and assembly eligibility that no technical
receipt can satisfy without Gary's VERIFIED_APPROVAL.
"""
from __future__ import annotations

import json
from types import MappingProxyType

import pytest

from factory.components import catalog
from factory.components.contracts import (
    ComponentContractError,
    ComponentPlan,
    Eligibility,
    Foundation,
    assembly_eligibility,
    complete_technical_receipts,
    evidenced_receipts_for_tests,
    load_component_plan,
    load_component_plans,
    load_foundation,
    require_assembly,
    require_component_plan,
    require_foundation,
    require_package,
    verify_item,
)

from lordz_synthetic import synthetic_foundation_doc, write_contract_tree

EXPECTED_COMPONENT_IDS = {
    "head-face-ears", "neck-shoulders", "torso-back-pelvis",
    "upper-arms-elbows", "forearms-wrists", "hands-digits", "thighs-knees",
    "lower-legs-ankles-feet", "tail", "upper-garments",
    "trousers-sash-panels", "accessories",
}


def test_exactly_the_twelve_approved_components_exist_in_fixture(
        contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    assert set(load_component_plans(contract_fixture_root, foundation)) == (
        EXPECTED_COMPONENT_IDS)


def test_component_cannot_be_eligible_without_verified_visual_resolution(
        contract_fixture_root):
    component = load_component_plan("head-face-ears", contract_fixture_root)
    result = assembly_eligibility(
        component,
        complete_technical_receipts(component),
        visual_resolution={"resolution": "PENDING"},
    )
    assert result.eligible is False
    assert "VERIFIED_APPROVAL" in result.reasons


def test_a_verified_approval_with_complete_receipts_is_eligible(
        contract_fixture_root, tmp_path):
    component = load_component_plan("tail", contract_fixture_root)
    # the rows must carry evidence: a bare PASS set is refused (Plan 2 Task 12)
    result = assembly_eligibility(
        component, evidenced_receipts_for_tests(component, tmp_path),
        visual_resolution={"resolution": "VERIFIED_APPROVAL",
                           "event_id": "evt-1"})
    assert result == Eligibility(True, ())


@pytest.mark.parametrize("resolution", [
    "REPORTED", "SESSION_TRANSCRIPT", "REJECTED", "APPROVED", "", None])
def test_no_other_resolution_word_is_an_approval(contract_fixture_root,
                                                 resolution):
    component = load_component_plan("tail", contract_fixture_root)
    result = assembly_eligibility(
        component, complete_technical_receipts(component),
        visual_resolution={"resolution": resolution})
    assert result.eligible is False


def test_a_missing_or_failed_technical_receipt_blocks_eligibility(
        contract_fixture_root):
    component = load_component_plan("tail", contract_fixture_root)
    receipts = dict(complete_technical_receipts(component))
    del receipts["uv_bake"]
    result = assembly_eligibility(component, receipts,
                                  {"resolution": "VERIFIED_APPROVAL",
                                   "event_id": "evt-1"})
    assert not result.eligible and any("uv_bake" in r for r in result.reasons)
    receipts = dict(complete_technical_receipts(component))
    receipts["motion"] = dict(receipts["motion"], status="FAIL")
    result = assembly_eligibility(component, receipts,
                                  {"resolution": "VERIFIED_APPROVAL",
                                   "event_id": "evt-1"})
    assert not result.eligible and any("motion" in r for r in result.reasons)


def test_the_foundation_digest_is_loader_computed_and_not_serialized(
        contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    doc = json.loads((contract_fixture_root / "contracts/components/lord-z/"
                      "foundation.json").read_text(encoding="utf-8"))
    assert "sha256" not in doc
    assert foundation.sha256 == catalog.foundation_digest_of(doc)
    assert len(foundation.sha256) == 64


def test_every_plan_pins_the_foundation_digest(contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    for plan in load_component_plans(contract_fixture_root, foundation).values():
        assert plan.foundation_sha256 == foundation.sha256


def test_a_plan_pinned_to_another_foundation_refuses(contract_fixture_root):
    path = (contract_fixture_root / "contracts/components/lord-z/plans/"
            "tail.json")
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["foundation_sha256"] = "0" * 64
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ComponentContractError, match="foundation"):
        load_component_plan("tail", contract_fixture_root)


def test_contracts_are_frozen_with_immutable_collections(contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    plan = load_component_plan("hands-digits", contract_fixture_root, foundation)
    assert isinstance(foundation, Foundation) and isinstance(plan, ComponentPlan)
    assert isinstance(foundation.interfaces, MappingProxyType)
    assert isinstance(foundation.budgets, MappingProxyType)
    assert isinstance(plan.required_stages, tuple)
    assert isinstance(plan.interface_ids, tuple)
    with pytest.raises(Exception):
        plan.component_id = "x"  # type: ignore[misc]
    with pytest.raises(TypeError):
        foundation.budgets["triangles"] = 1  # type: ignore[index]


def test_required_stages_are_the_closed_ordered_twelve(contract_fixture_root):
    plan = load_component_plan("torso-back-pelvis", contract_fixture_root)
    assert plan.required_stages == catalog.STAGES
    assert catalog.STAGES == (
        "bind_source", "inspect_source", "map_construction", "rest_form",
        "functional_surface", "topology_interface", "uv_bake",
        "rig_weights", "motion", "matched_review", "visual_decision",
        "freeze")


def test_bilateral_components_carry_separate_sides(contract_fixture_root):
    plans = load_component_plans(contract_fixture_root)
    assert plans["hands-digits"].bilateral == ("left", "right")
    assert plans["forearms-wrists"].bilateral == ("left", "right")
    assert plans["tail"].bilateral == ()
    assert plans["head-face-ears"].bilateral == ()


def test_hands_bind_the_right_source_and_the_p8k_topology(contract_fixture_root):
    plan = load_component_plan("hands-digits", contract_fixture_root)
    assert "meshy-hand4a-right/model.glb" in plan.source_ids
    assert "p1-ladder-v4-p-8k/left/candidate.blend" in plan.source_ids
    assert "p1-ladder-v4-p-8k/right/candidate.blend" in plan.source_ids
    assert not any("attachment-hand4a" in s for s in plan.source_ids)


def test_garments_declare_construction_fields(contract_fixture_root):
    plans = load_component_plans(contract_fixture_root)
    for cid in ("upper-garments", "trousers-sash-panels", "accessories"):
        c = plans[cid].construction
        for key in ("panels", "seams", "openings", "layer_order",
                    "attachment_points", "body_coverage", "clearance",
                    "deformation_owner"):
            assert key in c, (cid, key)
    assert plans["torso-back-pelvis"].construction == MappingProxyType({})


# --- verify_item ---------------------------------------------------------

def _inventory(**over):
    inv = {
        "meshes": [
            {"name": "LordZ_Vest", "owner_component": "upper-garments",
             "visible_faces": 900, "separate": True},
            {"name": "LordZ_Body", "owner_component": "torso-back-pelvis",
             "visible_faces": 5000, "separate": True},
        ],
        "body_surfaces_present": ["torso", "upper-arms"],
    }
    inv.update(over)
    return inv


def test_verify_item_accepts_a_separate_owned_garment(contract_fixture_root):
    plan = load_component_plan("upper-garments", contract_fixture_root)
    result = verify_item(_inventory(), plan)
    assert result.separate_meshes == ("LordZ_Vest",)
    assert result.unowned_visible_faces == 0
    assert result.body_coverage_missing == 0
    assert result.reasons == ()


def test_verify_item_rejects_a_painted_region_and_missing_body(
        contract_fixture_root):
    plan = load_component_plan("upper-garments", contract_fixture_root)
    inv = _inventory(meshes=[
        {"name": "LordZ_Body", "owner_component": "torso-back-pelvis",
         "visible_faces": 5000, "separate": True,
         "material_regions": ["vest-colour"]},
        {"name": "Loose", "owner_component": None,
         "visible_faces": 12, "separate": True},
    ], body_surfaces_present=["torso"])
    result = verify_item(inv, plan)
    assert result.separate_meshes == ()
    assert result.unowned_visible_faces == 12
    assert result.body_coverage_missing == 1
    assert result.reasons


# --- require_* refuse every mutation ----------------------------------------

def test_require_foundation_refuses_a_missing_interface_side(
        contract_fixture_root):
    doc = synthetic_foundation_doc()
    doc["interfaces"]["wrist-left"]["between"] = ["forearms-wrists"]
    with pytest.raises(ComponentContractError):
        require_foundation(doc, repo_root=contract_fixture_root)


def test_require_foundation_refuses_a_foreign_component(contract_fixture_root):
    doc = synthetic_foundation_doc()
    doc["components"].append("wings")
    with pytest.raises(ComponentContractError, match="wings"):
        require_foundation(doc, repo_root=contract_fixture_root)


def test_require_foundation_refuses_a_number_invented_for_an_unmeasured_value(
        contract_fixture_root):
    doc = synthetic_foundation_doc()
    doc["unmeasured"] = []
    with pytest.raises(ComponentContractError, match="UNMEASURED"):
        require_foundation(doc, repo_root=contract_fixture_root)


def test_require_plan_refuses_an_unknown_stage_or_neighbor(contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    doc = json.loads((contract_fixture_root / "contracts/components/lord-z/"
                      "plans/tail.json").read_text(encoding="utf-8"))
    bad = dict(doc, required_stages=doc["required_stages"] + ["polish"])
    with pytest.raises(ComponentContractError, match="polish"):
        require_component_plan(bad, foundation=foundation,
                               repo_root=contract_fixture_root)
    bad = dict(doc, protected_neighbors=doc["protected_neighbors"] + ["wings"])
    with pytest.raises(ComponentContractError, match="wings"):
        require_component_plan(bad, foundation=foundation,
                               repo_root=contract_fixture_root)


def test_require_package_and_assembly_reject_missing_bindings(
        contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    package = {
        "schema": catalog.PACKAGE_SCHEMA, "avatar_id": "lord-z",
        "lineage_id": "lord-z-full-rebuild-v1", "component_id": "tail",
        "candidate_id": "lord-z-tail-i000-0123abcd",
        "candidate_sha256": "3" * 64, "foundation_sha256": foundation.sha256,
        "iteration": "i000", "sequence": 0, "members": {
            "candidate.blend": {"sha256": "3" * 64, "bytes": 10}},
        "package_digest": "4" * 64, "receipt_sha256": "5" * 64,
        "visual_decision_event_id": "evt-1",
    }
    require_package(package, repo_root=contract_fixture_root)
    with pytest.raises(ComponentContractError):
        require_package(dict(package, members={}), repo_root=contract_fixture_root)
    with pytest.raises(ComponentContractError):
        require_package(dict(package, candidate_sha256="short"),
                        repo_root=contract_fixture_root)
    assembly = json.loads((contract_fixture_root / "contracts/components/"
                           "lord-z/assembly.json").read_text(encoding="utf-8"))
    require_assembly(assembly, foundation=foundation,
                     repo_root=contract_fixture_root)
    with pytest.raises(ComponentContractError):
        require_assembly(dict(assembly, inputs=assembly["inputs"][:-1]),
                         foundation=foundation, repo_root=contract_fixture_root)
    with pytest.raises(ComponentContractError):
        require_assembly(dict(assembly, may={"global_remesh": True}),
                         foundation=foundation, repo_root=contract_fixture_root)


def test_missing_tree_refuses_rather_than_defaulting(tmp_path):
    with pytest.raises(ComponentContractError, match="foundation"):
        load_foundation(tmp_path)
