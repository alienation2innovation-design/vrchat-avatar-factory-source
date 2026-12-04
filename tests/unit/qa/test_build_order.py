"""BODY_FIRST_LAYERED_OUTFIT/1: six must-fail gates, one positive fixture of the whole order, and the real products' classification."""
import json
import shutil
from pathlib import Path

import pytest

from factory.avatar import build_order as BO
from factory.avatar import garment_schedule as GS

REPO = Path(__file__).resolve().parents[3]
BASE = "a" * 64
OTHER = "b" * 64
LEGACY_TEX = "c" * 64
VERDICT = {"by": "Gary", "utc": "2026-10-13T00:00:00Z", "record": "chronicle#1", "sha256": BASE}


def approved(regions=BO.REGIONS, sha=BASE):
    return {"base": {"id": "BASE-v1", "sha256": sha, "frozen": True},
            "regions": {r: {"state": "BASE_APPROVED", "verdict": dict(VERDICT)} for r in regions},
            "fine_regions": {fine: {"state": "BASE_APPROVED"}
                             for coarse in regions for fine in BO.FINE_REGION_ROLLUP[coarse]}}


def project(**policy):
    pol = {"garment_material_slots": ["AF_LimbGarment"], "legacy_clothing_texture_hashes": [LEGACY_TEX], "fused_clothing_regions": ["torso"],
           "source_classification": {"clothed": {"class": "DESIGN_REFERENCE", "unclothed_regions": ["head"]},
                                     "body": {"class": "BASE_BODY", "regions": ["head", "arms_hands"]},
                                     "cuff_part": {"class": "PART"}}}
    pol.update(policy)
    # a project that declares the older order must ALSO declare its route and the custom-construction scope that order is (factory/avatar/route.py): the scope is explicit, with a setter and an authority
    scope = {"id": "garment_construction", "covers": ["reconstruct_garment"], "set_by": "a synthetic requester", "authority": "this test project explicitly requests custom garment construction"}
    return {"product_id": "toy", "build_order": BO.BUILD_ORDER_ID, "build_order_policy": pol, "garment_policy": {"legacy_garment_objects": ["OldCuff"]},
            "route": {"id": "APPEARANCE_PRESERVING_MESHY_MECHANICS/1", "custom_construction_scopes": [scope]}}


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "contracts/workflow").mkdir(parents=True)
    shutil.copy(REPO / BO.CONTRACT_REL, tmp_path / BO.CONTRACT_REL)
    (tmp_path / "avatar-projects/toy/assembly").mkdir(parents=True)
    return tmp_path


def give_layer_contract(repo):
    (repo / "avatar-projects/toy/assembly/contract.json").write_text(json.dumps({"parts": [{"id": "cuff_left"}]}))


def give_pack(repo, families=("cuff", "vest", "armband", "belt", "trousers", "stole", "collar"), contains=None):
    need = contains or ["front", "back", "side_left", "side_right", "three_quarter", "isolated", "fitted_to_base_v1", "trim_closeups", "named_colours_and_materials"]
    packs = {f: {"status": "APPROVED", "pack_sha256": "e" * 64, "approved_by": "Gary", "approved_utc": "2026-10-13T00:00:00Z", "record": "chronicle#2", "contains": need} for f in families}
    d = repo / "avatar-projects/toy/designs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "design-pack-approvals.json").write_text(json.dumps({"packs": packs}))


def give_approvals(repo, a):
    (repo / "avatar-projects/toy/assembly/base-approvals.json").write_text(json.dumps(a))


# ---- gate 1: production needs BASE_APPROVED regions in a frozen base
def test_gate1_production_refused_without_any_base_record(repo):
    give_layer_contract(repo)
    assert any("no base-approvals" in p for p in BO.stage_problems(repo, project(), "cuff-all"))


def test_gate1_production_refused_for_draft_region(repo):
    give_layer_contract(repo)
    give_pack(repo)
    a = approved()
    a["regions"]["arms_hands"] = {"state": "BASE_DRAFT", "verdict": None}
    give_approvals(repo, a)
    probs = BO.stage_problems(repo, project(), "cuff-all")
    assert any("arms_hands" in p and "BASE_DRAFT" in p for p in probs)


def test_gate1_production_refused_for_unfrozen_base_and_for_verdict_on_other_bytes(repo):
    give_layer_contract(repo)
    give_pack(repo)
    a = approved()
    a["base"]["frozen"] = False
    give_approvals(repo, a)
    assert any("not frozen" in p for p in BO.stage_problems(repo, project(), "cuff-all"))
    b = approved()
    b["regions"]["arms_hands"]["verdict"]["sha256"] = OTHER
    give_approvals(repo, b)
    assert any("different bytes" in p for p in BO.stage_problems(repo, project(), "cuff-all"))
    c = approved()
    c["regions"]["arms_hands"]["verdict"]["by"] = "Claude"
    give_approvals(repo, c)
    assert any("requires a Gary verdict" in p for p in BO.stage_problems(repo, project(), "cuff-all"))


def test_approval_modes_accept_human_in_both_and_automated_only_in_autonomous(tmp_path):
    import hashlib
    evidence = {}
    for key in ("gate_table", "prescreen_log", "known_bad_control"):
        path = tmp_path / key
        path.write_text(key)
        evidence[key] = {"path": str(path),
                         "sha256": hashlib.sha256(key.encode()).hexdigest()}
    auto = {"by": "automated_judge", "candidate_sha256": BASE,
            "state": "APPROVED", "evidence": evidence,
            "judges": [{"family": "anthropic", "verdict": "PASS"},
                       {"family": "xai", "verdict": "PASS"}]}
    assert BO.approval_problems(
        auto, BASE, {"approval_mode": BO.AUTONOMOUS_END_REVIEW}, tmp_path) == []
    assert BO.approval_problems(
        auto, BASE, {"approval_mode": BO.PER_REGION}, tmp_path)
    assert BO.approval_problems(
        VERDICT, BASE, {"approval_mode": BO.AUTONOMOUS_END_REVIEW}, tmp_path) == []


def test_gate1_a_blockout_needs_an_approved_design_pack_and_must_be_labelled(repo):
    give_layer_contract(repo)
    assert BO.stage_problems(repo, project(), "cuff-design", {"label": BO.DESIGN_LABEL})          # superseded: no blockout before the design pack is approved
    give_pack(repo)
    assert BO.stage_problems(repo, project(), "cuff-design", {"label": BO.DESIGN_LABEL}) == []
    assert BO.stage_problems(repo, project(), "cuff-proto", {"label": BO.DESIGN_LABEL}) == []
    assert any("must be labelled" in p for p in BO.stage_problems(repo, project(), "cuff-design", {"label": "APPROVED"}))


def test_gate1_only_the_regions_the_part_touches_are_required(repo):
    give_layer_contract(repo)
    give_pack(repo)
    give_approvals(repo, approved(regions=("arms_hands",)))
    assert BO.stage_problems(repo, project(), "cuff-all") == []
    assert any("torso" in p for p in BO.stage_problems(repo, project(), "vest-form"))


def test_fine_regions_roll_up_and_tail_open_prevents_torso_approval(repo):
    give_layer_contract(repo)
    give_pack(repo)
    a = approved()
    a["fine_regions"]["tail"] = {"state": "BASE_DRAFT"}
    give_approvals(repo, a)
    problems = BO.stage_problems(repo, project(), "vest-form")
    assert any("fine region 'tail'" in p and "BASE_DRAFT" in p for p in problems)
    assert BO.base_region_problems(a, ["arms_hands"]) == []


# ---- gate 2: a base body is clean
def test_gate2_base_refused_for_garment_slot_legacy_texture_or_fused_region():
    pj = project()
    probs = BO.base_body_problems({"materials": ["AF_LimbGarment"], "texture_hashes": [LEGACY_TEX], "cleaned_regions": []}, pj)
    assert len(probs) == 3
    assert BO.base_body_problems({"materials": ["Skin"], "texture_hashes": ["d" * 64], "cleaned_regions": ["torso"]}, pj) == []


# ---- gate 3: a clothed generated model is a design reference
def test_gate3_design_reference_is_refused_as_production_body_or_part():
    pj = project()
    assert BO.source_use_problems(pj, "clothed", "production_body", ["head"])
    assert BO.source_use_problems(pj, "clothed", "production_part")
    assert BO.source_use_problems(pj, "body", "production_part")
    assert BO.source_use_problems(pj, "body", "production_body", ["torso"])           # BASE_BODY, but not for torso
    assert BO.source_use_problems(pj, "unknown-source", "design_reference")           # unclassified
    assert BO.source_use_problems(pj, "clothed", "design_reference") == []
    assert BO.source_use_problems(pj, "body", "production_body", ["head"]) == []


def test_gate3_proportion_source_only_for_declared_unclothed_regions():
    pj = project()
    assert BO.source_use_problems(pj, "clothed", "proportion_source", ["head"]) == []
    assert BO.source_use_problems(pj, "clothed", "proportion_source", ["torso"])


# ---- gate 4: a garment lane needs a layer contract
def test_gate4_garment_lane_refused_without_layer_contract(repo):
    give_approvals(repo, approved())
    assert any("no layer contract" in p for p in BO.stage_problems(repo, project(), "cuff-all"))
    assert any("no layer contract" in p for p in BO.stage_problems(repo, project(), "cuff-design", {"label": BO.DESIGN_LABEL}))


# ---- gate 5: covered-face removal is assembly-only
def test_gate5_covered_face_removal_refused_outside_assembly(repo):
    give_layer_contract(repo)
    give_pack(repo)
    give_approvals(repo, approved())
    assert BO.stage_problems(repo, project(), "cuff-all", {"removes_covered_body_faces": True})
    assert BO.stage_problems(repo, project(), "base-cleanup", {"hide_covered_body_faces": True})
    assert BO.stage_problems(repo, project(), "assembly-link", {"removes_covered_body_faces": True}) == []


# ---- gate 6: assembly needs approved parts and a clean inventory
def test_gate6_assembly_refused_for_unapproved_part_legacy_object_texture_or_unowned_object():
    pj = project()
    part = {"id": "cuff_left", "approved_by": "Gary", "approved_sha256": BASE, "part_sha256": BASE}
    clean = {"objects": [{"name": "Body", "owner": "BASE"}, {"name": "Cuff_Left", "owner": "cuff_left", "texture_hashes": ["d" * 64]}]}
    assert BO.assembly_problems([part], clean, pj) == []
    assert BO.assembly_problems([dict(part, approved_by=None)], clean, pj)
    assert BO.assembly_problems([dict(part, part_sha256=OTHER)], clean, pj)
    assert BO.assembly_problems([], clean, pj)
    assert BO.assembly_problems([part], {"objects": clean["objects"] + [{"name": "OldCuff", "owner": "cuff_left"}]}, pj)
    assert BO.assembly_problems([part], {"objects": [{"name": "Cuff_Left", "owner": "cuff_left", "texture_hashes": [LEGACY_TEX]}]}, pj)
    assert BO.assembly_problems([part], {"objects": clean["objects"] + [{"name": "Mystery", "owner": None}]}, pj)


# ---- positive: the full order on synthetic data
def test_full_order_passes_on_synthetic_data(repo):
    pj = project()
    # 1/2: the clean base body and its per-region approvals
    assert BO.base_body_problems({"materials": ["Skin"], "texture_hashes": [], "cleaned_regions": ["torso"]}, pj) == []
    assert BO.source_use_problems(pj, "body", "production_body", ["head", "arms_hands"]) == []
    # 3: layer contract, design option, then production against the frozen approved base
    give_layer_contract(repo)
    give_pack(repo)
    give_approvals(repo, approved())
    assert BO.stage_problems(repo, pj, "cuff-design", {"label": BO.DESIGN_LABEL}) == []
    assert BO.stage_problems(repo, pj, "cuff-all") == []
    BO.require_for_job(repo, "toy", "cuff-all") if (repo / "avatar-projects/toy/PROJECT.json").is_file() else None
    # 4: assembly
    part = {"id": "cuff_left", "approved_by": "Gary", "approved_sha256": BASE, "part_sha256": BASE}
    assert BO.assembly_problems([part], {"objects": [{"name": "Body", "owner": "BASE"}, {"name": "Cuff_Left", "owner": "cuff_left"}]}, pj) == []
    assert BO.stage_problems(repo, pj, "assembly-link", {"removes_covered_body_faces": True}) == []


def test_products_without_the_build_order_are_untouched_by_its_gates_but_never_routeless(repo):
    scope = {"id": "garment_construction", "covers": ["reconstruct_garment"], "set_by": "a synthetic requester", "authority": "explicitly requested custom construction"}
    declared = {"product_id": "toy", "route": {"id": "APPEARANCE_PRESERVING_MESHY_MECHANICS/1", "custom_construction_scopes": [scope]}}
    assert BO.stage_problems(repo, declared, "cuff-all") == []                                 # the old order's gates (base approvals, packs, layer contract) do not apply to a product that did not declare it
    routeless = BO.stage_problems(repo, {"product_id": "toy"}, "cuff-all")                    # ... but a construction stage is never left without a route (factory/avatar/route.py)
    assert routeless and any("no route selected" in p for p in routeless)


def test_require_for_job_raises_and_refuse_if_blocked_applies_it(repo):
    pj = project()
    (repo / "avatar-projects/toy/PROJECT.json").write_text(json.dumps(pj))
    with pytest.raises(BO.BuildOrderRefused):
        BO.require_for_job(repo, "toy", "cuff-all")
    with pytest.raises(SystemExit) as e:
        GS.refuse_if_blocked(repo / "avatar-projects/toy/PROJECT.json", "cuff-all")
    assert "BASE_APPROVED" in str(e.value) or "layer contract" in str(e.value)
    give_layer_contract(repo)
    give_pack(repo)
    give_approvals(repo, approved())
    BO.require_for_job(repo, "toy", "cuff-all")
    GS.refuse_if_blocked(repo / "avatar-projects/toy/PROJECT.json", "cuff-all")


# ---- the real products
@pytest.mark.parametrize("product", ["lord-z", "relay"])
def test_real_project_declares_the_build_order_and_classifies_every_source(product):
    pj = json.loads((REPO / "avatar-projects" / product / "PROJECT.json").read_text("utf-8"))
    assert pj["build_order"] == BO.BUILD_ORDER_ID
    cls = pj["build_order_policy"]["source_classification"]
    assert {s["id"] for s in pj["sources"]} == set(cls)
    for sid, rec in cls.items():
        assert rec["class"] in BO.CLASSES, sid
        if rec["class"] == "BASE_BODY":
            assert rec["regions"] and set(rec["regions"]) <= set(BO.REGIONS)
        if rec["class"] == "DESIGN_REFERENCE":
            assert set(rec["unclothed_regions"]) <= set(BO.REGIONS)
    for sid, rec in cls.items():                                   # a clothed generated model is never a production body or part
        if rec["class"] == "DESIGN_REFERENCE":
            assert BO.source_use_problems(pj, sid, "production_body", ["head"])
            assert BO.source_use_problems(pj, sid, "production_part")


@pytest.mark.parametrize("product", ["lord-z", "relay"])
def test_real_base_approvals_record_no_invented_gary_verdict(product):
    a = json.loads((REPO / "avatar-projects" / product / "assembly" / "base-approvals.json").read_text("utf-8"))
    assert a["base"]["frozen"] is False and a["base"]["sha256"] is None
    for r, rec in a["regions"].items():
        assert rec["state"] != "BASE_APPROVED" and rec["verdict"] is None, r
    assert set(a["regions"]) == set(BO.REGIONS)


def test_real_lord_z_every_garment_stage_is_refused_today_under_the_freeze():
    pj = json.loads((REPO / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    for fam_stage in ("cuff-all", "armband-all", "vest-form", "belt-all", "trousers-all", "stole-all", "collar-form"):
        assert any("GARMENT FREEZE" in p for p in BO.stage_problems(REPO, pj, fam_stage)), fam_stage
    probs = BO.stage_problems(REPO, pj, "cuff-design", {"label": BO.DESIGN_LABEL})
    assert any("GARMENT FREEZE" in p for p in probs) and any("design pack" in p for p in probs)


def test_real_relay_garment_lane_is_refused_for_want_of_a_layer_contract():
    pj = json.loads((REPO / "avatar-projects/relay/PROJECT.json").read_text("utf-8"))
    assert any("no layer contract" in p for p in BO.stage_problems(REPO, pj, "cuff-design", {"label": BO.DESIGN_LABEL}))


def test_contract_shape():
    c = BO.load_contract(REPO)
    assert [s["id"] for s in c["stages"]] == ["DESIGN_PACK", "BASE_BODY", "OUTFIT_PARTS", "ASSEMBLY"]
    assert set(c["source_classes"]) == set(BO.CLASSES) and tuple(c["regions"]) == BO.REGIONS
    assert "ASSEMBLY" == [s for s in c["stages"] if s.get("only_stage_that_may")][0]["id"]
    assert c["fine_region_rollup"] == {k: list(v) for k, v in BO.FINE_REGION_ROLLUP.items()}
    assert c["fine_region_approval_required"] is True


def test_gate2_the_bodys_own_skin_material_is_not_a_garment_slot():
    pj = project()
    pj["garment_policy"]["changed_materials"] = ["LB_Beeruz_Body", "AF_LimbGarment"]       # as in Lord Z: the body material is 'changed' by garment work
    assert BO.base_body_problems({"materials": ["LB_Beeruz_Body"], "texture_hashes": [], "cleaned_regions": ["torso"]}, pj) == []
    real = json.loads((REPO / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    assert BO.base_body_problems({"materials": ["LB_Beeruz_Body"], "texture_hashes": [], "cleaned_regions": real["build_order_policy"]["fused_clothing_regions"]}, real) == []
    assert BO.base_body_problems({"materials": ["AF_LimbGarment"], "texture_hashes": [], "cleaned_regions": real["build_order_policy"]["fused_clothing_regions"]}, real)


# ---- gate 7: the garment freeze; gate 8: the design-pack gate
def frozen_project():
    pj = project()
    pj["build_order_policy"]["garment_freeze"] = {"set_by": "Gary, 2026-10-12"}
    return pj


def test_gate7_freeze_refuses_every_garment_stage_even_with_a_pack_until_every_region_is_approved(repo):
    give_layer_contract(repo)
    give_pack(repo)
    pj = frozen_project()
    assert any("GARMENT FREEZE" in p for p in BO.stage_problems(repo, pj, "cuff-design", {"label": BO.DESIGN_LABEL}))
    assert any("GARMENT FREEZE" in p for p in BO.stage_problems(repo, pj, "cuff-all"))
    partial = approved(regions=("head", "arms_hands"))
    partial["regions"]["torso"] = {"state": "NEEDS_CLEANUP", "verdict": None}
    partial["regions"]["legs_feet"] = {"state": "NEEDS_CLEANUP", "verdict": None}
    give_approvals(repo, partial)
    assert any("torso" in p and "FREEZE" in p for p in BO.stage_problems(repo, pj, "cuff-all"))
    give_approvals(repo, approved())
    assert BO.stage_problems(repo, pj, "cuff-all") == []                                    # lifted only by a complete, hash-bound set of Gary verdicts


def test_gate7_a_product_without_a_freeze_is_unaffected(repo):
    give_layer_contract(repo)
    give_pack(repo)
    give_approvals(repo, approved(regions=("arms_hands",)))
    assert BO.stage_problems(repo, project(), "cuff-all") == []


def test_gate8_no_modeling_without_an_approved_hash_bound_design_pack(repo):
    give_layer_contract(repo)
    give_approvals(repo, approved())
    assert any("no Gary-approved design pack" in p for p in BO.stage_problems(repo, project(), "cuff-all"))
    d = repo / "avatar-projects/toy/designs"
    d.mkdir(parents=True, exist_ok=True)
    pack = {"status": "PENDING_GARY_DESIGN_APPROVAL", "pack_sha256": "e" * 64, "approved_by": None, "approved_utc": None, "record": None, "contains": []}
    (d / "design-pack-approvals.json").write_text(json.dumps({"packs": {"cuff": pack}}))
    assert any("no Gary-approved design pack" in p for p in BO.stage_problems(repo, project(), "cuff-all"))
    give_pack(repo, contains=["front", "back"])
    assert any("lacks views" in p for p in BO.stage_problems(repo, project(), "cuff-all"))
    bad = {"cuff": {"status": "APPROVED", "pack_sha256": "short", "approved_by": "Gary", "approved_utc": "x", "record": "r", "contains": []}}
    (d / "design-pack-approvals.json").write_text(json.dumps({"packs": bad}))
    assert any("no Gary-approved design pack" in p for p in BO.stage_problems(repo, project(), "cuff-all"))
    give_pack(repo)
    assert BO.stage_problems(repo, project(), "cuff-all") == []


def test_gate8_a_pack_for_one_part_does_not_unlock_another(repo):
    give_layer_contract(repo)
    give_approvals(repo, approved())
    give_pack(repo, families=("cuff",))
    assert BO.stage_problems(repo, project(), "cuff-all") == []
    assert any("design pack" in p for p in BO.stage_problems(repo, project(), "vest-form"))
