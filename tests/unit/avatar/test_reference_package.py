"""Reference packages (factory/avatar/reference_package.py, contracts/workflow/reference-package.json): every avatar and region is authored and reviewed against ITS OWN hash-bound
references.  The avatars here are made up; nothing in the code knows a real one.  The negative fixtures are the point: each is a package or a job a trusting reader would accept, and
each is paired with a complete control that passes, so no gate here is "always refuse"."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import finish as FIN, reference_package as RP
from factory.ops import registry
from factory.qa import approval_readiness as AR
from tests.unit.avatar import reference_fixtures as RF
from tests.unit.avatar.reference_fixtures import GARMENT_VIEWS, LAYERS, VIEWS, good_package
from tests.unit.phase.test_component_digest import HAND_WEIGHT_JOB, TROUSER_JOB
from tests.unit.phase.test_preservation_gate import TROUSER_CHANGE, WRITER, world  # noqa: F401  (the fixture: the real Blender-lock runner with a fake process and synthetic snapshots)
from tools.phase import component_digest, repair_cycle as RC, writer_gate

REPO = RF.REPO
_sha, _put, _contracts, _write = RF.sha_of, RF.put, RF.contracts, RF.write_package


@pytest.fixture()
def repo(tmp_path):
    _contracts(tmp_path)
    _put(tmp_path, "contracts/anatomy/avatar-a.json", {"kind": "quadruped_declared", "arm_chains": [{"side": "Left"}], "hands": {"sides": ["Left"]},
                                                      "additional_regions": [{"region": "tail", "structure_kind": "bone_chain"}]})
    _put(tmp_path, "assets/candidate.blend", b"candidate A bytes")
    return tmp_path


def _cand(repo):
    return _sha(repo / "assets/candidate.blend")


# ------------------------------------------------------------------------------------------------------------------------------------------------ the valid scoped path
def test_a_valid_scoped_package_resolves_clean_and_every_gated_stage_is_open(repo):
    _write(repo, good_package(repo))
    r = RP.resolve(repo, "avatar-a", "forearm-left", _cand(repo))
    assert r["blocking"] == [] and r["problems"] == [] and r["stale"] is False and r["unresolved_tasks"] == []
    assert r["stages"] == {s: [] for s in RP.GATED_STAGES}
    assert r["later_stages"] == {"unity_integration": {"gated": False, "mechanics_layers": ["blender_motion", "unity_transfer"], "missing_mechanics_layers": []},
                                 "runtime_test": {"gated": False, "mechanics_layers": ["vrchat_runtime"], "missing_mechanics_layers": []}}
    assert r["anatomy_contract"] == "PRESENT" and r["region_declared"] and r["declared_by"] == "its own package" and r["region_required"] is False       # a segment between joints: its package declares it
    assert r["region_type"] == "limb_segment" and r["region_type_qualified"] and r["region_type_needs"]["views"] == list(VIEWS)
    assert r["sections"]["visual_references"] == 4 and r["sections"]["dimensions"] == {"measurements": 2, "interfaces": 2} and r["sections"]["retained"] == "POINTER"
    assert r["retained"] == {"forearm-left": {"record": "MISSING", "path": "avatar-projects/avatar-a/region-mechanics/forearm-left.json"}}                 # pointed at, never copied
    assert RP.authoring_preflight(repo, "avatar-a", "forearm-left", _cand(repo)) == []
    assert RP.authoring_preflight(repo, "avatar-a", "forearm-left", _cand(repo), target_sha256="7" * 64) == []


def test_a_diagnostic_target_proceeds_without_a_demonstrated_recipe_and_an_applied_one_does_not(repo):
    pkg = good_package(repo)
    pkg["recipes"] = [r for r in pkg["recipes"] if r["status"] == "research_suggestion"]
    _write(repo, pkg)
    args = (repo, "avatar-a", "forearm-left", _cand(repo))
    why = RP.authoring_preflight(*args, diagnostic_target=True)                                                                                            # a note with no plan is not a recipe to work from
    assert why[0].startswith("NO RECIPE READY") and any("no qualification plan" in w for w in why) and why == RP.authoring_preflight(*args, stage="target_development")
    RF.bind_plan(repo, pkg)                                                                                                                                # a COMPLETE plan is enough to develop a separate target
    _write(repo, pkg)
    assert RP.authoring_preflight(*args, diagnostic_target=True) == [] == RP.authoring_preflight(*args, stage="target_development")
    assert "no demonstrated recipe (1 research suggestion(s) recorded)" in RP.resolve(*args)["unresolved_tasks"]                                           # reported as a task...
    why = RP.authoring_preflight(*args)
    assert len(why) == 1 and why[0].startswith("no demonstrated recipe") and why == RP.authoring_preflight(*args, stage="applied_authoring")              # ...and a refusal once it would be applied
    pkg["recipes"][0]["status"] = "demonstrated"                                                                                                           # a label is not a demonstration
    _write(repo, pkg)
    assert any("called demonstrated without evidence" in p for p in RP.authoring_preflight(*args, diagnostic_target=True))


def test_work_on_a_region_does_not_start_without_a_recipe_of_its_own_or_while_its_plan_lists_a_missing_reference(repo):
    """the region authoring standard: authority, then the recipe of that part, then work.  The path that admitted the rejected forearm experiment (2026-11-15): target
    development did not ask for a recipe at all, so a plan that still listed missing references did not stop it."""
    args = (repo, "avatar-a", "forearm-left", _cand(repo))
    pkg = _early(repo)
    _write(repo, pkg)
    assert RP.authoring_preflight(*args, stage="target_development") == []                                   # the control: a complete plan
    RF.bind_plan(repo, pkg, mutate=lambda d: d.update(missing_evidence=["a relaxed inner view at the rest rotation of this arm"]))
    _write(repo, pkg)
    for stage in ("target_development", "applied_authoring", "target_approval"):
        why = RP.authoring_preflight(*args, stage=stage)
        assert why[0].startswith("NO RECIPE READY") and any("MISSING REFERENCE OR EVIDENCE: a relaxed inner view" in w for w in why), (stage, why)
    assert RP.authoring_preflight(*args, stage="scoped_repair") == []                                        # a repair of a recorded technical defect is not new authoring
    pkg["recipes"] = []
    _write(repo, pkg)
    assert any(w.startswith("NO RECIPE:") for w in RP.authoring_preflight(*args, stage="target_development"))
    other = good_package(repo, product="avatar-b", region="lower-leg-right")                                # another avatar and region: its own demonstrated recipe opens its own work
    _write(repo, other)
    assert RP.authoring_preflight(repo, "avatar-b", "lower-leg-right", _cand(repo), stage="target_development") == []
    other["recipes"] = [{"description": "borrowed from the arm", "status": "research_suggestion", "limitations": "none"}]
    _write(repo, other)
    assert RP.authoring_preflight(repo, "avatar-b", "lower-leg-right", _cand(repo), stage="target_development")[0].startswith("NO RECIPE READY")


# ------------------------------------------------------------------------------------------------------------------------------------------------ stage-specific requirements
def _early(repo):
    """an honest EARLY package: references, landmarks, dimensions and both interfaces recorded and the rest form shown; nothing demonstrated, one interface not yet measured with
    its neighbour, the proportion check still open, and no Blender-motion / Unity / VRChat evidence at all"""
    pkg = good_package(repo)
    pkg["recipes"] = [r for r in pkg["recipes"] if r["status"] == "research_suggestion"]
    pkg["mechanics_evidence"] = [m for m in pkg["mechanics_evidence"] if m["layer"] == "rest_appearance"]
    pkg["dimensions"]["interfaces"][1]["measured_together_with_neighbour"] = False
    pkg["proportion_checks"][0]["verdict"] = "FAIL"
    RF.bind_plan(repo, pkg)                                                                                  # its one method has a COMPLETE qualification plan (PLAN_READY), nothing demonstrated
    return pkg


def test_target_development_does_not_ask_for_motion_unity_or_runtime_evidence_and_the_later_stages_ask_for_more(repo):
    _write(repo, _early(repo))
    args = (repo, "avatar-a", "forearm-left", _cand(repo))
    r = RP.resolve(*args)
    assert r["problems"] == [] and r["stages"]["target_development"] == [] == RP.authoring_preflight(*args, diagnostic_target=True)      # a FAIL is what the target works on
    assert not any(layer in w for s in RP.GATED_STAGES for w in r["stages"][s] for layer in ("blender_motion", "unity_transfer", "vrchat_runtime"))
    assert r["later_stages"]["unity_integration"]["missing_mechanics_layers"] == ["blender_motion", "unity_transfer"]                    # reported, never a refusal
    assert r["later_stages"]["runtime_test"]["missing_mechanics_layers"] == ["vrchat_runtime"]
    assert r["stages"]["scoped_repair"] == []
    assert r["stages"]["target_approval"] == ["proportion check wrist_to_hand is FAIL"]
    assert r["stages"]["applied_authoring"] == ["no demonstrated recipe: applying a shape or appearance needs a method shown to work; develop it as a diagnostic target (not applied) first",
                                                "interface wrist was not measured together with its neighbour hand-left", "proportion check wrist_to_hand is FAIL"]
    assert RP.authoring_preflight(*args) == r["stages"]["applied_authoring"]


@pytest.mark.parametrize("mutate,text", [
    (lambda p: p["visual_references"].pop(), "no visual reference for view inner"),
    (lambda p: p["visual_references"][2].update(permitted_use="comparison_only"), "no visual reference for view outer"),
    (lambda p: p.update(landmarks=[]), "no landmark is recorded (locate them on the candidate; none is assumed)"),
    (lambda p: p["dimensions"].update(measurements=[]), "no dimension is measured on the candidate"),
    (lambda p: (p["dimensions"]["interfaces"].pop(0)), "1 interface(s) recorded; this region type needs at least 2 (each neighbour it meets)"),
    (lambda p: p.update(proportion_checks=[]), "no proportion check is recorded"),
    (lambda p: p.update(mechanics_evidence=[]), "no mechanics evidence for layer rest_appearance"),
])
def test_target_development_is_refused_for_each_missing_piece_of_what_the_region_type_needs(repo, mutate, text):
    pkg = _early(repo)
    _write(repo, pkg)
    args = (repo, "avatar-a", "forearm-left", _cand(repo))
    assert RP.authoring_preflight(*args, stage="target_development") == []                                   # the control
    mutate(pkg)
    _write(repo, pkg)
    for stage in ("target_development", "applied_authoring", "target_approval"):
        assert text in RP.authoring_preflight(*args, stage=stage), stage
    assert text in RP.resolve(*args)["stages"]["target_development"]


def test_a_scoped_repair_needs_this_candidates_package_and_one_usable_reference_and_nothing_more(repo):
    cand = _cand(repo)
    pkg = RF.repair_only_package(repo, "avatar-a", "collar", cand)
    _write(repo, pkg)
    args = (repo, "avatar-a", "collar", cand)
    assert RP.problems(repo, pkg) == [] and RP.authoring_preflight(*args, stage="scoped_repair") == []
    assert len(RP.authoring_preflight(*args, stage="target_development")) >= 4 and RP.authoring_preflight(*args) != []        # the same package is not enough to develop or apply a shape
    assert RP.authoring_preflight(repo, "avatar-a", "collar", "c" * 64, stage="scoped_repair")[0].startswith("STALE: the package describes candidate")
    assert any("REJECTED TARGET" in w for w in RP.authoring_preflight(*args, stage="scoped_repair", target_sha256="9" * 64)) is False     # no rejection recorded for it
    pkg["visual_references"][0]["permitted_use"] = "comparison_only"
    _write(repo, pkg)
    assert RP.authoring_preflight(*args, stage="scoped_repair") == ["no visual reference that may guide authoring (teaching_reference or design_authority)"]
    assert RP.authoring_preflight(repo, "avatar-a", "sash", cand, stage="scoped_repair")[0].startswith("no reference package for avatar-a / sash")


def test_stages_come_from_the_contract_and_an_unknown_stage_or_requirement_is_never_read_as_met(repo):
    _write(repo, good_package(repo))
    args = (repo, "avatar-a", "forearm-left", _cand(repo))
    for stage, text in (("unity_integration", "reported only"), ("runtime_test", "reported only"), ("made_up", "is not declared")):
        with pytest.raises(ValueError, match=text):
            RP.authoring_preflight(*args, stage=stage)
    contract = RP.load_contract(repo)
    assert [s for s, spec in contract["stages"].items() if spec["gated"]] == list(RP.GATED_STAGES)
    assert set(contract["stage_requirements"]) == {x for s in RP.GATED_STAGES for x in RP.stage_requirements(contract, s)[0]}
    for stage in RP.GATED_STAGES:                                                                              # no gated stage asks for the later layers
        assert set(RP.stage_requirements(contract, stage)[1]) <= {"rest_appearance"}
    assert RP.stage_requirements(contract, "applied_authoring")[0][:3] == contract["stages"]["target_development"]["requires"][:3]      # `includes` is followed, earliest first
    contract["stages"]["scoped_repair"]["requires"].append("a_check_nobody_wrote")
    (repo / RP.CONTRACT).write_text(json.dumps(contract), encoding="utf-8")
    assert any("a_check_nobody_wrote" in w and "does not implement" in w for w in RP.authoring_preflight(*args, stage="scoped_repair"))


def test_the_contract_states_the_same_writer_gate_constants_as_the_code():
    gate = RP.load_contract(REPO)["writer_gate"]
    assert tuple(gate["appearance_data_types"]) == RP.APPEARANCE_DATA_TYPES and tuple(gate["non_appearance_data_types"]) == RP.NON_APPEARANCE_DATA_TYPES
    assert tuple(gate["non_appearance_classes"]) == RP.NON_APPEARANCE_CLASSES
    assert set(RP.APPEARANCE_DATA_TYPES) | set(RP.NON_APPEARANCE_DATA_TYPES) == set(component_digest.DATA_TYPES)                        # every data type is on one side
    assert RP.load_contract(REPO)["method_demonstration"]["schema"] == RP.DEMONSTRATION_SCHEMA
    classes = {v.get("class") for v in json.loads((REPO / "contracts/pipeline/writer-gate.json").read_text(encoding="utf-8"))["scripts"].values()}
    assert classes <= set(RP.NON_APPEARANCE_CLASSES) | {"visible_geometry"}


# ------------------------------------------------------------------------------------------------------------------------------------------------ the Codex review, as a regression
def _codex_fixture(root):
    """tests of builds/_agents/codex-reference-package-review-daa9ae60/reproduce.py, ported: one URL-only front reference, no landmarks / dimensions / interfaces, and a
    `demonstrated` recipe pointing at an unrelated text file"""
    _contracts(root)
    _put(root, "contracts/anatomy/demo.json", {"arm_chains": [{"side": "Left"}]})
    ev = _put(root, "evidence.txt", b"This file contains no demonstration or measurements.")
    pkg = {"schema": RP.SCHEMA, "product_id": "demo", "region": "forearm-left", "region_type": "limb_segment", "candidate": {"id": "demo-candidate", "sha256": "a" * 64},
           "visual_references": [{"id": "front-only", "url": "https://example.org/front", "view": "front", "permitted_use": "teaching_reference"}],
           "references_3d": [], "landmarks": [], "dimensions": {"measurements": [], "interfaces": [], "may_change": [], "protected": []},
           "recipes": [{"description": "a supposed proven method", "status": "demonstrated", "evidence": ev}], "mechanics_evidence": [], "examples": [], "proportion_checks": []}
    _write(root, pkg)


def test_the_four_refusals_the_codex_review_found_missing_are_now_made_and_a_complete_package_still_passes(tmp_path):
    _codex_fixture(tmp_path)
    applied = RP.authoring_preflight(tmp_path, "demo", "forearm-left", "a" * 64)
    assert any("is not a readable JSON demonstration record" in w for w in applied) and "no landmark is recorded (locate them on the candidate; none is assumed)" in applied
    assert {"no visual reference for view back", "no visual reference for view outer", "no visual reference for view inner"} <= set(applied)
    approval = RP.approval_block(tmp_path, "demo", "forearm-left")[1]
    assert "reference package: no dimension is measured on the candidate" in approval and any("needs at least 2" in w for w in approval)
    no_purpose = RP.writer_gate_problems(tmp_path, "missing-product", "a" * 64, {"region": "forearm-left"})
    assert len(no_purpose) == 1 and no_purpose[0].startswith("REFERENCE_PACKAGE (forearm-left, applied_authoring): no reference package for missing-product / forearm-left")
    absent = RP.approval_block(tmp_path, "missing-product", "forearm-left")
    assert absent[0]["package"] == "MISSING" and len(absent[1]) == 1 and absent[1][0].startswith("reference package: no reference package for missing-product / forearm-left")
    _write(tmp_path, good_package(tmp_path, product="demo", candidate_sha256="a" * 64))                       # the paired control: the same four questions, a complete package
    assert RP.authoring_preflight(tmp_path, "demo", "forearm-left", "a" * 64) == []
    assert RP.approval_block(tmp_path, "demo", "forearm-left")[1] == []
    assert RP.writer_gate_problems(tmp_path, "demo", "a" * 64, {"region": "forearm-left", "recipe_id": "segment-surface"}) == []
    unnamed = RP.writer_gate_problems(tmp_path, "demo", "a" * 64, {"region": "forearm-left"})                 # a writer that does not say which recipe it runs is refused (review 2026-11-15 finding 3)
    assert len(unnamed) == 1 and "NO RECIPE SELECTED" in unnamed[0]


# ------------------------------------------------------------------------------------------------------------------------------------------------ demonstrated recipes
def _rule(repo, product, proposals, name="2026-01-01-target"):
    _put(repo, "avatar-projects/%s/diagnostics/%s/rulings.json" % (product, name), {"schema": RP.RULINGS_SCHEMA, "product": product, "proposals": proposals})


@pytest.mark.parametrize("change,text", [
    (dict(raw=b"The method was tried and it looked fine."), "is not a readable JSON demonstration record"),
    (dict(raw=json.dumps({"measured_on": "x", "region": "forearm-left"}).encode()), "does not declare schema af-method-demonstration/1"),
    (dict(mutate=lambda d: d.update(product_id="avatar-b")), "is of product 'avatar-b', not 'avatar-a'"),
    (dict(mutate=lambda d: d.update(region="forearm-right")), "is of region 'forearm-right', not 'forearm-left'"),
    (dict(mutate=lambda d: d.update(input_sha256="b" * 64)), "was run on input bbbbbbbbbbbb, not on the package's candidate"),
    (dict(mutate=lambda d: d.update(method={"recipe_id": "another-method"})), "demonstrates method 'another-method', not this recipe"),
    (dict(mutate=lambda d: d.pop("method")), "demonstrates method None, not this recipe"),
    (dict(mutate=lambda d: d["inspected"].update(images=[])), "lists no inspected images"),
    (dict(mutate=lambda d: d["inspected"]["images"].pop(3)), "has no capture of the result for view inner"),                                     # images 0-3 are the result captures (audit Q2)
    (dict(mutate=lambda d: d["inspected"]["images"][0].update(sha256="0" * 64)), "inspected image (front): demo/avatar-a-forearm-left-result-front.png no longer matches its sha256"),
    (dict(mutate=lambda d: d["inspected"]["images"][0].update(path="refs/never-rendered.png")), "refs/never-rendered.png does not exist"),
    (dict(mutate=lambda d: d["inspected"]["reviews"].pop()), "has no independent review"),
    (dict(mutate=lambda d: d["inspected"]["reviews"].pop(0)), "has no author review"),
    (dict(mutate=lambda d: d["inspected"]["reviews"][1]["reviewer"].update(id="author-session")), "by the same reviewer id"),
    (dict(mutate=lambda d: d["inspected"]["reviews"][1].update(verdict="NOT READY")), "review by reviewer-session (independent) has verdict 'NOT READY', not ACCEPTED"),
    (dict(mutate=lambda d: d["inspected"]["reviews"][0].update(notes=" ")), "review by author-session (author) has no notes"),
    (dict(mutate=lambda d: d["inspected"]["reviews"][0].update(reviewer={"id": "x", "kind": "bystander"})), "has a review without reviewer {id, kind: author | independent}"),
    (dict(mutate=lambda d: d.pop("inspected")), "has no author review"),
    (dict(mutate=lambda d: d["result"].update(sha256=d["input_sha256"])), "names a result identical to its input"),
    (dict(mutate=lambda d: d["result"].pop("sha256")), "names no result {sha256}"),
    (dict(mutate=lambda d: d["result"].update(sha256="9" * 64)), "names result 999999999999, which is the subject of a rejection"),          # the package's own rejected example
    (dict(mutate=lambda d: d["result"].update(sha256="d" * 64)), "names result dddddddddddd, which is the subject of a rejection"),          # a rejection ruling for this scope
    (dict(mutate=lambda d: d["result"].pop("applied")), "does not say whether the result was applied"),
])
def test_a_recipe_is_demonstrated_only_by_a_complete_candidate_bound_demonstration_record(repo, change, text):
    _rule(repo, "avatar-a", [{"id": "target-1", "ruling": "REJECTED", "by": "Gary", "subject_sha256": "d" * 64, "scopes": ["forearm-left"]}])
    pkg = good_package(repo)
    _write(repo, pkg)
    args = (repo, "avatar-a", "forearm-left", _cand(repo))
    assert RP.problems(repo, pkg) == [] and RP.authoring_preflight(*args) == []                               # the control: the complete record demonstrates the recipe
    RF.bind_demonstration(repo, pkg, **change)                                                                # a correctly hashed file that does not say what a demonstration says
    _write(repo, pkg)
    probs = RP.problems(repo, pkg)
    assert any(text in p for p in probs) and all(p.startswith("recipe 'segment-surface' is called demonstrated but its evidence") for p in probs), probs
    why = RP.authoring_preflight(*args)
    assert any(text in w for w in why) and any(w.startswith("no demonstrated recipe") for w in why)           # the hash is fine; the recipe still does not count
    early = RP.authoring_preflight(*args, diagnostic_target=True)                                             # and a dishonest package is refused at every stage
    assert early[:len(probs)] == probs and early[len(probs)].startswith("NO RECIPE READY") and all(w.startswith("recipe ") for w in early[len(probs) + 1:])


def test_a_demonstration_of_a_described_method_binds_its_description_and_one_valid_recipe_is_enough(repo):
    pkg = good_package(repo)
    pkg["recipes"] = [{"description": "relax along the bone", "status": "demonstrated", "limitations": "rest form only"}]
    RF.bind_demonstration(repo, pkg)
    assert RP.problems(repo, pkg) == []
    RF.bind_demonstration(repo, pkg, mutate=lambda d: d.update(method={"description": "some other idea"}))
    assert any("demonstrates method 'some other idea', not this recipe (description 'relax along the bone')" in p for p in RP.problems(repo, pkg))


# ------------------------------------------------------------------------------------------------------------------------------------------------ wrong avatar / reference
def test_a_landmark_or_measurement_borrowed_from_another_avatar_or_asset_is_refused(repo):
    pkg = good_package(repo)
    pkg["landmarks"][0]["source"] = {"product_id": "avatar-b", "asset_sha256": _cand(repo)}
    pkg["landmarks"][1]["source"]["asset_sha256"] = "b" * 64
    pkg["dimensions"]["measurements"][0]["measured_on_sha256"] = "b" * 64
    probs = RP.problems(repo, pkg)
    assert sum("is BORROWED" in p for p in probs) == 2 and any("measurement 'length' was measured on bbbbbbbbbbbb" in p for p in probs)
    _write(repo, pkg)
    assert any("BORROWED" in w for w in RP.authoring_preflight(repo, "avatar-a", "forearm-left", _cand(repo)))


def test_a_package_copied_into_another_avatars_folder_is_not_that_avatars_package(repo):
    _write(repo, good_package(repo), product="avatar-b")                                               # avatar-a's package placed under avatar-b
    r = RP.resolve(repo, "avatar-b", "forearm-left", _cand(repo))
    assert any(p.startswith("WRONG AVATAR") for p in r["blocking"])
    assert "no anatomy contract (contracts/anatomy/avatar-b.json): the regions this avatar requires cannot be derived" in r["unresolved_tasks"]
    assert any("WRONG AVATAR" in w for w in RP.authoring_preflight(repo, "avatar-b", "forearm-left", _cand(repo)))


def test_a_rig_only_landmark_is_not_an_observed_surface_and_an_evidenced_one_needs_evidence(repo):
    pkg = good_package(repo)
    pkg["landmarks"][0].update(basis=["existing_bone", "bone_name"])
    pkg["landmarks"][1].update(evidence=None, uncertainty_mm=None)
    probs = RP.problems(repo, pkg)
    assert any("'widest_girth' rests only on the existing rig" in p for p in probs)
    assert any("'ulna_line' claims MEASURED without hash-bound evidence" in p for p in probs) and any("without an uncertainty_mm" in p for p in probs)
    pkg["landmarks"][0].update(kind="inferred_internal", status="ASSUMED")                              # said honestly, the same landmark is a task, not a problem
    pkg["landmarks"][1].update(status="UNRESOLVED")
    assert RP.problems(repo, pkg) == []
    _write(repo, pkg)
    tasks = RP.resolve(repo, "avatar-a", "forearm-left")["unresolved_tasks"]
    assert "landmark widest_girth is ASSUMED" in tasks and "landmark ulna_line is UNRESOLVED" in tasks


@pytest.mark.parametrize("mutate,text", [
    (lambda p: p["references_3d"].append({"id": "kit", "path": "refs/source.glb", "sha256": p["references_3d"][0]["sha256"], "permitted_use": "teaching_reference",
                                          "may_be_imported_into_candidate": True}), "importable teaching reference with no license"),
    (lambda p: p["references_3d"][0].update(permitted_use="comparison_only"), "comparison_only and may not be imported"),
    (lambda p: p["visual_references"][0].update(sha256="0" * 64), "no longer matches its sha256"),
    (lambda p: p["visual_references"][0].update(path="refs/gone.png"), "refs/gone.png does not exist"),
    (lambda p: p["visual_references"][0].pop("sha256"), "carries no sha256"),
    (lambda p: p["examples"][0].pop("subject_sha256"), "names no subject_sha256"),
    (lambda p: p["examples"][0].update(subject_sha256=p["visual_references"][1]["sha256"]), "subject of a REJECTED example and is offered as design_authority"),
    (lambda p: p["retained"].update(components=[{"name": "skin", "fingerprint": "f1"}]), "never duplicates fingerprints"),
    (lambda p: p.update(region_type="wing"), "region_type 'wing' is not declared"),
    (lambda p: p["dimensions"]["protected"].append("mid_girth"), "both protected and changeable: mid_girth"),
])
def test_each_dishonest_or_unusable_entry_is_an_integrity_problem(repo, mutate, text):
    pkg = good_package(repo)
    assert RP.problems(repo, pkg) == []
    mutate(pkg)
    assert any(text in p for p in RP.problems(repo, pkg)), RP.problems(repo, pkg)


def test_a_rejected_subject_may_stay_as_a_comparison_only_reference(repo):
    pkg = good_package(repo)
    pkg["examples"][0]["subject_sha256"] = pkg["visual_references"][1]["sha256"]
    pkg["visual_references"][1]["permitted_use"] = "comparison_only"
    assert RP.problems(repo, pkg) == []
    _write(repo, pkg)
    assert "no visual reference for view back" in RP.resolve(repo, "avatar-a", "forearm-left")["unresolved_tasks"]      # kept for comparison; it no longer covers the view
    assert "no visual reference for view back" in RP.authoring_preflight(repo, "avatar-a", "forearm-left", _cand(repo), diagnostic_target=True)


# ------------------------------------------------------------------------------------------------------------------------------------------------ stale
def test_a_package_is_stale_for_another_candidate_and_after_a_bound_file_changes(repo):
    _write(repo, good_package(repo))
    cand = _cand(repo)
    assert RP.resolve(repo, "avatar-a", "forearm-left", cand)["stale"] is False
    later = RP.resolve(repo, "avatar-a", "forearm-left", "c" * 64)
    assert later["stale"] and later["stale_reasons"] == ["the package describes candidate %s, not cccccccccccc" % cand[:12]]
    for stage in RP.GATED_STAGES:
        assert later["stages"][stage] == ["STALE: the package describes candidate %s, not cccccccccccc" % cand[:12]]
    assert any(w.startswith("STALE: the package describes candidate") for w in RP.authoring_preflight(repo, "avatar-a", "forearm-left", "c" * 64))
    (repo / "refs/avatar-a-forearm-left-inner.png").write_bytes(b"repainted after the package was written")
    r = RP.resolve(repo, "avatar-a", "forearm-left", cand)
    assert r["stale"] and any("visual reference 'ref-inner' changed after it was bound" in s for s in r["stale_reasons"])
    assert any(w.startswith("STALE:") for w in RP.authoring_preflight(repo, "avatar-a", "forearm-left", cand))


# ------------------------------------------------------------------------------------------------------------------------------------------------ missing, undeclared, unqualified
def test_a_required_region_without_a_package_is_a_specific_task_and_never_an_invented_value(repo):
    r = RP.resolve(repo, "avatar-a", "elbow-left", _cand(repo))
    assert r["package"] == "MISSING" and r["region_required"] and r["declared_by"] == "anatomy contract (arm_chains[Left])" and r["region_type"] == "joint_region"
    assert r["unresolved_tasks"] == ["no reference package for elbow-left (avatar-projects/avatar-a/reference-package/elbow-left.json): establish it from this avatar's own references and measurements"]
    assert not any("rebuild" in t.lower() for t in r["unresolved_tasks"])
    assert all(len(r["stages"][s]) == 1 and r["stages"][s][0].startswith("no reference package for avatar-a / elbow-left") for s in RP.GATED_STAGES)
    why = RP.authoring_preflight(repo, "avatar-a", "elbow-left", _cand(repo))
    assert len(why) == 1 and why[0].startswith("no reference package for avatar-a / elbow-left")
    idx = RP.index(repo, "avatar-a")
    assert sorted(idx["regions"]) == ["elbow-left", "hand-left", "shoulder-left", "tail", "wrist-left"] and all(v["package"] == "MISSING" and v["gaps"] for v in idx["regions"].values())
    assert idx["regions"]["hand-left"]["region_type"] == "hand"
    undeclared = RP.resolve(repo, "avatar-a", "wing-left")
    assert undeclared["region_declared"] is False and undeclared["unresolved_tasks"][0] == "region wing-left is not declared: the anatomy contract does not require it and no package declares it"


def test_gaps_of_a_present_package_name_the_exact_missing_thing(repo):
    pkg = good_package(repo)
    pkg["visual_references"] = pkg["visual_references"][:3]                                             # no inner view
    pkg["mechanics_evidence"] = pkg["mechanics_evidence"][:1]
    pkg["dimensions"]["interfaces"][1]["measured_together_with_neighbour"] = False
    pkg["proportion_checks"][0]["verdict"] = "UNRESOLVED"
    _write(repo, pkg)
    tasks = RP.resolve(repo, "avatar-a", "forearm-left", _cand(repo))["unresolved_tasks"]
    assert tasks == ["no visual reference for view inner", "interface wrist was not measured together with its neighbour hand-left", "proportion check wrist_to_hand is UNRESOLVED",
                     "no mechanics evidence for layer blender_motion", "no mechanics evidence for layer unity_transfer", "no mechanics evidence for layer vrchat_runtime"]
    idx = RP.index(repo, "avatar-a")["regions"]["forearm-left"]
    assert idx["package"] == "PRESENT" and idx["gaps"] == tasks and idx["sections"]["mechanics_evidence"] == 1 and idx["required_by_anatomy"] is False


def test_an_unqualified_region_type_is_reported_and_refuses_authoring(repo):
    r = RP.resolve(repo, "avatar-a", "tail")
    assert r["region_type"] == "tail_or_chain" and r["region_type_qualified"] is False and any(t.startswith("region type tail_or_chain is unqualified") for t in r["unresolved_tasks"])
    _write(repo, good_package(repo, region="tail", region_type="tail_or_chain"))
    r = RP.resolve(repo, "avatar-a", "tail", _cand(repo))
    assert r["problems"] == [] and any(t.startswith("region type tail_or_chain is unqualified") for t in r["unresolved_tasks"])        # recordable and readable...
    for stage in RP.GATED_STAGES:                                                                                                      # ...and refused at every gated stage
        assert RP.authoring_preflight(repo, "avatar-a", "tail", _cand(repo), stage=stage) == ["region type tail_or_chain is unqualified: no requirements exist to author it against"]
    contract = RP.load_contract(repo)
    assert not RP.qualified(contract, "other_declared") and not RP.qualified(contract, "never-declared")
    assert all(RP.qualified(contract, t) == (spec.get("status") == "qualified" and bool(spec.get("needs"))) for t, spec in contract["region_types"].items())


def test_a_garment_resolves_through_its_own_package_without_an_anatomy_entry(repo):
    pkg = good_package(repo, product="avatar-c", region="collar", region_type="garment", views=GARMENT_VIEWS)      # avatar-c declares no anatomy at all
    pkg["dimensions"]["interfaces"] = pkg["dimensions"]["interfaces"][1:]
    pkg["landmarks"] = []                                                                               # a garment's sections do not list landmarks: none is demanded
    _write(repo, pkg)
    r = RP.resolve(repo, "avatar-c", "collar", _cand(repo))
    assert r["anatomy_contract"] == "MISSING" and r["region_declared"] and r["declared_by"] == "its own package" and r["region_type"] == "garment" and r["region_type_qualified"]
    assert r["blocking"] == [] and r["unresolved_tasks"] == []                                          # a garment needs no anatomy contract
    assert RP.authoring_preflight(repo, "avatar-c", "collar", _cand(repo)) == []
    assert list(RP.index(repo, "avatar-c")["regions"]) == ["collar"]
    body = RP.resolve(repo, "avatar-c", "elbow-left")                                                   # a body region of the same avatar still needs its anatomy declared
    assert body["unresolved_tasks"][0].startswith("no anatomy contract (contracts/anatomy/avatar-c.json)")


# ------------------------------------------------------------------------------------------------------------------------------------------------ rejections
def test_a_target_the_owner_rejected_for_this_scope_is_not_authored_again(repo):
    _write(repo, good_package(repo))
    bad, other = "d" * 64, "e" * 64
    _rule(repo, "avatar-a", [{"id": "target-1", "ruling": "REJECTED", "by": "Gary", "subject_sha256": bad, "scopes": ["forearm-left", "forearm-right"]},
                             {"id": "target-2", "ruling": "NOT PROPOSED", "by": "Lead", "subject_sha256": other},
                             {"id": "tail-target", "ruling": "REJECTED", "by": "Gary", "subject_sha256": other, "scopes": ["tail"]}])
    cand = _cand(repo)
    r = RP.resolve(repo, "avatar-a", "forearm-left", cand)
    assert [q["id"] for q in r["prior_rejections"]] == ["target-1"] and r["prior_rejections"][0]["rulings_path"] == "avatar-projects/avatar-a/diagnostics/2026-01-01-target/rulings.json"
    why = RP.authoring_preflight(repo, "avatar-a", "forearm-left", cand, target_sha256=bad, diagnostic_target=True)
    assert len(why) == 1 and why[0].startswith("REJECTED TARGET: dddddddddddd") and "target-1 by Gary" in why[0]
    assert RP.authoring_preflight(repo, "avatar-a", "forearm-left", cand, target_sha256=bad, stage="scoped_repair") == why                # at every gated stage
    assert RP.authoring_preflight(repo, "avatar-a", "forearm-left", cand, target_sha256=other) == []      # withdrawn by the Lead, and rejected for another scope: not a rejection here
    assert any("REJECTED TARGET" in w for w in RP.authoring_preflight(repo, "avatar-a", "forearm-left", cand, target_sha256="9" * 64))    # the package's own rejected example
    _put(repo, "avatar-projects/avatar-a/candidate-rulings.json", {"rulings": [{"sha256": "f" * 64, "label": "old build", "ruling": "REJECTED", "basis": "worn and rejected"}]})
    assert any("REJECTED TARGET: ffffffffffff" in w for w in RP.authoring_preflight(repo, "avatar-a", "forearm-left", cand, target_sha256="f" * 64))


def test_unreadable_rulings_are_not_an_absence_of_rejections(repo):
    _write(repo, good_package(repo))
    p = repo / "avatar-projects/avatar-a/diagnostics/x/rulings.json"
    p.parent.mkdir(parents=True)
    p.write_text("{ truncated", encoding="utf-8")
    r = RP.resolve(repo, "avatar-a", "forearm-left", _cand(repo))
    assert r["rulings_unreadable"] and r["rulings_unreadable"][0] in r["unresolved_tasks"]
    for stage in RP.GATED_STAGES:
        assert any("cannot be read" in w for w in RP.authoring_preflight(repo, "avatar-a", "forearm-left", _cand(repo), stage=stage))


# ------------------------------------------------------------------------------------------------------------------------------------------------ misleading proportion PASS
def test_a_taper_measured_alone_cannot_pass_wrist_to_hand_proportions(repo):
    pkg = good_package(repo)
    pkg["dimensions"]["interfaces"][1]["measured_together_with_neighbour"] = False                      # the forearm's own taper was measured; the wrist was never measured WITH the hand
    probs = RP.problems(repo, pkg)
    assert len(probs) == 1 and probs[0].startswith("MISLEADING PASS: proportion check 'wrist_to_hand' passes over interface 'wrist'") and "hand-left" in probs[0]
    _write(repo, pkg)
    assert any("MISLEADING PASS" in w for w in RP.authoring_preflight(repo, "avatar-a", "forearm-left", _cand(repo), diagnostic_target=True))
    for covers, text in (([], "names no interface it covers"), (["knuckles"], "which dimensions.interfaces does not record")):
        q = copy.deepcopy(pkg)
        q["proportion_checks"][0]["covers_interfaces"] = covers
        assert any(text in p for p in RP.problems(repo, q))
    pkg["proportion_checks"][0]["verdict"] = "UNRESOLVED"                                               # said honestly it is a task, not a dishonest record
    assert RP.problems(repo, pkg) == []


# ------------------------------------------------------------------------------------------------------------------------------------------------ approval readiness (targets)
def test_a_proposed_target_is_held_while_its_scope_has_no_package_an_open_proportion_check_or_a_problem(repo):
    q = dict(purpose="shape_target", subject_kind="target")
    no_review = "no internal visual review is recorded for this exact subject, scope and purpose"
    none = AR.status(repo, "avatar-a", "c" * 64, "forearm-left", **q)                                   # no package: an objection of its own
    assert none["reference_package"]["package"] == "MISSING" and none["problems"][0] == no_review and len(none["problems"]) == 3
    assert none["problems"][1].startswith("FORM COVERAGE UNKNOWN: forearm-left is not a region of the anatomy contract of avatar-a")          # nothing this avatar declares names the scope
    assert none["problems"][2].startswith("reference package: no reference package for avatar-a / forearm-left")
    assert "reference_package" not in AR.status(repo, "avatar-a", "c" * 64, "forearm-left")              # candidates are not read against it
    pkg = good_package(repo)
    _write(repo, pkg)
    ok = AR.status(repo, "avatar-a", "c" * 64, "forearm-left", **q)                                     # the control: a complete package adds no objection
    assert ok["problems"][0] == no_review and not any(p.startswith("reference package") for p in ok["problems"]) and ok["reference_package"]["proportion_checks"] == {"wrist_to_hand": "PASS"} and ok["reference_package"]["stages"]["target_approval"] == []
    pkg["proportion_checks"][0]["verdict"] = "UNRESOLVED"
    _write(repo, pkg)
    held = AR.status(repo, "avatar-a", "c" * 64, "forearm-left", **q)
    assert held["state"] == "INTERNAL_REVIEW_REQUIRED" and not held["approval_request_allowed"] and "reference package: proportion check wrist_to_hand is UNRESOLVED" in held["problems"]
    pkg["proportion_checks"][0]["verdict"] = "PASS"
    pkg["dimensions"]["interfaces"][1]["measured_together_with_neighbour"] = False
    _write(repo, pkg)
    assert any(p.startswith("reference package: MISLEADING PASS") for p in AR.status(repo, "avatar-a", "c" * 64, "forearm-left", **q)["problems"])


@pytest.mark.parametrize("mutate,text", [
    (lambda p: p["proportion_checks"][0].update(verdict="FAIL"), "reference package: proportion check wrist_to_hand is FAIL"),
    (lambda p: p["visual_references"].pop(), "reference package: no visual reference for view inner"),
    (lambda p: p.update(landmarks=[]), "reference package: no landmark is recorded (locate them on the candidate; none is assumed)"),
    (lambda p: p["dimensions"].update(measurements=[]), "reference package: no dimension is measured on the candidate"),
    (lambda p: p["dimensions"]["interfaces"].pop(0), "reference package: 1 interface(s) recorded; this region type needs at least 2 (each neighbour it meets)"),
    (lambda p: p.update(mechanics_evidence=[]), "reference package: no mechanics evidence for layer rest_appearance"),
])
def test_a_target_with_complete_reviews_is_still_held_by_each_unmet_approval_requirement(tmp_path, mutate, text):
    from tests.unit.qa.test_approval_readiness import evidence
    sha, _, _ = evidence(tmp_path, "test-cat", "forearm-left", purpose="shape_target", kind="target", declare_type="limb_segment")   # complete reviews AND a complete limb package
    q = dict(purpose="shape_target", subject_kind="target")
    form = [p for p in AR.status(tmp_path, "test-cat", sha, "forearm-left", **q)["problems"]]             # the control: a declared limb owes its form check and nothing else is open
    assert len(form) == 1 and form[0].startswith("FORM CHECK NOT RUN (limb_form)")
    pkg = json.loads(RP.record_path(tmp_path, "test-cat", "forearm-left").read_text(encoding="utf-8"))
    mutate(pkg)
    _write(tmp_path, pkg)
    held = AR.status(tmp_path, "test-cat", sha, "forearm-left", **q)
    assert held["state"] == "INTERNAL_REVIEW_REQUIRED" and not held["approval_request_allowed"] and held["problems"] == form + [text]
    with pytest.raises(AR.NotReady, match="reference package"):
        AR.require(tmp_path, "test-cat", sha, "forearm-left", **q)


def test_target_approval_does_not_wait_for_a_demonstrated_recipe_or_later_mechanics_evidence(tmp_path):
    from tests.unit.qa.test_approval_readiness import evidence
    sha, _, _ = evidence(tmp_path, "test-cat", "forearm-left", purpose="shape_target", kind="target")
    pkg = json.loads(RP.record_path(tmp_path, "test-cat", "forearm-left").read_text(encoding="utf-8"))
    pkg["recipes"] = [{"description": "sculpt against the sheets", "status": "research_suggestion", "limitations": "not demonstrated"}]
    pkg["mechanics_evidence"] = [m for m in pkg["mechanics_evidence"] if m["layer"] == "rest_appearance"]
    RF.bind_plan(tmp_path, pkg)                                                                               # a complete plan, nothing demonstrated
    _write(tmp_path, pkg)
    assert AR.status(tmp_path, "test-cat", sha, "forearm-left", purpose="shape_target", subject_kind="target")["state"] == "READY_FOR_GARY"
    pkg["recipes"] = []                                                                                       # a target with NO recipe of record is not offered
    _write(tmp_path, pkg)
    st = AR.status(tmp_path, "test-cat", sha, "forearm-left", purpose="shape_target", subject_kind="target")
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and any("NO RECIPE" in w for w in st["problems"])


# ------------------------------------------------------------------------------------------------------------------------------------------------ real paths: operations
def test_the_operations_registry_exposes_reference_package_read_only_on_every_surface(repo):
    from tools.mcp import factory_ops_server as S
    op = registry.operations()["reference-package"]
    assert op.mutating is False and [a.name for a in op.args] == ["product", "region", "sha256", "request_id"]
    assert "reference-package" in [t["name"] for t in S.Server(repo, read_only=True).tools()]
    _write(repo, _early(repo))
    doc = registry.call(repo, "reference-package", {"product": "avatar-a", "region": "forearm-left", "sha256": _cand(repo)}, read_only=True)
    assert doc["state"] == "OK" and doc["data"]["blocking"] == [] and doc["data"]["package"]["region_type"] == "limb_segment"
    assert doc["data"]["stages"]["target_development"] == [] and doc["data"]["stages"]["applied_authoring"][0].startswith("no demonstrated recipe")      # a fresh session sees which stage is open
    assert "stages open: target_development, scoped_repair (" in doc["summary"] and "is not approval" in doc["summary"]
    assert doc["evidence"][0]["sha256"] == _sha(RP.record_path(repo, "avatar-a", "forearm-left"))
    stale = registry.call(repo, "reference-package", {"product": "avatar-a", "region": "forearm-left", "sha256": "c" * 64})
    assert stale["data"]["stale"] is True and "(STALE)" in stale["summary"] and "stages open: none" in stale["summary"]
    idx = registry.call(repo, "reference-package", {"product": "avatar-a"}, read_only=True)
    assert idx["state"] == "OK" and idx["data"]["regions"]["forearm-left"]["package"] == "PRESENT" and idx["data"]["regions"]["elbow-left"]["package"] == "MISSING"
    assert registry.call(repo, "reference-package", {})["state"] == "REFUSED"


def test_context_carries_the_reference_package_summary_only_when_a_region_is_given(repo, monkeypatch):
    from factory.ops import operations as OPS
    base = {"product": "avatar-a", "avatar_id": "avatar-a", "candidate": {"tag": "A", "sha256": _cand(repo)}, "unknown": [], "records": []}
    monkeypatch.setattr(OPS, "_fallback_context", lambda repo, avatar, region=None: dict(base, region=region))
    with_region = registry.call(repo, "context", {"avatar": "avatar-a", "region": "elbow-left"})["data"]
    assert with_region["reference_package"]["package"] == "MISSING" and with_region["reference_package"]["unresolved_tasks"][0].startswith("no reference package for elbow-left")
    assert set(with_region["reference_package"]["stages"]) == set(RP.GATED_STAGES)
    assert "approval_readiness" in with_region and "reference_package" not in registry.call(repo, "context", {"avatar": "avatar-a"})["data"]


# ------------------------------------------------------------------------------------------------------------------------------------------------ the writer gate: derived, not labelled
@pytest.mark.parametrize("kw,expected", [
    (dict(), True),                                                                                                     # nothing known about the job: not harmless
    (dict(writer_class="visible_geometry"), True),
    (dict(writer_class="a_class_added_later"), True),
    (dict(writer_class="non_visible"), False),
    (dict(writer_class="read_only"), False),
    (dict(writer_class="non_visible", mutable_scope=TROUSER_JOB), True),                                                # positions, shape_keys: the scope decides, not the class
    (dict(writer_class="read_only", mutable_scope=[{"component": "x", "data_types": ["uv"], "rows": "all"}]), True),
    (dict(writer_class="visible_geometry", mutable_scope=HAND_WEIGHT_JOB), False),                                      # a scope restricted to weights
    (dict(writer_class="visible_geometry", mutable_scope=[{"component": "x", "data_types": ["rig", "weights"], "rows": "all"}]), False),
    (dict(writer_class="visible_geometry", mutable_scope=[{"component": "x", "data_types": ["weights", "materials"], "rows": "all"}]), True),
    (dict(writer_class="visible_geometry", mutable_scope=[]), True),                                                    # an empty or malformed scope restricts nothing
    (dict(writer_class="visible_geometry", mutable_scope=[{"component": "x", "data_types": [], "rows": "all"}]), True),
    (dict(writer_class="visible_geometry", mutable_scope=[{"component": "x", "data_types": ["everything"]}]), True),
    (dict(writer_class="non_visible", mutable_scope=HAND_WEIGHT_JOB, texture_output=True), True),                       # a texture output is appearance whatever else is said
])
def test_whether_a_job_alters_appearance_is_derived_from_class_scope_and_outputs(kw, expected):
    assert RP.alters_appearance(**kw)[0] is expected
    for data_type in RP.APPEARANCE_DATA_TYPES:
        assert RP.alters_appearance("non_visible", [{"component": "x", "data_types": [data_type], "rows": "all"}])[0] is True


def test_the_writer_gate_no_longer_depends_on_the_purpose_label(repo):
    cand = _cand(repo)
    gate = lambda change, **kw: RP.writer_gate_problems(repo, "avatar-a", cand, change, **kw)  # noqa: E731
    change = {"region": "collar", "scope": ["collar_surface"], "depends_on": []}
    for label in (None, "mechanics", "tidy-up", 7):                                                     # no purpose, or one that claims not to be authoring: still gated
        ch = dict(change) if label is None else dict(change, purpose=label)
        why = gate(ch, writer_class="visible_geometry")
        assert len(why) == 1 and why[0].startswith("REFERENCE_PACKAGE (collar, applied_authoring): no reference package for avatar-a / collar"), label
    for no_region in (None, {}, {"scope": [], "depends_on": []}, {"purpose": "shape_target"}):
        why = gate(no_region, mutable_scope=TROUSER_JOB)
        assert len(why) == 1 and "names no region" in why[0] and why[0].startswith("REFERENCE_PACKAGE (applied_authoring): the job can alter appearance"), no_region
    # the controls: jobs that cannot alter appearance are untouched, with no package and no region, and nothing is read for them (not even the contract)
    (repo / RP.CONTRACT).unlink()
    assert gate(None, writer_class="read_only") == [] == gate(None, writer_class="non_visible")
    assert gate(None, writer_class="visible_geometry", mutable_scope=HAND_WEIGHT_JOB) == [] == gate(change, writer_class="non_visible", mutable_scope=HAND_WEIGHT_JOB)
    assert gate(change, writer_class="visible_geometry")[0].startswith("REFERENCE_PACKAGE (collar, applied_authoring): the reference-package rules cannot be read")      # unreadable rules are not "no rules"
    assert "names no region" in gate({"purpose": "appearance"}, writer_class="non_visible", mutable_scope=HAND_WEIGHT_JOB)[0]        # a declared authoring purpose still raises a harmless-looking job


def test_a_label_can_raise_the_stage_of_a_defect_bound_repair_and_can_never_lower_it(repo):
    cand = _cand(repo)
    _write(repo, RF.repair_only_package(repo, "avatar-a", "collar", cand))                               # enough for a scoped repair, not for authoring
    change = {"region": "collar", "scope": ["collar_surface"], "depends_on": []}
    gate = lambda ch, bound: RP.writer_gate_problems(repo, "avatar-a", cand, ch, writer_class="visible_geometry", defect_bound=bound)  # noqa: E731
    assert RP.writer_stage(change, True) == "scoped_repair" and gate(change, True) == []                 # bound to a recorded technical defect: the repair may start
    assert gate(dict(change, purpose="mechanics"), True) == []                                           # a label that is not an authoring purpose changes nothing
    for raised in (dict(change, purpose="shape_target"), dict(change, purpose="appearance"), dict(change, target_sha256="7" * 64)):
        why = gate(raised, True)
        assert RP.writer_stage(raised, True) == "applied_authoring" and any("(collar, applied_authoring): no demonstrated recipe" in w for w in why), raised
    for lowered in (change, dict(change, purpose="mechanics"), dict(change, purpose="scoped_repair"), dict(change, diagnostic_target=True), dict(change, stage="scoped_repair")):
        why = gate(lowered, False)                                                                       # NOT bound to a defect: nothing the job says about itself makes it a repair
        assert RP.writer_stage(lowered, False) == "applied_authoring" and any("(collar, applied_authoring): no demonstrated recipe" in w for w in why), lowered
    assert any("no demonstrated recipe" in w for w in gate(dict(change, purpose="shape_target", diagnostic_target=True), True))      # diagnostic_target does not lower a successor-writing job


# ------------------------------------------------------------------------------------------------------------------------------------------------ real paths: the registered runner
def _unchanged_successor(world):  # noqa: F811
    world["snaps"]["successor.blend"] = (world["snaps"]["candidate.blend"][0], "b" * 64)


def test_an_appearance_writer_without_a_region_or_without_a_package_never_starts_whatever_its_purpose_label(world):  # noqa: F811
    _unchanged_successor(world)
    with pytest.raises(writer_gate.GateRefused, match="can alter appearance .its mutable_scope names positions, shape_keys. but its region_change names no region"):
        world["run"](WRITER, mutable_scope=TROUSER_JOB)                                                  # the Codex case: no purpose, no region
    world["package"].unlink()
    for change in (TROUSER_CHANGE, dict(TROUSER_CHANGE, purpose="mechanics"), dict(TROUSER_CHANGE, purpose="shape_target"), dict(TROUSER_CHANGE, purpose="appearance", diagnostic_target=True)):
        with pytest.raises(writer_gate.GateRefused, match=r"REFERENCE_PACKAGE \(trousers, applied_authoring\): no reference package for p / trousers"):
            world["run"](WRITER, mutable_scope=TROUSER_JOB, region_change=change)
    assert world["launched"] == [] and not world["out"].exists()
    world["run"](WRITER, mutable_scope=HAND_WEIGHT_JOB)                                                  # the control: a weights-only writer needs no region and no package
    assert len(world["launched"]) == 1


def test_the_same_appearance_writer_runs_with_a_complete_package_and_a_rejected_target_does_not(world):  # noqa: F811
    _unchanged_successor(world)
    world["run"](WRITER, mutable_scope=TROUSER_JOB, region_change=TROUSER_CHANGE)                         # the fixture's complete trousers package
    world["run"](WRITER, mutable_scope=TROUSER_JOB, region_change=dict(TROUSER_CHANGE, purpose="shape_target", target_sha256="7" * 64))
    assert len(world["launched"]) == 2
    with pytest.raises(writer_gate.GateRefused, match="REJECTED TARGET"):
        world["run"](WRITER, mutable_scope=TROUSER_JOB, region_change=dict(TROUSER_CHANGE, target_sha256="9" * 64))
    pkg = json.loads(world["package"].read_text(encoding="utf-8"))
    pkg["recipes"] = []
    world["package"].write_text(json.dumps(pkg), encoding="utf-8")
    with pytest.raises(writer_gate.GateRefused, match=r"REFERENCE_PACKAGE \(trousers, applied_authoring\): no demonstrated recipe"):
        world["run"](WRITER, mutable_scope=TROUSER_JOB, region_change=TROUSER_CHANGE)
    assert len(world["launched"]) == 2


def _texture_job(world, **extra):  # noqa: F811
    tmp = world["tmp"]
    sp = tmp / "texture.spec.json"
    sp.write_text(json.dumps({"product": "p", "blend": str(tmp / "candidate.blend"), "atlas": str(tmp / "atlas.png"), "out_atlas": str(tmp / "atlas.out.png"),
                              "report": str(tmp / "texture.json"), **extra}), "utf-8")
    from factory.avatar import blender_lock as BL
    return BL.run_registered(["blender", "-b", "--python", WRITER, "--", str(sp)], "t", repo_root=tmp)


def test_a_texture_only_writer_alters_appearance_and_an_export_or_a_read_only_script_does_not(world, monkeypatch):  # noqa: F811
    from factory.avatar import blender_lock as BL
    with pytest.raises(writer_gate.GateRefused, match="it writes a texture output. but its region_change names no region"):
        _texture_job(world)                                                                              # it writes no blend, so it was outside every gate before
    world["package"].unlink()
    with pytest.raises(writer_gate.GateRefused, match=r"REFERENCE_PACKAGE \(trousers, applied_authoring\): no reference package for p / trousers"):
        _texture_job(world, region_change=TROUSER_CHANGE)
    assert world["launched"] == []
    RF.install(world["tmp"], "p", "trousers", "a" * 64)
    _texture_job(world, region_change=TROUSER_CHANGE)                                                    # the paired control: the same job with the region's package
    assert len(world["launched"]) == 1
    world["package"].unlink()                                                                            # the unaffected controls, with no package at all:
    sp = world["tmp"] / "export.spec.json"
    sp.write_text(json.dumps({"product": "p", "blend": str(world["tmp"] / "candidate.blend"), "out_fbx": str(world["tmp"] / "x.fbx"), "report": str(world["tmp"] / "export.json")}), "utf-8")
    BL.run_registered(["blender", "-b", "--python", WRITER, "--", str(sp)], "t", repo_root=world["tmp"])  # an FBX export writes no successor and no texture
    monkeypatch.setattr(writer_gate, "classify", lambda script, repo_root=None: {"class": "read_only"})
    world["out"].unlink()
    world["run"](WRITER, mutable_scope=TROUSER_JOB)                                                      # a registered read-only script is not gated, whatever its spec says
    assert len(world["launched"]) == 3


def _open_defect(tmp, product, candidate_sha256, defect_id="trouser-clip", lineage="repair-1"):
    ref = tmp / "defect-ref.png"
    ref.write_bytes(b"reference")
    RC.append_event(dict(event="open", product=product, lineage=lineage, component="trousers", defect_id=defect_id, candidate_sha256=candidate_sha256, region="trousers",
                         symptom="clips skin", kind="technical", measured={}, hypotheses=[], owner="lead", dependencies=[], authority={"scope": "finish", "citation": "user repair request"},
                         closure_criterion={"text": "no clipping", "metric": "clip_mm", "op": "<=", "value": 0},
                         reference_views=[{"path": str(ref), "sha256": hashlib.sha256(ref.read_bytes()).hexdigest()}], candidate_views=[]), repo=tmp)
    return {"lineage": lineage, "defect_id": defect_id}


def test_only_a_job_bound_to_a_recorded_technical_defect_of_this_candidate_is_a_scoped_repair(world):  # noqa: F811
    _unchanged_successor(world)
    tmp = world["tmp"]
    _write(tmp, RF.repair_only_package(tmp, "p", "trousers", "a" * 64))                                  # one usable reference: a repair's package, not an authoring package
    job = dict(mutable_scope=TROUSER_JOB, region_change=TROUSER_CHANGE)
    with pytest.raises(writer_gate.GateRefused, match=r"REFERENCE_PACKAGE \(trousers, applied_authoring\): no demonstrated recipe"):
        world["run"](WRITER, **job)                                                                      # bound to nothing
    with pytest.raises(writer_gate.GateRefused, match=r"\(trousers, applied_authoring\)"):
        world["run"](WRITER, **job, lineage="repair-1", defect_id="trouser-clip")                        # names a defect nobody recorded: a claim is not a binding
    binding = _open_defect(tmp, "p", "a" * 64)
    assert FIN.defect_binding_problem(tmp, "p", binding["lineage"], binding["defect_id"], "a" * 64) is None
    assert FIN.defect_binding_problem(tmp, "p", binding["lineage"], binding["defect_id"], "c" * 64) == "input is neither a recorded subject nor a recorded descendant of this defect"
    assert FIN.defect_binding_problem(tmp, "p", None, binding["defect_id"], "a" * 64) == "the job names no lineage"
    with pytest.raises(writer_gate.GateRefused, match=r"\(trousers, applied_authoring\)"):
        world["run"](WRITER, **job, **binding, candidate_sha256="c" * 64)                                # ...nor is a spec that says it is of another candidate
    with pytest.raises(writer_gate.GateRefused, match=r"\(trousers, applied_authoring\)"):
        world["run"](WRITER, mutable_scope=TROUSER_JOB, region_change=dict(TROUSER_CHANGE, purpose="shape_target"), **binding)      # a bound job that declares authoring is authoring
    assert world["launched"] == []
    world["run"](WRITER, **job, **binding)                                                               # the recorded defect of this exact candidate: scoped_repair, and it runs
    assert len(world["launched"]) == 1
    world["package"].unlink()
    with pytest.raises(writer_gate.GateRefused, match=r"REFERENCE_PACKAGE \(trousers, scoped_repair\): no reference package for p / trousers"):
        world["run"](WRITER, **job, **binding)                                                           # a scoped repair still needs the region's package
    assert len(world["launched"]) == 1


# ------------------------------------------------------------------------------------------------------------------------------------------------ real paths: the repair route
def _finish(tmp_path, monkeypatch, launch=None):
    from factory.avatar import blender_lock as BL
    from subprocess import CompletedProcess
    from tests.unit.pipeline.test_finish_execution import setup_job
    from tools.phase import finish_methods as FM
    from types import SimpleNamespace
    monkeypatch.setattr(FM, "locate_blender", lambda config: SimpleNamespace(exe=Path("verified-blender.exe")), raising=False)
    seen = []

    def process(cmd, label, **kw):
        seen.append(json.loads(Path(cmd[-1]).read_text()))
        return CompletedProcess(cmd, 1, "", "fixture stops here")
    monkeypatch.setattr(BL, "run_registered", launch or process)
    return setup_job(tmp_path), seen


def test_the_repair_route_refuses_an_appearance_repair_without_a_region_or_a_package_before_any_launch(tmp_path, monkeypatch):
    job, seen = _finish(tmp_path, monkeypatch, launch=lambda *a, **k: pytest.fail("launched a repair the reference gate must refuse"))
    package = RP.record_path(tmp_path, "another-avatar", "collar")
    change = job.pop("region_change")
    with pytest.raises(ValueError, match="REFERENCE_PACKAGE_REQUIRED: REFERENCE_PACKAGE .scoped_repair.: the job can alter appearance .* but its region_change names no region"):
        FIN.run_repair(tmp_path, job)                                                                    # the Codex case on the repair route: no purpose, no region
    job["region_change"] = dict(change, purpose="appearance")
    with pytest.raises(ValueError, match=r"REFERENCE_PACKAGE \(collar, applied_authoring\): no visual reference for view back"):
        FIN.run_repair(tmp_path, job)                                                                    # a repair's package does not carry declared authoring
    job["region_change"] = change
    package.unlink()
    with pytest.raises(ValueError, match=r"REFERENCE_PACKAGE_REQUIRED: REFERENCE_PACKAGE \(collar, scoped_repair\): no reference package for another-avatar / collar"):
        FIN.run_repair(tmp_path, job)
    for stale_or_foreign in ("c" * 64, None):
        pkg = RF.repair_only_package(tmp_path, "another-avatar" if stale_or_foreign else "some-other-avatar", "collar", stale_or_foreign or job["candidate_sha256"])
        _write(tmp_path, pkg, product="another-avatar")
        with pytest.raises(ValueError, match="STALE: the package describes candidate|WRONG AVATAR"):
            FIN.run_repair(tmp_path, job)


def test_the_repair_route_runs_a_scoped_repair_with_its_package_and_a_weights_only_repair_without_one(tmp_path, monkeypatch):
    job, seen = _finish(tmp_path, monkeypatch)
    assert FIN.run_repair(tmp_path, job)["state"] == "REPAIR_FAILED" and len(seen) == 1                   # the control: past every gate and into the (fake) runner
    assert seen[0]["region_change"] == job["region_change"]                                              # the runner's own preflight reads the same declaration from the spec
    (tmp_path / "second").mkdir()
    job2, seen2 = _finish(tmp_path / "second", monkeypatch)
    RP.record_path(tmp_path / "second", "another-avatar", "collar").unlink()
    del job2["region_change"]
    job2["spec"]["mutable_scope"] = HAND_WEIGHT_JOB                                                      # restricted to weights: not appearance work, so no region and no package
    assert FIN.run_repair(tmp_path / "second", job2)["state"] == "REPAIR_FAILED" and len(seen2) == 1


def test_the_repair_route_reads_the_writers_registered_class():
    assert FIN._writer_class(REPO, "tools.phase.finish_methods:yoke_rebuild") == "visible_geometry"
    assert FIN._writer_class(REPO, "tools.phase.finish_methods:weight_rows") == "non_visible"
    assert FIN._writer_class(REPO, "tools.phase.finish_methods:no_such_method") is None and FIN._writer_class(REPO / "nowhere", "tools.phase.finish_methods:yoke_rebuild") is None
    policy = json.loads((REPO / "contracts/pipeline/repair-methods.json").read_text(encoding="utf-8"))["implemented"]
    unknown = sorted(m for m, impl in policy.items() if isinstance(impl, str) and FIN._writer_class(REPO, impl) is None)
    assert unknown == []                                                                                  # every implemented method resolves to a registered class today


# ------------------------------------------------------------------------------------------- reviews of c220cbd6 and 5b4dc119: the interface measurement
def _iface(pkg, name="elbow"):
    return next(i for i in pkg["dimensions"]["interfaces"] if i["name"] == name)


def _iface_report(repo, pkg, name="elbow"):
    RF.write_package(repo, pkg)
    r = RP.resolve(repo, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])
    return r, [t for t in r["unresolved_tasks"] if t.startswith("interface %s " % name)], [b for b in r["blocking"] if "interface %s " % name in b]


def _record(repo, iface):
    ev = iface["measured"]["evidence"][0]
    return ev, json.loads((repo / ev["path"]).read_text(encoding="utf-8"))


def _rebind(repo, iface, doc, name="evidence/rebound-sections.json"):
    iface["measured"]["evidence"] = [RF.put(repo, name, doc)]


def test_review_c220cbd6_an_interface_measurement_is_credited_only_with_evidence_of_this_candidate_that_agrees_with_the_reported_values(repo):
    """Codex at c220cbd6, through the registered operation: a record naming another candidate, an emptied evidence list, or a width 25 mm off its own section data left zero
    blocking problems and the same task count: the flag alone was read.  The control is the same package untouched."""
    base = good_package(repo)
    r, tasks, blocking = _iface_report(repo, base)
    assert tasks == [] and blocking == [] and RP.interface_standing(repo, base, _iface(base))["state"] == "MEASURED"                  # the control
    assert r["stages"]["applied_authoring"] == []
    n = len(r["unresolved_tasks"])

    wrong = good_package(repo)
    _iface(wrong)["measured_on_sha256"] = "0" * 64
    r, tasks, blocking = _iface_report(repo, wrong)
    assert len(tasks) == 1 and "CONTRADICTED" in tasks[0] and "measured on candidate 000000000000" in tasks[0] and len(blocking) == 1 and len(r["unresolved_tasks"]) == n + 1
    assert any("interface elbow" in w for w in r["stages"]["applied_authoring"])

    missing = good_package(repo)
    _iface(missing)["measured"]["evidence"] = []
    r, tasks, blocking = _iface_report(repo, missing)
    assert len(tasks) == 1 and "UNVERIFIED" in tasks[0] and "binds no evidence file" in tasks[0] and blocking == [] and len(r["unresolved_tasks"]) == n + 1

    wide = good_package(repo)
    _iface(wide)["values"]["station_1"]["girth_mm"] += 25
    r, tasks, blocking = _iface_report(repo, wide)
    assert len(tasks) == 1 and "station_1 reports girth_mm 235.0 and its section data measures 210.00" in tasks[0] and len(blocking) == 1

    other = good_package(repo)                                                                                                         # a section record of another candidate
    ev, doc = _record(repo, _iface(other))
    _rebind(repo, _iface(other), {**doc, "candidate_sha256": "1" * 64})
    assert "candidate_sha256" in _iface_report(repo, other)[1][0] and "CONTRADICTED" in _iface_report(repo, other)[1][0]

    gone = good_package(repo)                                                                                                          # an evidence file whose bytes changed after binding
    (repo / _iface(gone)["measured"]["evidence"][0]["path"]).write_text("{}", encoding="utf-8")
    assert "CONTRADICTED" in _iface_report(repo, gone)[1][0]
    good_package(repo)                                                                                                                 # restore the shared evidence file

    old = good_package(repo)                                                                                                           # an older record: the flag with no evidence and no candidate
    for k in ("measured", "measured_on_sha256"):
        _iface(old).pop(k)
    r, tasks, blocking = _iface_report(repo, old)
    assert len(tasks) == 1 and "UNVERIFIED" in tasks[0] and "an older record" in tasks[0] and blocking == []                           # uncertainty is reported, not a contradiction

    off = good_package(repo)
    _iface(off)["measured_together_with_neighbour"] = False
    assert _iface_report(repo, off)[1] == ["interface elbow was not measured together with its neighbour elbow-left"]


def test_review_5b4dc119_evidence_of_another_body_part_side_or_neighbour_is_not_credited(repo):
    """Codex at 5b4dc119: the genuine elbow measurement, values and candidate copied onto the wrist dropped the wrist task: every cited byte was genuine and described the elbow."""
    pkg = good_package(repo)
    n = len(_iface_report(repo, pkg)[0]["unresolved_tasks"])
    for key in ("measured", "measured_on_sha256", "values"):
        _iface(pkg, "wrist")[key] = copy.deepcopy(_iface(pkg, "elbow")[key])
    r, tasks, blocking = _iface_report(repo, pkg, "wrist")
    assert len(tasks) == 1 and "CONTRADICTED" in tasks[0] and "interface 'elbow', and this is interface 'wrist'" in tasks[0] and "neighbour_region" in tasks[0]
    assert len(blocking) == 1 and len(r["unresolved_tasks"]) == n + 1 and _iface_report(repo, pkg, "elbow")[1] == []                    # the elbow itself stays credited
    for field, value in (("side", "right"), ("region", "forearm-right"), ("product_id", "avatar-b"), ("neighbour_region", "hand-left"), ("interface", "wrist")):
        q = good_package(repo)
        ev, doc = _record(repo, _iface(q))
        _rebind(repo, _iface(q), {**doc, field: value})
        st = RP.interface_standing(repo, q, _iface(q))
        assert st["state"] == "CONTRADICTED" and any(field in w for w in st["why"]), (field, st)
    q = good_package(repo)                                                                                                             # a frame that does not put this region and its neighbour on the two sides
    ev, doc = _record(repo, _iface(q))
    _rebind(repo, _iface(q), {**doc, "frame": {**doc["frame"], "negative_side": "hand-left"}})
    assert any("two sides of this interface" in w for w in RP.interface_standing(repo, q, _iface(q))["why"])
    q = good_package(repo)                                                                                                             # no declared frame at all
    ev, doc = _record(repo, _iface(q))
    _rebind(repo, _iface(q), {k: v for k, v in doc.items() if k != "frame"})
    assert any("declares no measurement frame" in w for w in RP.interface_standing(repo, q, _iface(q))["why"])
    q = good_package(repo)                                                                                                             # a source file of the record changed after binding
    ev, doc = _record(repo, _iface(q))
    src = RF.put(repo, "evidence/source-sections.json", {"raw": 1})
    _rebind(repo, _iface(q), {**doc, "sources": doc["sources"] + [src]})
    assert RP.interface_standing(repo, q, _iface(q))["state"] == "MEASURED"
    (repo / src["path"]).write_text("changed", encoding="utf-8")
    assert any("source file" in w for w in RP.interface_standing(repo, q, _iface(q))["why"])


def test_review_5b4dc119_a_measurement_across_a_joint_covers_both_sides_and_every_reported_value_names_its_location(repo):
    """Codex at 5b4dc119: a centre-only section whose one reported number matched earned credit for measuring across the joint; and a reported station with its offset removed
    was skipped, so a 25 mm error in it went unseen."""
    centre = good_package(repo)
    ev, doc = _record(repo, _iface(centre))
    _rebind(repo, _iface(centre), {**doc, "stations": [s for s in doc["stations"] if s["offset_mm"] == 0]})
    _iface(centre)["values"] = {"station_1": _iface(centre)["values"]["station_1"]}
    st = RP.interface_standing(repo, centre, _iface(centre))
    assert st["state"] == "UNVERIFIED" and any("does not cover both sides of the joint" in w for w in st["why"])
    assert len(_iface_report(repo, centre)[1]) == 1

    one_sided = good_package(repo)                                                                                                     # the record covers both sides; the package reports one
    _iface(one_sided)["values"] = {k: v for k, v in _iface(one_sided)["values"].items() if v["offset_mm"] >= 0}
    assert any("lie on one side of the joint only" in w for w in RP.interface_standing(repo, one_sided, _iface(one_sided))["why"])

    unlocated = good_package(repo)
    row = _iface(unlocated)["values"]["station_1"]
    row["girth_mm"] += 25
    del row["offset_mm"]
    st = RP.interface_standing(repo, unlocated, _iface(unlocated))
    assert st["state"] != "MEASURED" and any("'station_1' does not identify its location" in w for w in st["why"])
    assert len(_iface_report(repo, unlocated)[1]) == 1

    bare = good_package(repo)                                                                                                          # a bare number names no location
    _iface(bare)["values"]["girth_mm"] = 210.0
    assert any("'girth_mm' does not identify its location" in w for w in RP.interface_standing(repo, bare, _iface(bare))["why"])

    nowhere = good_package(repo)                                                                                                       # a reported station the record does not have
    _iface(nowhere)["values"]["extra"] = {"offset_mm": 20.0, "girth_mm": 200.0}
    st = RP.interface_standing(repo, nowhere, _iface(nowhere))
    assert st["state"] == "CONTRADICTED" and any("has no such station or metric" in w for w in st["why"])

    unknown = good_package(repo)                                                                                                       # a metric the checker does not know is not waved through
    _iface(unknown)["values"]["station_1"]["roundness"] = 1.0
    assert any("names no metric the checker knows" in w for w in RP.interface_standing(repo, unknown, _iface(unknown))["why"])

    near = good_package(repo)                                                                                                          # 0.1 mm is inside the tolerance
    _iface(near)["values"]["station_2"]["girth_mm"] += 0.1
    assert RP.interface_standing(repo, near, _iface(near))["state"] == "MEASURED"


def test_review_5b4dc119_a_derived_ratio_names_the_two_locations_it_divides(repo):
    pkg = good_package(repo)
    e = _iface(pkg)
    e["derived"] = {"joint_over_above": {"ratio": round(210.0 / 212.0, 3), "metric": "girth_mm", "numerator_offset_mm": 0.0, "denominator_offset_mm": -10.0}}
    assert RP.interface_standing(repo, pkg, e)["state"] == "MEASURED"
    e["derived"]["joint_over_above"]["ratio"] = 0.6
    assert any("derived value 'joint_over_above' reports 0.6" in w for w in RP.interface_standing(repo, pkg, e)["why"])
    e["derived"] = {"ratio_without_places": {"ratio": 0.99}}
    assert any("does not name its metric and the two locations" in w for w in RP.interface_standing(repo, pkg, e)["why"])


def test_review_c220cbd6_a_proportion_pass_does_not_rest_on_an_interface_whose_measurement_is_not_supported(repo):
    pkg = good_package(repo)                                                                                                           # wrist_to_hand PASS covers the wrist
    assert not any("MISLEADING PASS" in w for w in RP.problems(repo, pkg))
    _iface(pkg, "wrist")["measured"]["evidence"] = []
    assert any("MISLEADING PASS" in w and "wrist" in w for w in RP.problems(repo, pkg))


def _primary(repo, iface):
    ev, doc = _record(repo, iface)
    return doc["primary"], json.loads((repo / doc["primary"]["path"]).read_text(encoding="utf-8"))


def test_review_d84ff28b_a_section_summary_is_checked_against_the_primary_measurement_it_was_copied_from(repo):
    """Codex at d84ff28b: with the genuine source files, a properly rehashed summary and a package that BOTH said 106.5 mm where the measurement said 81.5 mm kept the credit;
    so did a summary whose source list was empty.  Changing the package alone was already caught."""
    base = good_package(repo)
    assert RP.interface_standing(repo, base, _iface(base))["state"] == "MEASURED"                                                      # the control

    stale = good_package(repo)                                                                                                         # summary and package agree with each other, not with the measurement
    ev, doc = _record(repo, _iface(stale))
    doc["stations"][2]["girth_mm"] += 25
    _iface(stale)["values"]["station_2"]["girth_mm"] += 25
    _rebind(repo, _iface(stale), doc)
    r, tasks, blocking = _iface_report(repo, stale)
    assert len(tasks) == 1 and "CONTRADICTED" in tasks[0] and "the section record says girth_mm 233.0 at 10 mm and its primary measurement says 208.000" in tasks[0] and len(blocking) == 1

    nosrc = good_package(repo)                                                                                                         # the summary lists no source
    ev, doc = _record(repo, _iface(nosrc))
    _rebind(repo, _iface(nosrc), {**doc, "sources": []})
    r, tasks, blocking = _iface_report(repo, nosrc)
    assert len(tasks) == 1 and "UNVERIFIED" in tasks[0] and "is not among that record's sources" in tasks[0]

    noprim = good_package(repo)                                                                                                        # the summary names no primary at all
    ev, doc = _record(repo, _iface(noprim))
    _rebind(repo, _iface(noprim), {k: v for k, v in doc.items() if k != "primary"})
    assert any("names no primary measurement" in w for w in RP.interface_standing(repo, noprim, _iface(noprim))["why"])

    for field, value in (("candidate_sha256", "1" * 64), ("side", "right"), ("interface", "wrist"), ("neighbour_region", "hand-left"), ("region", "forearm-right"), ("product_id", "avatar-b")):
        q = good_package(repo)                                                                                                         # a primary of another candidate, side, interface, neighbour, region or product
        ev, doc = _record(repo, _iface(q))
        prim, pdoc = _primary(repo, _iface(q))
        other = RF.put(repo, "evidence/other-measurement.json", {**pdoc, field: value})
        _rebind(repo, _iface(q), {**doc, "primary": other, "sources": [other]})
        st = RP.interface_standing(repo, q, _iface(q))
        assert st["state"] == "CONTRADICTED" and any("primary measurement is of" in w for w in st["why"]), (field, st)

    q = good_package(repo)                                                                                                             # a summary station the primary does not have
    ev, doc = _record(repo, _iface(q))
    prim, pdoc = _primary(repo, _iface(q))
    fewer = RF.put(repo, "evidence/fewer-measurement.json", {**pdoc, "stations": pdoc["stations"][:2]})
    _rebind(repo, _iface(q), {**doc, "primary": fewer, "sources": [fewer]})
    assert any("has no counterpart in its primary measurement" in w for w in RP.interface_standing(repo, q, _iface(q))["why"])

    q = good_package(repo)                                                                                                             # the primary's bytes changed after the summary bound it
    prim, pdoc = _primary(repo, _iface(q))
    (repo / prim["path"]).write_text(json.dumps({**pdoc, "note": "edited"}), encoding="utf-8")
    assert RP.interface_standing(repo, q, _iface(q))["state"] == "CONTRADICTED"
    good_package(repo)

    q = good_package(repo)                                                                                                             # a file in no form the checker can read
    ev, doc = _record(repo, _iface(q))
    odd = RF.put(repo, "evidence/odd.json", {"candidate_sha256": q["candidate"]["sha256"], "numbers": [1, 2, 3]})
    _rebind(repo, _iface(q), {**doc, "primary": odd, "sources": [odd]})
    assert any("in no form the checker can read" in w for w in RP.interface_standing(repo, q, _iface(q))["why"])


def test_review_d84ff28b_the_two_older_primary_forms_are_read_with_their_identity_in_fixed_places(repo):
    pkg = good_package(repo)
    cand, region = pkg["candidate"]["sha256"], pkg["region"]
    kw = dict(product="avatar-a", region=region, side="left", cand=cand)
    joint = {"subject": "Avatar A, left elbow, neutral", "candidate_sha256": cand,
             "stations": [{"offset_mm_towards_wrist": o, "closed_contour": {"width_mm": 60.0, "depth_mm": 50.0, "perimeter_mm": g}} for o, g in ((-10, 212.0), (0, 210.0), (10, 208.0))]}
    st, bad, _positive = RP._primary_stations(joint, name="elbow", neighbour="elbow-left", okey="offset_mm_towards_wrist", **kw)
    assert bad == [] and st[10.0] == {"width_mm": 60.0, "depth_mm": 50.0, "girth_mm": 208.0}
    assert RP._primary_stations(joint, name="wrist", neighbour="hand-left", okey="offset_mm_towards_wrist", **kw)[1]                  # the elbow's sections do not name the wrist
    assert RP._primary_stations({**joint, "subject": "Avatar A, right elbow"}, name="elbow", neighbour="elbow-left", okey="offset_mm_towards_wrist", **kw)[1]
    sides = {"candidate_sha256": cand, "sides": {"Left": {"interface": "wrist", "neighbour": "hand-left", "widths": [{"offset_from_wrist_mm": -11.7, "width_mm": 91.7}]},
                                                 "Right": {"interface": "wrist", "neighbour": "hand-right", "widths": [{"offset_from_wrist_mm": -11.7, "width_mm": 86.7}]}}}
    st, bad, _positive = RP._primary_stations(sides, name="wrist", neighbour="hand-left", okey="offset_mm_towards_hand", **kw)
    assert bad == [] and st[-11.7] == {"width_mm": 91.7}                                                                               # the LEFT block, never the right one
    assert RP._primary_stations(sides, name="elbow", neighbour="elbow-left", okey="x", **kw)[1]
    assert RP._primary_stations({**sides, "candidate_sha256": "2" * 64}, name="wrist", neighbour="hand-left", okey="x", **kw)[1]


def _with_primary(repo, pkg, pdoc, doc=None, name="evidence/alt-measurement.json"):
    """rebind the elbow's summary to an edited primary (and optionally an edited summary)"""
    ev, cur = _record(repo, _iface(pkg))
    prim = RF.put(repo, name, pdoc)
    _rebind(repo, _iface(pkg), {**(doc or cur), "primary": prim, "sources": [prim]})


@pytest.mark.parametrize("where", ["primary", "summary", "package"])
@pytest.mark.parametrize("first", [True, False])
def test_review_6146a47e_two_different_values_at_one_signed_location_are_a_conflict_whichever_row_comes_first(repo, where, first):
    """Codex at 6146a47e: a 106.5 mm row beside the 81.5 mm row at one offset was credited when the conflicting row came FIRST (a dictionary kept the last row) and flagged
    when it came last."""
    pkg = good_package(repo)
    ev, doc = _record(repo, _iface(pkg))
    prim, pdoc = _primary(repo, _iface(pkg))
    put_row = lambda rows, row: rows.insert(0 if first else len(rows), row)  # noqa: E731
    if where == "primary":
        put_row(pdoc["stations"], {**pdoc["stations"][2], "girth_mm": pdoc["stations"][2]["girth_mm"] + 25})
        _with_primary(repo, pkg, pdoc)
    elif where == "summary":
        put_row(doc["stations"], {**doc["stations"][2], "girth_mm": doc["stations"][2]["girth_mm"] + 25})
        _rebind(repo, _iface(pkg), doc)
    else:
        vals = _iface(pkg)["values"]
        extra = {"offset_mm": vals["station_2"]["offset_mm"], "girth_mm": vals["station_2"]["girth_mm"] + 0.1}                      # each inside the tolerance of the measurement, and different
        _iface(pkg)["values"] = {"again": extra, **vals} if first else {**vals, "again": extra}
    st = RP.interface_standing(repo, pkg, _iface(pkg))
    assert st["state"] == "CONTRADICTED" and any("two different values of girth_mm at 10 mm" in w for w in st["why"]), st
    r, tasks, blocking = _iface_report(repo, pkg)
    assert len(tasks) == 1 and len(blocking) == 1


def test_review_6146a47e_rows_that_complement_or_repeat_each_other_at_one_location_are_not_a_conflict(repo):
    pkg = good_package(repo)
    ev, doc = _record(repo, _iface(pkg))
    prim, pdoc = _primary(repo, _iface(pkg))
    row = pdoc["stations"][2]
    pdoc["stations"] = pdoc["stations"][:2] + [{"offset_mm": row["offset_mm"], "width_mm": row["width_mm"]}, {"offset_mm": row["offset_mm"], "depth_mm": row["depth_mm"], "girth_mm": row["girth_mm"]},
                                               dict(row)]                                                                         # split by metric, then repeated identically
    _with_primary(repo, pkg, pdoc)
    assert RP.interface_standing(repo, pkg, _iface(pkg))["state"] == "MEASURED"


def test_review_6146a47e_the_side_of_the_joint_a_signed_offset_measures_comes_from_the_primary_and_swapped_sides_lose_the_credit(repo):
    """Codex at 6146a47e: swapping only negative_side and positive_side in the wrist summary kept the credit: the two names were compared as a set."""
    pkg = good_package(repo)
    ev, doc = _record(repo, _iface(pkg))
    frame = doc["frame"]
    _rebind(repo, _iface(pkg), {**doc, "frame": {**frame, "negative_side": frame["positive_side"], "positive_side": frame["negative_side"]}})
    st = RP.interface_standing(repo, pkg, _iface(pkg))
    assert st["state"] == "CONTRADICTED" and any("the two sides are swapped" in w for w in st["why"]), st
    r, tasks, blocking = _iface_report(repo, pkg)
    assert len(tasks) == 1 and len(blocking) == 1

    both = good_package(repo)                                                                                                          # summary AND primary swapped: agree with each other, and the stations now sit on the wrong parts
    ev, doc = _record(repo, _iface(both))
    prim, pdoc = _primary(repo, _iface(both))
    swap = {**doc["frame"], "negative_side": doc["frame"]["positive_side"], "positive_side": doc["frame"]["negative_side"]}
    _with_primary(repo, both, {**pdoc, "frame": swap}, {**doc, "frame": swap})
    assert RP.interface_standing(repo, both, _iface(both))["state"] == "MEASURED"                                                      # a primary is the authority for its own frame: nothing above it exists to contradict it
    unknown = good_package(repo)                                                                                                       # a primary that does not say which part is on which side
    ev, doc = _record(repo, _iface(unknown))
    prim, pdoc = _primary(repo, _iface(unknown))
    _with_primary(repo, unknown, {**pdoc, "frame": {"offset_key": "offset_mm"}})
    st = RP.interface_standing(repo, unknown, _iface(unknown))
    assert st["state"] == "UNVERIFIED" and any("does not establish which side of the joint" in w for w in st["why"])


def test_review_6146a47e_the_two_older_primary_forms_fix_their_own_direction(repo):
    pkg = good_package(repo)
    cand = pkg["candidate"]["sha256"]
    kw = dict(product="avatar-a", region="forearm-left", side="left", cand=cand)
    joint = {"subject": "Avatar A, left elbow, neutral", "candidate_sha256": cand,
             "stations": [{"offset_mm_towards_wrist": o, "closed_contour": {"width_mm": 60.0, "depth_mm": 50.0, "perimeter_mm": g}} for o, g in ((-10, 212.0), (10, 208.0))]}
    assert RP._primary_stations(joint, name="elbow", neighbour="elbow-left", okey="offset_mm_towards_wrist", **kw)[2] == "forearm-left"   # towards the wrist: the forearm, not the elbow
    assert RP._primary_stations(joint, name="elbow", neighbour="mystery-left", okey="offset_mm_towards_wrist", **kw)[2] is None          # a part the arm order does not know: not established
    rows = [{"fraction_elbow_to_wrist": 0.93, "offset_from_wrist_mm": -11.7, "width_mm": 91.7}, {"fraction_elbow_to_wrist": 1.0, "offset_from_wrist_mm": 0.0, "width_mm": 85.6},
            {"fraction_elbow_to_wrist": 1.1, "offset_from_wrist_mm": 16.7, "width_mm": 81.5}]
    sides = {"candidate_sha256": cand, "sides": {"Left": {"interface": "wrist", "neighbour": "hand-left", "widths": rows}}}
    assert RP._primary_stations(sides, name="wrist", neighbour="hand-left", okey="x", **kw)[2] == "hand-left"                             # beyond the wrist: the hand
    flipped = {"candidate_sha256": cand, "sides": {"Left": {"interface": "wrist", "neighbour": "hand-left", "widths": [dict(r, offset_from_wrist_mm=-r["offset_from_wrist_mm"]) for r in rows]}}}
    assert RP._primary_stations(flipped, name="wrist", neighbour="hand-left", okey="x", **kw)[2] is None                                  # signs that contradict the fractions establish nothing
    dup = {"candidate_sha256": cand, "sides": {"Left": {"interface": "wrist", "neighbour": "hand-left", "widths": [dict(rows[2], width_mm=106.5)] + rows}}}
    assert any("two different values of width_mm at 16.7 mm" in w for w in RP._primary_stations(dup, name="wrist", neighbour="hand-left", okey="x", **kw)[1])


def test_review_6146a47e_the_final_reported_value_is_compared_with_the_primary_so_the_tolerance_is_not_spent_twice(repo):
    """Codex at 6146a47e: primary 81.548, summary 81.698, package 81.848: each copy within 0.2 mm of the one before, the final value 0.30 mm off, credited."""
    def drift(summary_by, package_by):
        pkg = good_package(repo)
        ev, doc = _record(repo, _iface(pkg))
        doc["stations"][2]["girth_mm"] += summary_by
        _iface(pkg)["values"]["station_2"]["girth_mm"] += package_by
        _rebind(repo, _iface(pkg), doc)
        return RP.interface_standing(repo, pkg, _iface(pkg))
    assert drift(0.15, 0.15)["state"] == "MEASURED"                                                                                    # the control: 0.15 mm in all
    two = drift(0.15, 0.30)
    assert two["state"] == "CONTRADICTED" and any("the primary measurement says 208.000: 0.30 mm apart" in w for w in two["why"]), two
    assert drift(0.0, 0.30)["state"] == "CONTRADICTED" and drift(0.19, 0.19)["state"] == "MEASURED"
