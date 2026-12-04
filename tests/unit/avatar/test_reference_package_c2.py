"""Audit 2026-11-12 C2 (preparation): surface scopes an avatar declares for itself, rejected METHODS, and the qualification PLAN a recipe may bind.

Made-up avatars and temporary files only; no application, no native package.  A valid plan is preparation: nothing in these tests makes a method demonstrated.
"""
import json
from pathlib import Path

import pytest

from factory.avatar import reference_package as RP
from tests.unit.avatar import reference_fixtures as F

REPO = Path(__file__).resolve().parents[3]
PLANNED = "conform to a bound skin-covered reference surface"


@pytest.fixture
def repo(tmp_path):
    F.contracts(tmp_path)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/candidate.blend").write_bytes(b"candidate bytes of avatar-a")
    return tmp_path


def project(repo, product, scopes):
    p = repo / "avatar-projects" / product / "PROJECT.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(scopes if isinstance(scopes, str) else json.dumps({"schema": "af-avatar-project/1", "product_id": product, **({} if scopes is None else {"surface_scopes": scopes})}), encoding="utf-8")


def plan_of(pkg):
    """a complete qualification plan for the package's research suggestion, written from the package's own references, dimensions and interfaces"""
    d, surface = pkg["dimensions"], pkg["references_3d"][0]
    return {"schema": RP.QUALIFICATION_SCHEMA, "status": RP.PLAN_STATUS, "product_id": pkg["product_id"], "region": pkg["region"], "method": {"description": PLANNED},
            "method_class": "reference_surface_conformation",
            "input": {"candidate_sha256": pkg["candidate"]["sha256"],
                      "reference_surface": {"id": surface["id"], "path": surface["path"], "sha256": surface["sha256"], "preparation": dict(surface["preparation"])}},
            "fits": {"measurement": "length", "value_mm": 167.0},
            "protected_interfaces": ["elbow", "wrist"], "permitted_scope": {"may_change": list(d["may_change"]), "must_not_change": list(d["protected"])},
            "evidence_kinds": {"surface_geometry": {"in_scope": True, "evidence_required": ["clay views of the target"]},
                               "normal_map_detail": {"in_scope": True, "evidence_required": ["the same views with the normal map on"]},
                               "joint_placement": {"in_scope": False, "why_out_of_scope": "joints are frozen"},
                               "deformation": {"in_scope": False, "why_out_of_scope": "rest form first"}},
            "expected_visible_result": [{"form": "one broad outer mass", "where": "outer", "supported_by": ["ref-outer", "ref-front"]}],
            "matched_views": {v: ["ref-" + v] for v in F.VIEWS},
            "review_criteria": {"author_review": True, "independent_review": True, "accept_only_if": ["each form can be pointed to"], "reject_if": ["a wrapping ridge", "a featureless tube"]},
            "preservation_checks": ["the candidate still hashes the same", "nothing outside the permitted span moved"],
            "not_a_repeat_of": {"rm-tube": "nothing is smoothed", "rm-rope": "the ridges are replaced, not kept"}}


def prep_report(repo, surface, name, **facts):
    """a preparation report OF one surface: it names the surface file's sha256, as the real reports do (arm_crop.sha256)"""
    return F.put(repo, "evidence/%s.json" % name, {"schema": "fixture-prep/1", "arm_crop": {"file": surface["path"], "sha256": surface["sha256"]}, **facts})


def planned_package(repo, mutate=None, raw=None, **kw):
    """a package whose only method is a research suggestion that binds a qualification plan; two methods were rejected for the scope"""
    pkg = F.good_package(repo, **kw)
    pkg["references_3d"][0]["usable_sides"] = list(F.VIEWS)                                                                 # a review found the bound surface usable from every side
    pkg["references_3d"][0]["preparation"] = prep_report(repo, pkg["references_3d"][0], "source-prep")                      # and its measurements come from its own report
    pkg["recipes"] = [{"description": PLANNED, "status": "research_suggestion", "method_class": "reference_surface_conformation"},
                      {"description": "smooth and add masses", "status": "research_suggestion", "method_class": "formula_smoothing"}]
    pkg["rejected_methods"] = [{"id": "rm-tube", "method_class": "formula_smoothing", "what": "smoothing into a tube", "by": "Owner", "date": "2026-11-12", "basis": "reads as a tube"},
                               {"id": "rm-rope", "method_class": "rope_ridges", "what": "rope-like ridges", "by": "Owner", "date": "2026-11-12", "basis": "rejected look"}]
    doc = plan_of(pkg)
    if mutate:
        mutate(doc, pkg)
    pkg["recipes"][0]["qualification"] = F.put(repo, "evidence/%s-%s-plan.json" % (pkg["product_id"], pkg["region"]), raw if raw is not None else doc)
    return pkg


def state(repo, pkg):
    return {m["recipe"]: m for m in RP.method_qualification(repo, pkg)}


# ------------------------------------------------------------------------------------------------------------------------------------ the plan
def test_a_valid_plan_is_plan_ready_and_is_never_a_demonstration(repo):
    pkg = planned_package(repo)
    assert RP.problems(repo, pkg) == []
    assert state(repo, pkg)[PLANNED]["qualification"] == "PLAN_READY"
    assert state(repo, pkg)["smooth and add masses"]["qualification"] == "REJECTED_METHOD"                                  # a research note of a rejected class is shown as rejected
    F.write_package(repo, pkg)
    r = RP.resolve(repo, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])
    assert r["problems"] == [] and r["stages"]["target_development"] == []
    assert any("no demonstrated recipe" in w for w in r["stages"]["applied_authoring"])                                     # a plan opens nothing that needs a demonstration
    assert any("PLAN_READY is preparation" in t for t in r["unresolved_tasks"]) and any("no demonstrated recipe" in t for t in r["unresolved_tasks"])
    assert RP._demonstrated(repo, pkg, RP.load_contract(repo)) == []


def test_a_package_with_no_plan_keeps_its_methods_visible_as_unqualified(repo):
    pkg = F.good_package(repo)
    pkg["recipes"] = [{"description": "untested idea", "status": "research_suggestion"}]
    F.write_package(repo, pkg)
    r = RP.resolve(repo, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])
    assert [m["qualification"] for m in r["method_qualification"]] == ["UNQUALIFIED"]
    assert any("every recorded method is unqualified" in t for t in r["unresolved_tasks"])


def test_the_complete_fixture_package_is_demonstrated_and_carries_no_unqualified_task(repo):
    """control: the new reporting does not disturb a package whose recipe is demonstrated"""
    pkg = F.good_package(repo)
    F.write_package(repo, pkg)
    r = RP.resolve(repo, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])
    assert r["method_qualification"][0]["qualification"] == "DEMONSTRATED"
    assert not any("unqualified" in t or "PLAN_READY" in t or "qualification plan" in t for t in r["unresolved_tasks"]) and all(v == [] for v in r["stages"].values())


def _set(path, value):
    def go(doc, pkg):
        node = doc
        for k in path[:-1]:
            node = node[k]
        if value is _DROP:
            node.pop(path[-1])
        else:
            node[path[-1]] = value
    return go


_DROP = object()


@pytest.mark.parametrize("mutate, text", [
    (_set(["schema"], "something-else/1"), "does not declare schema"),
    (_set(["status"], "RUN"), "a plan is not a run and not a result"),
    (_set(["verdict"], "ACCEPTED"), "a plan records no outcome"),
    (_set(["ready_for_gary"], True), "a plan records no outcome"),
    (_set(["product_id"], "avatar-b"), "a plan written for another avatar"),
    (_set(["region"], "forearm-right"), "is of region"),
    (_set(["method", "description"], "another method"), "not this recipe"),
    (_set(["input", "candidate_sha256"], "0" * 64), "not the package's candidate"),
    (_set(["fits", "measurement"], "made_up_length"), "names no span it must fit"),
    (_set(["fits", "value_mm"], 303.0), "must fit length = 303.0 mm but the package measured 167.0 mm"),                       # the longer historical arm does not fit
    (_set(["protected_interfaces"], ["elbow"]), "does not list protected interface 'wrist'"),
    (_set(["permitted_scope", "may_change"], ["mid_girth", "length"]), "permits a change to 'length'"),
    (_set(["permitted_scope", "must_not_change"], []), "does not keep 'length' unchanged"),
    (_set(["evidence_kinds", "joint_placement"], _DROP), "does not say whether joint_placement is in scope"),
    (_set(["evidence_kinds", "normal_map_detail"], {"in_scope": True}), "puts normal_map_detail in scope without evidence_required"),
    (_set(["evidence_kinds", "deformation"], {"in_scope": False}), "puts deformation out of scope without why_out_of_scope"),
    (_set(["evidence_kinds", "looks_fine"], {"in_scope": True, "evidence_required": ["x"]}), "names evidence kind 'looks_fine'"),
    (_set(["expected_visible_result"], []), "states no expected_visible_result"),
    (_set(["expected_visible_result"], [{"form": "a mass", "supported_by": ["no-such-reference"]}]), "not a usable reference of the package"),
    (_set(["matched_views", "inner"], []), "has no matched reference for view inner"),
    (_set(["matched_views", "inner"], ["ref-front"]), "not a usable reference of that view"),
    (_set(["review_criteria", "independent_review"], False), "does not require both an author review and an independent review"),
    (_set(["review_criteria", "reject_if"], []), "states no review_criteria"),
    (_set(["preservation_checks"], []), "states no preservation_checks"),
    (_set(["method_class"], "formula_smoothing"), "which was REJECTED for this scope (rm-tube by Owner)"),
    (_set(["not_a_repeat_of", "rm-rope"], ""), "does not say how it differs from rejected method 'rm-rope'"),
])
def test_each_missing_or_dishonest_part_of_a_plan_is_named_and_the_method_is_not_plan_ready(repo, mutate, text):
    pkg = planned_package(repo, mutate)
    row = state(repo, pkg)[PLANNED]
    assert any(text in w for w in row["problems"]), row["problems"]
    assert row["qualification"] == "PLAN_INVALID"
    F.write_package(repo, pkg)
    r = RP.resolve(repo, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])
    assert any(t.startswith("qualification plan incomplete: ") and text in t for t in r["unresolved_tasks"])                # visible as an open task
    if "REJECTED for this scope" not in text:
        assert r["problems"] == []                                                                                          # an incomplete plan does not make the package dishonest
    pkg["recipes"][0]["status"] = "demonstrated"                                                                            # and nothing can be demonstrated against it
    plan_sha = pkg["recipes"][0]["qualification"]["sha256"]
    F.bind_demonstration(repo, pkg, mutate=lambda doc: doc.update(qualification={"sha256": plan_sha}))
    assert any("an incomplete plan qualifies nothing" in w for w in RP.problems(repo, pkg)) and RP._demonstrated(repo, pkg, RP.load_contract(repo)) == []


def test_a_plan_cannot_lean_on_a_comparison_only_image(repo):
    def go(doc, pkg):
        pkg["visual_references"][2]["permitted_use"] = "comparison_only"                                                    # ref-outer
    pkg = planned_package(repo, go)
    found = state(repo, pkg)[PLANNED]["problems"]
    assert any("'ref-outer', which is not a usable reference of the package" in w for w in found), found
    assert any("matches view outer with 'ref-outer'" in w for w in found), found


def test_a_plan_file_that_is_not_a_plan_or_changed_after_binding_is_refused(repo):
    pkg = planned_package(repo, raw=b"notes about a method, not a plan")
    assert any("is not readable JSON" in w for w in state(repo, pkg)[PLANNED]["problems"])
    pkg = planned_package(repo)
    (repo / pkg["recipes"][0]["qualification"]["path"]).write_text("{}", encoding="utf-8")                                  # edited after it was bound
    assert any("qualification plan" in w and "sha256" in w for w in RP.problems(repo, pkg)), RP.problems(repo, pkg)
    assert state(repo, pkg)[PLANNED]["qualification"] == "PLAN_INVALID"
    F.write_package(repo, pkg)
    assert RP.resolve(repo, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])["stale"] is True


def test_a_rejected_method_class_is_not_planned_or_demonstrated_again_and_a_research_note_of_it_may_stay(repo):
    pkg = planned_package(repo)
    assert RP.problems(repo, pkg) == []                                                                                     # "smooth and add masses" stays as a research suggestion
    pkg["recipes"][1]["qualification"] = dict(pkg["recipes"][0]["qualification"])
    assert any("is of method_class 'formula_smoothing', REJECTED for this scope (rm-tube by Owner)" in w for w in RP.problems(repo, pkg))
    pkg = planned_package(repo)
    pkg["recipes"][1]["status"] = "demonstrated"
    assert any("REJECTED for this scope" in w and "never demonstrated or planned again" in w for w in RP.problems(repo, pkg))
    pkg = planned_package(repo)
    pkg["rejected_methods"].append({"id": "rm-x"})
    assert any("rejected method 'rm-x' needs id, method_class, what and by" in w for w in RP.problems(repo, pkg))


def test_a_demonstration_of_a_planned_method_must_name_the_plan_it_was_judged_against(repo):
    pkg = planned_package(repo)
    pkg["recipes"][0]["status"] = "demonstrated"
    plan_sha = pkg["recipes"][0]["qualification"]["sha256"]
    F.bind_demonstration(repo, pkg)                                                                                         # a complete record that names no plan
    assert any("does not name the qualification plan the recipe binds" in w for w in RP.problems(repo, pkg))
    assert state(repo, pkg)[PLANNED]["qualification"] == "DEMONSTRATION_INVALID"                                            # called demonstrated; the record does not hold
    F.bind_demonstration(repo, pkg, mutate=lambda doc: doc.update(qualification={"sha256": "1" * 64}))                    # another plan's criteria
    assert any("does not name the qualification plan the recipe binds" in w for w in RP.problems(repo, pkg))
    F.bind_demonstration(repo, pkg, mutate=lambda doc: doc.update(qualification={"sha256": plan_sha}))
    assert RP.problems(repo, pkg) == [] and state(repo, pkg)[PLANNED]["qualification"] == "DEMONSTRATED"


def test_the_contract_states_the_same_plan_constants_as_the_code():
    c = RP.load_contract(REPO)["method_qualification"]
    assert c["schema"] == RP.QUALIFICATION_SCHEMA and tuple(c["evidence_kinds"]) == RP.EVIDENCE_KINDS
    assert c["status_value"] == RP.PLAN_STATUS and tuple(c["forbidden_keys"]) == RP.PLAN_RESULT_WORDS
    assert "rejected_methods" in RP.load_contract(REPO)["sections"] and "rejected_methods" in RP.LIST_SECTIONS


# ------------------------------------------------------------------------------------------------------------------------------------ surface scopes
def test_an_avatar_requires_the_surface_scopes_it_declares_itself_and_a_missing_package_stays_visible(repo):
    project(repo, "avatar-a", [{"region": "forearm-left", "region_type": "limb_segment", "declared_by": "owner's rejection", "why": "open appearance defect"},
                              {"region": "forearm-right", "region_type": "limb_segment", "declared_by": "owner's rejection"}])
    F.write_package(repo, F.good_package(repo))
    idx = RP.index(repo, "avatar-a")
    assert idx["required_surface_scopes"] == ["forearm-left", "forearm-right"] and idx["declaration_problems"] == []
    right = idx["regions"]["forearm-right"]
    assert right["package"] == "MISSING" and right["required_by_surface_scope"] is True and right["region_type"] == "limb_segment" and right["region_type_qualified"] is True
    assert any("no reference package for forearm-right" in g and "this avatar's own references" in g for g in right["gaps"])
    assert idx["regions"]["forearm-left"]["package"] == "PRESENT" and idx["regions"]["forearm-left"]["required_by_surface_scope"] is True
    r = RP.resolve(repo, "avatar-a", "forearm-right")
    assert r["region_required"] is True and r["region_declared"] is True and "project surface scope" in r["declared_by"]
    assert all(v for v in r["stages"].values())                                                                             # nothing is mirrored from the left: every stage is refused


def test_nothing_is_inherited_from_another_avatar_and_an_undeclared_segment_is_not_required(repo):
    project(repo, "avatar-a", [{"region": "forearm-left", "region_type": "limb_segment", "declared_by": "owner"}])
    project(repo, "avatar-b", None)
    assert RP.declared_surface_scopes(repo, "avatar-b") == ({}, [])
    assert RP.declared_surface_scopes(repo, "avatar-without-a-project") == ({}, [])
    idx = RP.index(repo, "avatar-b")
    assert idx["required_surface_scopes"] == [] and "forearm-left" not in idx["regions"]
    r = RP.resolve(repo, "avatar-b", "forearm-left")
    assert r["region_required"] is False and r["region_declared"] is False
    assert any("is not declared" in t for t in r["unresolved_tasks"])
    left = F.good_package(repo)                                                                                             # avatar-a's package read as avatar-b's is still refused
    F.write_package(repo, left, product="avatar-b")
    assert any("WRONG AVATAR" in w for w in RP.resolve(repo, "avatar-b", "forearm-left")["problems"])


@pytest.mark.parametrize("scopes, text", [
    ("{ this is not json", "cannot be read: its declared surface scopes are unknown, not empty"),
    ({"forearm-left": "limb_segment"}, "is present and is not a list (dict): its declared surface scopes are unknown, not empty"),
    ([{"region": "forearm-left", "region_type": "limb_segment"}], "an entry without region and declared_by"),
    ([{"region": "forearm-left", "region_type": "muscly_bit", "declared_by": "owner"}], "region_type 'muscly_bit'"),
    ([{"region": "forearm-left", "region_type": "limb_segment", "declared_by": "owner"}, {"region": "forearm-left", "region_type": "limb_segment", "declared_by": "owner"}], "declares forearm-left twice"),
])
def test_a_declaration_that_cannot_be_read_is_a_problem_and_never_an_absence(repo, scopes, text):
    project(repo, "avatar-a", scopes if isinstance(scopes, str) else scopes)
    if isinstance(scopes, dict):
        (repo / "avatar-projects/avatar-a/PROJECT.json").write_text(json.dumps({"surface_scopes": scopes}), encoding="utf-8")
    F.write_package(repo, F.good_package(repo))
    idx = RP.index(repo, "avatar-a")
    assert any(text in w for w in idx["declaration_problems"]), idx["declaration_problems"]
    r = RP.resolve(repo, "avatar-a", "forearm-left", F.sha_of(repo / "assets/candidate.blend"))
    assert any(text in w for w in r["problems"]) and all(v for v in r["stages"].values())                                   # an unreadable declaration blocks; it is not read as "nothing declared"


def test_a_declared_scope_of_an_unqualified_type_is_listed_and_refused(repo):
    project(repo, "avatar-a", [{"region": "tail", "region_type": "tail_or_chain", "declared_by": "owner"}])
    idx = RP.index(repo, "avatar-a")
    assert idx["regions"]["tail"]["region_type_qualified"] is False and any("unqualified" in g for g in idx["regions"]["tail"]["gaps"])


# ------------------------------------------------------------------------------------------------------------------------------------ the real records
def test_lord_z_declares_both_forearms_and_only_the_left_has_a_package_with_a_plan_and_no_demonstration():
    idx = RP.index(REPO, "lord-z")
    assert idx["required_surface_scopes"] == ["arm-left", "arm-right", "forearm-left", "forearm-right"] and idx["declaration_problems"] == []   # the whole-arm scopes of 2026-11-17 beside the forearm scopes
    assert idx["regions"]["forearm-right"]["package"] == "MISSING"
    left = RP.resolve(REPO, "lord-z", "forearm-left")
    assert left["problems"] == []
    rows = {m["method_class"]: m for m in left["method_qualification"]}
    assert {k: v["qualification"] for k, v in rows.items()} == {"reference_surface_conformation": "PLAN_INVALID", "internal_muscle_construction": "REJECTED_METHOD",
                                                                "formula_smoothing_with_added_masses": "REJECTED_METHOD",
                                                                "own_surface_narrow_feature_correction_with_local_strokes": "PLAN_INVALID"}   # round 5 (2026-11-17): run, NOT IMPROVED; its plan now lists what a further run needs
    why = rows["reference_surface_conformation"]["problems"]
    # Every view has references usable with limits. The remaining gaps keep the plan incomplete.
    assert len(why) == 2 and all("records MISSING EVIDENCE" in w for w in why)
    assert any("relaxed" in w.lower() for w in why) and any("muscular definition" in w for w in why)
    assert len(rows["reference_surface_conformation"]["missing_evidence"]) == 2 and len(rows["reference_surface_conformation"]["execution_prerequisites"]) == 3
    assert not any("hold" in w.lower() or "admission" in w.lower() for w in why)                                             # execution prerequisites are not reported as missing evidence
    td = left["stages"]["target_development"]                                                                               # since 2026-11-15 an incomplete plan keeps the region with the Lead, each missing reference named
    assert td[0].startswith("NO RECIPE READY") and sum("MISSING REFERENCE OR EVIDENCE" in w for w in td) == 3 and sum("REJECTED METHOD" in w for w in td) == 2
    assert not any(r.get("status") == "demonstrated" for r in left["package"]["recipes"])
    assert any("no demonstrated recipe" in w for w in left["stages"]["applied_authoring"]) and left["stages"]["target_approval"]      # nothing may be applied or offered
    classes = {m["method_class"] for m in left["package"]["rejected_methods"]}
    assert classes == {"internal_muscle_construction", "formula_smoothing_with_added_masses", "rope_or_spiral_ridges", "historical_arm_transplant", "normal_strength_reduction_as_geometry_repair"}
    views = {v["view"] for v in left["package"]["visual_references"] if v["permitted_use"] in RP.USABLE and v.get("skin_covered") is True}
    assert views == {"front", "back", "outer", "inner"}
    inner = [v for v in left["package"]["visual_references"] if v["view"] == "inner" and v["permitted_use"] in RP.USABLE]
    assert {v["id"] for v in inner} == {"richer-1890-inner-flexed", "smk-kas224-inner", "smk-kas224-inner-closeup", "thomson-1896-pl18-fig2-midway", "richer-1890-pl80-open-palm"}
    cords = [v for v in left["package"]["visual_references"] if v["id"].startswith("thomson-1896-pl20")]
    assert len(cords) == 3 and all(v["permitted_use"] == "comparison_only" and "cord" in v["limits"].lower() for v in cords)      # cord-like definition may guide nothing
    assert any("inner rest rotation" in g.lower() for g in left["package"]["gaps"])
    assert any("muscular definition on a thick forearm" in g.lower() for g in left["package"]["gaps"])
    assert all(any(w in v["limits"].lower() for w in ("flexed", "low", "seam", "tensed", "supination")) for v in inner)
    assert all(v["permitted_use"] == "comparison_only" for v in left["package"]["visual_references"] if "girth" in v["id"] and ("kas224" in v["id"] or v["view"] in ("outer", "inner")))
    sides = {r["id"]: r.get("usable_sides") for r in left["package"]["references_3d"]}
    assert sides == {"smk-kas11-arm-crop": ["front", "back"], "smk-kas224-arm-crop": ["front", "back", "outer", "inner"]}
    assert all(v["permitted_use"] == "comparison_only" for v in left["package"]["visual_references"] if v["id"].startswith("gray-"))        # exposed-muscle plates guide nothing


def test_relay_declares_no_surface_scope_and_gets_none_of_lord_zs():
    assert RP.declared_surface_scopes(REPO, "relay") == ({}, [])
    idx = RP.index(REPO, "relay")
    assert idx["required_surface_scopes"] == [] and "forearm-left" not in idx["regions"] and "forearm-right" not in idx["regions"]


# ====================================================================================================================================
# Codex's independent re-check of 48ac6cd4 at f7758dda (C2-R1 to R5).  Each test reproduces the reviewed failure and keeps its valid and legacy controls.
# ====================================================================================================================================
def scope_of(region_type):
    return [{"region": "forearm-left", "region_type": region_type, "declared_by": "fixture owner"}]


def resolved(repo, pkg, region="forearm-left"):
    F.write_package(repo, pkg)
    return RP.resolve(repo, pkg["product_id"], region, pkg["candidate"]["sha256"])


def demonstrate(repo, pkg, index=0):
    rec = pkg["recipes"][index]
    rec["status"] = "demonstrated"
    plan = rec.get("qualification")
    F.bind_demonstration(repo, pkg, index=index, mutate=(lambda doc: doc.update(qualification={"sha256": plan["sha256"]})) if plan else None)


def all_blocked(r):
    return all(r["stages"][s] for s in RP.GATED_STAGES)


# ---------------------------------------------------------------------------------------------------------------------------- R1: the declaration decides the type
def test_r1_a_declared_limb_is_not_satisfied_by_a_package_of_accessory_evidence(repo):
    project(repo, "avatar-a", scope_of("limb_segment"))
    r = resolved(repo, F.good_package(repo, region_type="rigid_accessory", views=("front", "side", "fitted_on_body")))
    assert r["region_type"] == "limb_segment" and r["region_required"] is True
    assert any(w.startswith("TYPE CONFLICT: the package states region_type rigid_accessory but this avatar declares forearm-left as limb_segment") for w in r["problems"])
    assert all_blocked(r)
    assert any("no visual reference for view outer" in w for w in r["stages"]["target_development"])                        # the LIMB's needs are the ones reported


def test_r1_a_package_cannot_swap_a_declared_unqualified_type_for_a_qualified_one(repo):
    project(repo, "avatar-a", scope_of("tail_or_chain"))
    r = resolved(repo, F.good_package(repo))                                                                                # the package says limb_segment
    assert r["region_type"] == "tail_or_chain" and r["region_type_qualified"] is False and all_blocked(r)
    assert any("TYPE CONFLICT" in w for w in r["problems"])
    assert all(any("region type tail_or_chain is unqualified" in w for w in r["stages"][s]) for s in RP.GATED_STAGES)
    pkg = F.good_package(repo)
    pkg["region_type"] = "tail_or_chain"                                                                                    # control: the package agrees; still refused, with no conflict
    r = resolved(repo, pkg)
    assert not any("TYPE CONFLICT" in w for w in r["problems"]) and all_blocked(r)


def test_r1_an_anatomy_region_keeps_its_declared_type_against_its_package(repo):
    F.put(repo, "contracts/anatomy/avatar-a.json", {"kind": "quadruped_declared", "arm_chains": [{"side": "Left"}], "hands": {"sides": ["Left"]}})
    pkg = F.good_package(repo, region="elbow-left", region_type="rigid_accessory", views=("front", "side", "fitted_on_body"))
    r = resolved(repo, pkg, "elbow-left")
    assert r["region_type"] == "joint_region" and any("TYPE CONFLICT: the package states region_type rigid_accessory but this avatar declares elbow-left as joint_region" in w for w in r["problems"])
    assert all_blocked(r)
    ok = F.good_package(repo, region="elbow-left", region_type="joint_region")                                              # control: a package of the declared type
    r = resolved(repo, ok, "elbow-left")
    assert r["problems"] == [] and all(v == [] for v in r["stages"].values())


def test_r1_controls_an_agreeing_package_and_a_package_only_region_are_unchanged(repo):
    project(repo, "avatar-a", scope_of("limb_segment"))
    r = resolved(repo, F.good_package(repo))
    assert r["problems"] == [] and r["region_type"] == "limb_segment" and all(v == [] for v in r["stages"].values())
    cuff = F.good_package(repo, region="cuff-left", region_type="rigid_accessory", views=("front", "side", "fitted_on_body"))  # nothing declares it: its package does
    r = resolved(repo, cuff, "cuff-left")
    assert r["region_type"] == "rigid_accessory" and r["declared_by"] == "its own package" and r["region_required"] is False
    assert r["problems"] == [] and all(v == [] for v in r["stages"].values())


# ---------------------------------------------------------------------------------------------------------------------------- R2: present and invalid is not absent
@pytest.mark.parametrize("document, text", [
    ("[]", "is not a JSON object (list): its declared surface scopes are unknown, not empty"),
    ('"forearm-left"', "is not a JSON object (str)"),
    ('{"surface_scopes": null}', "is present and is not a list (null): its declared surface scopes are unknown, not empty"),
    ('{"surface_scopes": "forearm-left"}', "is present and is not a list (str)"),
    ('{"surface_scopes": [null]}', "an entry without region and declared_by"),
    ('{"surface_scopes": [{"region": {"a": 1}, "region_type": "limb_segment", "declared_by": "x"}]}', "an entry without region and declared_by"),
])
def test_r2_a_present_but_invalid_project_declaration_blocks_and_is_never_read_as_optional(repo, document, text):
    project(repo, "avatar-a", document)
    r = resolved(repo, F.good_package(repo))
    assert any(text in w for w in r["problems"]), r["problems"]
    assert all_blocked(r)
    idx = RP.index(repo, "avatar-a")
    assert any(text in w for w in idx["declaration_problems"])


@pytest.mark.parametrize("document", [None, '{"schema": "af-avatar-project/1"}', '{"surface_scopes": []}'])
def test_r2_legacy_controls_no_project_entry_no_key_and_an_empty_list_declare_nothing_and_block_nothing(repo, document):
    if document is not None:
        project(repo, "avatar-a", document)
    assert RP.declared_surface_scopes(repo, "avatar-a") == ({}, [])
    r = resolved(repo, F.good_package(repo))
    assert r["problems"] == [] and r["region_required"] is False and all(v == [] for v in r["stages"].values())


# ---------------------------------------------------------------------------------------------------------------------------- R3: the reported state follows the evidence
def test_r3_a_demonstration_is_not_reported_demonstrated_after_its_plan_changes_or_goes_missing(repo):
    pkg = planned_package(repo)
    demonstrate(repo, pkg)
    assert state(repo, pkg)[PLANNED]["qualification"] == "DEMONSTRATED" and resolved(repo, pkg)["stages"]["applied_authoring"] == []     # control
    plan = repo / pkg["recipes"][0]["qualification"]["path"]
    plan.write_text("{}", encoding="utf-8")
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "DEMONSTRATION_INVALID" and any("no longer matches its sha256" in w for w in row["problems"])
    assert RP._demonstrated(repo, pkg, RP.load_contract(repo)) == []
    r = resolved(repo, pkg)
    assert all_blocked(r) and any("no demonstrated recipe" in w for w in r["stages"]["applied_authoring"])
    plan.unlink()
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "DEMONSTRATION_INVALID" and any("does not exist" in w for w in row["problems"])
    assert all_blocked(resolved(repo, pkg))


def test_r3_a_demonstrated_recipe_of_a_rejected_class_is_reported_rejected_and_demonstrates_nothing(repo):
    pkg = planned_package(repo)
    rec = pkg["recipes"][0]
    rec["method_class"] = "formula_smoothing"
    rec.pop("qualification")
    rec["status"] = "demonstrated"
    F.bind_demonstration(repo, pkg)
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "REJECTED_METHOD" and "rm-tube by Owner" in row["problems"][0]
    assert RP._demonstrated(repo, pkg, RP.load_contract(repo)) == []
    assert any("demonstrates a method of class 'formula_smoothing', REJECTED for this scope" in w for w in RP.problems(repo, pkg))
    assert all_blocked(resolved(repo, pkg))


def test_r3_each_method_is_judged_on_its_own_evidence(repo):
    pkg = planned_package(repo)
    pkg["recipes"][1] = {"recipe_id": "independent-method", "status": "demonstrated", "method_class": "another_class"}
    demonstrate(repo, pkg, 0)
    other = json.loads((repo / pkg["recipes"][0]["evidence"]["path"]).read_text(encoding="utf-8"))                         # a second method, no plan, with its own complete record
    other["method"] = {"recipe_id": "independent-method"}
    other.pop("qualification")
    pkg["recipes"][1]["evidence"] = F.put(repo, "evidence/independent-method-demonstration.json", other)
    assert {k: v["qualification"] for k, v in state(repo, pkg).items()} == {PLANNED: "DEMONSTRATED", "independent-method": "DEMONSTRATED"}
    (repo / pkg["recipes"][0]["qualification"]["path"]).write_text("{}", encoding="utf-8")                                  # only the first method's plan changes
    got = {k: v["qualification"] for k, v in state(repo, pkg).items()}
    assert got == {PLANNED: "DEMONSTRATION_INVALID", "independent-method": "DEMONSTRATED"}
    assert [r.get("recipe_id") for r in RP._demonstrated(repo, pkg, RP.load_contract(repo))] == ["independent-method"]


def test_r3_legacy_control_a_demonstrated_recipe_with_no_plan_and_no_class_is_still_demonstrated(repo):
    pkg = F.good_package(repo)                                                                                              # the fixture every older test uses
    assert [m["qualification"] for m in RP.method_qualification(repo, pkg)] == ["DEMONSTRATED", "UNQUALIFIED"]
    assert RP.problems(repo, pkg) == []


# ---------------------------------------------------------------------------------------------------------------------------- R4: the method's own input
def test_r4_a_surface_method_does_not_qualify_from_an_unbound_surface_and_cannot_be_demonstrated_on_it(repo):
    def wrong(doc, pkg):
        doc["input"]["reference_surface"] = {"id": "not-in-this-package", "path": "unavailable/missing.stl", "sha256": "0" * 64}
    pkg = planned_package(repo, wrong)
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "PLAN_INVALID" and any("names reference surface 'not-in-this-package', which is not a 3D reference of the package" in w for w in row["problems"])
    demonstrate(repo, pkg)
    assert state(repo, pkg)[PLANNED]["qualification"] == "DEMONSTRATION_INVALID"
    r = resolved(repo, pkg)
    assert any("no demonstrated recipe" in w for w in r["stages"]["applied_authoring"]) and r["stages"]["applied_authoring"]


@pytest.mark.parametrize("mutate, text", [
    (lambda doc, pkg: doc["input"].pop("reference_surface"), "works from a 3D reference surface, and names none"),
    (lambda doc, pkg: doc["input"].update(reference_surface="the scan"), "input.reference_surface is not an object"),
    (lambda doc, pkg: doc["input"]["reference_surface"].update(sha256="1" * 64), "with other bytes than the package binds"),
    (lambda doc, pkg: doc["input"]["reference_surface"].update(path="refs/other.glb"), "with other bytes than the package binds"),
    (lambda doc, pkg: pkg["references_3d"][0].update(permitted_use="comparison_only"), "which is comparison_only and may guide nothing"),
    (lambda doc, pkg: pkg["references_3d"][0].update(usable_sides=["front", "back"]), "usable from front, back: MISSING EVIDENCE, no usable 3D surface for outer, inner"),
    (lambda doc, pkg: pkg["references_3d"][0].pop("usable_sides"), "usable from no side (references_3d[].usable_sides is not recorded): MISSING EVIDENCE"),
    (lambda doc, pkg: doc.update(prerequisites_not_met=["no usable 3D surface for inner or outer sides"]), "records prerequisites_not_met without saying which kind"),
    (lambda doc, pkg: doc.update(missing_evidence=["no usable 3D surface for inner or outer sides"]), "records MISSING EVIDENCE: no usable 3D surface for inner or outer sides"),
    (lambda doc, pkg: doc.update(missing_evidence="none"), "missing_evidence must be a list of text"),
    (lambda doc, pkg: doc.update(execution_prerequisites=[{"hold": True}]), "execution_prerequisites must be a list of text"),
])
def test_r4_each_missing_piece_of_the_surface_input_keeps_the_plan_incomplete(repo, mutate, text):
    pkg = planned_package(repo, mutate)
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "PLAN_INVALID" and any(text in w for w in row["problems"]), row["problems"]
    demonstrate(repo, pkg)
    assert state(repo, pkg)[PLANNED]["qualification"] != "DEMONSTRATED" and RP._demonstrated(repo, pkg, RP.load_contract(repo)) == []


def test_r4_a_surface_file_that_is_gone_is_reported_for_the_method(repo):
    pkg = planned_package(repo)
    (repo / pkg["references_3d"][0]["path"]).unlink()
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "PLAN_INVALID" and any("reference surface 'source':" in w and "does not exist" in w for w in row["problems"])


def test_r4_execution_prerequisites_are_reported_apart_and_are_not_missing_evidence(repo):
    pkg = planned_package(repo, lambda doc, pkg: doc.update(execution_prerequisites=["the owner's hold is in force", "launch admission is evaluated when work is authorized"], missing_evidence=[]))
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "PLAN_READY" and row["problems"] == []                                                   # a hold is not a gap in the evidence
    assert row["execution_prerequisites"] == ["the owner's hold is in force", "launch admission is evaluated when work is authorized"] and row["missing_evidence"] == []


def test_r4_control_a_method_class_with_no_surface_requirement_needs_no_surface(repo):
    def other(doc, pkg):
        doc["method_class"] = "another_class"
        pkg["recipes"][0]["method_class"] = "another_class"
        doc["input"].pop("reference_surface")
    pkg = planned_package(repo, other)
    assert state(repo, pkg)[PLANNED]["qualification"] == "PLAN_READY"
    assert "reference_surface_conformation" in RP.load_contract(REPO)["method_qualification"]["method_classes_requiring_reference_surface"]


# ---------------------------------------------------------------------------------------------------------------------------- R5: contents and types
@pytest.mark.parametrize("mutate, text", [
    (_set(["review_criteria", "accept_only_if"], ["  "]), "a blank criterion is no criterion"),
    (_set(["review_criteria", "reject_if"], ["a ridge", ""]), "a blank criterion is no criterion"),
    (_set(["review_criteria", "reject_if"], "a ridge"), "a blank criterion is no criterion"),
    (_set(["preservation_checks"], [""]), "a blank check checks nothing"),
    (_set(["preservation_checks"], [None]), "a blank check checks nothing"),
    (_set(["evidence_kinds", "surface_geometry", "evidence_required"], [None]), "a blank or null entry names no evidence"),
    (_set(["permitted_scope", "may_change"], [" "]), "states no permitted_scope.may_change"),
    (_set(["protected_interfaces"], [{"name": "elbow"}, "wrist"]), "protected_interfaces must be a list of interface names as text"),
    (_set(["protected_interfaces"], "elbow, wrist"), "protected_interfaces must be a list of interface names as text"),
    (_set(["expected_visible_result"], [{"form": "a mass", "supported_by": [{"id": "ref-outer"}]}]), "without supported_by reference ids as text"),
    (_set(["expected_visible_result"], [{"form": " ", "supported_by": ["ref-outer"]}]), "has an expected form without a description"),
    (_set(["matched_views", "front"], [["ref-front"]]), "has no matched reference for view front"),
    (_set(["matched_views"], ["front"]), "has no matched reference for view front"),
])
def test_r5_blank_or_wrongly_typed_plan_contents_are_reported_and_never_qualify(repo, mutate, text):
    pkg = planned_package(repo, mutate)
    row = state(repo, pkg)[PLANNED]                                                                                         # returns; never raises
    assert row["qualification"] == "PLAN_INVALID" and any(text in w for w in row["problems"]), row["problems"]
    r = resolved(repo, pkg)                                                                                                 # the diagnostic comes back through the resolver
    assert any(t.startswith("qualification plan incomplete: ") and text in t for t in r["unresolved_tasks"])
    demonstrate(repo, pkg)
    r = resolved(repo, pkg)
    assert state(repo, pkg)[PLANNED]["qualification"] == "DEMONSTRATION_INVALID" and any("no demonstrated recipe" in w for w in r["stages"]["applied_authoring"])


def test_r5_the_blank_plan_codex_reproduced_no_longer_clears_applied_authoring(repo):
    def empty(doc, pkg):
        for k in ("accept_only_if", "reject_if"):
            doc["review_criteria"][k] = ["  "]
        doc["preservation_checks"] = [""]
        doc["evidence_kinds"]["surface_geometry"]["evidence_required"] = [None]
    pkg = planned_package(repo, empty)
    assert len(state(repo, pkg)[PLANNED]["problems"]) == 3
    demonstrate(repo, pkg)
    assert resolved(repo, pkg)["stages"]["applied_authoring"]


def test_r5_a_plan_whose_shape_defeats_a_rule_is_reported_malformed_instead_of_raising(repo, monkeypatch):
    pkg = planned_package(repo)

    def boom(*a, **k):
        raise TypeError("unhashable type: 'dict'")
    monkeypatch.setattr(RP, "_qualification_problems", boom)
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "PLAN_INVALID" and "could not be evaluated (TypeError: unhashable type: 'dict'): a malformed plan qualifies nothing" in row["problems"][0]
    assert resolved(repo, pkg)["method_qualification"][0]["qualification"] == "PLAN_INVALID"


def test_r5_control_the_valid_plan_and_its_complete_demonstration_are_unchanged(repo):
    project(repo, "avatar-a", scope_of("limb_segment"))
    pkg = planned_package(repo)
    r = resolved(repo, pkg)
    assert r["problems"] == [] and [m["qualification"] for m in r["method_qualification"]] == ["PLAN_READY", "REJECTED_METHOD"]
    assert r["stages"]["target_development"] == [] and r["stages"]["target_approval"] == [] and len(r["stages"]["applied_authoring"]) == 1
    demonstrate(repo, pkg)
    r = resolved(repo, pkg)
    assert r["problems"] == [] and r["method_qualification"][0]["qualification"] == "DEMONSTRATED" and all(v == [] for v in r["stages"].values())


# ---------------------------------------------------------------------------------------------------------------------------- the real records after the corrections
def test_lord_z_still_reports_its_incomplete_method_and_missing_right_forearm_and_relay_inherits_neither():
    left = RP.resolve(REPO, "lord-z", "forearm-left")
    assert left["problems"] == [] and left["region_type"] == "limb_segment" and left["required_by_surface_scope"] is True
    td = left["stages"]["target_development"]                                                                               # since 2026-11-15 an incomplete plan keeps the region with the Lead, each missing reference named
    assert td[0].startswith("NO RECIPE READY") and sum("MISSING REFERENCE OR EVIDENCE" in w for w in td) == 3 and sum("REJECTED METHOD" in w for w in td) == 2
    assert any("proportion check wrist_to_hand is FAIL" in w for w in left["stages"]["target_approval"])                    # nothing may be offered
    assert any(t.startswith("qualification plan incomplete: ") and "MISSING EVIDENCE" in t for t in left["unresolved_tasks"])
    assert any("no demonstrated recipe" in w for w in left["stages"]["applied_authoring"])
    assert not any(m["qualification"] in ("PLAN_READY", "DEMONSTRATED") for m in left["method_qualification"])
    idx = RP.index(REPO, "lord-z")
    assert idx["regions"]["forearm-right"]["package"] == "MISSING" and idx["regions"]["forearm-right"]["required_by_surface_scope"] is True
    assert idx["declaration_problems"] == [] and len(idx["required_regions"]) == 16
    relay = RP.index(REPO, "relay")
    assert relay["required_surface_scopes"] == [] and relay["declaration_problems"] == []
    assert not any(k.startswith("forearm") for k in relay["regions"])
    for side in ("left", "right"):
        r = RP.resolve(REPO, "relay", "forearm-" + side)
        assert r["region_required"] is False and r["region_declared"] is False and r["package"] == "MISSING"


# ====================================================================================================================================
# Codex's second re-check at 545c903b: four remaining cases (here R6 to R9), with the supplied controls.
# ====================================================================================================================================
def first(repo, pkg):
    return resolved(repo, pkg)["method_qualification"][0]


# ---------------------------------------------------------------------------------------------------------------------------- R6: a cited plan stays linked
def test_r6_dropping_or_truncating_the_plan_binding_does_not_restore_a_demonstration_that_cites_the_plan(repo):
    pkg = planned_package(repo)
    demonstrate(repo, pkg)
    assert first(repo, pkg)["qualification"] == "DEMONSTRATED" and all(v == [] for v in resolved(repo, pkg)["stages"].values())      # control: complete and linked
    pkg["references_3d"][0]["usable_sides"] = ["front", "back"]
    assert first(repo, pkg)["qualification"] == "DEMONSTRATION_INVALID"                                                     # control: the plan no longer holds
    rec = pkg["recipes"][0]
    binding = rec.pop("qualification")
    r = resolved(repo, pkg)                                                                                                 # the binding removed; the record still cites the plan
    assert r["method_qualification"][0]["qualification"] == "DEMONSTRATION_INVALID" and all_blocked(r)
    assert any("cites qualification plan" in w and "the recipe binds no plan" in w for w in r["problems"])
    rec["qualification"] = {"sha256": binding["sha256"]}                                                                    # only the digest kept
    r = resolved(repo, pkg)
    assert r["method_qualification"][0]["qualification"] == "DEMONSTRATION_INVALID" and all_blocked(r)
    assert any("only a digest, no path" in w for w in r["problems"]) and any("not a complete binding {path, sha256}" in w for w in r["problems"])
    rec["qualification"] = binding
    assert first(repo, pkg)["qualification"] == "DEMONSTRATION_INVALID"                                                     # restored: refused for the original reason
    pkg["references_3d"][0]["usable_sides"] = list(F.VIEWS)
    assert first(repo, pkg)["qualification"] == "DEMONSTRATED"


def test_r6_a_planned_method_with_a_digest_only_binding_is_not_unqualified_or_ready(repo):
    pkg = planned_package(repo)
    pkg["recipes"][0]["qualification"] = {"sha256": pkg["recipes"][0]["qualification"]["sha256"]}
    row = first(repo, pkg)
    assert row["qualification"] == "PLAN_INVALID" and "without a path" in row["problems"][0]


def test_r6_legacy_control_a_record_that_cites_no_plan_on_a_recipe_that_binds_none_still_counts(repo):
    pkg = F.good_package(repo)
    record = json.loads((repo / pkg["recipes"][0]["evidence"]["path"]).read_text(encoding="utf-8"))
    assert "qualification" not in record and "qualification" not in pkg["recipes"][0]
    r = resolved(repo, pkg)
    assert r["problems"] == [] and r["method_qualification"][0]["qualification"] == "DEMONSTRATED" and all(v == [] for v in r["stages"].values())


# ---------------------------------------------------------------------------------------------------------------------------- R7: a present, unreadable project entry
def test_r7_a_directory_at_the_project_entry_path_blocks_and_a_genuinely_absent_entry_does_not(repo):
    pkg = F.good_package(repo)
    r = resolved(repo, pkg)
    assert r["problems"] == [] and all(v == [] for v in r["stages"].values()) and RP.declared_surface_scopes(repo, "avatar-a") == ({}, [])   # legacy control: no entry
    (repo / "avatar-projects" / "avatar-a" / "PROJECT.json").mkdir(parents=True)
    scopes, bad = RP.declared_surface_scopes(repo, "avatar-a")
    assert scopes == {} and len(bad) == 1 and "is present and is not a readable file" in bad[0] and "unknown, not empty" in bad[0]
    r = resolved(repo, pkg)
    assert all_blocked(r) and any("is present and is not a readable file" in w for w in r["problems"])
    assert r["method_qualification"][0]["qualification"] == "DEMONSTRATION_INVALID"                                         # the method cannot be judged either
    assert any("is present and is not a readable file" in w for w in RP.index(repo, "avatar-a")["declaration_problems"])


def test_r7_an_entry_that_cannot_be_examined_is_unknown_not_absent(repo, monkeypatch):
    target = repo / "avatar-projects" / "avatar-a" / "PROJECT.json"
    real = Path.lstat

    def lstat(self, *a, **k):
        if self == target:
            raise PermissionError("access denied")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "lstat", lstat)
    scopes, bad = RP.declared_surface_scopes(repo, "avatar-a")
    assert scopes == {} and "cannot be examined (PermissionError)" in bad[0]


# ---------------------------------------------------------------------------------------------------------------------------- R8: judged by the declared type
def _no_inner(plan, pkg):
    plan["matched_views"].pop("inner")
    pkg["references_3d"][0]["usable_sides"] = ["front", "back"]


def test_r8_changing_the_type_a_package_states_does_not_change_what_a_method_is_judged_by(repo):
    project(repo, "avatar-a", scope_of("limb_segment"))
    pkg = planned_package(repo, _no_inner)
    assert first(repo, pkg)["qualification"] == "PLAN_INVALID"                                                              # control: the declared limb needs every view
    demonstrate(repo, pkg)
    assert first(repo, pkg)["qualification"] == "DEMONSTRATION_INVALID"
    pkg["region_type"] = "tail_or_chain"                                                                                    # the same evidence under another package type
    row = first(repo, pkg)
    assert row["qualification"] == "DEMONSTRATION_INVALID"
    assert any("has no matched reference for view inner" in w for w in row["problems"])                                     # still the limb views
    assert any("cannot be judged while this region's declaration is unresolved: TYPE CONFLICT" in w for w in row["problems"])
    pkg["recipes"][0]["status"] = "research_suggestion"
    pkg["recipes"][0].pop("evidence", None)
    row = first(repo, pkg)
    assert row["qualification"] == "PLAN_INVALID" and any("no usable 3D surface for outer, inner" in w for w in row["problems"])


def test_r8_a_complete_method_is_refused_while_the_type_conflict_stands_and_passes_once_it_is_resolved(repo):
    project(repo, "avatar-a", scope_of("limb_segment"))
    pkg = planned_package(repo)
    demonstrate(repo, pkg)
    assert first(repo, pkg)["qualification"] == "DEMONSTRATED"                                                              # control: declared and stated types agree
    pkg["region_type"] = "tail_or_chain"
    row = first(repo, pkg)
    assert row["qualification"] == "DEMONSTRATION_INVALID" and any("TYPE CONFLICT" in w for w in row["problems"])
    pkg["region_type"] = "limb_segment"
    assert first(repo, pkg)["qualification"] == "DEMONSTRATED"


def test_r8_control_a_package_only_region_is_judged_by_its_own_type(repo):
    cuff = F.good_package(repo, region="cuff-left", region_type="rigid_accessory", views=("front", "side", "fitted_on_body"))
    r = resolved(repo, cuff, "cuff-left")
    assert r["method_qualification"][0]["qualification"] == "DEMONSTRATED" and r["problems"] == []


# ---------------------------------------------------------------------------------------------------------------------------- R9: the permitted use of the actual references
@pytest.mark.parametrize("use, state_after, text", [
    ("comparison_only", "DEMONSTRATION_INVALID", "which is comparison_only and may guide nothing"),
    (None, "DEMONSTRATION_INVALID", "whose permitted_use is None: a method may work only from a reference with a declared use that may guide it"),
    ("unknown", "DEMONSTRATION_INVALID", "whose permitted_use is 'unknown'"),
    ("teaching_reference", "DEMONSTRATED", None),
    ("source_of_this_character", "DEMONSTRATED", None),
])
def test_r9_a_method_counts_its_surface_only_with_a_declared_use_that_may_guide_it(repo, use, state_after, text):
    pkg = planned_package(repo)
    demonstrate(repo, pkg)
    surface = pkg["references_3d"][0]
    if use is None:
        surface.pop("permitted_use")
    else:
        surface["permitted_use"] = use
    row = first(repo, pkg)
    assert row["qualification"] == state_after, row["problems"]
    if text:
        assert any(text in w for w in row["problems"]), row["problems"]
        assert RP._demonstrated(repo, pkg, RP.load_contract(repo)) == []


def test_r9_a_form_cannot_cite_a_3d_reference_without_an_eligible_use(repo):
    def cite_surface(doc, pkg):
        doc["expected_visible_result"][0]["supported_by"] = ["source"]
        pkg["references_3d"][0]["permitted_use"] = "unknown"
    row = first(repo, planned_package(repo, cite_surface))
    assert any("supported by 'source', which is not a usable reference of the package" in w for w in row["problems"])


def test_r9_a_sibling_method_with_its_own_valid_evidence_is_unaffected(repo):
    pkg = planned_package(repo)
    pkg["recipes"][1] = {"recipe_id": "independent-method", "status": "demonstrated", "method_class": "another_class"}
    demonstrate(repo, pkg, 0)
    other = json.loads((repo / pkg["recipes"][0]["evidence"]["path"]).read_text(encoding="utf-8"))
    other["method"] = {"recipe_id": "independent-method"}
    other.pop("qualification")
    pkg["recipes"][1]["evidence"] = F.put(repo, "evidence/independent-method-demonstration.json", other)
    pkg["references_3d"][0]["permitted_use"] = "unknown"                                                                    # the FIRST method's surface loses its declared use
    got = {k: v["qualification"] for k, v in state(repo, pkg).items()}
    assert got == {PLANNED: "DEMONSTRATION_INVALID", "independent-method": "DEMONSTRATED"}
    assert [r.get("recipe_id") for r in RP._demonstrated(repo, pkg, RP.load_contract(repo))] == ["independent-method"]


# ====================================================================================================================================
# Codex's re-check at b54f3e1b: a surface scope whose region_type is a JSON array or object crashed resolve and index (here R10).
# ====================================================================================================================================
def _two_forearms(left_type):
    return [{"region": "forearm-right", "region_type": "limb_segment", "declared_by": "fixture owner"}, *scope_of(left_type)]


def _cli(capsys, *argv):
    code = RP._main(list(argv))
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("bad_type, word", [(["limb_segment"], "list"), ({"name": "limb_segment"}, "dict"), (7, "int"), (None, "null"), (True, "bool")])
def test_r10_a_scope_type_that_is_not_text_is_a_structured_refusal_and_never_hides_the_valid_regions(repo, capsys, bad_type, word):
    pkg = planned_package(repo)
    demonstrate(repo, pkg)
    F.write_package(repo, pkg)
    project(repo, "avatar-a", _two_forearms(bad_type))
    scopes, bad = RP.declared_surface_scopes(repo, "avatar-a")
    assert list(scopes) == ["forearm-right"]                                                                                # the valid entry is still declared
    assert len(bad) == 1 and "declares forearm-left with a region_type that is not text (%s " % word in bad[0] and "unknown, not empty" in bad[0]
    r = RP.resolve(repo, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])                                            # returns; does not raise
    assert r["schema"] == RP.RESOLUTION_SCHEMA and all_blocked(r) and any("region_type that is not text" in w for w in r["problems"])
    assert r["method_qualification"][0]["qualification"] == "DEMONSTRATION_INVALID"                                         # the method refusal is kept
    assert any("no demonstrated recipe" in w for w in r["stages"]["applied_authoring"]) and r["stages"]["target_approval"]   # authoring and approval stay refused
    code, out = _cli(capsys, "resolve", "avatar-a", "--region", "forearm-left", "--candidate", pkg["candidate"]["sha256"], "--repo", str(repo))
    assert code == 1 and out["schema"] == RP.RESOLUTION_SCHEMA and out["blocking"]
    code, out = _cli(capsys, "index", "avatar-a", "--repo", str(repo))
    assert code == 0 and sorted(out["regions"]) == ["forearm-left", "forearm-right"]                                        # both body parts are still listed
    assert out["required_surface_scopes"] == ["forearm-right"] and any("region_type that is not text" in w for w in out["declaration_problems"])
    assert out["regions"]["forearm-right"]["package"] == "MISSING" and out["regions"]["forearm-right"]["required_by_surface_scope"] is True
    assert out["regions"]["forearm-right"]["region_type"] == "limb_segment"


def test_r10_controls_an_unknown_type_name_and_a_valid_type_behave_as_before(repo, capsys):
    pkg = planned_package(repo)
    demonstrate(repo, pkg)
    F.write_package(repo, pkg)
    project(repo, "avatar-a", _two_forearms("unlisted_type"))                                                               # the existing control: an unknown STRING
    code, out = _cli(capsys, "resolve", "avatar-a", "--region", "forearm-left", "--candidate", pkg["candidate"]["sha256"], "--repo", str(repo))
    assert code == 1 and any("region_type 'unlisted_type'" in w for w in out["problems"]) and out["method_qualification"][0]["qualification"] == "DEMONSTRATION_INVALID"
    code, out = _cli(capsys, "index", "avatar-a", "--repo", str(repo))
    assert code == 0 and sorted(out["regions"]) == ["forearm-left", "forearm-right"] and len(out["declaration_problems"]) == 1
    project(repo, "avatar-a", _two_forearms("limb_segment"))                                                                # valid
    code, out = _cli(capsys, "resolve", "avatar-a", "--region", "forearm-left", "--candidate", pkg["candidate"]["sha256"], "--repo", str(repo))
    assert code == 0 and out["problems"] == [] and out["method_qualification"][0]["qualification"] == "DEMONSTRATED" and all(v == [] for v in out["stages"].values())
    code, out = _cli(capsys, "index", "avatar-a", "--repo", str(repo))
    assert code == 0 and out["declaration_problems"] == [] and out["required_surface_scopes"] == ["forearm-left", "forearm-right"]


@pytest.mark.parametrize("bad_type", [["limb_segment"], {"name": "limb_segment"}])
def test_r10_a_package_that_states_a_type_that_is_not_text_is_refused_without_raising(repo, bad_type):
    pkg = F.good_package(repo)
    pkg["region_type"] = bad_type
    r = resolved(repo, pkg)
    assert all_blocked(r) and any("is not declared in" in w for w in r["problems"]) and r["region_type_qualified"] is False
    assert sorted(RP.index(repo, "avatar-a")["regions"]) == ["forearm-left"]


# ====================================================================================================================================
# Codex's review at 79a6a6b6: the plan selected one scan and carried another scan's preparation report and figures (here R11).
# ====================================================================================================================================
def two_scans(repo, mutate=None):
    """a planned package with a second 3D reference (an older scan, usable from front and back) that has its own file and its own preparation report"""
    def go(doc, pkg):
        source = pkg["references_3d"][0]
        source["preparation"] = prep_report(repo, source, "source-prep", radius_ratio={"0.5": 1.77})
        doc["input"]["reference_surface"]["preparation"] = dict(source["preparation"])
        older = dict(F.put(repo, "refs/older-scan.stl", b"an older scan of another statue"), id="older-scan", license="public domain", permitted_use="teaching_reference",
                     may_be_imported_into_candidate=False, usable_sides=["front", "back"])
        older["preparation"] = prep_report(repo, older, "older-scan-prep", radius_ratio={"0.5": 1.69})
        pkg["references_3d"].append(older)
        doc["reference_surface_facts"] = {"of": "source", "preparation": dict(pkg["references_3d"][0]["preparation"]), "radius_ratio": {"0.5": 1.77}}
        doc["comparison_surfaces"] = [{"id": "older-scan", "role": "back-view comparison", "preparation": dict(older["preparation"])}]
        if mutate:
            mutate(doc, pkg)
    return planned_package(repo, go)


def test_r11_control_a_selected_scan_with_its_own_report_and_a_labelled_comparison_is_plan_ready(repo):
    pkg = two_scans(repo)
    assert RP.problems(repo, pkg) == []
    assert state(repo, pkg)[PLANNED]["qualification"] == "PLAN_READY"
    demonstrate(repo, pkg)
    assert state(repo, pkg)[PLANNED]["qualification"] == "DEMONSTRATED"


@pytest.mark.parametrize("mutate, text", [
    # the reviewed mix-up: the plan selects one scan and keeps the other scan's report
    (lambda doc, pkg: doc["input"]["reference_surface"].update(preparation=dict(pkg["references_3d"][1]["preparation"])),
     "pairs reference surface 'source' with preparation report evidence/older-scan-prep.json, but the package binds evidence/source-prep.json to that surface"),
    (lambda doc, pkg: doc["input"]["reference_surface"].pop("preparation"), "pairs reference surface 'source' with preparation report None"),
    (lambda doc, pkg: doc.update(bound_preparation={"prep_report": dict(pkg["references_3d"][1]["preparation"])}), "carries bound_preparation naming another report than the selected surface's own"),
    (lambda doc, pkg: doc["reference_surface_facts"].update(of="older-scan"), "states reference_surface_facts of 'older-scan' while the selected surface is 'source'"),
    (lambda doc, pkg: doc["reference_surface_facts"].update(preparation=dict(pkg["references_3d"][1]["preparation"])), "states reference_surface_facts of 'source' without the surface's own preparation report"),
    (lambda doc, pkg: doc.update(reference_surface_facts="see the older report"), "states reference_surface_facts of 'see the older report' while the selected surface is 'source'"),
    (lambda doc, pkg: doc["comparison_surfaces"][0].update(preparation=dict(pkg["references_3d"][0]["preparation"])), "names comparison surface 'older-scan' without a role and that surface's own preparation report"),
    (lambda doc, pkg: doc["comparison_surfaces"][0].pop("role"), "names comparison surface 'older-scan' without a role"),
    (lambda doc, pkg: doc["comparison_surfaces"][0].update(id="source"), "lists the selected surface 'source' as a comparison of itself"),
    (lambda doc, pkg: doc["comparison_surfaces"][0].update(id="unknown-scan"), "names comparison surface 'unknown-scan', which is not a 3D reference of the package"),
    (lambda doc, pkg: doc.update(comparison_surfaces="older-scan"), "comparison_surfaces must be a list"),
    (lambda doc, pkg: pkg["references_3d"][0].pop("preparation"), "to which the package binds no preparation report"),
])
def test_r11_a_selected_scan_paired_with_another_scans_report_or_facts_is_refused(repo, mutate, text):
    pkg = two_scans(repo, mutate)
    row = state(repo, pkg)[PLANNED]
    assert row["qualification"] == "PLAN_INVALID" and any(text in w for w in row["problems"]), row["problems"]
    demonstrate(repo, pkg)
    assert state(repo, pkg)[PLANNED]["qualification"] == "DEMONSTRATION_INVALID" and RP._demonstrated(repo, pkg, RP.load_contract(repo)) == []


def test_r11_the_package_itself_refuses_a_surface_bound_to_another_surfaces_report(repo):
    def swap(doc, pkg):
        pkg["references_3d"][0]["preparation"] = dict(pkg["references_3d"][1]["preparation"])                               # the selected scan now carries the older scan's report
        doc["input"]["reference_surface"]["preparation"] = dict(pkg["references_3d"][1]["preparation"])                    # and the plan agrees with the package: consistent, and wrong
        doc["reference_surface_facts"]["preparation"] = dict(pkg["references_3d"][1]["preparation"])
    pkg = two_scans(repo, swap)
    found = RP.problems(repo, pkg)
    assert any("3D reference 'source' binds preparation report evidence/older-scan-prep.json, which does not name this reference's bytes" in w for w in found), found
    assert state(repo, pkg)[PLANNED]["qualification"] == "PLAN_INVALID"
    assert all_blocked(resolved(repo, pkg))


def test_r11_a_changed_or_incomplete_preparation_binding_is_reported(repo):
    pkg = two_scans(repo)
    (repo / pkg["references_3d"][0]["preparation"]["path"]).write_text("{}", encoding="utf-8")                              # the report edited after binding
    assert any("preparation report" in w and "sha256" in w for w in RP.problems(repo, pkg))
    F.write_package(repo, pkg)
    assert RP.resolve(repo, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])["stale"] is True
    pkg = two_scans(repo)
    pkg["references_3d"][1]["preparation"] = {"sha256": pkg["references_3d"][1]["preparation"]["sha256"]}
    assert any("3D reference 'older-scan' carries a preparation entry that is not a complete binding" in w for w in RP.problems(repo, pkg))


def test_r11_legacy_control_a_3d_reference_without_a_preparation_report_is_still_a_valid_package(repo):
    pkg = F.good_package(repo)
    assert "preparation" not in pkg["references_3d"][0] and RP.problems(repo, pkg) == []
    r = resolved(repo, pkg)
    assert r["method_qualification"][0]["qualification"] == "DEMONSTRATED" and all(v == [] for v in r["stages"].values())


def test_r11_lord_z_plan_takes_its_surface_facts_from_the_selected_scans_own_report():
    left = RP.resolve(REPO, "lord-z", "forearm-left")
    assert left["problems"] == []
    pkg = left["package"]
    refs = {r["id"]: r for r in pkg["references_3d"]}
    assert refs["smk-kas224-arm-crop"]["preparation"]["path"].endswith("c2_reference_prep_r2.json") and refs["smk-kas11-arm-crop"]["preparation"]["path"].endswith("c2_reference_prep.json")
    recipe = next(r for r in pkg["recipes"] if r.get("method_class") == "reference_surface_conformation")
    import json as _json
    plan = _json.loads((REPO / recipe["qualification"]["path"]).read_text(encoding="utf-8"))
    surf = plan["input"]["reference_surface"]
    assert surf["id"] == "smk-kas224-arm-crop" and surf["preparation"] == refs["smk-kas224-arm-crop"]["preparation"]
    assert plan["reference_surface_facts"]["of"] == "smk-kas224-arm-crop" and plan["reference_surface_facts"]["preparation"] == surf["preparation"]
    assert [(c["id"], c["role"]) for c in plan["comparison_surfaces"]] == [("smk-kas11-arm-crop", "back-view comparison")]
    assert plan["comparison_surfaces"][0]["preparation"] == refs["smk-kas11-arm-crop"]["preparation"] and "bound_preparation" not in plan
    r2 = _json.loads((REPO / surf["preparation"]["path"]).read_text(encoding="utf-8"))
    assert plan["reference_surface_facts"]["lord_z_mean_radius_over_scan_mean_radius"] == r2["scan"]["lord_z_mean_radius_over_scan_mean_radius"]      # the figures are the selected scan's
    why = next(m for m in left["method_qualification"] if m["method_class"] == "reference_surface_conformation")["problems"]
    assert not any("preparation" in w or "reference_surface_facts" in w or "comparison surface" in w for w in why)
    assert any("proportion check wrist_to_hand is FAIL" in w for w in left["stages"]["target_approval"])                    # the approval request stays blocked


@pytest.mark.parametrize("case, expected", [
    ("correct_including_comparison", ("PLAN_READY", "DEMONSTRATED")),
    ("other_primary_with_selected_in_comparisons", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("other_primary_with_selected_at_root", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("unknown_layout_with_competing_primary", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("invented_widening_alias", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("invented_axis_alias", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("malformed_primary", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("malformed_report", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("copied_station", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("missing_station", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("unsourced_measurement", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("copied_comparison_measurement", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
    ("boolean_count", ("PLAN_INVALID", "DEMONSTRATION_INVALID")),
])
def test_primary_scan_measurements_in_read_only_operation(repo, case, expected):
    from factory.ops import registry

    field = "lord_z_mean_radius_over_scan_mean_radius"
    def records(doc, pkg):
        selected, comparison = pkg["references_3d"]
        crop = {"file": selected["path"], "sha256": selected["sha256"]}
        other_crop = {"file": comparison["path"], "sha256": comparison["sha256"]}
        scan = {"arm_crop": crop, field: {"0.5": 1.77, "0.8": 1.93}, "triangles_in_arm_crop": 1}
        report = {"schema": "lead-c2-reference-prep/2", "scan": scan, "comparisons": [other_crop]}
        facts = doc["reference_surface_facts"]
        facts.pop("radius_ratio")
        facts[field] = {"0.5": 1.77, "0.8": 1.93}
        if case.startswith("other_primary"):
            scan["arm_crop"] = other_crop
            report["comparisons"] = [crop]
            if case.endswith("at_root"):
                report["arm_crop"] = crop
        elif case == "malformed_primary":
            scan["arm_crop"] = [crop]
        elif case == "unknown_layout_with_competing_primary":
            report.update(schema="unknown/3", arm_crop=crop)
            report[field] = facts[field]
            scan["arm_crop"] = other_crop
        elif case == "invented_widening_alias":
            key = "single_widening_factor_used_for_comparison_views"
            scan[key] = facts[key] = 1.42
        elif case == "invented_axis_alias":
            key = "cross_section_axis_reading_deg"
            scan[key] = facts[key] = {"scan": 14, "lord_z": 15}
        elif case == "malformed_report":
            report = b"partial json: " + selected["sha256"].encode()
        elif case == "copied_station":
            facts[field]["0.5"] = 1.69
        elif case == "missing_station":
            del scan[field]["0.8"]
        elif case == "unsourced_measurement":
            facts["median_edge_mm"] = 9.9
        elif case == "copied_comparison_measurement":
            doc["comparison_surfaces"][0]["radius_ratio"] = {"0.5": 1.77}
        elif case == "boolean_count":
            facts["triangles_in_arm_crop"] = True
        selected["preparation"] = F.put(repo, "evidence/selected-prep.json", report)
        doc["input"]["reference_surface"]["preparation"] = dict(selected["preparation"])
        facts["preparation"] = dict(selected["preparation"])

    pkg = two_scans(repo, records)
    args = {"product": pkg["product_id"], "region": pkg["region"], "sha256": pkg["candidate"]["sha256"]}
    def status():
        F.write_package(repo, pkg)
        data = registry.call(repo, "reference-package", args, read_only=True)["data"]
        return next(r["qualification"] for r in data["method_qualification"] if r["recipe"] == PLANNED)

    plan = status()
    demonstrate(repo, pkg)
    assert (plan, status()) == expected
