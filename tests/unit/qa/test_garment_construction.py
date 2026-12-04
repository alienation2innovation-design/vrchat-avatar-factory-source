"""Garment-construction gate (factory-wide, Gary 2026-10-11): PAINTED_REGION < EXTRACTED_SHELL < GARMENT_DRAFT < COMPLETED_GARMENT.  A painted region, extracted shell, texture overlay or preserved legacy mesh is never a garment; completion is never inferred from
mesh separation, closed topology, material assignment, coverage, hash preservation or passing structural tests - it needs Gary's exact visual verdict bound to the garment-set digest.
The rejected lane is preserved as MUST-FAIL fixtures: pv-684c22584f17 / pv-1f1ac3e93d86 / pv-cc51980bebfd (texture overlay on the legacy atlas, two thin cuff shells at 2048x1024)."""
from __future__ import annotations

import copy
import json

import pytest

from factory.avatar import garment_construction as GC

SHA = "a" * 64
RSHA = "9" * 64


@pytest.fixture(autouse=True)
def eligible_live_recipe(monkeypatch):
    """The recipe file in the repository is a DRAFT until the garment stages are proven; these tests exercise the gate against a live recipe that is valid, non-draft and at the declared version.  The recipe must-fail tests pass their own resolution."""
    monkeypatch.setattr(GC, "live_recipe", lambda repo_root=None: {"version": GC.RECIPE_VERSION, "sha256": RSHA, "problems": []})


C04_BASE_MAP = "830fd40a8b29c84322369e64ad4910b9d4f21c5974e129fb8f33131e2bc32ac8"       # candidate04 base map (rank-1 contract)


def tex(size=(4096, 4096), s=SHA):
    return {"sha256": s, "size": list(size), "path": "x.png"}


def good(kind="cuff", obj="Garment_Cuff_Left"):
    return {"id": obj, "kind": kind, "object": obj, "derivation": "RETOPOLOGY_OF_MESHY_SOURCE",
            "method": {"recipe": GC.RECIPE, "recipe_version": GC.RECIPE_VERSION, "recipe_sha256": RSHA, "derivation": "GRID_PROJECTION_RETOPOLOGY"},
            "source": {"id": "meshy-arm-extract-2-2-1", "path": "builds/x/arm-source.blend", "sha256": SHA, "objects": ["MeshyCuff_Left"], "form_deviation_mm": {"p50": 0.6, "p99": 2.0, "max": 3.0}},
            "mesh": {"object": obj, "digest": "b" * 64},
            "topology": {"faces": 9000, "quad_fraction": 0.97, "ngon_fraction": 0.0, "non_manifold_edges": 0, "degenerate_faces": 0, "body_coincident_vertex_fraction": 0.0, "valence_irregular_fraction": 0.06, "boundary_loops": 0},
            "thickness": {"min_mm": 2.6, "mean_mm": 3.1, "no_wall_fraction": 0.0, "rim_bevel_segments_min": 3, "closed_walls": True},
            "uv": {"own_uv_set": True, "overlap_texels": 0, "island_count": 1, "texel_density_cv": 0.12, "padding_texels_min": 8, "texel_density_per_m2": 14_000_000.0, "uses_legacy_atlas": False},
            "materials": {"name": f"MAT_{obj}", "shared_with_other_objects": False, "baked_directional_lighting": False, "material_digest": "c" * 64,
                          "textures": {k: tex(s=f"{i:x}" * 64) for i, k in enumerate(GC.REQUIRED_TEXTURES, start=1)},
                          "appearance": {"appearance_source_sha256": [C04_BASE_MAP], "leaf_scan": {"performed": True, "method": "authority_hash_match", "hits": 0}}},
            "ownership": {"seams": [{"id": "seam-1", "owner": obj, "modeled": True, "object": obj, "mesh_digest": "b" * 64, "material_digest": "c" * 64}], "trim": [{"id": "rim", "owner": obj, "modeled": True, "object": obj, "mesh_digest": "b" * 64, "material_digest": "c" * 64}], "closures": [], "ornament_mounts": [], "declared_none": ["closures", "ornament_mounts"]},
            "attachment": {"weights_bound": True, "unweighted_vertices": 0, "penetration_mm_p99": 0.1, "penetration_mm_max": 0.6, "contact_fraction": 0.4, "floating_fraction": 0.0, "rest_form_passed_visual_before_rigging": True},
            "captures": {"path": "caps.json", "sha256": SHA, "kinds": list(GC.REQUIRED_CAPTURE_KINDS), "views": list(GC.REQUIRED_CAPTURE_VIEWS), "complete": True, "source_candidate_matched": True},
            "deformation": {"poses": {p: {"clipping_mm": 0.4, "ok": True} for p in GC.REQUIRED_POSES[kind]}}}


def record():
    comps = {cid: good(kind, f"G_{cid}") for cid, kind in GC.REQUIRED_COMPONENTS.items()}
    return {"schema": GC.SCHEMA, "product": "p", "lineage": "l", "candidate_sha256": SHA, "components": comps}


def approving(rec):
    d = GC.garment_set_digest(rec)
    return lambda gate, sha: {"resolution": "VERIFIED_APPROVAL", "why": "console", "bindings": {"garment_set_digest": d}} if (gate, sha) == (GC.GATE, SHA) else {"resolution": "PENDING", "why": "none"}


def test_a_fully_evidenced_garment_with_gary_s_exact_verdict_is_completed():
    r = record()
    assert GC.shell_problems(good()) == [] and GC.completion_problems(good()) == []
    assert GC.component_state(good()) == "GARMENT_DRAFT"                      # without the verdict a perfect construction is still a draft
    assert GC.component_state(good(), verdict_ok=True) == "COMPLETED_GARMENT"
    res = GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r))
    assert res["complete"] and set(res["states"].values()) == {"COMPLETED_GARMENT"}


def test_completion_is_never_inferred_without_gary_s_verdict():
    r = record()
    res = GC.record_problems(r, candidate_sha256=SHA, resolver=lambda g, s: {"resolution": "PENDING", "why": "no verdict row"})
    assert not res["complete"] and set(res["states"].values()) == {"GARMENT_DRAFT"} and any("Gary's exact visual verdict is PENDING" in p for p in res["problems"])
    assert not GC.record_problems(r, candidate_sha256=SHA)["complete"]                                  # no resolver: nothing is assumed
    assert not GC.record_problems(r, candidate_sha256=SHA, resolver=lambda g, s: (_ for _ in ()).throw(RuntimeError("chronicle failed")))["complete"]
    rej = GC.record_problems(r, candidate_sha256=SHA, resolver=lambda g, s: {"resolution": "REJECTED", "why": "latest verdict REJECT_VISUAL"})
    assert not rej["complete"] and any("REJECTED" in p for p in rej["problems"])


def test_a_verdict_for_other_garments_does_not_carry_over_to_changed_ones():
    r = record()
    ok = approving(r)
    r["components"]["trousers"]["mesh"]["digest"] = "d" * 64                  # the garment changed after Gary judged it
    res = GC.record_problems(r, candidate_sha256=SHA, resolver=ok)
    assert not res["complete"] and any("different garment set" in p for p in res["problems"])
    r2 = record()
    r2["components"]["trousers"]["materials"]["material_digest"] = "e" * 64
    assert any("different garment set" in p for p in GC.record_problems(r2, candidate_sha256=SHA, resolver=approving(record()))["problems"])


# ---------------------------------------------------------------- must-fail fixtures: the rejected lane
def overlay_fixture():
    """pv-1f1ac3e93d86 / pv-cc51980bebfd: vest, belt, trousers, stole and ornaments exist only as material regions of Beeruz_Body's legacy atlas."""
    return {"kind": "vest", "object": None, "derivation": "PAINTED_REGION"}


def legacy_cuff_fixture():
    """The two legacy cuffs (with or without the candidate04 replay): a thin shell on the shared 2048x1024 legacy atlas, fragmented UVs, rough topology."""
    c = good("cuff", "LeftForearmCuff")
    c["derivation"] = "EXTRACTED_BODY_SHELL"
    c["source"] = {}
    c["topology"].update(quad_fraction=0.0, valence_irregular_fraction=0.31, boundary_loops=2)
    c["thickness"].update(min_mm=0.0, mean_mm=0.0, rim_bevel_segments_min=0, closed_walls=False)
    c["uv"].update(uses_legacy_atlas=True, overlap_texels=635, texel_density_cv=0.9, padding_texels_min=1)
    c["materials"].update(name="AF_LimbGarment", shared_with_other_objects=True)
    c["materials"]["textures"] = {k: tex((2048, 1024), SHA) for k in GC.REQUIRED_TEXTURES}
    c["attachment"].update(penetration_mm_p99=1.4, penetration_mm_max=3.0, rest_form_passed_visual_before_rigging=False)
    c["captures"] = {"path": "c.json", "sha256": SHA, "kinds": ["textured"], "views": ["front"], "complete": False}
    c["deformation"] = {"poses": {}}
    c["ownership"] = {"seams": [{"id": "painted", "owner": "Beeruz_Body", "modeled": False}]}
    return c


def test_must_fail__a_painted_region_or_texture_overlay_is_never_a_garment():
    c = overlay_fixture()
    assert GC.component_state(c) == "PAINTED_REGION" and any("not a garment" in p for p in GC.shell_problems(c))
    assert GC.component_state({"kind": "vest", "object": "Beeruz_Body_painted", "derivation": "PAINTED_REGION"}) == "PAINTED_REGION"
    r = record()
    r["components"]["vest_shoulders"] = c
    res = GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r))
    assert not res["complete"] and res["states"]["vest_shoulders"] == "PAINTED_REGION"


def test_must_fail__the_legacy_cuffs_are_extracted_shells_and_every_named_defect_is_reported():
    c = legacy_cuff_fixture()
    assert GC.component_state(c, verdict_ok=True) == "EXTRACTED_SHELL"           # even Gary's verdict cannot promote a shell
    text = " | ".join(GC.shell_problems(c, legacy_texture_hashes={SHA}) + GC.completion_problems(c, legacy_texture_hashes={SHA}))
    for needle in ("never a construction", "no approved form authority", "too thin", "unfinished boundaries", "legacy body atlas", "shared with other objects", "legacy body/cuff atlas file", "rough topology", "overlapping UVs",
                   "inconsistent texel density", "fragmented boundaries", "2048x1024", "attachment is not evidenced", "matched SOURCE/CANDIDATE captures are incomplete", "deformation not verified", "painted seam or trim is not a construction"):
        assert needle in text, needle


@pytest.mark.parametrize("deriv", ["EXTRACTED_BODY_SHELL", "PROCEDURAL_PRIMITIVE", "BODY_SURFACE_COPY", "LEGACY_MESH_PRESERVED"])
def test_must_fail__preserved_legacy_meshes_shells_primitives_and_copies_are_shells(deriv):
    c = good()
    c["derivation"] = deriv
    assert GC.component_state(c, verdict_ok=True) == "EXTRACTED_SHELL"


def test_must_fail__mesh_separation_closed_topology_material_assignment_and_passing_structure_do_not_complete_a_garment():
    """Separate object + closed manifold + own material + zero overlaps + all structural thresholds, but none of the evidence: it is a draft at best."""
    c = good()
    for k in ("ownership", "captures", "deformation"):
        c[k] = {}
    c["attachment"]["rest_form_passed_visual_before_rigging"] = False
    assert GC.component_state(c, verdict_ok=True) == "GARMENT_DRAFT" and GC.shell_problems(c) == [] and GC.completion_problems(c)


def test_must_fail__low_resolution_cuff_art_alone_blocks_completion():
    c = good()
    c["uv"]["texel_density_per_m2"] = 3_000_000.0
    c["materials"]["textures"]["basecolor"] = tex((2048, 1024))
    probs = GC.completion_problems(c)
    assert GC.component_state(c, verdict_ok=True) == "GARMENT_DRAFT" and any("low-resolution art" in p for p in probs) and any("2048x1024" in p for p in probs)


@pytest.mark.parametrize("edit,why,where", [
    (lambda c: c["topology"].__setitem__("quad_fraction", 0.5), "rough topology: quad", "completion"),
    (lambda c: c["topology"].__setitem__("ngon_fraction", 0.2), "n-gon", "completion"),
    (lambda c: c["topology"].__setitem__("valence_irregular_fraction", 0.5), "edge flow", "completion"),
    (lambda c: c["topology"].__setitem__("non_manifold_edges", 4), "non-manifold", "completion"),
    (lambda c: c["topology"].__setitem__("body_coincident_vertex_fraction", 0.9), "extracted body shell", "shell"),
    (lambda c: c.__setitem__("source", {}), "no approved form authority", "shell"),
    (lambda c: c["source"].__setitem__("objects", []), "no approved form authority", "shell"),
    (lambda c: c["source"]["form_deviation_mm"].__setitem__("p99", 40.0), "does not follow its approved source", "shell"),
    (lambda c: c["thickness"].__setitem__("min_mm", 0.3), "too thin", "shell"),
    (lambda c: c["thickness"].__setitem__("rim_bevel_segments_min", 0), "unfinished boundaries", "shell"),
    (lambda c: c["thickness"].__setitem__("closed_walls", False), "unfinished boundaries", "shell"),
    (lambda c: c["thickness"].__setitem__("no_wall_fraction", 0.4), "meet no opposing wall", "shell"),
    (lambda c: c["thickness"].pop("no_wall_fraction"), "no_wall_fraction", "shell"),
    (lambda c: c["uv"].__setitem__("overlap_texels", 1), "overlapping UVs", "completion"),
    (lambda c: c["uv"].__setitem__("texel_density_cv", 0.8), "inconsistent texel density", "completion"),
    (lambda c: c["uv"].__setitem__("padding_texels_min", 1), "fragmented boundaries", "completion"),
    (lambda c: c["uv"].__setitem__("uses_legacy_atlas", True), "legacy body atlas", "shell"),
    (lambda c: c["materials"].__setitem__("shared_with_other_objects", True), "shared", "shell"),
    (lambda c: c["materials"].__setitem__("baked_directional_lighting", True), "directional lighting", "completion"),
    (lambda c: c["materials"].pop("material_digest"), "material set is not bound", "completion"),
    (lambda c: c["materials"]["textures"].pop("normal"), "texture normal is missing", "completion"),
    (lambda c: c["materials"]["textures"].pop("smoothness"), "texture smoothness is missing", "completion"),
    (lambda c: c.__setitem__("method", {"recipe": "other"}), "not bound to the garment-production recipe", "completion"),
    (lambda c: c["mesh"].__setitem__("digest", "x"), "mesh is not bound", "completion"),
    (lambda c: c["ownership"].pop("trim"), "ownership of trim is not declared", "completion"),
    (lambda c: c["ownership"].__setitem__("declared_none", []), "none listed and none declared", "completion"),
    (lambda c: c["ownership"]["seams"][0].__setitem__("modeled", False), "painted seam or trim", "completion"),
    (lambda c: c["attachment"].__setitem__("weights_bound", False), "not skinned", "completion"),
    (lambda c: c["attachment"].__setitem__("rest_form_passed_visual_before_rigging", False), "BEFORE rigging", "completion"),
    (lambda c: c["attachment"].__setitem__("penetration_mm_max", 5.0), "penetrates", "completion"),
    (lambda c: c["attachment"].__setitem__("floating_fraction", 0.9), "floating", "completion"),
    (lambda c: c["captures"].__setitem__("kinds", ["textured"]), "captures are incomplete", "completion"),
    (lambda c: c["captures"].__setitem__("views", ["front"]), "captures are incomplete", "completion"),
    (lambda c: c["captures"].__setitem__("source_candidate_matched", False), "captures are incomplete", "completion"),
    (lambda c: c["deformation"]["poses"].pop("wrist_flexion"), "deformation not verified", "completion"),
    (lambda c: c["deformation"]["poses"]["forearm_twist"].__setitem__("clipping_mm", 6.0), "clips or failed", "completion"),
])
def test_must_fail__each_requirement_is_enforced_and_lands_in_the_right_state(edit, why, where):
    c = copy.deepcopy(good())
    edit(c)
    probs = GC.shell_problems(c) + GC.completion_problems(c)
    assert any(why in p for p in probs), probs
    assert GC.component_state(c, verdict_ok=True) == ("EXTRACTED_SHELL" if where == "shell" else "GARMENT_DRAFT")


def test_an_unmeasured_record_never_completes():
    for key in ("topology", "thickness", "uv", "materials", "attachment", "captures", "deformation", "mesh", "method", "ownership"):
        c = good()
        c[key] = {}
        assert GC.component_state(c, verdict_ok=True) != "COMPLETED_GARMENT", key


def test_the_records_own_state_label_cannot_override_the_measurement():
    r = record()
    r["components"]["trousers"]["state"] = "COMPLETED_GARMENT"
    r["components"]["trousers"]["uv"]["overlap_texels"] = 9
    res = GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r))
    assert not res["complete"] and res["states"]["trousers"] == "GARMENT_DRAFT" and any("disagrees with the measured state" in p for p in res["problems"])


def test_a_record_needs_every_required_component_the_bindings_and_the_right_candidate_and_kind():
    r = record()
    del r["components"]["stole_panels"]
    res = GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r))
    assert not res["complete"] and res["states"]["stole_panels"] == "PAINTED_REGION"
    assert any("different candidate bytes" in p for p in GC.record_problems(record(), candidate_sha256="b" * 64)["problems"])
    r = record()
    r["components"]["cuff_left"]["kind"] = "vest"
    assert any("is not 'cuff'" in p for p in GC.record_problems(r, candidate_sha256=SHA)["problems"])
    for k in ("product", "lineage"):
        r = record()
        del r[k]
        assert any(f"binds no {k}" in p for p in GC.record_problems(r, candidate_sha256=SHA)["problems"])
    assert not GC.record_problems({"schema": "other"})["complete"]


def pin_doc():
    return {"objects": {"Body": {"mesh": {"v": 1}}, "Rig": {"bones": 1}, "EyeL": {"m": 1}, "OldCuff": {"m": 9}}, "hands_wrists": {"h": 1}, "materials": {"Skin": ["a"], "Cloth": ["b"], "Eyes": ["c"]}}


def test_protected_objects_hands_and_unchanged_materials_must_equal_the_pin_with_names_from_the_policy():
    pin = pin_doc()
    ok = {"objects": {"Body": {"mesh": {"v": 1}}, "Rig": {"bones": 1}, "EyeL": {"m": 1}}, "hands_wrists": {"h": 1}, "materials": {"Skin": ["a"], "Cloth": ["NEW"], "Eyes": ["c"]}}
    kw = dict(garment_objects=("OldCuff",), changed_materials=("Cloth",))
    assert GC.protected_problems(ok, pin, **kw) == []
    for edit, why in ((lambda d: d["objects"]["Body"].__setitem__("mesh", {"v": 2}), "protected object Body differs"), (lambda d: d.__setitem__("hands_wrists", {"h": 2}), "hand/wrist"), (lambda d: d["objects"].pop("Rig"), "Rig is missing"),
                      (lambda d: d["materials"].__setitem__("Skin", ["z"]), "material Skin"), (lambda d: d["objects"].__setitem__("EyeL", {"m": 2}), "EyeL")):
        bad = copy.deepcopy(ok)
        edit(bad)
        assert any(why in p for p in GC.protected_problems(bad, pin, **kw)), why
    assert GC.protected_problems({"objects": {}}, pin, **kw)            # an empty record protects nothing
    r = record()
    r["protected"] = ok
    assert GC.record_problems(r, candidate_sha256=SHA, pin=pin, resolver=approving(r), garment_objects=("OldCuff",), changed_materials=("Cloth",))["complete"]
    r["protected"] = {}
    assert not GC.record_problems(r, candidate_sha256=SHA, pin=pin, resolver=approving(r), garment_objects=("OldCuff",), changed_materials=("Cloth",))["complete"]


def test_sale_readiness_additionally_needs_the_exact_unity_import_inspected():
    r = record()
    assert GC.sale_problems(r)
    r["unity"] = {"imported_fbx_sha256": SHA, "prefab": "p.prefab", "original_renderers_inspected": True, "poses_inspected": ["wrist_flexion"], "inspection_capture": "u.png"}
    assert GC.sale_problems(r) == []
    r["unity"]["original_renderers_inspected"] = False
    assert GC.sale_problems(r)


# ---------------------------------------------------------------- enforcement: only COMPLETED_GARMENT satisfies garment coverage
def world(tmp_path, *, complete=True):
    repo = tmp_path / "repo"
    (repo / "avatar-projects/p").mkdir(parents=True)
    (repo / "avatar-projects/p/PROJECT.json").write_text(json.dumps({"garment_policy": {"required": True, "record_dir": "builds/_garments/p", "required_components": GC.REQUIRED_COMPONENTS}}), "utf-8")
    r = record()
    r["inventory"] = []                       # nothing visible outside the record's own components (the verifier writes the measured inventory)
    (repo / "builds/_garments/p").mkdir(parents=True)
    (repo / f"builds/_garments/p/{SHA}.json").write_text(json.dumps(r), "utf-8")
    return repo, r, (approving(r) if complete else (lambda g, s: {"resolution": "PENDING", "why": "none"}))


def test_a_product_without_a_garment_policy_is_not_gated(tmp_path):
    (tmp_path / "avatar-projects/q").mkdir(parents=True)
    (tmp_path / "avatar-projects/q/PROJECT.json").write_text("{}", "utf-8")
    assert GC.coverage_problems(tmp_path, "q", SHA) == []
    GC.require_for_stage(tmp_path, "q", "unity_import", SHA)


def test_must_fail__export_unity_certification_and_release_refuse_without_completed_garments(tmp_path):
    repo, r, resolver = world(tmp_path, complete=False)
    for stage in ("u0_export", "unity_pose_replay", "certification_run", "promote_base", "release_build", "human_test_prepare", "publish_avatar"):
        with pytest.raises(GC.GarmentCoverageRefused):
            GC.require_for_job(repo, "p", stage, {SHA}, resolver=resolver)
    GC.require_for_job(repo, "p", "render_board", {SHA}, resolver=resolver)                      # an ordinary stage is untouched
    with pytest.raises(GC.GarmentCoverageRefused, match="COMPLETED_GARMENT"):
        GC.require_for_job(repo, "p", "u0_export", {"f" * 64}, resolver=resolver)                 # a candidate with no record at all
    with pytest.raises(GC.GarmentCoverageRefused):
        GC.require_for_job(repo, "p", "u0_export", set(), resolver=resolver)


def test_a_complete_record_with_gary_s_verdict_lets_the_gated_stage_through(tmp_path):
    repo, r, resolver = world(tmp_path, complete=True)
    assert GC.coverage_problems(repo, "p", SHA, resolver=resolver) == []
    GC.require_for_job(repo, "p", "u0_export", {SHA, "9" * 64}, resolver=resolver)


def test_the_launcher_and_the_console_gate_are_wired():
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    assert "_GCN.require_for_job(" in (root / "tools/lb_qa.py").read_text("utf-8")
    from factory.qa import face_records as FR
    assert FR.GATE_GARMENT == GC.GATE and GC.GATE in FR.VERDICT_GATES

# ---- recipe identity (Codex 2026-10-12): completion resolves the LIVE recipe, validates it, requires the exact declared version and binds its current SHA-256


def _recipe(**kw):
    return {"version": GC.RECIPE_VERSION, "sha256": RSHA, "problems": [], **kw}


@pytest.mark.parametrize("recipe,why", [
    ({"version": None, "sha256": None, "problems": ["the garment-production recipe cannot be resolved: missing"]}, "cannot be resolved"),
    (_recipe(sha256="8" * 64), "current SHA-256"),
    (_recipe(version="0.1.0"), "not the 1.0.0 this gate declares"),
    (_recipe(problems=["the garment-production recipe 1.0.0 is still a DRAFT and is not eligible to certify a completed garment"]), "DRAFT"),
    (_recipe(problems=["recipe is invalid: step x"]), "invalid"),
])
def test_must_fail__a_missing_changed_draft_or_wrong_version_recipe_refuses_completion(recipe, why):
    c = good()
    assert any(why in p for p in GC.completion_problems(c, recipe=recipe))
    assert GC.component_state(c, verdict_ok=True, recipe=recipe) == "GARMENT_DRAFT"


def test_must_fail__a_record_naming_another_recipe_version_or_no_recipe_hash_refuses():
    c = good()
    c["method"]["recipe_version"] = "0.1.0"
    assert any("requires exactly" in p for p in GC.completion_problems(c))
    c = good()
    del c["method"]["recipe_sha256"]
    assert any("current SHA-256" in p for p in GC.completion_problems(c))


def test_the_repository_recipe_is_resolved_from_disk_and_a_draft_is_refused(monkeypatch):
    monkeypatch.undo()
    live = GC.live_recipe()
    assert live["sha256"] and live["version"]
    method = {"recipe": GC.RECIPE, "recipe_version": GC.RECIPE_VERSION, "recipe_sha256": live["sha256"], "derivation": "x"}
    if live["version"] != GC.RECIPE_VERSION or live["problems"]:
        assert GC.recipe_problems(method, live)
    else:
        assert GC.recipe_problems(method, live) == []


def test_a_recipe_that_is_missing_from_the_repository_refuses(tmp_path, monkeypatch):
    monkeypatch.undo()
    live = GC.live_recipe(tmp_path)
    assert live["sha256"] is None and any("cannot be resolved" in p for p in live["problems"])


# ---- owned-feature identity: every modeled feature is bound by object name, mesh digest and material digest, and the garment-set digest covers them


def medallion(obj="Garment_Belt"):
    return {"id": "medallion-housing", "owner": obj, "modeled": True, "object": "Ornament_Medallion", "mesh_digest": "d" * 64, "material_digest": "e" * 64}


def belt_with_medallion():
    c = good("belt", "Garment_Belt")
    c["ownership"]["ornament_mounts"] = [medallion()]
    c["ownership"]["declared_none"] = ["closures"]
    return c


def test_a_belt_assembly_with_a_bound_medallion_housing_is_a_draft_that_can_complete():
    c = belt_with_medallion()
    assert GC.completion_problems(c) == []
    r = record()
    r["components"]["belt_medallion"] = c
    assert GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r))["complete"]


@pytest.mark.parametrize("edit,why", [
    (lambda e: e.pop("object"), "not bound to an object"),
    (lambda e: e.pop("mesh_digest"), "not bound to an object"),
    (lambda e: e.__setitem__("material_digest", "short"), "not bound to an object"),
    (lambda e: e.__setitem__("modeled", False), "not a modeled, owned feature"),
])
def test_must_fail__an_unbound_medallion_is_refused(edit, why):
    c = belt_with_medallion()
    edit(c["ownership"]["ornament_mounts"][0])
    assert any(why in p for p in GC.completion_problems(c))


def test_must_fail__a_changed_medallion_changes_the_garment_set_digest_and_voids_garys_verdict():
    r = record()
    r["components"]["belt_medallion"] = belt_with_medallion()
    resolver = approving(r)
    assert GC.record_problems(r, candidate_sha256=SHA, resolver=resolver)["complete"]
    before = GC.garment_set_digest(r)
    r["components"]["belt_medallion"]["ownership"]["ornament_mounts"][0]["mesh_digest"] = "f" * 64
    assert GC.garment_set_digest(r) != before
    res = GC.record_problems(r, candidate_sha256=SHA, resolver=resolver)
    assert not res["complete"] and any("different garment set" in p for p in res["problems"])
    mid = GC.garment_set_digest(r)
    r["components"]["belt_medallion"]["ownership"]["ornament_mounts"][0]["material_digest"] = "f" * 64
    assert GC.garment_set_digest(r) != mid


def test_must_fail__a_duplicate_or_shared_owned_object_is_refused():
    c = belt_with_medallion()
    c["ownership"]["trim"].append({**medallion(), "id": "trim-2"})
    assert any("more than one feature" in p for p in GC.completion_problems(c))
    c = belt_with_medallion()
    c["ownership"]["trim"].append({**medallion(), "id": "medallion-housing"})
    assert any("listed twice" in p for p in GC.completion_problems(c))
    r = record()
    r["components"]["belt_medallion"] = belt_with_medallion()
    r["components"]["trousers"]["ownership"]["ornament_mounts"] = [medallion("G_trousers")]
    res = GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r))
    assert not res["complete"] and any("claimed by both" in p for p in res["problems"])


def test_must_fail__an_owned_feature_that_is_missing_or_changed_in_the_candidate_is_refused():
    r = record()
    r["components"]["belt_medallion"] = belt_with_medallion()
    live = {c["object"]: {"mesh_digest": c["mesh"]["digest"], "material_digest": c["materials"]["material_digest"]} for c in r["components"].values()}
    live["Ornament_Medallion"] = {"mesh_digest": "d" * 64, "material_digest": "e" * 64}
    assert GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r), live_objects=live)["complete"]
    missing = {k: v for k, v in live.items() if k != "Ornament_Medallion"}
    assert any("is not in the candidate" in p for p in GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r), live_objects=missing)["problems"])
    changed = {**live, "Ornament_Medallion": {"mesh_digest": "0" * 64, "material_digest": "e" * 64}}
    assert any("changed since measurement" in p for p in GC.record_problems(r, candidate_sha256=SHA, resolver=approving(r), live_objects=changed)["problems"])


def test_an_intrinsic_rim_feature_must_carry_the_garment_s_own_digests():
    c = good()
    c["ownership"]["trim"][0]["mesh_digest"] = "7" * 64
    assert any("garment's own geometry" in p for p in GC.completion_problems(c))


# ---- the rejected stole-all-q preview chain (pv-b9cfeb08b6a5, candidate 79a817bc...): inherited cuffs + leaf atlas ----
REJECTED_CANDIDATE = "79a817bccf30cee03eeb445e151b0c0089c9eac404eb5a45e3a988fd675b25ba"
REJECTED_INVENTORY = [
    {"object": "Beeruz_Body", "faces": 33623, "hidden_viewport": False, "hidden_render": False, "materials": ["LB_Beeruz_Body"], "images": []},
    {"object": "Garment_Stole_Front", "faces": 9762, "hidden_viewport": False, "hidden_render": False, "materials": ["MAT_Garment_Stole_Front"], "images": []},
    {"object": "LeftForearmCuff", "faces": 2024, "hidden_viewport": False, "hidden_render": False, "materials": ["AF_LimbGarment"],
     "images": [{"path": "C:/Projects/vrchat-avatar-factory/builds/_work/lord-z-replay-r1/assembly-20260928T213809Z/c1_cuff_right/AF_LimbGarment_base.png", "sha256": "ab" * 32}]},
    {"object": "RightForearmCuff", "faces": 2024, "hidden_viewport": False, "hidden_render": False, "materials": ["AF_LimbGarment"], "images": []},
]


def test_inherited_visible_cuffs_make_the_review_partial_and_refuse_visual_approval():
    """MUST FAIL for candidate 79a817bc (preview pv-b9cfeb08b6a5): two visible forearm cuffs owned by no component, one reading the legacy cuff atlas."""
    comps = {"stole_front": {"object": "Garment_Stole_Front", "ownership": {}}}
    probs = GC.inventory_problems(REJECTED_INVENTORY, comps, garment_objects=("LeftForearmCuff", "RightForearmCuff"))
    assert any("LeftForearmCuff" in p and "no current garment authority" in p for p in probs)
    assert any("RightForearmCuff" in p for p in probs)
    assert any("legacy appearance" in p and "AF_LimbGarment_base.png" in p for p in probs)
    assert not any("Garment_Stole_Front" in p or "Beeruz_Body" in p for p in probs)
    assert REJECTED_CANDIDATE.startswith("79a817bc")


def test_a_hidden_or_owned_object_is_not_inherited():
    inv = [dict(o) for o in REJECTED_INVENTORY]
    for o in inv:
        if o["object"].endswith("ForearmCuff"):
            o["hidden_viewport"] = o["hidden_render"] = True
    assert GC.inventory_problems(inv, {"stole_front": {"object": "Garment_Stole_Front"}}) == []
    inv2 = [dict(o) for o in REJECTED_INVENTORY]
    owned = {"stole_front": {"object": "Garment_Stole_Front"}, "cuffs": {"object": "Garment_Cuff_Left", "ownership": {"trim": [{"object": "LeftForearmCuff"}, {"object": "RightForearmCuff"}]}}}
    assert GC.inventory_problems(inv2, owned) == []


# ---- minimum production protections (Codex ruling on the 2026-10-12 audit): T1, T3, T8, T8b, T11 ----
LEGACY_HASHES = frozenset({"046d59dd" + "0" * 56, "33f3ce14" + "0" * 56, "4126509a" + "0" * 56, "48a46a14" + "0" * 56})
CUFF_ATLAS = [{"path": "C:/x/c1_cuff_right/AF_LimbGarment_base.png", "sha256": "046d59dd" + "0" * 56}, {"path": "C:/x/AF_LimbGarment_mr.png", "sha256": "33f3ce14" + "0" * 56}, {"path": "C:/x/AF_LimbGarment_normal.png", "sha256": "4126509a" + "0" * 56}]


def inv_79a817bc(body_images=()):
    return [{"object": "Beeruz_Body", "faces": 33623, "hidden_viewport": False, "hidden_render": False, "materials": ["LB_Beeruz_Body"], "images": list(body_images)},
            {"object": "Garment_Stole_Front", "faces": 9762, "hidden_viewport": False, "hidden_render": False, "materials": ["MAT_Garment_Stole_Front"], "images": []},
            {"object": "LeftForearmCuff", "faces": 2024, "hidden_viewport": False, "hidden_render": False, "materials": ["AF_LimbGarment"], "images": CUFF_ATLAS},
            {"object": "RightForearmCuff", "faces": 2024, "hidden_viewport": False, "hidden_render": False, "materials": ["AF_LimbGarment"], "images": CUFF_ATLAS}]


def test_T1_the_stage_gate_refuses_the_inherited_cuff_inventory_even_for_a_complete_record(tmp_path):
    repo, r, resolver = world(tmp_path, complete=True)
    assert GC.coverage_problems(repo, "p", SHA, resolver=resolver) == []
    r["inventory"] = inv_79a817bc()
    (repo / f"builds/_garments/p/{SHA}.json").write_text(json.dumps(r), "utf-8")
    pj = json.loads((repo / "avatar-projects/p/PROJECT.json").read_text())
    pj["garment_policy"]["legacy_garment_objects"] = ["LeftForearmCuff", "RightForearmCuff"]
    pj["garment_policy"]["legacy_texture_hashes"] = sorted(LEGACY_HASHES)
    (repo / "avatar-projects/p/PROJECT.json").write_text(json.dumps(pj), "utf-8")
    probs = GC.coverage_problems(repo, "p", SHA, resolver=resolver)
    assert any("LeftForearmCuff" in p for p in probs) and any("legacy appearance" in p for p in probs), probs


def test_T1_a_record_without_an_inventory_cannot_pass_the_stage_gate(tmp_path):
    repo, r, resolver = world(tmp_path, complete=True)
    r.pop("inventory")
    (repo / f"builds/_garments/p/{SHA}.json").write_text(json.dumps(r), "utf-8")
    assert any("no inventory" in p for p in GC.coverage_problems(repo, "p", SHA, resolver=resolver))


def test_T1_the_preview_publisher_refuses_the_same_inventory():
    probs = GC.preview_refusals(inv_79a817bc(), {"stole_front": {"object": "Garment_Stole_Front"}}, tour_only=["cuff-", "whole-back", "whole-oblique"], garment_objects=("LeftForearmCuff", "RightForearmCuff"), legacy_texture_hashes=LEGACY_HASHES)
    assert any("RightForearmCuff" in p for p in probs) and any("046d59dd" in p or "AF_LimbGarment_base" in p for p in probs)


def test_T3_rejected_clothing_painted_into_the_body_slots_refuses_the_preview():
    body = [{"path": "C:/x/body_base.png", "sha256": "48a46a14" + "0" * 56}]
    inv = [o for o in inv_79a817bc(body) if "Cuff" not in o["object"]]
    probs = GC.preview_refusals(inv, {"stole_front": {"object": "Garment_Stole_Front"}}, tour_only=[], legacy_texture_hashes=LEGACY_HASHES)
    assert any("Beeruz_Body" in p and "legacy material slot" in p and "48a46a14" in p for p in probs), probs
    neutral = [dict(o, images=[]) if o["object"] == "Beeruz_Body" else o for o in inv]
    assert GC.preview_refusals(neutral, {"stole_front": {"object": "Garment_Stole_Front"}}, tour_only=[], legacy_texture_hashes=LEGACY_HASHES) == []


def test_T8_the_banner_is_derived_and_never_asserts_absence_or_digest_protection():
    import re
    from pathlib import Path
    view = (Path(__file__).resolve().parents[3] / "blender_scripts/qa/lordz_diagnostic_view.py").read_text("utf-8")
    for phrase in ("are absent from the candidate", "digest-protected", "are the approved ones"):
        assert phrase not in view, f"the viewer still hard-codes the claim {phrase!r}"
    lines = GC.banner_lines(inv_79a817bc(), body_region={"vertices": 1234, "max_move_mm": 71.2}, garment_objects=("LeftForearmCuff",), legacy_texture_hashes=LEGACY_HASHES)
    text = " ".join(lines)
    assert "1234 vertices" in text and "PARTIAL" in text and "VISUAL APPROVAL REFUSED" in text
    assert not re.search(r"\babsent\b|digest-protected|approved", text.replace("VISUAL APPROVAL REFUSED", ""))
    clean = GC.banner_lines([o for o in inv_79a817bc() if "Cuff" not in o["object"]], garment_objects=("LeftForearmCuff",), legacy_texture_hashes=LEGACY_HASHES)
    assert "no declared body attachment region" in " ".join(clean)


def test_T8b_a_tour_that_drops_the_cuffs_or_the_whole_views_is_refused():
    inv = inv_79a817bc()
    drops = GC.preview_refusals(inv, {}, tour_only=["trousers", "whole-front", "whole-elbow-bent"], garment_objects=("LeftForearmCuff",), legacy_texture_hashes=LEGACY_HASHES, required_components=("cuff_left", "cuff_right"))
    assert any("omits the cuff close-ups" in p for p in drops) and any("whole-back" in p for p in drops) and any("whole-oblique" in p for p in drops)
    only_required = GC.tour_coverage_problems(["trousers"], families=GC.families_in_play([], required_components=("cuff_left",)))
    assert any("cuff" in p for p in only_required)                                   # required, though not even in the candidate yet
    assert GC.tour_coverage_problems(["cuff-", "whole-back", "whole-oblique"], families=["cuff"]) == []
    assert GC.tour_coverage_problems([], families=["cuff"]) == []                    # the full tour covers everything


def test_T11_an_open_cuff_rejection_blocks_every_other_garment_stage_until_gary_overrides():
    from factory.avatar import garment_schedule as GS
    proj = {"regional_authority": {"garment_rebuild": {"open_rejections": [{"id": "c", "components": ["cuff_left", "cuff_right"], "blocks": ["vest", "belt", "trousers", "stole", "armband", "collar", "borders"], "reason": "r", "override": None}]}}}
    for stage, keys in (("stole-all", ()), ("belt-all", ()), ("trousers-all", ()), ("vest-form", ()), ("torso-form", ("vest", "belt")), ("torso-textured", ("stole_front",)), ("pipeline-tubes", ()), ("collar-form", ())):
        assert GS.blocked_problems(proj, stage, keys), (stage, keys)
    assert GS.blocked_problems(proj, "cuff-all") == []                                # the way out is never blocked by its own rejection
    empty = json.loads(json.dumps(proj))
    empty["regional_authority"]["garment_rebuild"]["open_rejections"][0]["override"] = {"by": "", "utc": "", "note": ""}
    assert GS.blocked_problems(empty, "stole-all"), "an empty override is not a recorded override"
    gary = json.loads(json.dumps(proj))
    gary["regional_authority"]["garment_rebuild"]["open_rejections"][0]["override"] = {"by": "Gary", "utc": "2026-10-13T00:00:00Z", "note": "resume the stole"}
    assert GS.blocked_problems(gary, "stole-all") == []


def test_T11_the_real_project_carries_the_open_cuff_rejection():
    from pathlib import Path
    from factory.avatar import garment_schedule as GS
    pj = json.loads((Path(__file__).resolve().parents[3] / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    assert GS.blocked_problems(pj, "stole-all") and GS.blocked_problems(pj, "belt-all") and not GS.blocked_problems(pj, "cuff-all")


def test_T11_the_build_driver_calls_the_schedule_before_any_work():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[3] / "tools/lordz_garment_build.py").read_text("utf-8")
    main = src[src.index("def main(argv=None)"):]
    assert main.index("refuse_if_blocked") < main.index("out.mkdir(parents=True, exist_ok=True)")


def test_every_materials_stage_neutralizes_the_body_and_removes_the_rejected_cuffs():
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    src = (root / "tools/lordz_garment_build.py").read_text("utf-8")
    direct = [l for l in src.splitlines() if "lordz_garment_materials.py" in l and "blender(" in l and "def run_materials" not in l and "subprocess" not in l]
    assert len(direct) == 1, direct                                           # only run_materials itself runs the materials stage
    mat = (root / "blender_scripts/authoring/lordz_garment_materials.py").read_text("utf-8")
    assert "neutralize_body" in mat and "remove_objects" in mat



# ---- leaf/cannabis refusal at the material, preview and final-candidate levels (Gary: forbidden everywhere) ----------------------
LEGACY_SRC = "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c"           # arm-source.blend: hash-approved for GEOMETRY only


def test_a_final_candidate_without_an_appearance_record_is_refused():
    c = good()
    c["materials"].pop("appearance")
    assert any("no appearance record" in p for p in GC.completion_problems(c))


def test_a_leaf_bearing_legacy_material_does_not_survive_because_its_source_is_approved_for_geometry():
    c = good()
    c["materials"]["appearance"]["appearance_source_sha256"] = [LEGACY_SRC]
    assert any("legacy leaf source" in p and "geometry only" in p for p in GC.completion_problems(c))


def test_a_green_area_percentage_is_not_semantic_appearance_authority():
    c = good()
    c["materials"]["appearance"] = {"appearance_source_sha256": [C04_BASE_MAP], "leaf_scan": {"performed": True, "method": "colour_fraction", "hits": 0}}
    assert any("colour or green-area statistics" in p for p in GC.completion_problems(c))
    c["materials"]["appearance"]["leaf_scan"]["method"] = "green_area"
    assert any("not accepted" in p for p in GC.completion_problems(c))


def test_an_unrun_leaf_scan_and_a_scan_with_hits_are_refused():
    c = good()
    c["materials"]["appearance"]["leaf_scan"] = {"performed": False}
    assert any("no leaf/cannabis scan" in p for p in GC.completion_problems(c))
    c["materials"]["appearance"]["leaf_scan"] = {"performed": True, "method": "semantic_review", "hits": 2}
    assert any("imagery found" in p for p in GC.completion_problems(c))
    c["materials"]["appearance"] = {"appearance_source_sha256": [C04_BASE_MAP], "leaf_scan": {"performed": True, "method": "semantic_review", "hits": 0}, "preserves_legacy_motif": True}
    assert any("forbidden" in p for p in GC.completion_problems(c))


def test_an_appearance_that_is_not_the_astral_diamond_authority_is_refused():
    c = good()
    c["materials"]["appearance"]["appearance_source_sha256"] = ["f" * 64]
    assert any("not the Astral Diamond" in p for p in GC.completion_problems(c))


def test_a_visible_owned_garment_reading_a_legacy_leaf_texture_blocks_the_preview():
    c = good()
    inv = [{"object": c["object"], "faces": 100, "hidden_viewport": False, "hidden_render": False, "materials": ["m"],
            "images": [{"path": "cuff_leaf_atlas.png", "sha256": "e" * 64}]}]
    probs = GC.inventory_problems(inv, {"cuff_left": c})
    assert any("legacy leaf appearance" in p for p in probs)
    inv[0]["images"] = [{"path": "ok.png", "sha256": LEGACY_SRC}]
    assert any("legacy leaf appearance" in p for p in GC.inventory_problems(inv, {"cuff_left": c}))
    inv[0]["images"] = [{"path": "diamond_base.png", "sha256": C04_BASE_MAP}]
    assert GC.inventory_problems(inv, {"cuff_left": c}) == []


# ---- DIAGNOSTIC_FEASIBILITY preview: the legacy leaf cuff may appear only as a labelled negative control ----------------------------
def _inv(name, images=(), hidden=False):
    return {"object": name, "faces": 10, "hidden_viewport": hidden, "hidden_render": hidden, "materials": ["m"], "images": list(images)}


def _feas_ok():
    return [_inv("Beeruz_Body"), _inv("Cuff_Meshy_Fit_Left"), _inv("NEGCTRL_LegacyLeaf_MeshyCuff_Left", [{"path": "", "sha256": LEGACY_SRC}]),
            _inv("TARGET_AstralDiamond_cand04_Cuff_Left", [{"path": "diamond_base.png", "sha256": C04_BASE_MAP}])]


def test_a_feasibility_preview_with_a_labelled_negative_control_and_a_clay_fit_may_open():
    assert GC.feasibility_preview_refusals(_feas_ok()) == []


def test_a_feasibility_preview_refuses_a_wrap_a_legacy_material_on_the_fit_and_an_unlabelled_extra():
    inv = _feas_ok() + [_inv("Garment_Wrap_Left")]
    assert any("wrap/spacer/connector" in p for p in GC.feasibility_preview_refusals(inv))
    inv = _feas_ok()
    inv[1]["images"] = [{"path": "leaf.png", "sha256": LEGACY_SRC}]
    assert any("legacy material must be disabled" in p for p in GC.feasibility_preview_refusals(inv))
    inv = _feas_ok() + [_inv("LegacyLeafCuff_Left")]                      # a legacy cuff that is not prefixed as the negative control
    assert any("neither an approved body object" in p for p in GC.feasibility_preview_refusals(inv))
    inv = _feas_ok()
    inv[0]["images"] = [{"path": "x.png", "sha256": LEGACY_SRC}]
    assert any("legacy texture in a material slot" in p for p in GC.feasibility_preview_refusals(inv))
    assert any("no on-arm cuff" in p for p in GC.feasibility_preview_refusals([_inv("Beeruz_Body")]))


def test_the_placement_diagnostic_may_show_an_envelope_overlays_and_posed_benches_but_never_a_wrap():
    ok = [_inv("Beeruz_Body"), _inv("Cuff_FitEnvelope_Left"), _inv("OVERLAY_boundary"), _inv("BENCH_wrist_flexion_55_hand"), _inv("LABEL_BENCH_x")]
    assert GC.feasibility_preview_refusals(ok) == []
    assert any("wrap/spacer/connector" in p for p in GC.feasibility_preview_refusals(ok + [_inv("Garment_Wrap_Left")]))
    assert any("neither an approved body object" in p for p in GC.feasibility_preview_refusals(ok + [_inv("LegacyCuff")]))
