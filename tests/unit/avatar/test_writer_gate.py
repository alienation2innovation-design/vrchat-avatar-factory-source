import json
from pathlib import Path

import pytest

from factory.avatar import c5_compat as C
from factory.avatar import mission_check as MC
from factory.avatar import writer_gate as G
from factory.avatar import writer_progress as WP
from factory.avatar import region_derive as RD

ROOT = Path(__file__).resolve().parents[3]


REAL_REFERENCE_PROBLEMS = G.reference_problems


@pytest.fixture(autouse=True)
def _reference_admission_is_tested_elsewhere(monkeypatch):
    """The region's reference package and the recipe the launch will run (writer_gate.reference_problems, added 2026-11-15) are exercised in tests/unit/qa/test_region_form.py
    and in one test below; the tests in this file are about the launch gate's other checks."""
    monkeypatch.setattr(G, "reference_problems", lambda *a, **k: [])
SHOULDER_OK = {"reverse_p90_shoulder_mm": 1.0, "shoulder_offset_max_mm": 5.0, "stretch_max": 1.5, "non_manifold_edges": 0, "chirality_ok": True, "predicted_tris": 35000}
HEAD_OK = {"ring_vertex_count_match": True, "ring_gap_max_mm": 0.0, "shape_keys_preserved": True}
DAG = {"milestone": "AF-R15", "lineage_id": "lord-z-full-rebuild-v1", "mission_state": "ACTIVE", "mission_status": {"active_subset": "lord-z-full-rebuild-v1"},
       "nodes": [{"task_id": "r15-neck-shoulders"}, {"task_id": "r15-head-face-ears"}]}
PIPE = {"tasks": [{"task_id": "base", "depends_on": [], "evidence": "ev/base.json"},
                  {"task_id": "r15-neck-shoulders", "depends_on": ["base"], "evidence": "ev/ns.json"},
                  {"task_id": "r15-head-face-ears", "depends_on": ["r15-neck-shoulders"], "evidence": "ev/h.json"}]}
TRACKED = {"ev/base.json", "ev/ns.json", "ev/h.json"}


def sha_of(path):
    return {"/s": G.SHOULDER_MASTER, "/h": G.HEAD_IDENTITY, "/nk": next(iter(G.REFERENCE_ONLY))}.get(path)


def req(profile="shoulder", **kw):
    r = {"profile": profile, "task_id": G.PROFILES[profile]["task_id"],
         "source_sha256": G.TORSO_MASTER,
         "sources": [{"role": "shoulder_master" if profile == "shoulder" else "head_identity", "path": "/s" if profile == "shoulder" else "/h",
                      "sha256": G.SHOULDER_MASTER if profile == "shoulder" else G.HEAD_IDENTITY}],
         "metrics": SHOULDER_OK if profile == "shoulder" else HEAD_OK}
    r.update(kw)
    return r


def prob(r, **kw):
    kw.setdefault("dag", DAG), kw.setdefault("pipeline", PIPE), kw.setdefault("tracked", TRACKED), kw.setdefault("file_sha", sha_of)
    kw.setdefault("authority_resolver", lambda *_a, **_k: {"glb_sha256": G.TORSO_MASTER})
    return G.launch_problems(ROOT, r, **kw)


def test_clean_requests_pass_both_profiles():
    assert prob(req("shoulder")) == [] and prob(req("head")) == []


def test_empty_or_missing_task_and_request_refused():
    assert prob(None) and prob({})
    assert prob(req(task_id=""))
    assert prob(req(task_id="r15-head-face-ears"))          # wrong task for the shoulder profile
    assert prob(req(task_id="nope"))


def test_dependency_without_committed_evidence_refused():
    assert any("no committed evidence" in x for x in prob(req(), tracked={"ev/ns.json"}))


def test_exact_source_hash_and_reference_only_enforced():
    bad = req(sources=[{"role": "shoulder_master", "path": "/s", "sha256": "0" * 64}])
    assert prob(bad)
    nk = next(iter(G.REFERENCE_ONLY))
    assert any("reference-only" in x for x in prob(req(sources=[{"role": "shoulder_master", "path": "/nk", "sha256": nk}])))
    assert prob(req(sources=[]))                              # required role missing


def test_profiles_do_not_demand_hand_or_tail_metrics():
    assert C.shoulder_problems(SHOULDER_OK) == [] and C.head_problems(HEAD_OK) == []


def test_region_metrics_fail_closed_and_chirality():
    for k, v in (("reverse_p90_shoulder_mm", 9), ("shoulder_offset_max_mm", 99), ("stretch_max", 5), ("non_manifold_edges", 2), ("chirality_ok", False), ("predicted_tris", 61000)):
        assert C.shoulder_problems(dict(SHOULDER_OK, **{k: v})), k
    for k, v in (("ring_vertex_count_match", False), ("ring_gap_max_mm", 0.5), ("shape_keys_preserved", False)):
        assert C.head_problems(dict(HEAD_OK, **{k: v})), k
    import numpy as np
    L, R = np.array([[0.2, 0, 1.3]]), np.array([[-0.2, 0, 1.3]])
    assert C.chirality_ok(L, R) and not C.chirality_ok(R, L)


def test_deferred_mission_and_historical_task_refused_at_gate():
    assert prob(req(), dag=dict(DAG, mission_state="DEFERRED"))


def test_real_repo_refuses_shoulder_and_head_today_for_missing_dependency_evidence():
    # Source authority is now the first refusal. Injecting a verified authority
    # still proves the pre-existing dependency refusal behind it.
    for prof in ("shoulder", "head"):
        p = G.launch_problems(
            ROOT, req(prof), file_sha=sha_of,
            authority_resolver=lambda *_a, **_k: {"glb_sha256": G.TORSO_MASTER})
        assert any("no committed evidence" in x or "not satisfied" in x for x in p), p
    # the committed torso package record is PENDING_GARY_VISUAL_APPROVAL / not a frozen pin: it must not satisfy the dependency of neck-shoulders
    p = G.launch_problems(
        ROOT, req("shoulder"), file_sha=sha_of,
        authority_resolver=lambda *_a, **_k: {"glb_sha256": G.TORSO_MASTER})
    assert any("r15-torso-back-pelvis" in x and ("not satisfied" in x or "no committed evidence" in x) for x in p), p


def test_pending_candidate_evidence_does_not_satisfy_a_dependency(tmp_path):
    ev = tmp_path / "ev" / "t.json"
    ev.parent.mkdir()
    ev.write_text(json.dumps({"status": "PENDING_GARY_VISUAL_APPROVAL", "is_frozen_pin": False, "visual_decision_event_id": None}))
    assert G.dependency_problems({"tasks": [{"task_id": "a", "depends_on": ["b"]}, {"task_id": "b", "depends_on": [], "evidence": "ev/t.json"}]}, "a", {"ev/t.json"}, tmp_path)
    ev.write_text(json.dumps({"status": "FROZEN", "is_frozen_pin": True, "visual_decision_event_id": "evt-1"}))
    assert G.dependency_problems({"tasks": [{"task_id": "a", "depends_on": ["b"]}, {"task_id": "b", "depends_on": [], "evidence": "ev/t.json"}]}, "a", {"ev/t.json"}, tmp_path) == []


def test_writer_boundary_never_reaches_staging_after_refusal(tmp_path):
    touched = []
    hooks = {k: (lambda *a, **k2: touched.append(k) or None) for k in ("spawn_window", "release_viewers", "blender_processes", "spawn_writer")}
    pdir = tmp_path / "progress"
    out = tmp_path / "out.blend"
    with pytest.raises(G.LaunchRefused):
        WP.run_visible_writer(repo_root=ROOT, product="lord-z", candidate_name="x", writer_cmd=["blender"], progress_dir=pdir, input_path=tmp_path / "in.blend",
                              stage="s", operation="o", output_path=out, hooks=hooks, launch=None)
    assert touched == [] and not pdir.exists() and not out.exists()


def test_cli_run_refuses_without_launch_and_stages_nothing(tmp_path, capsys):
    spec = {"repo_root": str(ROOT), "product": "lord-z", "candidate_name": "x", "writer_cmd": ["blender"], "progress_dir": str(tmp_path / "p"), "input_path": str(tmp_path / "i"),
            "stage": "s", "operation": "o", "output_path": str(tmp_path / "o")}
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    assert WP.main(["run", "--spec", str(sp)]) == 1
    assert '"staged": false' in capsys.readouterr().out and not (tmp_path / "p").exists()


def relief_ok():
    bands = {}
    for name in ("abdomen_front", "midline_abdomen", "chest_front", "obliques_front", "back"):
        scored = {"n": 2800, "rms_ratio": 0.9, "corr": 0.93, "fold_fraction": 0.0, "edges": 4000, "folds": 0}
        authored = {"n": 100, "rms_ratio": 0.4, "corr": 0.1, "fold_fraction": 0.5, "edges": 200, "folds": 100}
        boundary = {"n": 100, "rms_ratio": 1.8, "corr": 0.2, "fold_fraction": 0.4, "edges": 200, "folds": 80}
        bands[name] = {"scored": scored, "classes": {"derived_interior": scored, "derived_boundary_2": boundary, "authored": authored},
                       "boundary_band": dict(boundary, scored=False),
                       "authored_transition": {"shared_seam_edges": 80, "open_authored_boundary_edges": 0,
                                               "seam_dihedral_p95_deg": 18.0, "seam_dihedral_max_deg": 37.0,
                                               "adjoining_derived_dihedral_p95_deg": 15.0}}
    return {"authority_partition_version": 1,
            "boundary_policy": "derived faces within two shared-edge hops of authored faces are reported but not scored",
            **bands}


TORSO_OK = {"reverse_p90_skin_mm": 1.4, "skin_targets_measured": 20000, "silhouette_p95_mm": 3.0, "non_manifold_edges": 0, "winding_same_direction_edges": 0, "derived_source_normal_mean_dot": 0.97, "ring_closed_signed_volume_m3": 0.2, "boundary_edges": 4 * 40, "stretch_max": 1.9, "stretch_measured_on": "extracted_source_surface_rest_edges", "stretch_source_sha256": "3" * 64, "tris": 30000, "chirality_ok": True, "ring_snap_max_mm": 3.0,
            "invalid_normal_texels": 0, "invalid_normal_fraction": 0.0,
            "wrap_bound_reached_fraction": 0.995,
            "transition_strip": {"rings": 4, "faces": 200,
                                 "dihedral_p95_deg": 18.0,
                                 "dihedral_max_deg": 37.0,
                                 "vertex_edge_ratio_max": 2.0,
                                 "tiny_face_count": 0},
            "authored_socket": {"status": "AUTHORED_SOCKET",
                                "ring_planarity_mm": 0.2,
                                "collar_dihedral_p95_deg": 18.0,
                                "non_ring_boundary_edges": 0,
                                "pelvis_clearance_mm": 3.0},
            "stray_geometry": {"connected_components": 1,
                               "cut_plane_stray_faces": 0},
            "interfaces": {n: {"closed": True, "planar_dev_mm": 0.2, "vertex_count": 40} for n in C.TORSO_INTERFACES},
            "relief": relief_ok()}


TORSO_SOURCES = [{"role": "torso_master", "path": "/t", "sha256": G.TORSO_MASTER}, {"role": "rig_skeleton", "path": "/rig", "sha256": G.HEAD_IDENTITY},
                 {"role": "template_topology", "path": "/tpl", "sha256": G.TEMPLATE_BODY_A}, {"role": "template_skeleton", "path": "/tsk", "sha256": G.TEMPLATE_SKELETON}]


PARAMS = {"schema": "af-torso-source-parameters/1", "source_sha256": G.TORSO_MASTER,
          "parameters": {k: {"value": ({"kind": "EXTRACTED_SOURCE_SURFACE_REST_EDGES"} if k == "stretch_reference" else 1), "origin": "fixture", "source_sha256": G.TORSO_MASTER}
                         for k in ("registration", "cut_planes", "ring_heights", "shoulder_planes", "extraction", "midline_box", "refinement_zone", "relief_bands_3d", "relief_rectangles_rendered", "review_views", "stretch_reference")}}
RECEIPT = {"declaration": "SOURCE_SURFACE_RETOPOLOGY", "source": {"sha256": G.TORSO_MASTER},
           "source_parameters": {"source_sha256": G.TORSO_MASTER, "path": "/params", "sha256": "p" * 64},
           "kept_face_ids": {"count": 5, "ids_file": "/ids", "ids_file_sha256": "i" * 64}, "tolerance_mm": 0.05,
           "correspondence": {"derived_vertices": 100, "max_mm": 0.001, "all_nearest_faces_in_kept": True},
           "step_signature": RD.step_signature("torso-back-pelvis")}
DERIV = {"declaration": "SOURCE_SURFACE_RETOPOLOGY", "receipt_path": "/rcpt", "receipt_sha256": "r" * 64}


def treq(**kw):
    r = {"profile": "torso", "region": "torso-back-pelvis", "task_id": "r15-torso-back-pelvis", "source_sha256": G.TORSO_MASTER,
         "sources": TORSO_SOURCES, "metrics": TORSO_OK, "derivation": DERIV}
    r.update(kw)
    return r


def tprob(r, **kw):
    pipe = {"tasks": [{"task_id": "r15-foundation", "depends_on": [], "evidence": "ev/f.json"}, {"task_id": "r15-torso-back-pelvis", "depends_on": ["r15-foundation"], "evidence": "ev/t.json"}]}
    dag = dict(DAG, nodes=[{"task_id": "r15-torso-back-pelvis"}])
    docs = {"/rcpt": kw.get("receipt", RECEIPT), "/params": PARAMS}
    return G.launch_problems(ROOT, r, dag=dag, pipeline=pipe, tracked=kw.get("tracked", {"ev/f.json"}), file_sha=lambda p: {"/t": G.TORSO_MASTER, "/rig": G.HEAD_IDENTITY, "/tpl": G.TEMPLATE_BODY_A, "/tsk": G.TEMPLATE_SKELETON, "/nk": next(iter(G.REFERENCE_ONLY)), "/rcpt": "r" * 64, "/ids": "i" * 64, "/params": "p" * 64}.get(p), read_json=kw.get("read_json", lambda p: docs[p]), authority_resolver=kw.get("authority_resolver", lambda *_a, **_k: {"glb_sha256": G.TORSO_MASTER}))


def test_the_launch_gate_itself_asks_for_the_regions_reference_package_and_the_selected_recipe(monkeypatch):
    """the torso / neck / segment launcher did not read the reference package (review 2026-11-15 finding 3).  launch_problems is what run_visible_writer calls before any
    window, state file or Blender process exists; nothing is launched here."""
    monkeypatch.setattr(G, "reference_problems", REAL_REFERENCE_PROBLEMS)
    for launch in (treq(), treq(diagnostic=True, label="DIAGNOSTIC", diagnostic_problems=[])):
        why = tprob(launch)
        assert any(p.startswith("REFERENCE_PACKAGE (torso-back-pelvis, applied_authoring): no reference package for lord-z / torso-back-pelvis") for p in why), why
    with pytest.raises(G.LaunchRefused, match="REFERENCE_PACKAGE"):
        G.require_launch(ROOT, treq(), reference_gate=lambda *a, **k: ["REFERENCE_PACKAGE (x, applied_authoring): SELECTED RECIPE NOT READY"],
                         dag=dict(DAG, nodes=[{"task_id": "r15-torso-back-pelvis"}]), pipeline={"tasks": []}, tracked=set(), authority_resolver=lambda *_a, **_k: {"glb_sha256": "0" * 64, "glb_path": "x"})


def test_the_real_launch_gate_binds_the_recipe_check_to_the_task_and_covers_the_older_head_and_shoulder_profiles(monkeypatch, tmp_path):
    """review of 437d6833, through launch_problems itself with valid dependencies, sources and metrics (nothing is launched): a torso job cannot nominate the forearm package,
    the `head` and `shoulder` compatibility profiles are asked for their own part's recipe, and the read-only views profile is still admitted."""
    from tests.unit.avatar import reference_fixtures as RFX
    from tests.unit.qa import test_region_form as T
    monkeypatch.setattr(G, "reference_problems", REAL_REFERENCE_PROBLEMS)
    h = T._two_recipes(tmp_path, product="lord-z", region="forearms-wrists")
    monkeypatch.setitem(globals(), "ROOT", tmp_path)                                                                            # the disposable project is the only input that changes
    torso = treq(candidate_sha256=h, recipe_id="segment-surface")
    assert any("no reference package for lord-z / torso-back-pelvis" in x for x in tprob(torso))
    named = tprob(dict(torso, reference_region="forearms-wrists"))
    assert len(named) == 1 and "is not a part task r15-torso-back-pelvis (profile torso) changes" in named[0]
    for profile, part in (("head", "head-face-ears"), ("shoulder", "neck-shoulders")):
        why = prob(req(profile))
        assert why and all("lord-z / %s" % part in x for x in why), why
        RFX.install(tmp_path, "lord-z", part, h, region_type="limb_segment")
        assert any("NO RECIPE SELECTED" in x for x in prob(req(profile, candidate_sha256=h)))
        assert prob(req(profile, candidate_sha256=h, recipe_id="segment-surface")) == []                                        # the control: its own package and the recipe it runs
    RFX.install(tmp_path, "lord-z", "torso-back-pelvis", h, region_type="limb_segment")
    assert tprob(torso) == []                                                                                                   # the control: the torso's own package
    assert G.launch_problems(tmp_path, {"profile": "views", "task_id": None, "sources": [], "metrics": {"read_only": True}}, dag=DAG, pipeline=PIPE, tracked=set(),
                             authority_resolver=lambda *_a, **_k: {"glb_sha256": G.TORSO_MASTER}) == []


def test_writer_gate_refuses_before_other_checks_when_source_authority_is_missing():
    def refused(*_a, **_k):
        from factory.source_authority import SourceAuthorityRefused
        raise SourceAuthorityRefused("missing durable source approval")
    problems = G.launch_problems(ROOT, treq(), dag=dict(DAG, nodes=[{"task_id": "r15-torso-back-pelvis"}]),
                                 pipeline={"tasks": []}, tracked=set(), authority_resolver=refused)
    assert any("source authority" in p and "missing durable source approval" in p for p in problems)


def test_every_region_writer_refuses_a_superseded_source_binding():
    current = "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973"
    old = G.TORSO_MASTER
    problems = prob(req("head", source_sha256=old),
                    authority_resolver=lambda *_a, **_k: {"glb_sha256": current})
    assert any("launch source_sha256" in p and old in p and current in p
               for p in problems), problems


def test_torso_profile_passes_without_hand_or_head_metrics():
    assert tprob(treq()) == []


def test_region_writer_refuses_missing_reordered_or_legacy_step_signature():
    missing = dict(RECEIPT)
    missing.pop("step_signature")
    assert any("step_signature" in p for p in tprob(treq(), receipt=missing))

    reordered = dict(RECEIPT, step_signature=list(reversed(RECEIPT["step_signature"])))
    assert any("reordered" in p for p in tprob(treq(), receipt=reordered))

    legacy = [dict(row) for row in RECEIPT["step_signature"]]
    legacy[2].update(module="blender_scripts.authoring.hand.legacy", function="build_hand")
    problems = tprob(treq(), receipt=dict(RECEIPT, step_signature=legacy))
    assert any("legacy" in p or "blender_scripts.authoring.hand" in p for p in problems)


def test_torso_requires_foundation_evidence_and_task():
    assert any("r15-foundation" in x for x in tprob(treq(), tracked=set()))
    assert tprob(treq(task_id=""))
    assert tprob(treq(task_id="r15-neck-shoulders"))


def test_torso_source_exact_and_diagnostics_never_production():
    assert tprob(treq(sources=[{"role": "torso_master", "path": "/t", "sha256": "0" * 64}] + TORSO_SOURCES[1:]))
    assert any("rig_skeleton" in x for x in tprob(treq(sources=TORSO_SOURCES[:1] + TORSO_SOURCES[2:])))   # the frozen-rig source is required
    nk = next(iter(G.REFERENCE_ONLY))
    assert any("reference-only" in x for x in tprob(treq(sources=[{"role": "torso_master", "path": "/nk", "sha256": nk}] + TORSO_SOURCES[1:])))
    assert any("not an allowed production role" in x for x in tprob(treq(sources=TORSO_SOURCES + [{"role": "package_evidence", "path": "/t", "sha256": G.TORSO_MASTER}])))
    for t in ("2044eaee", "7b532e1b", "8a91d0f7", "9d881b61", "3ddec5fe"):
        assert any(k.startswith(t) for k in G.REFERENCE_ONLY)


def test_torso_each_metric_and_every_interface_fail_closed():
    for k, v in (("reverse_p90_skin_mm", 6), ("silhouette_p95_mm", 20), ("non_manifold_edges", 1), ("winding_same_direction_edges", 18), ("winding_same_direction_edges", None), ("derived_source_normal_mean_dot", 0.89), ("derived_source_normal_mean_dot", None), ("ring_closed_signed_volume_m3", -0.01), ("ring_closed_signed_volume_m3", None), ("boundary_edges", 7), ("stretch_max", 9), ("tris", 40000), ("tris", 12000), ("chirality_ok", False), ("skin_targets_measured", 100)):
        assert C.torso_problems(dict(TORSO_OK, **{k: v})), k
    for n in C.TORSO_INTERFACES:
        ifs = {k: v for k, v in TORSO_OK["interfaces"].items() if k != n}
        assert C.torso_problems(dict(TORSO_OK, interfaces=ifs, boundary_edges=3 * 40)), n
    bad = dict(TORSO_OK["interfaces"], **{"tail-root": {"closed": True, "planar_dev_mm": 5.0, "vertex_count": 40}})
    assert C.torso_problems(dict(TORSO_OK, interfaces=bad))


def test_torso_rejects_invalid_normal_texels_and_incomplete_wrap_bake():
    assert any("invalid normal texels" in x for x in C.torso_problems(
        dict(TORSO_OK, invalid_normal_texels=10,
             invalid_normal_fraction=0.003)))
    assert any("wrap-bound bake reach" in x for x in C.torso_problems(
        dict(TORSO_OK, wrap_bound_reached_fraction=0.979)))
    missing = dict(TORSO_OK)
    missing.pop("invalid_normal_fraction")
    assert any("invalid normal texels" in x for x in C.torso_problems(missing))


def test_c004_saved_bake_fails_g1_as_required():
    fixture = json.loads((ROOT / "tests/fixtures/torso/c004_bake_g1.json").read_text("utf-8"))
    assert fixture["candidate_sha256"].startswith("204ce2a4")
    assert fixture["verdict"] == "FAIL_AS_REQUIRED"
    assert fixture["invalid_normal_fraction"] > fixture["invalid_normal_fraction_limit"]
    assert any("invalid normal texels" in x for x in C.torso_problems(
        dict(TORSO_OK,
             invalid_normal_texels=fixture["invalid_normal_texels"],
             invalid_normal_fraction=fixture["invalid_normal_fraction"],
             wrap_bound_reached_fraction=fixture["wrap_bound_reached_fraction"])))


def test_torso_rejects_transition_strip_foldovers_and_degenerate_faces():
    bad = dict(TORSO_OK, transition_strip={
        "rings": 4, "faces": 300, "dihedral_p95_deg": 31.0,
        "dihedral_max_deg": 61.0, "vertex_edge_ratio_max": 4.01,
        "tiny_face_count": 1})
    problems = C.torso_problems(bad)
    assert any("transition strip dihedral p95" in x for x in problems)
    assert any("transition strip dihedral max" in x for x in problems)
    assert any("transition strip local edge ratio" in x for x in problems)
    assert any("transition strip tiny faces" in x for x in problems)
    assert any("transition strip" in x for x in C.torso_problems(
        dict(TORSO_OK, transition_strip=None)))


def test_c004_transition_strip_fails_g2_as_required():
    fixture = json.loads((ROOT / "tests/fixtures/torso/c004_transition_g2.json").read_text("utf-8"))
    assert fixture["candidate_sha256"].startswith("204ce2a4")
    assert fixture["verdict"] == "FAIL_AS_REQUIRED"
    assert set(fixture["problems"]) == {
        "dihedral_p95_deg", "dihedral_max_deg",
        "vertex_edge_ratio_max", "tiny_face_count"}
    assert len(C.torso_problems(dict(
        TORSO_OK, transition_strip=fixture["transition_strip"]))) >= 4


def test_torso_rejects_undeclared_or_geometrically_invalid_tail_socket():
    bad = dict(TORSO_OK, authored_socket={
        "status": "AUTHORED_UNDER_GARMENT", "ring_planarity_mm": 1.01,
        "collar_dihedral_p95_deg": 30.01, "non_ring_boundary_edges": 1,
        "pelvis_clearance_mm": 1.99})
    problems = C.torso_problems(bad)
    for phrase in ("AUTHORED_SOCKET", "ring planarity", "collar dihedral",
                   "non-ring boundary", "pelvis clearance"):
        assert any(phrase in x for x in problems), (phrase, problems)
    assert any("authored tail socket" in x for x in C.torso_problems(
        dict(TORSO_OK, authored_socket=None)))


def test_c004_tail_socket_fails_g3_as_required():
    fixture = json.loads((ROOT / "tests/fixtures/torso/c004_socket_g3.json").read_text("utf-8"))
    assert fixture["candidate_sha256"].startswith("204ce2a4")
    assert fixture["verdict"] == "FAIL_AS_REQUIRED"
    problems = C.torso_problems(dict(
        TORSO_OK, authored_socket=fixture["authored_socket"]))
    assert len([x for x in problems if "authored tail socket" in x]) == 5


def test_torso_rejects_extra_components_and_cut_plane_fragments():
    problems = C.torso_problems(dict(
        TORSO_OK, stray_geometry={"connected_components": 2,
                                  "cut_plane_stray_faces": 1}))
    assert any("connected components" in x for x in problems)
    assert any("cut-plane stray faces" in x for x in problems)
    assert any("stray geometry" in x for x in C.torso_problems(
        dict(TORSO_OK, stray_geometry=None)))


def test_c004_cut_plane_fragment_fails_g4_as_required():
    fixture = json.loads((ROOT / "tests/fixtures/torso/c004_stray_g4.json").read_text("utf-8"))
    assert fixture["candidate_sha256"].startswith("204ce2a4")
    assert fixture["verdict"] == "FAIL_AS_REQUIRED"
    assert fixture["stray_geometry"]["cut_plane_stray_faces"] > 0
    assert any("cut-plane stray faces" in x for x in C.torso_problems(
        dict(TORSO_OK, stray_geometry=fixture["stray_geometry"])))


def test_flattened_abdomen_and_crumpled_surface_cannot_pass():
    def with_band(name, **kw):
        rel = relief_ok()
        rel[name]["scored"].update(kw)
        return dict(TORSO_OK, relief=rel)
    assert C.torso_problems(TORSO_OK) == []
    assert C.torso_problems(with_band("abdomen_front", rms_ratio=0.69, corr=0.795))        # the rejected i002: within 1-2 mm of the skin, yet flat
    assert any("RMS ratio" in x for x in C.torso_problems(with_band("chest_front", rms_ratio=0.55)))
    assert any("correlation" in x for x in C.torso_problems(with_band("obliques_front", corr=0.7)))
    assert any("fold fraction" in x for x in C.torso_problems(with_band("abdomen_front", fold_fraction=0.074)))     # a crumpled sheet that still measures well on distance
    assert any("RMS ratio" in x for x in C.torso_problems(with_band("back", rms_ratio=1.6)))      # manufactured relief is not preserved relief
    assert any("unmeasurable" in x for x in C.torso_problems(with_band("abdomen_front", rms_ratio=None, corr=None)))
    assert any("not measured" in x for x in C.torso_problems(dict(TORSO_OK, relief=None)))
    no_band = dict(TORSO_OK, relief={k: v for k, v in TORSO_OK["relief"].items() if k != "obliques_front"})
    assert any("obliques_front" in x for x in C.torso_problems(no_band))


def test_stretch_must_be_measured_against_extracted_source_rest_edges():
    assert any("extracted source surface" in x for x in C.torso_problems(dict(TORSO_OK, stretch_measured_on="pre_cut_mesh")))
    bad = dict(TORSO_OK)
    bad.pop("stretch_measured_on")
    assert C.torso_problems(bad)


def test_known_bad_i002_fixture_fails_every_front_relief_band():
    fx = json.loads((ROOT / "tests/fixtures/torso/i002_relief.json").read_text("utf-8"))
    assert fx["candidate_sha256"].startswith("17b40ca4")
    probs = C.relief_problems(fx["relief"])
    assert any("construction authority was not partitioned" in x for x in probs)
    assert C.torso_problems(dict(TORSO_OK, relief=fx["relief"]))


def test_boundary_relief_is_reported_but_not_scored_and_authored_transition_is_scored():
    assert C.relief_problems(relief_ok()) == []
    rel = relief_ok()
    rel["obliques_front"]["boundary_band"].update(corr=-1.0, rms_ratio=99.0, fold_fraction=1.0)
    rel["obliques_front"]["classes"]["derived_boundary_2"].update(corr=-1.0, rms_ratio=99.0, fold_fraction=1.0)
    assert C.relief_problems(rel) == []
    rel["obliques_front"]["authored_transition"]["seam_dihedral_p95_deg"] = 31.0
    assert any("authored-to-derived seam dihedral p95" in p for p in C.relief_problems(rel))


def test_authored_faces_without_a_shared_derived_seam_do_not_invent_seam_failure():
    rel = relief_ok()
    row = rel["abdomen_front"]
    row["classes"]["authored"]["edges"] = 75
    row["authored_transition"].update(
        shared_seam_edges=0,
        seam_dihedral_p95_deg=None,
        seam_dihedral_max_deg=None,
    )
    assert C.relief_problems(rel) == []


def test_full_authored_transition_band_is_scored_not_only_shared_edge():
    rel = relief_ok()
    transition = rel["obliques_front"]["authored_transition"]
    transition.update({
        "transition_band_edges": 12,
        "transition_band_dihedral_p95_deg": 31.0,
        "transition_band_dihedral_max_deg": 40.0,
    })
    assert any("transition-band dihedral p95" in item
               for item in C.relief_problems(rel))


def test_known_bad_i002_rendered_the_same_way_fails_the_rendered_relief_gate():
    fx = json.loads((ROOT / "tests/fixtures/torso/i002_rendered_relief.json").read_text("utf-8"))
    assert fx["candidate_sha256"].startswith("17b40ca4")
    probs = C.render_relief_problems(fx["rendered_relief"])
    for band in C.RENDER_RELIEF_LIMITS["bands"]:
        assert any(band in x for x in probs), band
    assert C.render_relief_problems({}) and C.render_relief_problems({b: {"rms_ratio": None, "corr": None} for b in C.RENDER_RELIEF_LIMITS["bands"]})
    assert C.render_relief_problems(fx["trial_geometry_plus_normal_for_reference"]) == []


def test_every_known_bad_torso_fixture_fails_the_frozen_rendered_relief_gate():
    from factory.avatar import torso_board as TB
    from factory.avatar import torso_source_parameters as SP
    fx = json.loads((ROOT / "tests/fixtures/torso/rendered_relief_fixtures_i002_i006.json").read_text("utf-8"))
    params = json.loads((ROOT / SP.PARAMETER_PATH).read_text("utf-8"))
    # The fixture retains the rectangles used when those historical images
    # were rendered.  Production never reads them as defaults: its current
    # rectangles must come from the source-bound parameter contract.
    assert set(fx["rects"]) == set(TB.relief_rects(params))
    assert all(len(rect) == 5 for rect in fx["rects"].values())
    assert fx["limits"] == {"rms_ratio": list(C.RENDER_RELIEF_LIMITS["rms_ratio"]), "corr": C.RENDER_RELIEF_LIMITS["corr"]}
    assert sorted(fx["fixtures"]) == ["i002", "i003", "i004", "i005", "i006"]
    for name, f in fx["fixtures"].items():
        assert C.render_relief_problems(f["rendered_relief"]), name


def test_torso_launch_refused_without_a_seq47_derivation_receipt():
    assert tprob(treq()) == []
    assert any("no derivation declared" in x for x in tprob(treq(derivation=None)))
    assert any("not one of" in x for x in tprob(treq(derivation=dict(DERIV, declaration="TEMPLATE_WRAP"))))
    assert any("hashes to" in x for x in tprob(treq(derivation=dict(DERIV, receipt_sha256="x" * 64))))
    bad_src = dict(RECEIPT, source={"sha256": "0" * 64})
    assert any("bound Meshy master" in x for x in tprob(treq(), receipt=bad_src))
    assert any("kept source face ids" in x for x in tprob(treq(), receipt=dict(RECEIPT, kept_face_ids={"count": 0})))
    assert any("not proven within" in x for x in tprob(treq(), receipt=dict(RECEIPT, correspondence=dict(RECEIPT["correspondence"], max_mm=0.5))))      # the tolerance is never widened
    assert any("not proven within" in x for x in tprob(treq(), receipt=dict(RECEIPT, correspondence={"derived_vertices": 0})))
    assert any("not among the kept faces" in x for x in tprob(treq(), receipt=dict(RECEIPT, correspondence=dict(RECEIPT["correspondence"], all_nearest_faces_in_kept=False))))


def test_views_profile_is_read_only_and_cannot_stage_output(tmp_path):
    ok = {"profile": "views", "task_id": None, "sources": [], "metrics": {"read_only": True}}
    assert G.launch_problems(
        ROOT, ok, dag=DAG, pipeline=PIPE, tracked=set(),
        authority_resolver=lambda *_a, **_k: {"glb_sha256": G.TORSO_MASTER}) == []
    with pytest.raises(G.LaunchRefused):
        WP.run_visible_writer(repo_root=ROOT, product="lord-z", candidate_name="x", writer_cmd=["x"], progress_dir=tmp_path / "p", input_path=tmp_path / "i", stage="s", operation="o",
                              output_path=tmp_path / "o.blend", launch=ok)
    assert not (tmp_path / "p").exists()


# ---- c007 build order W2 ---------------------------------------------------------------------------------------------------------------------------
def _without_bake(metrics):
    return {k: v for k, v in metrics.items() if k not in ("invalid_normal_texels", "invalid_normal_fraction", "wrap_bound_reached_fraction")}


def test_pre_launch_ignores_only_the_bake_metrics_the_writer_itself_produces():
    assert tprob(treq(metrics=_without_bake(TORSO_OK))) == []          # the bake cannot be measured before it runs; step_gates enforces it afterwards
    assert any("silhouette" in x for x in tprob(treq(metrics=dict(_without_bake(TORSO_OK), silhouette_p95_mm=20))))
    assert C.torso_problems(_without_bake(TORSO_OK))                   # the frozen check itself is unchanged: an unmeasured bake is still a failure there


def test_diagnostic_launch_records_the_reds_but_keeps_every_other_check():
    red = dict(TORSO_OK, silhouette_p95_mm=20)
    assert tprob(treq(metrics=red))                                    # without the flag the red refuses the launch
    ok = treq(metrics=red, diagnostic=True, label="DIAGNOSTIC", diagnostic_problems=["silhouette"])
    assert tprob(ok) == []
    assert any("DIAGNOSTIC" in x for x in tprob(treq(metrics=red, diagnostic=True, diagnostic_problems=[])))
    assert any("diagnostic_problems" in x for x in tprob(treq(metrics=red, diagnostic=True, label="DIAGNOSTIC")))
    assert tprob(dict(ok, task_id=""))                                 # mission / task checks still apply
    assert tprob(ok, tracked=set())                                    # dependency evidence still applies
    assert tprob(dict(ok, sources=[{"role": "torso_master", "path": "/t", "sha256": "0" * 64}] + TORSO_SOURCES[1:]))
    assert tprob(ok, receipt={k: v for k, v in RECEIPT.items() if k != "step_signature"})
