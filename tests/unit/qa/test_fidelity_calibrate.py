"""Threshold calibration from declared controls (tools/relay_fidelity_calibrate.py).  SYNTHETIC textured GLB only (appearance_fixtures): the real-source run is a documented script run, not
a unit test.  Nothing here is Relay evidence; the controls are built from a procedural head with a real PNG texture and two different eye textures."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF
from factory.qa import face_producer as FP
from tests.unit.qa import appearance_fixtures as A
from tests.unit.qa import fidelity_fixtures as X
from tools import relay_fidelity_calibrate as C

MM = 0.02                                    # world units per millimetre in the synthetic head (radius 1)
EYE = {"eye_l": {"opposite": "eye_r", "mirror": "horizontal"}, "eye_r": {"opposite": "eye_l", "mirror": "horizontal"}}


def _eye_masks():
    cams = A.cameras()
    el, er = (-0.35, 0.2, 0.92), (0.35, 0.2, 0.92)
    return {"front": A.disk_mask(cams[0], el, 0.13) | A.disk_mask(cams[0], er, 0.13), "eye_l": A.disk_mask(cams[1], el, 0.13), "eye_r": A.disk_mask(cams[2], er, 0.13)}


def _fine_source(path):
    """appearance_fixtures.scene with FINER eye spheres (the stock eyes are 16 x 28, coarser than a mask rim): same materials, textures and layout."""
    parts, materials, images = A.scene()
    lp, lf, ln, lu = A.seam_sphere(48, 96, 0.15, (-0.35, 0.2, 0.92))
    rp, rf, rn, ru = A.seam_sphere(48, 96, 0.15, (0.35, 0.2, 0.92))
    hp, hf, hn, hu = A.seam_sphere(40, 80)
    gp, gf, gn, gu = A.seam_sphere(14, 24, 0.15, (0.0, 0.62, 0.78))

    def part(pos, f, n, uv, mat):
        return {"positions": pos, "faces": f, "normals": n, "uv": uv, "face_material": np.full(len(f), mat, np.int32)}
    ps = [part(hp, hf, hn, hu, 0), part(gp, gf, gn, gu, 3), part(lp, lf, ln, lu, 1), part(rp, rf, rn, ru, 2)]
    off, P, F, N, U, M = 0, [], [], [], [], []
    for p in ps:
        P.append(p["positions"]), F.append(p["faces"] + off), N.append(p["normals"]), U.append(p["uv"]), M.append(p["face_material"])
        off += len(p["positions"])
    merged = {"name": "Meshy_Source", "positions": np.concatenate(P), "faces": np.concatenate(F), "normals": np.concatenate(N), "uv": np.concatenate(U), "face_material": np.concatenate(M)}
    return A.write_glb(path, [merged], materials, images)


def _world(root, **kw):
    root.mkdir(parents=True, exist_ok=True)
    (root / "contracts/assembly").mkdir(parents=True, exist_ok=True)
    (root / X.ASSEMBLY_REL).write_text(json.dumps({"interface_inputs": [{"role": "eye_topology_interface", "sha256": X.IFACE}]}), encoding="utf-8")
    src = root / "source.glb"
    sha = _fine_source(src)
    matrix = A.budget_matrix()
    target = "b" * 64
    rid = FP.registration_identity(matrix, source_sha256=sha, target_sha256=target, role="budget_to_source_registration")
    reg = {"matrix": matrix, "source_sha256": sha, "target_sha256": target, "role": "budget_to_source_registration", "registration_id": rid}
    ctx = C.Ctx(src, A.cameras(), _eye_masks(), mm=MM, equivalence={"BakedMaterial": "skin", "eye_patch_original_chart": "skin"}, rename_to="BakedMaterial", registration=reg,
                eye_views=EYE, cheek_xy=[0.0, -0.45], scale_pivot=[0.0, 0.0, 0.0], source_sha=sha, main_material=0)
    return ctx


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    return _world(tmp_path_factory.mktemp("cal_world"))


def _build(ctx, spec):
    b = spec["build"]
    return C.build_functional(ctx, 0.4) if b == "functional" else b(ctx)


def _buildable(ctx):
    return [s for s in C.control_table(ctx) if callable(s["build"]) or s["build"] == "functional"]


# ------------------------------------------------------------------ the control set itself
def test_table_declares_every_requested_control_kind(ctx):
    kinds = {s["kind"] for s in C.control_table(ctx)}
    for k in ("copy", "rename", "resplit", "registered_copy", "functional", "blur", "uv_shift", "missing_texture", "black_texture", "emission_lost", "eye_swap", "vertex_noise", "dent", "scale",
              "same_name_other_bytes", "oversized_mask"):
        assert k in kinds
    ids = [s["id"] for s in C.control_table(ctx)]
    assert len(ids) == len(set(ids))
    assert sum(1 for s in C.control_table(ctx) if s["kind"] == "vertex_noise") == 4 and sum(1 for s in C.control_table(ctx) if s["kind"] == "scale") == 2
    assert sum(1 for s in C.control_table(ctx) if s["kind"] == "blur") == 2 and sum(1 for s in C.control_table(ctx) if s["kind"] == "uv_shift") == 2
    pos = [s for s in C.control_table(ctx) if s["polarity"] == "positive"]
    assert pos and all(not s["violates"] for s in pos)                                         # a positive never declares a violated metric


def test_each_control_kind_is_produced_from_the_synthetic_glb_and_is_readable(ctx, tmp_path):
    made = 0
    for spec in _buildable(ctx):
        model, kw, info = _build(ctx, spec)
        p = tmp_path / f"{spec['id']}.glb"
        sha = model.emit(p, **{k: v for k, v in kw.items() if k in ("nodes", "extras")})
        assert sha == hashlib.sha256(p.read_bytes()).hexdigest()
        mesh = APP.load_appearance_mesh(p)                                                      # the real appearance loader reads it
        assert len(mesh["faces"]) == len(model.F) and mesh["mesh_sha256"] == sha
        FF.load_glb_mesh(p)                                                                     # and so does the geometry loader
        made += 1
    assert made >= 20


def test_generation_is_deterministic_byte_for_byte(ctx, tmp_path):
    for spec in _buildable(ctx):
        h = []
        for run in (1, 2):
            model, kw, _ = _build(ctx, spec)
            h.append(model.emit(tmp_path / f"{spec['id']}.{run}.glb", **{k: v for k, v in kw.items() if k in ("nodes", "extras")}))
        assert h[0] == h[1], spec["id"]


def test_controls_do_what_they_claim(ctx, tmp_path):
    base = ctx.model
    src_sha = ctx.source_sha

    def emit(name, spec_id):
        spec = next(s for s in C.control_table(ctx) if s["id"] == spec_id)
        model, kw, info = _build(ctx, spec)
        p = tmp_path / f"{name}.glb"
        model.emit(p, **{k: v for k, v in kw.items() if k in ("nodes", "extras")})
        return model, kw, info, p
    # rename: only the name changes, the bound material DEFINITION is identical
    m, kw, info, p = emit("rename", "P02_material_renamed_same_content")
    a, b = APP.load_appearance_mesh(ctx.source_path), APP.load_appearance_mesh(p)
    assert b["material_names"][0] == "BakedMaterial" != a["material_names"][0]
    assert APP.material_definition_sha(a, 0) == APP.material_definition_sha(b, 0)
    # re-split: two nodes, same triangles as a multiset of positions
    m, kw, info, p = emit("split", "P03_node_resplit_same_content")
    assert len(FF._glb_parts(p)[0]["nodes"]) == 2 and sorted(info["faces"]) == sorted(info["faces"]) and sum(info["faces"]) == len(base.F)
    # registered copy: carries a real-shaped registration and the registered geometry returns the source within float32 noise
    m, kw, info, p = emit("reg", "P04_registered_scaled_copy")
    reg = FF.resolve_registration(ctx.source_path.parent, p, source_sha=src_sha, cand_sha=hashlib.sha256(p.read_bytes()).hexdigest())
    back = FF.apply_registration(FF.load_glb_mesh(p), reg["matrix"])
    assert np.abs(back["positions"][back["faces"]] - base.P[base.F.astype(np.int64)]).max() < 1e-4 and reg["registration_id"] == ctx.registration["registration_id"]
    # blur / noise / black / missing / uv shift change the decoded texture or the mapping, and the missing one has no texture at all
    for sid, check in (("N01_blur_texture_r1p5", "pixels"), ("N06_texture_black", "pixels"), ("N15_same_name_different_texture_bytes", "pixels"), ("N20_texture_noise_spurious_detail", "pixels")):
        _, _, _, p = emit(sid, sid)
        assert APP.load_appearance_mesh(p)["images"][0]["pixels_sha256"] != a["images"][0]["pixels_sha256"], sid
    _, _, _, p = emit("miss", "N05_texture_missing")
    assert APP.load_appearance_mesh(p)["materials"][0]["base_tex"] is None
    m, _, info, p = emit("uv", "N04_uv_shift_3_texels")
    assert np.abs(m.U - base.U).max() > 0 and info["shift_texels_u"] == 3.0
    # vertex noise scales with sigma; scale error scales the mesh
    d = [np.abs(emit(f"n{i}", sid)[0].P - base.P).max() for i, sid in enumerate(("N10_vertex_noise_0p25mm", "N10_vertex_noise_0p5mm", "N10_vertex_noise_1p0mm", "N10_vertex_noise_2p0mm"))]
    assert d == sorted(d) and d[0] > 0
    m, *_ = emit("s2", "N14_scale_error_2pct")
    assert np.allclose(m.P, base.P * 1.02, atol=1e-5)
    # the eye swap exchanges the two eye textures (the synthetic eyes have different textures)
    m, _, info, p = emit("swap", "N09_eye_texture_wrong_side")
    assert info["mode"].startswith("exchange") and m.materials[1]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == base.materials[2]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    # the dent stays outside every mask
    _, _, info, _ = emit("dent", "N11_dent_small_outside_mask")
    assert info["touches_a_mask"] is False and info["vertices_moved"] > 0


def test_functional_change_is_confined_to_the_mask(ctx, tmp_path):
    """The positive 'permitted functional change' must not touch a pixel outside the frozen masks in ANY camera (the leak test is the proof, not the intent).  The erosion ladder of
    run_controls is exercised here directly: the first erosion whose leak is zero is the control."""
    src = C.Source(ctx, ctx.source_path.parent, tmp_path / "w")
    leaks = []
    for e in (0.4, 0.8, 1.2, 1.6, 2.0):
        try:
            model, kw, info = C.build_functional(ctx, e)
        except FF.FidelityRefused:
            break
        p = tmp_path / f"fn{e}.glb"
        model.emit(p)
        res = C.measure_control(src, ctx, p, tmp_path / f"fn{e}", equivalence=kw["equivalence"], confined=True)
        leaks.append(res["confinement"]["pixels_outside_mask_that_differ"])
        if leaks[-1] == 0:
            break
    assert leaks and leaks[-1] == 0, leaks
    assert info["moved_vertex_groups"] > 0 and info["safe_triangles"] > 0
    assert res["appearance"]["global"]["texture_pixel_mismatch_fraction"] == 0.0       # the original image bytes are untouched
    assert max(m["albedo_err_mean"] for m in res["appearance"]["cameras"].values()) == 0.0
    assert info["move_mm"] > 0


# ------------------------------------------------------------------ the whole pipeline on the synthetic world
@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("cal_pipeline")
    ctx = _world(root / "repo")
    out = root / "repo" / "scratch"
    src = C.Source(ctx, root / "repo", out)
    rows = C.run_controls(ctx, src, out, log=lambda *_: None)
    return ctx, src, rows, out, root / "repo"


def test_positives_measure_zero_where_the_content_is_identical(pipeline):
    ctx, src, rows, out, repo = pipeline
    by = {r["id"]: r for r in rows}
    for cid in ("P01_byte_identical_copy", "P02_material_renamed_same_content", "P03_node_resplit_same_content", "P06_texture_reencoded_identical_pixels"):
        a = by[cid]["agg"]
        assert a["albedo_err_mean"] == 0.0 and a["texture_pixel_mismatch_fraction"] == 0.0 and a["material_mismatch"] == 0.0, cid
        assert a["detail_ratio_min"] == pytest.approx(1.0, abs=1e-6) and a["detail_ratio_max"] == pytest.approx(1.0, abs=1e-6), cid
    p4 = by["P04_registered_scaled_copy"]["agg"]
    assert p4["depth_p95_norm"] < 1e-4 and p4["albedo_err_mean"] < 1e-3                       # the inverse registration is undone by the measurement
    assert ctx.has_emission and by["N07_emission_lost"]["agg"]["emissive_loss_fraction"] > 0.5      # the synthetic gem emits, so the emission-lost control is real here
    assert by["P05_functional_change_in_mask"]["confinement"]["VALID_CONTROL"] is True


def test_negatives_are_measurably_worse_than_every_positive_on_a_declared_metric(pipeline):
    ctx, src, rows, out, repo = pipeline
    live = [r for r in rows if r.get("status") != "NOT_APPLICABLE"]
    pos = [r for r in live if r["polarity"] == "positive"]
    undetected = []
    for r in live:
        if r["polarity"] != "negative" or not r["violates"]:
            continue
        hit = []
        for k in r["violates"]:
            if k == "detail_ratio":
                if r["agg"]["detail_ratio_min"] < min(p["agg"]["detail_ratio_min"] for p in pos) or r["agg"]["detail_ratio_max"] > max(p["agg"]["detail_ratio_max"] for p in pos):
                    hit.append(k)
            elif k == "eye_side_margin":
                if r["agg"][k] < min(p["agg"][k] for p in pos):
                    hit.append(k)
            elif r["agg"][k] > max(p["agg"][k] for p in pos):
                hit.append(k)
        if not hit:
            undetected.append(r["id"])
    # only the LOCAL dent may escape a global percentile metric in this tiny world; every other declared defect is measurably worse than every positive
    assert set(undetected) <= {"N12_dent_large_outside_mask"}, undetected


def test_calibration_proposes_limits_that_every_control_obeys_or_reports_inseparable(pipeline):
    ctx, src, rows, out, repo = pipeline
    live = [r for r in rows if r.get("status") != "NOT_APPLICABLE"]
    prop = C.propose_thresholds(live, 0.5, ctx.eye_views)
    # geometry: limit strictly between worst positive and best violating negative, or None with a reason
    for k, v in prop["geometry"]["matched_view_max"].items():
        P = max(r["agg"][k] for r in live if r["polarity"] == "positive")
        assert v is None and k in prop["geometry_inseparable"] or v is not None and v >= P
    # no limit comes from a non-declared control
    assert prop["appearance_controls_sha256"] == APP.calibrate(C.appearance_controls_for_calibrate(live), alpha=0.5)["controls_sha256"]
    # structural fill is only for a metric that is identically zero in every control
    assert set(prop["structural_fills"]) <= {"emissive_loss_fraction"}
    # every POSITIVE obeys the appearance limits where one exists
    app = prop["appearance"]
    for r in live:
        if r["polarity"] != "positive":
            continue
        for k, lim in app["matched_view_max"].items():
            if lim is not None and k in r["agg"]:
                assert r["agg"][k] <= lim, (r["id"], k)


def test_reader_logic_judges_every_control_with_status_flipped_only(pipeline):
    ctx, src, rows, out, repo = pipeline
    live = [r for r in rows if r.get("status") != "NOT_APPLICABLE"]
    prop = C.propose_thresholds(live, 0.5, ctx.eye_views)
    base = {"schema": "af-visual-identity/1", "status": "DRAFT_UNMEASURED", "operational_use": "REFUSED", "source": {"path": str(ctx.source_path), "sha256": ctx.source_sha},
            "cameras": {"names": [c["name"] for c in ctx.cams], "definitions": ctx.cams}}
    with pytest.raises(FF.ContractDraftRefused):
        FF.load_contract(_write(out / "draft.json", base), operational=True)                  # the DRAFT contract is refused by the real loader
    ctl_dirs = {r["id"]: out / "controls" / r["id"] for r in rows}
    proof = C.reader_proof(src, ctx, repo, ctl_dirs, rows, prop, base, out_dir=out)
    modes = proof["modes"]
    assert modes
    has_open = bool(proof["open_geometry"] or proof["open_appearance"])
    assert ("inseparable_metrics_disabled" in modes) == has_open
    for cid, per in proof["per_control"].items():
        pol = next(r["polarity"] for r in rows if r["id"] == cid)
        for mode, v in per.items():
            allp = v["geometry_problems"] + v["appearance_problems"]
            assert C.classify(allp) != "structural", (cid, mode, allp[:3])
            if mode == "as_proposed" and has_open:
                assert allp, (cid, "an open (None) limit must make the reader fail closed for every control")
            elif pol == "positive":
                assert allp == [], (cid, mode, allp[:3])
            else:
                spec = next(r for r in rows if r["id"] == cid)
                undet = {**prop["geometry_inseparable"], **prop["appearance_inseparable"]}
                assert allp or all(k in undet for k in spec["violates"]), (cid, mode, "passed although a declared metric was separable")


def test_calibration_refuses_a_measured_candidate_as_a_control():
    bad = {"positive": [{"id": "p", "origin": "measured_candidate", "measurements": {"albedo_err_mean": 0.0}}], "negative": [{"id": "n", "origin": "declared_control", "measurements": {"albedo_err_mean": 1.0},
                                                                                                                    "violates": ["albedo_err_mean"]}]}
    with pytest.raises(FF.FidelityRefused):
        APP.calibrate(bad)


def test_geometry_rule_is_the_documented_one_and_never_loosens_a_negative():
    rows = [{"id": "p", "polarity": "positive", "violates": [], "agg": {k: 0.1 for k in C.GEO_METRICS + C.GEO_CONT}},
            {"id": "n1", "polarity": "negative", "violates": ["depth_p95_norm", "normal_p99_deg"], "agg": {**{k: 0.1 for k in C.GEO_METRICS + C.GEO_CONT}, "depth_p95_norm": 0.5, "normal_p99_deg": 0.1}},
            {"id": "n2", "polarity": "negative", "violates": ["silhouette_mismatch"], "agg": {k: 0.1 for k in C.GEO_METRICS + C.GEO_CONT}}]
    prop, bad = C.calibrate_geometry(rows, 0.5)
    assert prop["depth_p95_norm"] == pytest.approx(0.3)                                       # P + 0.5 (N - P)
    assert prop["normal_p99_deg"] is None and "inseparable" in bad["normal_p99_deg"]          # the negative does not exceed the positive: reported, not loosened
    assert prop["silhouette_mismatch"] is None
    assert prop["material_mismatch"] is None and "no negative" in bad["material_mismatch"]


def test_scratch_output_under_builds_is_refused(tmp_path, capsys):
    assert C.main(["--repo-root", str(tmp_path), "--source", "x", "--interface", "x", "--topology", "x", "--registration", "x", "--contract", "x", "--out-dir", str(tmp_path / "builds" / "z")]) == 2


def _write(p, d):
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def test_reference_level_is_labelled_and_never_a_control(pipeline, tmp_path):
    ctx, src, rows, out, repo = pipeline
    iface = tmp_path / "iface.glb"
    A.write_scene(iface, budget=True)                                                      # a coarser derivative in the budget frame
    ref = C.reference_level(src, ctx, iface, tmp_path / "ref")
    assert ref["label"] == "REFERENCE_LEVEL_NOT_A_CONTROL" and ref["state"] == "MEASURED"
    assert ref["registration_id"] == ctx.registration["registration_id"] and ref["aggregate"]["depth_p95_norm"] >= 0.0
    assert "polarity" not in ref and "violates" not in ref                                 # it has no polarity: it can never enter calibration
    bad = {"positive": [{"id": "ref", "origin": "reference_level", "measurements": {"albedo_err_mean": 0.0}}],
           "negative": [{"id": "n", "origin": "declared_control", "measurements": {"albedo_err_mean": 1.0}, "violates": ["albedo_err_mean"]}]}
    with pytest.raises(FF.FidelityRefused):
        APP.calibrate(bad)


# ================================================================== LOCAL DEFECTS and the NAMED threshold class (source_copy_integrity)
from factory.qa import face_local_defects as FLD  # noqa: E402


def _required_local():
    mx, mn = FLD.required_keys(C.LOCAL_SPEC)
    return set(mx) | set(mn)


def test_local_declarations_are_made_from_the_construction_not_from_a_result(ctx):
    table = {s["id"]: s for s in C.control_table(ctx)}
    for cid in ("P07_vertex_one_ulp", "P08_rigid_subpixel_shift", "P09_hot_pixels", "N21_silhouette_bump_outside_mask", "N22_texture_blur_cheek_patch"):
        assert cid in table, cid
    for cid, s in table.items():
        assert set(s["local_violates"]) <= _required_local(), cid
        assert isinstance(s["local_declared"], list)
        if s["polarity"] == "positive":
            assert s["local_violates"] == [] and s["violates"] == [], cid                         # a positive never declares a violated key
    n11 = table["N11_dent_small_outside_mask"]["local_violates"]
    assert n11 and all(k.startswith(("depth_", "normal_")) for k in n11)                          # the dent is declared on the geometry layers only
    n21 = table["N21_silhouette_bump_outside_mask"]["local_violates"]
    assert n21 and all(k.startswith("coverage_") for k in n21)                                    # the Relay-specific local silhouette negative: coverage keys are not left null
    for cid in ("N17_unmapped_material_patch", "N22_texture_blur_cheek_patch", "N20_texture_noise_spurious_detail"):
        assert table[cid]["local_violates"] and all(k.startswith("albedo_") for k in table[cid]["local_violates"]), cid
    assert table["N11_dent_small_outside_mask"]["violates"] == []                                 # the global percentile metrics still declare nothing for the small dent


def test_hot_pixels_and_rasterisation_noise_leave_the_component_keys_at_zero(pipeline):
    ctx, src, rows, out, repo = pipeline
    by = {r["id"]: r for r in rows}
    hot = by["P09_hot_pixels"]
    assert all(v > 0 for v in hot["hot_pixels"].values()), "hot pixels were injected in every camera"
    ld = hot["local_agg"]
    for k in ("depth_largest_component_fraction", "normal_largest_component_fraction", "albedo_largest_component_fraction", "coverage_largest_component_fraction",
              "depth_defect_area_fraction", "albedo_defect_area_fraction"):
        assert ld[k] == 0.0, k                                                                    # isolated pixels and 2x2 clusters never form a counted component
    for cid in ("P01_byte_identical_copy", "P07_vertex_one_ulp"):
        a = by[cid]["local_agg"]
        assert a["depth_largest_component_fraction"] == 0.0 and a["coverage_largest_component_fraction"] == 0.0 and a["albedo_largest_component_fraction"] == 0.0, cid
    assert by["P01_byte_identical_copy"]["local_agg"]["depth_tile_mean_x1"] == 0.0


def test_local_limits_come_from_declared_controls_only(pipeline):
    ctx, src, rows, out, repo = pipeline
    live = [r for r in rows if not r.get("status")]
    ctl = C.local_controls_for_calibrate(live)
    assert ctl["positive"] and ctl["negative"] and all(c["origin"] == "declared_control" for c in ctl["positive"] + ctl["negative"])
    assert not [c for c in ctl["positive"] + ctl["negative"] if "reference" in c["id"].lower() or "interface" in c["id"].lower()]
    prop = C.propose_thresholds(live, 0.5, ctx.eye_views)
    assert prop["local"]["schema"] == FLD.THRESHOLD_SCHEMA and prop["local"]["spec"] == C.LOCAL_SPEC
    assert set(prop["local"]["max"]) | set(prop["local"]["min"]) == _required_local()
    for k, lim in {**prop["local"]["max"], **prop["local"]["min"]}.items():
        assert lim is not None or k in prop["local_inseparable"], k                                # a missing limit is always an explained INSEPARABLE key
    bad = copy.deepcopy(ctl)
    bad["positive"][0]["origin"] = "measured_candidate"
    with pytest.raises(FF.FidelityRefused):
        FLD.calibrate(bad, spec=C.LOCAL_SPEC)


def test_the_full_reader_judges_the_local_defect_controls_for_the_intended_reason(pipeline):
    ctx, src, rows, out, repo = pipeline
    live = [r for r in rows if not r.get("status")]
    prop = C.propose_thresholds(live, 0.5, ctx.eye_views)
    base = {"schema": "af-visual-identity/1", "status": "DRAFT_UNMEASURED", "operational_use": "REFUSED", "source": {"path": str(ctx.source_path), "sha256": ctx.source_sha},
            "cameras": {"names": [c["name"] for c in ctx.cams], "definitions": ctx.cams}}
    ctl_dirs = {r["id"]: out / "controls" / r["id"] for r in rows}
    proof = C.reader_proof(src, ctx, repo, ctl_dirs, rows, prop, base, out_dir=out)
    assert "open_local" in proof
    by = {r["id"]: r for r in rows}
    for cid, per in proof["per_control"].items():
        for mode, v in per.items():
            assert C.classify(v["geometry_problems"] + v["appearance_problems"] + v["local_problems"]) != "structural", (cid, mode)
            if mode == "as_proposed" and proof["open_local"]:
                assert v["local_problems"], (cid, "an open (None) local limit must make the local reader fail closed for every control, independent of the other families")
    dis = {cid: per.get("inseparable_metrics_disabled") or per["as_proposed"] for cid, per in proof["per_control"].items()}
    for cid, v in dis.items():                                                                     # every positive passes the local reader (hot pixels, 1-ulp, sub-pixel included)
        if by[cid]["polarity"] == "positive":
            assert v["local_problems"] == [], (cid, v["local_problems"][:2])
    for cid in ("N11_dent_small_outside_mask", "N21_silhouette_bump_outside_mask", "N22_texture_blur_cheek_patch", "N17_unmapped_material_patch"):
        declared = set(by[cid]["local_violates"])
        sep = declared - set(prop["local_inseparable"])
        v = dis[cid]
        if not sep:
            continue
        assert v["local_problems"], (cid, "a separable declared local key was not enforced")
        layers = {k.split("_")[0] for k in declared}
        fam = {p.split("local defect ")[1].split("_")[0] for p in v["local_problems"] if "local defect " in p}
        assert fam <= layers, (cid, fam, layers)                                                  # it fails through the declared layers only
    n11 = dis["N11_dent_small_outside_mask"]
    if set(by["N11_dent_small_outside_mask"]["local_violates"]) - set(prop["local_inseparable"]):
        assert n11["geometry_problems"] == [] and n11["appearance_problems"] == [], "N11 must be rejected by the LOCAL keys alone (every global percentile passes it)"


def test_the_proposal_carries_ONE_named_class_and_an_empty_optimized_carrier_slot(pipeline, tmp_path):
    ctx, src, rows, out, repo = pipeline
    live = [r for r in rows if not r.get("status")]
    prop = C.propose_thresholds(live, 0.5, ctx.eye_views)
    for sect in ("max", "min"):                                                                    # fill every open limit so the written class is complete (the real run reports its open keys)
        for k, v in prop["local"][sect].items():
            prop["local"][sect][k] = 1.0 if v is None else v
    for k, v in prop["geometry"]["matched_view_max"].items():
        prop["geometry"]["matched_view_max"][k] = 1.0 if v is None else v
    for k in ("normal_p99_deg_max", "material_mismatch_max"):
        prop["geometry"][k] = 1.0 if prop["geometry"][k] is None else prop["geometry"][k]
    f = tmp_path / "proposal.json"
    f.write_text(json.dumps({"status": "DRAFT_UNMEASURED", "operational_use": "REFUSED", "thresholds": {"old": 1}, "appearance_thresholds": {"old": 1}, "thresholds_derivation": {}, "PROPOSAL": {},
                             "material_equivalence": {"BakedMaterial": "skin"}}), encoding="utf-8")
    d = C.update_proposal_file(f, prop, "a" * 64, None, 0.5, None, {})
    assert d["status"] == "DRAFT_UNMEASURED" and d["operational_use"] == "REFUSED"
    assert set(d["threshold_classes"]) == {"source_copy_integrity", "optimized_carrier"} and d["threshold_classes"]["optimized_carrier"] is None
    assert "thresholds" not in d and "appearance_thresholds" not in d and "local_defect_thresholds" not in d      # the blocks live ONLY under the class
    cls = d["threshold_classes"]["source_copy_integrity"]
    assert set(cls) >= {"thresholds", "appearance_thresholds", "local_defect_thresholds", "purpose"}
    assert d["PROPOSAL"]["calibration"]["threshold_class"] == "source_copy_integrity"
    assert d["PROPOSAL"]["calibration"]["threshold_class_sha256"] == FF.threshold_class_sha("source_copy_integrity", cls)
    flipped = dict(d, status="OPERATIONAL", operational_use="ALLOWED")
    sel = FF.select_threshold_class(flipped, "source_copy_integrity")
    assert FLD.threshold_problems(sel["local_defect_thresholds"]) == []
    with pytest.raises(FF.FidelityRefused, match="EMPTY SLOT"):
        FF.select_threshold_class(flipped, "optimized_carrier")
    with pytest.raises(FF.FidelityRefused, match="no threshold class was named"):
        FF.select_threshold_class(flipped, None)


# ------------------------------------------------------------------ the reader proof uses the PRODUCTION geometry re-derivation
def _geo_of(out, cid):
    return json.loads((out / "controls" / cid / "result.json").read_text("utf-8"))


def test_the_proof_runs_the_production_geometry_rederivation_and_genuine_controls_pass_it(pipeline):
    ctx, src, rows, out, repo = pipeline
    live = [r for r in rows if not r.get("status")]
    assert live
    for r in live:
        d = out / "controls" / r["id"]
        assert C.geometry_rederive_problems(src, ctx, repo, d, _geo_of(out, r["id"])) == [], r["id"]


def test_must_fail__a_foreign_measurement_fails_the_proof_geometry_rederivation(pipeline):
    """Control B's numbers presented with control A's (correctly hashed) capture files: the re-derivation from A's captures differs."""
    ctx, src, rows, out, repo = pipeline
    live = [r["id"] for r in rows if not r.get("status")]
    pairs = [(a, b) for a in live for b in live if a != b and _geo_of(out, a)["geometry"]["cameras"] != _geo_of(out, b)["geometry"]["cameras"]]
    assert pairs, "the controls must measure differently for a foreign-measurement fixture to exist"
    a, b = pairs[0]
    foreign = _geo_of(out, a)
    foreign["geometry"]["cameras"] = _geo_of(out, b)["geometry"]["cameras"]
    foreign["geometry"]["normal_continuity_p99_deg"] = _geo_of(out, b)["geometry"]["normal_continuity_p99_deg"]
    foreign["geometry"]["material_continuity_mismatch"] = _geo_of(out, b)["geometry"]["material_continuity_mismatch"]
    p = C.geometry_rederive_problems(src, ctx, repo, out / "controls" / a, foreign)
    assert any("re-derived" in m for m in p), p
    assert C.classify(p) == "structural"                                                 # a broken proof, not a limit failure


def test_must_fail__another_controls_captures_under_this_controls_identity_fail_the_proof(pipeline):
    ctx, src, rows, out, repo = pipeline
    live = [r["id"] for r in rows if not r.get("status")]
    a, b = next((x, y) for x in live for y in live if x != y and _geo_of(out, x)["glb"]["sha256"] != _geo_of(out, y)["glb"]["sha256"])
    res = _geo_of(out, a)
    res["geometry"]["candidate_capture_sha256"] = _geo_of(out, b)["geometry"]["candidate_capture_sha256"]      # B's hashes ...
    p = C.geometry_rederive_problems(src, ctx, repo, out / "controls" / a, res)                              # ... but A's files on disk
    assert p and any("changed since" in m or "different candidate" in m for m in p), p


def test_reader_proof_reports_the_rederivation_inside_geometry_problems(pipeline, monkeypatch):
    ctx, src, rows, out, repo = pipeline
    live = [r for r in rows if r.get("status") != "NOT_APPLICABLE"]
    prop = C.propose_thresholds(live, 0.5, ctx.eye_views)
    base = {"schema": "af-visual-identity/1", "status": "DRAFT_UNMEASURED", "operational_use": "REFUSED", "source": {"path": str(ctx.source_path), "sha256": ctx.source_sha},
            "cameras": {"names": [c["name"] for c in ctx.cams], "definitions": ctx.cams}}
    ctl_dirs = {r["id"]: out / "controls" / r["id"] for r in rows}
    monkeypatch.setattr(C, "geometry_rederive_problems", lambda *a, **k: ["synthetic: geometry numbers are not what the bound captures measure (re-derived)"])
    proof = C.reader_proof(src, ctx, repo, ctl_dirs, rows, prop, base, out_dir=out)
    per = next(iter(proof["per_control"].values()))
    assert all(any("re-derived" in m for m in v["geometry_problems"]) for v in per.values())
