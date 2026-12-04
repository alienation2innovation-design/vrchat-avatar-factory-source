"""m1a-r7 slice 1 — axilla topology + rest-reserve proof battery (no bpy).

Proves the proposed axilla upgrade is safe BEFORE any promotion:
append-only insertion contract, band-structure STOP checks, UV/seam
preservation, extended-symmetry full proof, skelfit bit-identity
(insertion AND anatomy — landmark vertices are never displaced),
candidate determinism/mirroring/ROI bounds, the measured mask-safety
cliff guard, the r7-recess weight profile, frozen thresholds, and the
permanent axilla-web regression metric. Canonical data stays r6."""

from __future__ import annotations

import json
import math

import pytest

from builder.v2 import (
    axilla_anatomy,
    axilla_topology,
    base_data,
    deform_checks,
    poses,
    skeleton_fit,
    symmetry,
    tpose_calibration,
    weights3,
)


@pytest.fixture(scope="module")
def canon():
    # the axilla engine's input is the m1a-r6 stage; since the r7
    # promotion the canonical body already CONTAINS these rings, so the
    # engine is proven against the archived byte-frozen stage.
    return (
        base_data.load_base_body(base_data.R6_STAGE_DIR),
        base_data.load_symmetry_map(base_data.R6_STAGE_DIR),
        base_data.load_landmarks(),
    )


@pytest.fixture(scope="module")
def layout(canon):
    base, _, landmarks = canon
    return skeleton_fit.fit_skeleton(base, landmarks)


@pytest.fixture(scope="module")
def inserted(canon):
    base, sym, _ = canon
    return axilla_topology.insert_axilla_loops(base, sym)


@pytest.fixture(scope="module")
def deep(canon, inserted, layout):
    _, _, landmarks = canon
    refined, partner = inserted
    return axilla_anatomy.candidate(refined, partner, "deep", landmarks, layout)


def test_budget_and_append_only(canon, inserted):
    base, _, _ = canon
    refined, partner = inserted
    assert len(refined["verts"]) - len(base["verts"]) == 120
    assert len(refined["faces"]) - len(base["faces"]) == 120
    tris = sum(1 for f in refined["faces"] if len(f) == 3)
    quads = sum(1 for f in refined["faces"] if len(f) == 4)
    assert tris == 20 and quads * 2 + tris == 21688
    for i, v in enumerate(base["verts"]):
        assert refined["verts"][i] == v, i
    stage_sym = base_data.load_symmetry_map(base_data.R6_STAGE_DIR)
    assert partner[: len(base["verts"])] == stage_sym["partner"]


def test_face_bookkeeping_and_uv_corners(canon, inserted):
    base, _, _ = canon
    refined, _ = inserted
    n_orig_faces = len(base["faces"])
    rewritten = [i for i in range(n_orig_faces)
                 if refined["faces"][i] != base["faces"][i]]
    # band-0 first ring + band-1 ring rewrite original quads (2 bands x
    # 20 quads x 2 sides); the SECOND band-0 ring splits faces appended
    # by the first, so only 80 ORIGINAL faces are touched — every other
    # original face is byte-identical.
    assert len(rewritten) == 80
    assert len(refined["uv"]["uvs"]) == sum(len(f) for f in refined["faces"])

    def corner_uv_map(body):
        out: dict[int, set] = {}
        cursor = 0
        for face in body["faces"]:
            for c, v in enumerate(face):
                out.setdefault(v, set()).add(tuple(body["uv"]["uvs"][cursor + c]))
            cursor += len(face)
        return out

    old_map = corner_uv_map(base)
    new_map = corner_uv_map(refined)
    for v in range(len(base["verts"])):
        assert new_map[v] == old_map[v], v
    for v in range(len(base["verts"]), len(refined["verts"])):
        assert 1 <= len(new_map[v]) <= 2, v


def test_extended_symmetry_full_proof(canon, inserted):
    _, sym, _ = canon
    refined, partner = inserted
    verts = [tuple(v) for v in refined["verts"]]
    faces = [tuple(f) for f in refined["faces"]]
    checks = symmetry.verify_symmetry_map(verts, faces, partner)
    assert [c["name"] for c in checks if not c["ok"]] == []
    for i in range(len(sym["partner"]), len(partner)):
        p = partner[i]
        assert p != i
        assert verts[i][0] == -verts[p][0]
        assert verts[i][1] == verts[p][1]
        assert verts[i][2] == verts[p][2]


def test_skelfit_bit_identical_after_insertion_and_anatomy(canon, inserted,
                                                          deep, layout):
    _, _, landmarks = canon
    refined, _ = inserted
    assert skeleton_fit.fit_skeleton(refined, landmarks) == layout
    # the anatomy NEVER displaces landmark vertices -> hard identity
    assert skeleton_fit.fit_skeleton(deep, landmarks) == layout


def test_candidates_deterministic_mirrored_roi_bounded(canon, inserted, layout):
    _, _, landmarks = canon
    refined, partner = inserted
    protected = set()
    for indices in landmarks["sets"].values():
        protected.update(indices)
    for name in axilla_anatomy.CANDIDATES:
        cand = axilla_anatomy.candidate(refined, partner, name, landmarks, layout)
        again = axilla_anatomy.candidate(refined, partner, name, landmarks, layout)
        assert base_data.canonical_json_bytes(again) \
            == base_data.canonical_json_bytes(cand)
        assert cand["faces"] == refined["faces"]
        assert cand["uv"] == refined["uv"]
        verts = [tuple(v) for v in cand["verts"]]
        for i, p in enumerate(partner):
            assert verts[i][0] == -verts[p][0]
            assert verts[i][1] == verts[p][1]
            assert verts[i][2] == verts[p][2]
        moved = [i for i in range(len(verts))
                 if cand["verts"][i] != refined["verts"][i]]
        assert moved
        for i in moved:
            assert i not in protected, i
    with pytest.raises(ValueError):
        axilla_anatomy.candidate(refined, partner, "extreme", landmarks, layout)


def test_deterministic_double_insertion(canon, inserted):
    base, sym, _ = canon
    refined, partner = inserted
    again, partner2 = axilla_topology.insert_axilla_loops(base, sym)
    assert base_data.canonical_json_bytes(again) \
        == base_data.canonical_json_bytes(refined)
    assert partner2 == partner


def test_deep_candidate_is_mask_safe_and_threshold_green(canon, inserted,
                                                         deep, layout):
    """The measured cliff: an 11 mm scoop flips the armpit geodesic
    mask cuts (hand weights change, the fist breaks). The 'deep' 10 mm
    candidate must stay strictly mask-safe: every protected-region
    original vertex keeps byte-identical weights, and the fist / knee /
    shoulder poses stay inside the frozen thresholds with the r7-recess
    profile."""
    base, _, landmarks = canon
    _, partner = inserted
    sym_ext = axilla_topology.extended_symmetry(
        base_data.load_symmetry_map(), partner)
    overrides = weights3.load_overrides()
    res = weights3.generate(deep, landmarks, sym_ext, overrides,
                            axilla_profile="r7-recess")
    checks = weights3.validate_weights(deep, sym_ext, res["weights_doc"])
    assert [c["name"] for c in checks if not c["ok"]] == []
    constants = res["provenance_doc"]["generator"]["constants"]
    assert constants["axilla_profile"] == "r7-recess"
    # the byte-identity baseline is the ARCHIVED r8-era weights: the
    # canonical lb1-r9 weights additionally carry the measured
    # torso/leg smoothing halo of the body reinforcement rings, which
    # the r7-era regeneration this test performs legitimately predates
    canon_w = json.loads(
        (base_data.R8_STAGE_DIR / "weights.json").read_text())["weights"]
    w = res["weights_doc"]["weights"]
    prov = res["provenance_doc"]["vertices"]
    protected_regions = ("hand", "digit", "head", "leg", "foot", "toes", "crotch")
    # since the m1b-r8 promotion the r8-era weights carry the
    # measured mouth smoothing halo (<= 0.005 per-bone Head/Neck
    # redistribution around the repaired mouth patch); the r7-era
    # regeneration this test performs legitimately differs there, so
    # the byte-identity contract applies OUTSIDE that halo
    mouth_c = (0.0, -0.146259, 1.46455)  # the measured r7 seam point
    for i in range(len(base["verts"])):
        if any(t in prov[i]["region"] for t in protected_regions):
            p = base["verts"][i]
            if math.dist(p, mouth_c) < 0.100:
                continue
            assert w[i] == canon_w[i], (i, prov[i]["region"])
    verts = [tuple(v) for v in deep["verts"]]
    faces = [tuple(f) for f in deep["faces"]]
    edges = deform_checks.edge_list(faces)
    matrix = {p["name"]: p for p in poses.expand_poses()}
    th = deform_checks.THRESHOLDS
    for pose_name in ("hand_fist.L", "knee_bend_max.L",
                      "shoulder_overhead_raise.L", "deep_crouch"):
        mats = deform_checks.pose_bone_matrices(
            layout, matrix[pose_name]["rotations"])
        d = deform_checks.skin_vertices(verts, w, mats)
        m = deform_checks.deformation_metrics(verts, d, faces, edges)
        assert m["max_edge_stretch"] < th["max_edge_stretch"]["fail"], pose_name
    # approved shoulder envelope stays green with the recess profile
    mats = deform_checks.pose_bone_matrices(
        layout, matrix["shoulder_overhead_raise.L"]["rotations"])
    d = deform_checks.skin_vertices(verts, w, mats)
    m = deform_checks.deformation_metrics(verts, d, faces, edges)
    assert m["max_edge_stretch"] <= 2.7


# The T-pose axilla-web defect measured on the r6 canonical before the
# axilla gate (the rejected membrane) — the frozen regression baseline.
R6_WEB_BASELINE_MAX_M = 0.0573


def test_web_metric_regression():
    """The permanent instrumentation: the promoted canonical (r7 body +
    r7-recess weights + tpose-calibration-1.1.0) stays measurably below
    the frozen r6 membrane baseline, mirror-consistently."""
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    canon_w = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text())["weights"]
    cal = tpose_calibration.load_calibration()
    rot = tpose_calibration.pose_rotations(cal)
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    d = deform_checks.skin_vertices(
        verts, canon_w, deform_checks.pose_bone_matrices(layout, rot))
    web = deform_checks.axilla_web_metric(verts, d, faces, layout)
    assert web["samples"] > 0
    assert web["max_web_m"] < R6_WEB_BASELINE_MAX_M - 0.002
    web_r = deform_checks.axilla_web_metric(verts, d, faces, layout, ".R")
    assert web_r["max_web_m"] == pytest.approx(web["max_web_m"], abs=1e-9)


def test_stage_is_r6_and_r7_stage_is_the_promoted_chain(canon, deep):
    """The archived stage is the frozen r6 revision; the archived
    m1a-r7 stage is exactly the axilla chain applied to it (the full
    byte proof lives in test_promotion.py; the canonical body has
    moved on to m1b-r8-face)."""
    base, _, _ = canon
    assert len(base["verts"]) == 10726
    assert base_data.canonical_mesh_hash(base) \
        == "2396bcde7b62cfe4e126fafae55b405f87f5a9c2f617dec671c636bc482f2814"
    r7_stage = base_data.load_base_body(base_data.R7_STAGE_DIR)
    assert len(r7_stage["verts"]) \
        == base_data.EXPECTATIONS["m1a-r7-axilla"]["verts"] == 10846
    assert r7_stage["verts"] == deep["verts"]
    assert r7_stage["faces"] == deep["faces"]
    assert r7_stage["uv"] == deep["uv"]
    with pytest.raises(ValueError):
        weights3.generate(base, base_data.load_landmarks(),
                          base_data.load_symmetry_map(),
                          weights3.load_overrides(),
                          axilla_profile="r8-nope")
