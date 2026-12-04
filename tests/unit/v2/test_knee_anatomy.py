"""K1 — m1a-r5 knee-anatomy candidate system (pure math, no bpy).

Proves the K1 machine contract for every candidate in the lineup:
byte-frozen candidate hashes, deterministic regeneration, exact
symmetry, out-of-ROI byte identity, topology/UV/order preservation,
seam smoothness, mesh quality, anatomical bounds, and the protected
skelfit-2.0.0 pivot. Also guards the frozen r4 source hash and the
approved-pivot literals against drift. Canonical promotion of a
candidate is K2, gated on GATE-K1 — nothing here touches production
artifacts.
"""

from __future__ import annotations

import math

import pytest

from builder.v2 import base_data, knee_anatomy, mesh_checks, skeleton_fit, symmetry

# The three K1 candidates, byte-frozen (any parameter/algorithm drift
# fails here and requires a conscious re-freeze + re-review).
CANDIDATE_HASHES = {
    "A_subtle": "ff88c1285a36d21eff5c38ffc2c10d70554e733c2bddea0baa2d0c5396e7c24c",
    "B_balanced": "a731ac8b75756f12601f3878cdba74abbdfc30ae777793569d2585b57ddef6f7",
    "C_pronounced": "29386dc13cca0a0c5dc6482a2d2cdce0a01a8fff03515d26a7382c7cc4f63d65",
}


@pytest.fixture(scope="module")
def canon():
    # K1 operated on the r4 revision; since the m1a-r6 promotion that
    # geometry lives as the archived ingestion stage (byte-frozen).
    base = base_data.load_base_body(base_data.R4_STAGE_DIR)
    sym = base_data.load_symmetry_map(base_data.R4_STAGE_DIR)
    landmarks = base_data.load_landmarks()
    return base, sym, landmarks


@pytest.fixture(scope="module")
def candidates(canon):
    base, sym, _ = canon
    return {
        name: knee_anatomy.candidate_geometry(base, sym, name)
        for name in knee_anatomy.CANDIDATES
    }


def test_r4_source_is_the_frozen_revision(canon):
    base, _, _ = canon
    assert base_data.canonical_mesh_hash(base) \
        == knee_anatomy.R4_CANONICAL_MESH_HASH


def test_approved_pivot_literals_match_the_live_fit(canon):
    base, _, landmarks = canon
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    assert tuple(layout["bones"]["LowerLeg.L"]["head"]) \
        == knee_anatomy.APPROVED_PIVOT_L


def test_candidate_hashes_are_frozen(canon, candidates):
    for name, cand in candidates.items():
        assert base_data.canonical_mesh_hash(cand) == CANDIDATE_HASHES[name], name


def test_candidates_regenerate_deterministically(canon, candidates):
    base, sym, _ = canon
    for name in knee_anatomy.CANDIDATES:
        again = knee_anatomy.candidate_geometry(base, sym, name)
        assert base_data.canonical_json_bytes(again) \
            == base_data.canonical_json_bytes(candidates[name]), name


def test_topology_uv_order_untouched(canon, candidates):
    base, _, _ = canon
    for name, cand in candidates.items():
        assert len(cand["verts"]) == len(base["verts"]), name
        assert cand["faces"] == base["faces"], name
        assert cand["uv"] == base["uv"], name
        faces = [tuple(f) for f in cand["faces"]]
        assert mesh_checks.topology_hash(faces) == base_data.SOURCE_L0_TOPOLOGY_HASH


def test_out_of_roi_vertices_byte_identical(canon, candidates):
    base, _, _ = canon
    for name, cand in candidates.items():
        for i, (a, b) in enumerate(zip(base["verts"], cand["verts"])):
            if a == b:
                continue
            # a moved vertex must lie inside the per-side ROI (checked
            # on its ORIGINAL position)
            assert abs(a[0]) >= knee_anatomy.ROI_SIDE_MIN_ABS_X, (name, i)
            assert knee_anatomy.ROI_Z_MIN < a[2] < knee_anatomy.ROI_Z_MAX, (name, i)


def test_exact_bilateral_symmetry(canon, candidates):
    _, sym, _ = canon
    partner = sym["partner"]
    for name, cand in candidates.items():
        verts = [tuple(v) for v in cand["verts"]]
        for i, p in enumerate(partner):
            assert verts[i][0] == -verts[p][0], (name, i)
            assert verts[i][1] == verts[p][1], (name, i)
            assert verts[i][2] == verts[p][2], (name, i)


def test_no_centerline_vertices_in_roi(canon, candidates):
    base, sym, _ = canon
    partner = sym["partner"]
    for name, cand in candidates.items():
        moved = [i for i, (a, b) in enumerate(zip(base["verts"], cand["verts"]))
                 if a != b]
        assert moved, name  # the refinement actually does something
        assert all(partner[i] != i for i in moved), name


def test_roi_boundary_is_smooth(canon, candidates):
    """No displacement seams: the displacement difference across any
    edge stays under a bound scaled to the candidate's amplitude
    (loops are ~24-27 mm apart; the lobes are smoothstep-shaped)."""
    base, _, _ = canon
    faces = [tuple(f) for f in base["faces"]]
    adjacency = symmetry.vertex_adjacency(len(base["verts"]), faces)
    for name, cand in candidates.items():
        disp = {}
        for i, (a, b) in enumerate(zip(base["verts"], cand["verts"])):
            if a != b:
                disp[i] = tuple(b[k] - a[k] for k in range(3))
        worst = 0.0
        for i, d in disp.items():
            for n in adjacency[i]:
                dn = disp.get(n, (0.0, 0.0, 0.0))
                delta = math.sqrt(sum((d[k] - dn[k]) ** 2 for k in range(3)))
                worst = max(worst, delta)
        amplitude = max(knee_anatomy.CANDIDATES[name].values())
        assert worst <= amplitude * 1.05, (name, worst)


def test_mesh_quality_preserved(canon, candidates):
    base, _, _ = canon
    faces = [tuple(f) for f in base["faces"]]
    base_volume = mesh_checks.signed_volume(
        [tuple(v) for v in base["verts"]], faces
    )
    for name, cand in candidates.items():
        verts = [tuple(v) for v in cand["verts"]]
        assert all(math.isfinite(c) for v in verts for c in v), name
        smallest = mesh_checks.min_face_area(verts, faces)
        assert smallest > mesh_checks.ZERO_AREA_EPSILON, name
        volume = mesh_checks.signed_volume(verts, faces)
        assert volume > 0.0, name
        # local knee lobes may only nudge total volume slightly
        assert abs(volume - base_volume) / base_volume < 0.01, name


def test_approved_pivot_is_preserved(canon, candidates):
    """The R1-approved absolute knee pivot must remain valid on every
    candidate: the recomputed skelfit pivot moves < 2 mm and the
    approved pivot's depth fraction stays inside the anatomical
    window. A violation is a hard STOP, never a silent refit."""
    _, _, landmarks = canon
    lo, hi = knee_anatomy.PIVOT_FRACTION_WINDOW
    for name, cand in candidates.items():
        meas = knee_anatomy.knee_measurements(cand, landmarks)
        assert meas["recomputed_pivot_shift_mm"] \
            <= knee_anatomy.PIVOT_TOLERANCE_M * 1000, name
        assert lo <= meas["approved_pivot_depth_fraction"] <= hi, name


def test_anatomy_moves_in_the_intended_direction(canon, candidates):
    """Monotone lineup: patellar prominence and condylar fullness grow
    subtle -> balanced -> pronounced, and every candidate improves on
    the r4 tube (production-standard bounds, not VRChat requirements)."""
    base, _, landmarks = canon
    r4 = knee_anatomy.knee_measurements(base, landmarks)
    front = {"r4": r4["stations"]["patella_478"]["front_y"]}
    ml = {"r4": r4["stations"]["condyle_451"]["ml"]}
    for name, cand in candidates.items():
        meas = knee_anatomy.knee_measurements(cand, landmarks)
        front[name] = meas["stations"]["patella_478"]["front_y"]
        ml[name] = meas["stations"]["condyle_451"]["ml"]
    # patellar front extends forward (more negative), in order
    assert front["r4"] > front["A_subtle"] > front["B_balanced"] > front["C_pronounced"]
    # but never cartoonish (< 12 mm added prominence)
    assert front["r4"] - front["C_pronounced"] <= 12.0
    # condylar ML grows in order
    assert ml["r4"] < ml["A_subtle"] < ml["B_balanced"] < ml["C_pronounced"]


def test_unknown_candidate_rejected(canon):
    base, sym, _ = canon
    with pytest.raises(ValueError, match="unknown knee candidate"):
        knee_anatomy.candidate_geometry(base, sym, "D_extreme")


def test_landmark_and_symmetry_bytes_untouched(canon):
    """The refinement writes geometry only: the committed landmark
    index sets and symmetry map keep their frozen hashes."""
    base, sym, landmarks = canon
    prov = base_data.load_provenance(base_data.R4_STAGE_DIR)
    assert base_data.landmark_hash(landmarks) == prov["canonical"]["landmark_hash"]
    assert base_data.symmetry_map_hash(sym) == prov["canonical"]["symmetry_map_hash"]
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]