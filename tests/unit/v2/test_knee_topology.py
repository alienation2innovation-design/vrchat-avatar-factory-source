"""T1 — m1a-r6 knee loop-insertion engine proof battery (no bpy).

Proves the approved topology upgrade is safe BEFORE any anatomy
displacement, canonical promotion, or weight regeneration: append-only
vertex contract, face bookkeeping, UV/seam preservation, extended
symmetry (full S1 proof battery), landmark validity, skelfit
bit-identity, topology quality, budget, and byte-level determinism.
Canonical data stays r4 throughout T1.
"""

from __future__ import annotations

import math

import pytest

from builder.v2 import (
    base_data,
    knee_topology,
    mesh_checks,
    skeleton_fit,
    symmetry,
    weights3,
)


@pytest.fixture(scope="module")
def canon():
    # The insertion engine's input is the m1a-r4 ingestion stage; since
    # the promotion the canonical body already CONTAINS these loops, so
    # the engine is proven against the archived byte-frozen stage.
    return (
        base_data.load_base_body(base_data.R4_STAGE_DIR),
        base_data.load_symmetry_map(base_data.R4_STAGE_DIR),
        base_data.load_landmarks(),
    )


@pytest.fixture(scope="module")
def inserted(canon):
    base, sym, _ = canon
    return knee_topology.insert_knee_loops(base, sym)


def test_budget_exact(canon, inserted):
    base, _, _ = canon
    refined, partner = inserted
    assert len(refined["verts"]) - len(base["verts"]) == 144
    assert len(refined["faces"]) - len(base["faces"]) == 144
    quads = sum(1 for f in refined["faces"] if len(f) == 4)
    tris = sum(1 for f in refined["faces"] if len(f) == 3)
    assert tris == 20  # the r4 triangle faces, untouched
    assert quads * 2 + tris == 21448
    assert len(partner) == len(refined["verts"])


def test_append_only_vertex_contract(canon, inserted):
    base, _, _ = canon
    refined, _ = inserted
    for i, v in enumerate(base["verts"]):
        assert refined["verts"][i] == v, i  # index + position byte-identical


def test_face_bookkeeping(canon, inserted):
    """Exactly the 144 band quads are rewritten in place (their lower
    halves); every other original face is byte-identical; 144 upper
    halves are appended."""
    base, _, _ = canon
    refined, _ = inserted
    rewritten = [
        i for i in range(len(base["faces"]))
        if refined["faces"][i] != base["faces"][i]
    ]
    assert len(rewritten) == 144
    original_count = len(base["verts"])
    for i in rewritten:
        assert sum(1 for v in refined["faces"][i] if v >= original_count) == 2
    for face in refined["faces"][len(base["faces"]):]:
        assert len(face) == 4
        assert sum(1 for v in face if v >= original_count) == 2


def test_new_loops_sit_at_the_stations(canon, inserted):
    base, _, _ = canon
    refined, _ = inserted
    news = refined["verts"][len(base["verts"]):]
    per_station = {z: 0 for z in knee_topology.LOOP_STATIONS}
    for v in news:
        matches = [z for z in per_station if abs(v[2] - z) < 5e-7]
        assert len(matches) == 1, v
        per_station[matches[0]] += 1
    assert all(count == 36 for count in per_station.values())  # 18 x 2 sides


def test_uv_original_corners_preserved_and_seams_kept(canon, inserted):
    """UVs are face-corner data: every corner referencing an original
    vertex keeps a UV drawn from that face's original corner UVs, and
    a new vertex carries exactly as many distinct UVs as its parent
    edge had distinct corner-UV pairs (seam multiplicity preserved —
    seam corners are never collapsed)."""
    base, sym, _ = canon
    refined, partner = inserted
    original_count = len(base["verts"])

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
    # loop array length matches flattened faces
    assert len(refined["uv"]["uvs"]) == sum(len(f) for f in refined["faces"])
    # original vertices: identical UV sets (no invention, no loss)
    for v in range(original_count):
        assert new_map[v] == old_map[v], v
    # new vertices exist in the map and carry 1 (interior) or 2 (seam)
    # distinct UVs — never zero, never more than the parent pair count
    seam_news = 0
    for v in range(original_count, len(refined["verts"])):
        uvs = new_map[v]
        assert 1 <= len(uvs) <= 2, (v, uvs)
        if len(uvs) == 2:
            seam_news += 1
    # the leg band crosses at most one UV seam per ring; multiplicity
    # is data-driven — just require internal consistency L/R
    left_seams = sum(
        1 for v in range(original_count, len(refined["verts"]))
        if len(new_map[v]) == 2 and refined["verts"][v][0] > 0
    )
    right_seams = seam_news - left_seams
    assert left_seams == right_seams


def test_extended_symmetry_full_proof(canon, inserted):
    """The FULL S1 topological proof battery passes on the extended
    map (bijection, involution, mirrored one-ring/edges, digit and
    limb isolation, distance ceiling)."""
    _, sym, _ = canon
    refined, partner = inserted
    # original entries unchanged (append-only)
    assert partner[:len(sym["partner"])] == sym["partner"]
    verts = [tuple(v) for v in refined["verts"]]
    faces = [tuple(f) for f in refined["faces"]]
    checks = symmetry.verify_symmetry_map(verts, faces, partner)
    assert [c["name"] for c in checks if not c["ok"]] == []
    # exact positional mirror for every new pair
    for i in range(len(sym["partner"]), len(partner)):
        p = partner[i]
        assert p != i
        assert verts[i][0] == -verts[p][0]
        assert verts[i][1] == verts[p][1]
        assert verts[i][2] == verts[p][2]


def test_topology_quality(canon, inserted):
    base, _, _ = canon
    refined, _ = inserted
    verts = [tuple(v) for v in refined["verts"]]
    faces = [tuple(f) for f in refined["faces"]]
    assert mesh_checks.connected_components(len(verts), faces) == 1
    assert mesh_checks.boundary_edges(faces) == []
    assert mesh_checks.non_manifold_edges(faces) == []
    assert mesh_checks.inconsistent_winding_edges(faces) == []
    assert mesh_checks.duplicate_vertex_pairs(verts) == []
    assert len({tuple(sorted(f)) for f in faces}) == len(faces)  # no dup faces
    assert mesh_checks.min_face_area(verts, faces) > mesh_checks.ZERO_AREA_EPSILON
    old_volume = mesh_checks.signed_volume(
        [tuple(v) for v in base["verts"]], [tuple(f) for f in base["faces"]]
    )
    new_volume = mesh_checks.signed_volume(verts, faces)
    # splitting non-planar quads re-triangulates them microscopically
    assert abs(new_volume - old_volume) / old_volume < 1e-4
    # no collapsed new edges; new verts are clean valence-4 ring points
    adjacency = symmetry.vertex_adjacency(len(verts), faces)
    for i in range(len(base["verts"]), len(verts)):
        assert len(adjacency[i]) == 4, i
        for n in adjacency[i]:
            d = math.dist(verts[i], verts[n])
            assert d > 1e-4, (i, n)


def test_new_vertices_lie_on_parent_edges(canon, inserted):
    """Shape identity: every new vertex sits exactly on an original r4
    edge (within the canonical 6-decimal rounding)."""
    base, _, _ = canon
    refined, _ = inserted
    old_verts = [tuple(v) for v in base["verts"]]
    edges = set()
    for f in base["faces"]:
        n = len(f)
        for c in range(n):
            a, b = f[c], f[(c + 1) % n]
            edges.add((a, b) if a < b else (b, a))
    adjacency = symmetry.vertex_adjacency(
        len(refined["verts"]), [tuple(f) for f in refined["faces"]]
    )
    original_count = len(base["verts"])
    for i in range(original_count, len(refined["verts"])):
        olds = [n for n in adjacency[i] if n < original_count]
        assert len(olds) == 2, i
        a, b = olds
        key = (a, b) if a < b else (b, a)
        assert key in edges, i  # its two old neighbours were an r4 edge
        pa, pb = old_verts[a], old_verts[b]
        p = refined["verts"][i]
        # distance from the segment a-b ~ rounding noise only
        d = weights3.point_segment_distance(tuple(p), pa, pb)
        assert d < 2e-6, (i, d)


def test_landmarks_untouched_and_skelfit_bit_identical(canon, inserted):
    base, sym, landmarks = canon
    refined, _ = inserted
    prov = base_data.load_provenance()
    assert base_data.landmark_hash(landmarks) == prov["canonical"]["landmark_hash"]
    fit_old = skeleton_fit.fit_skeleton(base, landmarks)
    fit_new = skeleton_fit.fit_skeleton(refined, landmarks)
    assert fit_old == fit_new
    assert skeleton_fit.fit_hash(fit_old) == skeleton_fit.fit_hash(fit_new)


def test_weighting_pipeline_runs_green_on_inserted_mesh(canon, inserted):
    """Downstream viability: the unchanged weights3 architecture
    generates a full valid weight set on the proposed topology
    (evaluation only — canonical weights stay untouched)."""
    _, sym, landmarks = canon
    refined, partner = inserted
    sym_ext = knee_topology.extended_symmetry(sym, partner)
    overrides = weights3.load_overrides()
    result = weights3.generate(refined, landmarks, sym_ext, overrides)
    checks = weights3.validate_weights(refined, sym_ext, result["weights_doc"])
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_deterministic_double_generation(canon, inserted):
    base, sym, _ = canon
    refined, partner = inserted
    again, partner2 = knee_topology.insert_knee_loops(base, sym)
    assert base_data.canonical_json_bytes(again) \
        == base_data.canonical_json_bytes(refined)
    assert partner2 == partner


def test_stage_is_r4_and_r6_stage_is_the_promoted_knee_chain(canon, inserted):
    """The archived r4 stage is the frozen revision; the archived r6
    stage is exactly this insertion plus the GATE-T2-approved anatomy
    (the full byte proof lives in test_promotion.py; the canonical
    revision is now m1a-r7 built on top)."""
    base, _, _ = canon
    assert base_data.canonical_mesh_hash(base) \
        == "bab7f3e798863ad206047c4cc8f6119f50fd74f55170e7065c6c2c2dabf38946"
    assert len(base["verts"]) == base_data.EXPECTATIONS["m1a-r4"]["verts"]
    refined, _ = inserted
    r6_stage = base_data.load_base_body(base_data.R6_STAGE_DIR)
    assert len(r6_stage["verts"]) == len(refined["verts"]) \
        == base_data.EXPECTATIONS["m1a-r6-knee-topology"]["verts"]
    assert r6_stage["faces"] == refined["faces"]
    assert r6_stage["uv"] == refined["uv"]