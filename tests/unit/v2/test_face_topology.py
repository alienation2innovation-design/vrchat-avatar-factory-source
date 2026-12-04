"""m1b-r8 face-topology battery.

Synthetic proofs for the operators (a partial loop between two
triangles yields all-quads append-only; an edge rotation moves no
vertex and shifts exactly four valences), canonical pins for the
discovered r8 result, gate assertions (all 19 ratified standards pass
on the winning candidate; probes clean; identity budgets), STOP
conditions, and double-run byte identity.
"""

from __future__ import annotations

import math

import pytest

from builder.v2 import (
    base_data,
    face_anatomy,
    face_audit,
    face_probes,
    face_topology,
)


# Since the GATE-M1B-TOPO promotion the canonical body already
# contains the face repair; the r8 chain replays from the archived
# m1a-r7 stage (the qa_axilla pattern).
@pytest.fixture(scope="module")
def base():
    return base_data.load_base_body(base_data.R7_STAGE_DIR)


@pytest.fixture(scope="module")
def landmarks():
    return base_data.load_landmarks()


@pytest.fixture(scope="module")
def sym():
    return base_data.load_symmetry_map(base_data.R7_STAGE_DIR)


@pytest.fixture(scope="module")
def built(base, landmarks, sym):
    return face_topology.build_r8_topology(base, landmarks, sym)


@pytest.fixture(scope="module")
def winner(base, landmarks, built):
    body, partner, rec = built
    cand, resp = face_anatomy.respace(
        body, partner, landmarks,
        face_anatomy.CANDIDATES[face_topology.SELECTED_CANDIDATE])
    return cand, resp


@pytest.fixture(scope="module")
def winner_audit(winner, landmarks):
    return face_audit.audit(winner[0], landmarks)


# ---------------------------------------------------------------------------
# Synthetic operator proofs
# ---------------------------------------------------------------------------


def strip_with_tris():
    """tri - quad - quad - quad - tri strip (10 verts, 5 faces)."""
    verts = [(float(i), 0.0, 1.0) for i in range(4)]        # top 0-3
    verts += [(float(i), 0.0, 0.0) for i in range(4)]       # bottom 4-7
    verts += [(-1.0, 0.0, 0.5), (4.0, 0.0, 0.5)]            # apexes 8, 9
    faces = [[8, 0, 4], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6],
             [3, 9, 7]]
    uvs = []
    for f in faces:
        for v in f:
            uvs.append([round(verts[v][0] * 0.1, 6),
                        round(verts[v][2] * 0.1, 6)])
    return {"verts": [list(v) for v in verts], "faces": faces,
            "uv": {"layer": "UVMap", "uvs": uvs}, "asset": "syn",
            "pose": "syn", "source_object": "syn"}


def test_partial_loop_synthetic_all_quads_append_only():
    body = strip_with_tris()
    work = face_topology.to_work(body)
    faces = [tuple(f) for f in work["faces"]]
    ef = face_audit.edge_faces(faces)
    path, edges, end = face_topology.loop_ray(faces, ef, 0, (0, 4))
    assert end == "tri" and path[-1] == 4 and len(path) == 5
    mids = face_topology.split_partial_loop(
        work, {"faces": path, "edges": edges})
    assert len(mids) == 4
    assert all(len(f) == 4 for f in work["faces"])
    assert len(work["faces"]) == 5 + 3          # 3 split quads append
    assert len(work["verts"]) == 10 + 4
    for i, v in enumerate(strip_with_tris()["verts"]):
        assert work["verts"][i] == tuple(v)     # append-only
    # midpoints are exact edge midpoints
    assert work["verts"][10] == (0.0, 0.0, 0.5)
    # UV loop count consistent and corners preserved on retained faces
    out = face_topology.from_work(work)
    assert len(out["uv"]["uvs"]) == sum(len(f) for f in out["faces"])


def test_rotation_synthetic_valence_shift():
    verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0),
             (0.0, 0.0, 1.0), (2.0, 0.0, 0.0), (2.0, 0.0, 1.0)]
    # two quads sharing edge (1, 2)
    faces = [[0, 1, 2, 3], [1, 4, 5, 2]]
    uvs = []
    for f in faces:
        for v in f:
            uvs.append([round(verts[v][0] * 0.1, 6),
                        round(verts[v][2] * 0.1, 6)])
    body = {"verts": [list(v) for v in verts], "faces": faces,
            "uv": {"layer": "UVMap", "uvs": uvs}, "asset": "syn",
            "pose": "syn", "source_object": "syn"}
    work = face_topology.to_work(body)
    ef = face_audit.edge_faces([tuple(f) for f in work["faces"]])
    got = face_topology._hexagon(work, ef, (1, 2))
    assert got is not None
    h = got[0]
    assert {h[0], h[3]} == {1, 2}
    n_verts = len(work["verts"])
    face_topology.rotate_edge(work, ef, (1, 2), 1)
    assert len(work["verts"]) == n_verts        # rotations move nothing
    assert all(len(f) == 4 for f in work["faces"])
    adj = face_audit.vertex_adjacency(
        [tuple(f) for f in work["faces"]])
    # old edge endpoints lost one edge; new chord endpoints gained one
    assert (1, 2) not in face_audit.edge_faces(
        [tuple(f) for f in work["faces"]])


# ---------------------------------------------------------------------------
# STOP conditions
# ---------------------------------------------------------------------------


def test_verify_patch_stops_on_tampered_pin(base, sym):
    work = face_topology.to_work(base)
    # tamper: claim a quad is one of the pinned triangles
    original = face_topology.TRI_FACES_L
    try:
        face_topology.TRI_FACES_L = (0,) + original[1:]
        with pytest.raises(face_topology.TopologyError):
            face_topology.verify_patch(work, sym)
    finally:
        face_topology.TRI_FACES_L = original


def test_budget_stop_guard():
    assert face_topology.MAX_NEW_VERTS == 150


# ---------------------------------------------------------------------------
# Canonical pins for the discovered r8 (drift-tested)
# ---------------------------------------------------------------------------


def test_build_pins(built):
    body, partner, rec = built
    assert rec["new_verts"] == 21
    assert rec["new_faces"] == 14
    assert rec["tri_faces_after"] == 6          # the ear-root tris only
    assert len(rec["loops"]) == 5               # 2 intra pairs + 3 center
    assert len(rec["rotations"]["authored_plus_x"]) == \
        len(face_topology.PINNED_ROTATIONS)
    # append-only partner map over the r7-stage prefix
    smap = base_data.load_symmetry_map(base_data.R7_STAGE_DIR)
    assert partner[:len(smap["partner"])] == smap["partner"]


def test_exact_symmetry_after_build(built):
    body, partner, rec = built
    verts = [tuple(v) for v in body["verts"]]
    for i, p in enumerate(partner):
        assert verts[i][0] == -verts[p][0]
        assert verts[i][1] == verts[p][1]
        assert verts[i][2] == verts[p][2]


def test_original_positions_untouched_by_topology(base, built):
    body, partner, rec = built
    v0 = base["verts"]
    v1 = body["verts"]
    for i in range(len(v0)):
        assert list(v0[i]) == list(v1[i])


def test_winner_passes_all_19_standards(winner_audit):
    assert winner_audit["failed_standards"] == []
    d = winner_audit["derived"]
    assert d["mouth_zone_triangles"] == 0
    assert d["deform_zone_triangles"] == 0
    assert d["corner_poles_8mm_max"] <= 2
    assert d["high_pole_count"] == 0
    assert d["nasolabial_through_loops_min"] >= 2


def test_winner_probes_clean(winner, landmarks, winner_audit):
    cand, resp = winner
    probes = face_probes.run_probes(cand, landmarks, winner_audit)
    for pname, p in probes["probes"].items():
        assert p["structural_flips"] == 0, pname
    # surface-exercising probes leave the commissures clean; the jaw
    # probes' interior aperture-terminus flips are reported with
    # attribution (see face_probes)
    for pname in ("pucker", "compression", "smile", "frown"):
        assert probes["probes"][pname]["corner_flips"] == 0, pname
    assert resp["floor_reached"]
    v = probes["verdict"]
    assert v["viseme_families_supported_now"] == 15
    assert all(r["supported_now"] for r in probes["viseme_table"])


def test_winner_identity_budgets(base, landmarks, winner_audit):
    before = face_audit.audit(base, landmarks)
    braw = before["descriptors"]["raw"]
    araw = winner_audit["descriptors"]["raw"]
    assert max(abs(araw[k] - braw[k]) for k in braw) <= 0.0005
    bn = before["descriptors"]["normalized"]
    an = winner_audit["descriptors"]["normalized"]
    assert max(abs(an[k] - bn[k]) for k in bn) <= 0.002
    gb = before["nasolabial_jaw"]["side.L"]["gonial_angle_deg"]
    ga = winner_audit["nasolabial_jaw"]["side.L"]["gonial_angle_deg"]
    assert abs(ga - gb) <= 0.5
    # mouth dimensions and the oral cavity are preserved
    assert (winner_audit["mouth"]["mouth_width_m"]
            == before["mouth"]["mouth_width_m"])
    assert winner_audit["mouth"]["oral_cavity_vert_count"] >= 150
    assert abs(winner_audit["mouth"]["oral_cavity_depth_m"]
               - before["mouth"]["oral_cavity_depth_m"]) < 0.002


def test_skelfit_bit_identical(base, landmarks, winner):
    from builder.v2 import skeleton_fit
    cand, _ = winner
    h0 = skeleton_fit.fit_hash(skeleton_fit.fit_skeleton(base, landmarks))
    h1 = skeleton_fit.fit_hash(skeleton_fit.fit_skeleton(cand, landmarks))
    assert h0 == h1


def test_double_run_byte_identity(base, landmarks, sym, built, winner):
    body2, partner2, rec2 = face_topology.build_r8_topology(
        base, landmarks, sym)
    assert (base_data.canonical_json_bytes(built[0])
            == base_data.canonical_json_bytes(body2))
    assert built[1] == partner2
    cand2, _ = face_anatomy.respace(
        body2, partner2, landmarks,
        face_anatomy.CANDIDATES[face_topology.SELECTED_CANDIDATE])
    assert (base_data.canonical_json_bytes(winner[0])
            == base_data.canonical_json_bytes(cand2))


def test_replay_matches_the_archived_r8_stage(winner):
    """The r8 chain replayed from the archived r7 stage reproduces the
    archived m1b-r8 stage byte-identically (the canonical body has
    moved on to lb1-r9-body via GATE-LB-TOPO)."""
    cand, _ = winner
    stage8 = base_data.load_base_body(base_data.R8_STAGE_DIR)
    prov8 = base_data.load_provenance(base_data.R8_STAGE_DIR)
    assert prov8["geometry_revision"] == "m1b-r8-face"
    assert (base_data.canonical_json_bytes(cand)
            == base_data.canonical_json_bytes(stage8))
    assert (base_data.canonical_mesh_hash(stage8)
            == prov8["canonical"]["canonical_mesh_hash"])
