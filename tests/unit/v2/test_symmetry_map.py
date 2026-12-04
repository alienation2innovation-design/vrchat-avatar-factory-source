"""S1 symmetry map: the frozen pairing contract and its full proof.

The committed symmetry_map.json is the permanent contract for mirrored
weights and mirrored morph targets — every topological property the S1
hard gate demanded is re-proven here on each test run, plus negative
tests that show the verifier actually catches corrupted maps.
"""

from __future__ import annotations

import pytest

from builder.v2 import base_data, mesh_checks, symmetry


@pytest.fixture(scope="module")
def data():
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    return base, sym, verts, faces


def test_full_topological_proof_passes(data):
    _, sym, verts, faces = data
    checks = symmetry.verify_symmetry_map(verts, faces, sym["partner"])
    assert [c["name"] for c in checks if not c["ok"]] == []
    names = {c["name"] for c in checks}
    # every proof obligation from the S1 gate is actually present
    assert {
        "no_unmatched_vertices",
        "bijection",
        "involution",
        "max_pair_distance_within_10mm",
        "opposite_side_pairing",
        "centerline_self_pairs_legitimate",
        "matching_vertex_valence",
        "mirrored_one_ring_topology",
        "mirrored_edges_exist",
        "no_cross_finger_pairing",
        "digit_ball_correspondence",
        "digit_balls_disjoint",
        "no_cross_limb_pairing",
    } <= names


def test_map_is_an_exact_mirror_involution(data):
    _, sym, verts, _ = data
    partner = sym["partner"]
    assert len(partner) == len(verts)
    assert sorted(partner) == list(range(len(verts)))  # bijection
    for i, p in enumerate(partner):
        assert partner[p] == i  # involution
        xi, yi, zi = verts[i]
        xp, yp, zp = verts[p]
        assert xi == -xp and yi == yp and zi == zp  # exact bilateral symmetry


def test_recorded_seed_statistics_respect_the_hard_cap(data):
    _, sym, _, _ = data
    assert sym["hard_max_pair_distance_mm"] == 10.0
    assert 0.0 < sym["max_seed_pair_distance_mm"] < 10.0
    assert 0.0 < sym["max_symmetrization_movement_mm"] < 5.0
    assert sym["self_pair_count"] == 168


def test_symmetrization_preserved_topology(data):
    base, _, _, faces = data
    assert mesh_checks.topology_hash(faces) == base_data.R9_TOPOLOGY_HASH


def test_extension_record_is_present(data):
    """The promoted map records its append-only extension chain: the
    r4-stage entries survive verbatim, the r6 knee block added 144,
    the r7 axilla block added 120, the r8 face block added 21 (with
    three self-paired centerline loop midpoints), and the r9 body
    block added 344 (with 8 self-paired torso centreline midpoints)."""
    _, sym, _, _ = data
    assert sym["extended"]["revision"] == base_data.CANONICAL_REVISION
    r4_sym = base_data.load_symmetry_map(base_data.R4_STAGE_DIR)
    r6_sym = base_data.load_symmetry_map(base_data.R6_STAGE_DIR)
    r7_sym = base_data.load_symmetry_map(base_data.R7_STAGE_DIR)
    r8_sym = base_data.load_symmetry_map(base_data.R8_STAGE_DIR)
    n4, n6, n7, n8 = (len(r4_sym["partner"]), len(r6_sym["partner"]),
                      len(r7_sym["partner"]), len(r8_sym["partner"]))
    assert sym["partner"][:n4] == r4_sym["partner"]
    assert sym["partner"][:n6] == r6_sym["partner"]
    assert sym["partner"][:n7] == r7_sym["partner"]
    assert sym["partner"][:n8] == r8_sym["partner"]
    assert n6 == n4 + 144
    assert n7 == n6 + 120
    assert n8 == n7 + 21
    assert len(sym["partner"]) == n8 + 344


def test_map_rebuilds_identically_from_canonical_geometry(data):
    """On the exactly-symmetric canonical verts the seeded pairing is
    distance-zero and must reproduce the committed map exactly."""
    _, sym, verts, _ = data
    rebuilt = symmetry.build_symmetry_map(verts)
    assert rebuilt["partner"] == sym["partner"]


def test_verifier_rejects_a_swapped_pair(data):
    _, sym, verts, faces = data
    partner = list(sym["partner"])
    # graft a cross-pairing: swap the partners of two far-apart verts
    a = 0
    b = next(i for i in range(len(verts)) if abs(verts[i][2] - verts[a][2]) > 0.5)
    partner[a], partner[b] = partner[b], partner[a]
    checks = symmetry.verify_symmetry_map(verts, faces, partner)
    assert any(not c["ok"] for c in checks)


def test_verifier_rejects_unmatched_vertices(data):
    _, sym, verts, faces = data
    partner = list(sym["partner"])
    partner[7] = -1
    checks = symmetry.verify_symmetry_map(verts, faces, partner)
    bad = {c["name"] for c in checks if not c["ok"]}
    assert "no_unmatched_vertices" in bad


def test_verifier_rejects_duplicate_partner_claims(data):
    _, sym, verts, faces = data
    partner = list(sym["partner"])
    partner[3] = partner[5]  # two vertices claim the same partner
    checks = symmetry.verify_symmetry_map(verts, faces, partner)
    bad = {c["name"] for c in checks if not c["ok"]}
    assert "bijection" in bad or "involution" in bad


def test_hard_distance_ceiling_is_a_fail_not_a_clamp():
    """A vertex with no mirror candidate within 10 mm aborts seeding."""
    verts = [(0.5, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.2, 0.0, 0.0)]  # no partner for the third
    with pytest.raises(ValueError, match="hard FAIL"):
        symmetry.build_symmetry_map(verts)


def test_fingertips_are_stable_and_mirrored(data):
    _, sym, verts, faces = data
    adjacency = symmetry.vertex_adjacency(len(verts), faces)
    tips = symmetry.find_fingertips(verts, adjacency)
    partner = sym["partner"]
    for digit in ("thumb", "index", "middle", "ring", "little"):
        left = tips["left"][digit]
        right = tips["right"][digit]
        assert partner[left] == right
        assert verts[left][0] > 0.0 > verts[right][0]
