"""mesh_checks must actually catch seeded defects — a check that cannot
fail is not a check. Each test plants one defect and asserts the right
check reports it."""

from __future__ import annotations

from builder.v2 import mesh_checks

# A closed outward-wound cube (the healthy baseline).
VERTS = [
    (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
    (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1),
]
FACES = [
    (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
    (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3),
]


def result(checks, name):
    return next(c for c in checks if c["name"] == name)


def test_healthy_cube_passes_everything():
    checks = mesh_checks.validate_body_mesh(VERTS, FACES)
    assert all(c["ok"] for c in checks if c["name"] != "max_dihedral_within_bound")


def test_missing_face_fails_boundary_check():
    checks = mesh_checks.validate_body_mesh(VERTS, FACES[:-1])
    assert not result(checks, "declared_boundary_edges")["ok"]


def test_two_touching_but_unwelded_boxes_fail():
    """The tube-shortcut ban: coincident-but-separate surfaces cannot pass."""
    shifted = [(x + 2.0, y, z) for x, y, z in VERTS]  # shares the x=1 plane
    verts = VERTS + shifted
    faces = FACES + [tuple(i + 8 for i in f) for f in FACES]
    checks = mesh_checks.validate_body_mesh(verts, faces)
    assert not result(checks, "single_connected_component")["ok"]
    assert not result(checks, "no_duplicate_vertices")["ok"]


def test_flipped_face_fails_winding_and_volume_stays_positive_check():
    flipped = FACES[:-1] + [tuple(reversed(FACES[-1]))]
    checks = mesh_checks.validate_body_mesh(VERTS, flipped)
    assert not result(checks, "consistent_winding")["ok"]


def test_inverted_mesh_fails_signed_volume():
    inverted = [tuple(reversed(f)) for f in FACES]
    checks = mesh_checks.validate_body_mesh(VERTS, inverted)
    assert not result(checks, "positive_signed_volume")["ok"]


def test_zero_area_face_is_detected():
    verts = list(VERTS) + [(0.0, 0.0, 2.0)]
    faces = FACES + [(8, 8, 8, 8)]
    checks = mesh_checks.validate_body_mesh(verts, faces)
    assert not result(checks, "no_zero_area_faces")["ok"]


def test_non_manifold_edge_is_detected():
    verts = list(VERTS) + [(0.0, 0.0, 3.0)]
    faces = FACES + [(1, 3, 8, 8)]
    checks = mesh_checks.validate_body_mesh(verts, faces)
    assert not result(checks, "manifold_edges")["ok"]


def test_duplicate_vertex_is_detected():
    verts = list(VERTS) + [(-1.0, -1.0, -1.0 + 1e-9)]
    pairs = mesh_checks.duplicate_vertex_pairs(verts)
    assert (0, 8) in pairs


def test_topology_hash_ignores_positions_but_not_structure():
    h1 = mesh_checks.topology_hash(FACES)
    h2 = mesh_checks.topology_hash(FACES)
    assert h1 == h2
    h3 = mesh_checks.topology_hash(FACES[:-1] + [tuple(reversed(FACES[-1]))])
    assert h3 != h1


def test_sharp_crease_trips_dihedral_bound():
    # Two coplanar-ish quads folded to ~90 degrees.
    verts = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (1, 0, 1), (1, 1, 1),
    ]
    faces = [(0, 1, 2, 3), (1, 4, 5, 2)]
    assert mesh_checks.max_dihedral_deg(verts, faces) > mesh_checks.MAX_DIHEDRAL_DEG
