"""Catmull-Clark correctness on known cases + attribute interpolation."""

from __future__ import annotations

import pytest

from builder.v2 import mesh_checks, subdivide

CUBE_VERTS = [
    (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
    (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1),
]
# Outward-wound unit-2 cube.
CUBE_FACES = [
    (0, 1, 3, 2),   # -X
    (4, 6, 7, 5),   # +X
    (0, 4, 5, 1),   # -Y
    (2, 3, 7, 6),   # +Y
    (0, 2, 6, 4),   # -Z
    (1, 5, 7, 3),   # +Z
]


def test_cube_counts_after_one_level():
    verts, faces, _, _ = subdivide.subdivide(CUBE_VERTS, CUBE_FACES, levels=1)
    # V' = V + F + E = 8 + 6 + 12 = 26; F' = 4 per quad = 24.
    assert len(verts) == 26
    assert len(faces) == 24
    checks = mesh_checks.validate_body_mesh(verts, faces)
    failed = [c for c in checks if not c["ok"] and c["name"] != "max_dihedral_within_bound"]
    assert failed == []


def test_cube_face_points_are_exact():
    verts, _, _, _ = subdivide.subdivide(CUBE_VERTS, CUBE_FACES, levels=1)
    # Face points occupy indices 8..13 in input face order; -X face first.
    assert verts[8] == pytest.approx((-1.0, 0.0, 0.0))
    assert verts[9] == pytest.approx((1.0, 0.0, 0.0))


def test_cube_shrinks_but_keeps_positive_volume():
    verts, faces, _, _ = subdivide.subdivide(CUBE_VERTS, CUBE_FACES, levels=2)
    volume = mesh_checks.signed_volume(verts, faces)
    assert 0.0 < volume < 8.0


def test_attribute_interpolation_preserves_partition_of_unity():
    attrs = [{"a": 1.0} if v[0] < 0 else {"b": 1.0} for v in CUBE_VERTS]
    verts, faces, out_attrs, _ = subdivide.subdivide(
        CUBE_VERTS, CUBE_FACES, attrs=attrs, levels=2
    )
    assert len(out_attrs) == len(verts)
    for attr in out_attrs:
        assert sum(attr.values()) == pytest.approx(1.0, abs=1e-12)
    # The +X/-X halves stay dominated by their own attribute.
    for vert, attr in zip(verts, out_attrs):
        if vert[0] < -0.5:
            assert attr.get("a", 0.0) > 0.5
        if vert[0] > 0.5:
            assert attr.get("b", 0.0) > 0.5


def test_face_tags_are_inherited():
    tags = ["minus_x", "plus_x", "minus_y", "plus_y", "minus_z", "plus_z"]
    _, faces, _, out_tags = subdivide.subdivide(
        CUBE_VERTS, CUBE_FACES, face_tags=tags, levels=1
    )
    assert len(out_tags) == len(faces) == 24
    assert out_tags[:4] == ["minus_x"] * 4


def test_open_mesh_is_rejected():
    with pytest.raises(ValueError, match="closed manifold"):
        subdivide.subdivide(CUBE_VERTS, CUBE_FACES[:-1], levels=1)


def test_subdivision_is_deterministic():
    a = subdivide.subdivide(CUBE_VERTS, CUBE_FACES, levels=2)
    b = subdivide.subdivide([tuple(v) for v in CUBE_VERTS], [tuple(f) for f in CUBE_FACES], levels=2)
    assert a[0] == b[0]
    assert a[1] == b[1]
