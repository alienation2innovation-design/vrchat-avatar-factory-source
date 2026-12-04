"""Regression for detect_fold_faces (tools.phase.elbow_corrective_math),
the self-intersection/fold detector used by elbow_corrective_key_z4a.py to
select and accept the inner-elbow "unfold" correction.

Codex found (2026-11-02, reviewing the uncommitted writer before it was
ever shipped) that the FIRST version of this detector compared a face's
posed normal against its own FIXED REST normal -- which flags a plain,
undeformed, rigidly-rotated triangle as "folded" merely because a rotation
past 90 degrees makes posed-dot-rest negative, with unchanged edges and no
intersection whatsoever. That is exactly what a strongly LowerArm-weighted
vertex near a 90-120 degree elbow bend does: rotate rigidly by close to
the full bend angle. The bug was never committed; it is fixed here before
any correction tuned against the old metric is trusted.

The fix compares each face's posed normal only to its OWN EDGE-ADJACENT
neighbour faces' posed normals (never to any fixed/global rest reference).
This is immune to the rigid-rotation false positive by construction: a
rotation is an isometry, so it preserves the angle between any two
vectors it transforms TOGETHER, including two adjacent faces' normals --
however large the rotation, adjacent faces that were aligned at rest stay
aligned. Only a genuine LOCAL fold, where the surface doubles back on
itself relative to its own immediate neighbours, produces a near-180-
degree relative angle between true mesh neighbours.
"""
import numpy as np

import pytest

from tools.phase.elbow_corrective_math import (
    build_face_adjacency, detect_fold_faces, face_normal_newell,
)


def _rotation_x(deg):
    t = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])


def test_negative_control_rigid_rotation_120deg_is_not_flagged():
    """A flat patch (4 triangles fanned around a centre vertex), rigidly
    rotated 120 degrees. Edge lengths and all relative face angles are
    unchanged by construction -- this must report zero flips."""
    rest = np.array([
        [0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [0.0, 0.01, 0.0],
        [-0.01, 0.0, 0.0],
        [0.0, -0.01, 0.0],
    ])
    faces = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]
    adjacency = build_face_adjacency(faces)
    posed = rest @ _rotation_x(120.0).T

    # Edge lengths must be unchanged (sanity: confirms this really is a
    # pure rigid rotation, not an accidental stretch).
    for a, b in ((0, 1), (0, 2), (0, 3), (0, 4)):
        assert np.isclose(np.linalg.norm(rest[a] - rest[b]),
                           np.linalg.norm(posed[a] - posed[b]))

    flips = detect_fold_faces(posed, faces, adjacency, list(range(len(faces))))
    assert flips == {}


def test_negative_control_rigid_rotation_170deg_is_not_flagged():
    """Same patch, an even larger (near-maximal) 170-degree rigid rotation."""
    rest = np.array([
        [0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [0.0, 0.01, 0.0],
        [-0.01, 0.0, 0.0],
        [0.0, -0.01, 0.0],
    ])
    faces = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]
    adjacency = build_face_adjacency(faces)
    posed = rest @ _rotation_x(170.0).T
    flips = detect_fold_faces(posed, faces, adjacency, list(range(len(faces))))
    assert flips == {}


def test_positive_control_actual_fold_over_is_flagged():
    """Two triangles sharing an edge, consistent winding (both normals
    +Z at rest -- a flat, continuous, UNFOLDED sheet). Folding one
    triangle 180 degrees about the shared edge (its normal flips to -Z,
    the other untouched at +Z) is a genuine local self-intersection and
    must be flagged on at least one of the two faces."""
    rest = np.array([
        [0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [0.0, 0.01, 0.0],
        [0.002, -0.01, 0.0],
    ])
    faces = [[0, 1, 2], [1, 0, 3]]
    adjacency = build_face_adjacency(faces)

    n_a_rest = face_normal_newell(faces[0], rest)
    n_b_rest = face_normal_newell(faces[1], rest)
    assert n_a_rest @ n_b_rest > 0.99  # construction check: flat, consistent winding

    folded = rest.copy()
    folded[3] = np.array([rest[3][0], -rest[3][1], -rest[3][2]])

    flips = detect_fold_faces(folded, faces, adjacency, [0, 1])
    assert flips, "an actual 180-degree fold-over must be flagged"


def test_build_face_adjacency_shares_edges_both_directions():
    faces = [[0, 1, 2], [1, 0, 3]]
    adjacency = build_face_adjacency(faces)
    assert 1 in adjacency[0]
    assert 0 in adjacency[1]


def test_non_adjacent_faces_never_compared():
    """Two triangles that share NO edge or vertex: however their normals
    relate, they must never influence each other's flip status."""
    faces = [[0, 1, 2], [3, 4, 5]]
    adjacency = build_face_adjacency(faces)
    assert adjacency[0] == set()
    assert adjacency[1] == set()
    V = np.array([
        [0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.01, 0.0], [0.01, 0.0, 0.0],  # opposite winding
    ])
    flips = detect_fold_faces(V, faces, adjacency, [0, 1])
    assert flips == {}


# ---- Codex's 2026-11-03 finding: detect_fold_faces is a sharp-angle -----
# warning, not an intersection test. These three ground-truth gaps are
# pinned here so its counts are never again reported as "confirmed
# self-intersections" without this caveat. The real intersection
# instrument is factory.qa.crossings.find_crossings (reused, not rebuilt).

def test_sharp_non_intersecting_hinge_is_flagged_but_not_crossing():
    """A real 170-degree crease (a hinge fold, not a rigid rotation of a
    flat patch) that is 10 degrees short of touching itself scores a high
    severity -- expected and fine as a SHARP-ANGLE reading, but this test
    exists specifically to pin that the severity is high (0.9848) even
    though factory.qa.crossings would find zero actual crossing here."""
    rest = np.array([
        [0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, -0.01, 0.0],
    ])
    faces = [[0, 1, 2], [1, 0, 3]]
    adjacency = build_face_adjacency(faces)
    theta = np.radians(170.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
    folded = rest.copy()
    folded[3] = Rx @ rest[3]
    flips = detect_fold_faces(folded, faces, adjacency, [0, 1])
    assert flips and max(flips.values()) == pytest.approx(0.9848, abs=1e-3)


def test_ordinary_convex_tetrahedron_is_spuriously_flagged():
    """A closed convex tetrahedron has zero folds and zero intersections
    by construction -- it is just four flat faces meeting at ordinary
    ~109-degree dihedral corners. detect_fold_faces flags ALL FOUR of its
    faces anyway, which is exactly why it must never be read as
    intersection evidence on its own."""
    tet_v = np.array([
        [1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0],
    ])
    tet_faces = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]
    adjacency = build_face_adjacency(tet_faces)
    flips = detect_fold_faces(tet_v, tet_faces, adjacency, [0, 1, 2, 3])
    assert len(flips) == 4


def test_actual_crossing_non_adjacent_triangles_is_invisible_to_this_metric():
    """Two triangles that genuinely cross, sharing no vertex or edge, are
    structurally invisible to detect_fold_faces (it only ever looks at
    edge-adjacent pairs) -- proving it cannot be used, by itself, to find
    the real self-intersections a skinned mesh actually has."""
    v = np.array([
        [-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.0, 0.01, 0.0],
        [0.0, -0.01, -0.01], [0.0, -0.01, 0.01], [0.0, 0.01, 1e-9],
    ])
    faces = [[0, 1, 2], [3, 4, 5]]
    adjacency = build_face_adjacency(faces)
    assert adjacency[0] == set() and adjacency[1] == set()  # confirm non-adjacent
    flips = detect_fold_faces(v, faces, adjacency, [0, 1])
    assert flips == {}
