from pathlib import Path

import numpy as np
import pytest

from factory.avatar import c5_derive as D
from factory.avatar import region_derive as R
from factory.avatar import c5_torso


def test_bake_source_expands_exactly_one_source_face_ring_without_changing_construction_set():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0],
                         [0, 1, 0], [1, 1, 0], [2, 1, 0],
                         [0, 2, 0], [1, 2, 0], [2, 2, 0]], float)
    faces = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
                      [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]], int)
    expanded = D.expand_source_face_ring(vertices, faces, [0], rings=1)
    assert expanded["source_face_ids"].tolist() == [0, 1, 3]
    assert expanded["construction_face_ids"].tolist() == [0]
    assert len(expanded["F"]) == 3


def test_snap_then_split_reuses_near_plane_vertices_and_leaves_no_cut_fragments():
    vertices = np.array([
        [-1.0, 0.0, 0.0004], [1.0, 0.0, 0.0020],
        [1.0, 1.0, -0.0020], [-1.0, 1.0, -0.0003],
    ])
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    parent_ids = np.array([10, 11], dtype=np.int64)

    out_v, out_f, out_ids, ring, report = R.snap_then_split_plane_tri(
        vertices, faces, parent_ids, centre=[0, 0, 0], normal=[0, 0, 1],
        keep="pos", snap_epsilon_m=0.0005, discard_short_edge_m=0.0002)

    assert report["snapped_source_vertices"] == 2
    assert report["split_crossing_edges"] == 1
    assert report["discard_short_edges_collapsed"] == 0
    assert report["cut_fragments"] == 0
    assert len(out_ids) == len(out_f)
    assert np.all(out_v[ring, 2] == 0.0)
    assert all(float(out_v[face, 2].min()) >= 0.0 for face in out_f)
    edge_lengths = []
    for face in out_f:
        edge_lengths.extend(np.linalg.norm(
            out_v[face] - out_v[np.roll(face, -1)], axis=1).tolist())
    assert min(edge_lengths) >= 0.0002


def test_carrier_plane_cut_snaps_near_vertices_before_splitting():
    vertices = np.array([
        [-1.0, 0.0, 0.0004], [1.0, 0.0, 0.0020],
        [1.0, 1.0, -0.0020], [-1.0, 1.0, -0.0003],
    ])
    faces = [[0, 1, 2], [0, 2, 3]]

    out_v, out_f, ring = c5_torso.bisect_plane(
        vertices, faces, c=[0, 0, 0], n=[0, 0, 1], keep="pos")

    assert len(out_v) == 5  # four inputs retained internally; one true crossing added
    assert np.all(out_v[ring, 2] == 0.0)
    assert all(float(out_v[face, 2].min()) >= 0.0 for face in out_f)


def test_cubic_rim_bridge_resamples_target_and_matches_derived_tangent():
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    rim = np.c_[np.cos(angles), np.sin(angles), np.zeros(12)]
    centre = np.array([[0.0, 0.0, 0.0]])
    source_vertices = np.vstack([rim, centre])
    source_faces = np.array([
        [12, i, (i + 1) % 12] for i in range(12)
    ], dtype=np.int64)
    target_angles = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    target = np.c_[1.2 * np.cos(target_angles),
                   1.2 * np.sin(target_angles),
                   np.full(7, -0.20)]

    bridge = D.cubic_rim_bridge(
        source_vertices, source_faces, list(range(12)), target, rings=4)

    assert bridge["positions"].shape == (5, 12, 3)
    assert bridge["faces"].shape == (4 * 12 * 2, 3)
    assert np.array_equal(bridge["positions"][0],
                          source_vertices[bridge["derived_loop"]])
    assert bridge["report"]["derived_rim_vertices"] == 12
    assert bridge["report"]["target_input_vertices"] == 7
    assert bridge["report"]["bridge_rings"] == 4
    assert bridge["report"]["smoothing"] == "none"
    assert bridge["report"]["projection"] == "none"
    # First cubic step leaves the rim in the measured tangent half-space.
    first_step = bridge["positions"][1] - bridge["positions"][0]
    assert float(np.min(np.einsum(
        "ij,ij->i", first_step, bridge["derived_surface_tangents"]))) > 0.0
    combined = np.vstack([bridge["positions"].reshape(-1, 3), centre])
    remapped_source = np.array([
        [60, i, (i + 1) % 12] for i in range(12)
    ], dtype=np.int64)
    p95, maximum = D.bridge_seam_dihedral(
        combined, remapped_source, bridge["faces"], list(range(12)))
    assert p95 < 30.0
    assert maximum < 60.0


def test_source_orientation_flips_a_consistently_reversed_surface():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    source_faces = np.array([[0, 1, 2]])
    candidate_faces = np.array([[0, 2, 1]])

    fixed, report = D.orient_to_source(
        vertices, candidate_faces, np.array([False]), vertices, source_faces)

    assert np.cross(vertices[fixed[0, 1]] - vertices[fixed[0, 0]],
                    vertices[fixed[0, 2]] - vertices[fixed[0, 0]])[2] > 0
    assert report["flipped"] is True
    assert report["mean_dot_before"] == -1.0
    assert report["mean_dot_after"] == 1.0
from factory.avatar import c5_torso


def _grid(n=12):
    V = np.array([(x, y, 0.03 * np.sin(x)) for y in range(n) for x in range(n)], float)
    F = []
    for y in range(n - 1):
        for x in range(n - 1):
            a = y * n + x
            F += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    lock = np.array([x in (0, n - 1) or y in (0, n - 1)
                     for y in range(n) for x in range(n)], bool)
    return V, np.array(F, np.int64), lock


def test_edge_collapse_decimation_reduces_faces_and_preserves_locked_rim_positions():
    V, F, lock = _grid()
    rim = {tuple(x) for x in V[lock]}
    V2, F2, lock2, stats = R.collapse_decimate(V, F, lock, target_faces=120)
    assert len(F2) <= 120
    assert stats["method"] == "deterministic_short_edge_collapse"
    assert rim <= {tuple(x) for x in V2[lock2]}
    assert D.directed_edge_faults(F2)["non_manifold_edges"] == 0


def test_edge_collapse_decimation_fails_if_locked_mesh_cannot_reach_target():
    V, F, _ = _grid(5)
    with np.testing.assert_raises_regex(RuntimeError, "cannot reach target"):
        R.collapse_decimate(V, F, np.ones(len(V), bool), target_faces=4)


def test_source_projection_rejects_a_nearer_opposite_facing_sheet():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                  [0, 0, .01], [0, 1, .01], [1, 0, .01]], float)
    F = np.array([[0, 1, 2], [3, 4, 5]], np.int64)  # +Z then -Z
    surface = D.SourceSurface(V, F, spacing=.05)
    p, d, face = surface.closest(np.array([[.2, .2, .009]]), k=12,
                                 normals=np.array([[0, 0, 1.0]]), min_dot=.2)
    assert face.tolist() == [0]
    assert np.allclose(p[0, 2], 0.0)


def test_orient_faces_repairs_same_direction_shared_edges():
    faces = np.array([[0, 1, 2], [1, 2, 3]], np.int64)
    assert D.directed_edge_faults(faces)["same_direction_twice"] == 1
    fixed = D.orient_faces(faces)
    assert D.directed_edge_faults(fixed)["same_direction_twice"] == 0


def test_unique_faces_removes_a_reversed_duplicate_added_after_hole_fill():
    faces = np.array([[0, 1, 2], [2, 1, 0], [2, 1, 3]], np.int64)
    cleaned, kept = D.unique_faces(faces)
    assert kept.tolist() == [0, 2]
    assert len(cleaned) == 2
    assert D.directed_edge_faults(D.orient_faces(cleaned))["non_manifold_edges"] == 0


def test_remove_seam_flaps_drops_only_the_dangling_face_on_a_three_face_edge():
    faces = np.array([
        [0, 1, 2], [0, 2, 5], [2, 1, 6],
        [1, 0, 3], [1, 3, 7], [3, 0, 8],
        [0, 1, 4],
    ], np.int64)
    cleaned, kept = D.remove_seam_flaps(faces)
    assert 6 not in kept.tolist()
    assert len(cleaned) == 6
    assert all(4 not in face for face in cleaned.tolist())


def test_boundary_smoothing_keeps_every_boundary_vertex_on_source():
    vertices, faces, _ = _grid(5)
    surface = D.SourceSurface(vertices, faces, spacing=.05)
    out = D.smooth_source_boundaries(vertices, faces, surface, iters=3)
    boundary = sorted({v for loop in D.boundary_loops_tri(faces) for v in loop})
    _, dist, _ = surface.closest(out[boundary])
    assert float(dist.max()) < 1e-9
    interior = sorted(set(range(len(vertices))) - set(boundary))
    assert np.allclose(out[interior], vertices[interior])


def test_explicit_rim_bridge_keeps_both_loops_and_is_a_closed_annulus():
    angles_a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    angles_d = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    authored = np.c_[1.2 * np.cos(angles_a), 1.2 * np.sin(angles_a), np.zeros(8)]
    derived = np.c_[np.cos(angles_d), np.sin(angles_d), np.zeros(12)]
    vertices = np.vstack([authored, derived])
    loop_a = list(range(8))
    # Opposite winding is the contract used by stitch_authored.
    loop_d = list(range(8, 20))[::-1]
    faces = D.bridge_rims(vertices, loop_a, loop_d)
    faults = D.directed_edge_faults(D.orient_faces(faces))
    assert faults["non_manifold_edges"] == 0
    assert faults["boundary_edges"] == 20
    assert set(np.unique(faces)) == set(loop_a + loop_d)
    p95, maximum = D.bridge_seam_dihedral(vertices, np.array([[8, 9, 19], [9, 10, 19]], np.int64), faces, loop_d)
    assert np.isfinite(p95) and np.isfinite(maximum)


def test_outward_boundary_offset_moves_away_from_disk_interior():
    vertices = np.array([
        [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.0],
    ])
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    loop = D.boundary_loops_tri(faces)[0]
    offset = D.outward_boundary_offsets(vertices, faces, loop, 0.1)
    assert np.all(np.linalg.norm(offset[:, :2], axis=1) > np.linalg.norm(vertices[loop, :2], axis=1))
    extra = list(range(len(vertices), len(vertices) + len(loop)))
    strip = D.tangent_strip(loop, extra)
    assert len(strip) == 2 * len(loop)


def test_tangent_annulus_splits_square_corners_and_closes_each_wedge():
    vertices = np.array([
        [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.0],
    ])
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    loop = D.boundary_loops_tri(faces)[0]
    positions, strip, outer = D.tangent_annulus(vertices, faces, loop, len(vertices), 0.1)
    assert len(positions) == 8
    assert len(strip) == 12
    assert len(outer) == 8
    combined = np.vstack([vertices, positions])
    assert D.directed_edge_faults(D.orient_faces(strip))["boundary_edges"] == 12
    assert np.isfinite(combined).all()


def test_authored_smoothing_moves_only_authored_transition_not_derived_surface():
    faces = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6]])
    mask = D.authored_smoothing_mask(
        7, faces, derived_start=4, derived_count=2,
        derived_extra=[], ring_vertices={0}, seam_anchors={3})
    assert not mask[0]              # declared interface
    assert not mask[4] and not mask[5]  # source-derived surface
    assert mask[3]                  # authored offset strip is fairing territory


def test_torso_writer_requests_a_wider_authored_transition_band():
    script = (Path(__file__).resolve().parents[3] /
              "tools/base_v1_torso_derive_build.py").read_text("utf-8")
    assert "transition_width_m=0.008" in script


def test_sliver_collapse_keeps_boundary_vertex_and_rest_mapping():
    vertices = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1e-8, 1e-10, 0.0],
        [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
    ])
    faces = np.array([[0, 1, 2], [0, 2, 3], [2, 1, 4], [2, 4, 3]])
    rest = vertices + 2.0
    out_v, out_f, out_rest, stats = R.collapse_sliver_faces(vertices, faces, rest, min_cross=1e-8)
    assert stats["collapsed_vertices"] == 1
    assert len(out_v) == len(out_rest)
    assert np.allclose(out_rest - out_v, 2.0)
    assert D.directed_edge_faults(out_f)["non_manifold_edges"] == 0


def test_h1_sliver_collapse_merges_short_edge_without_opening_closed_mesh():
    # A closed tetrahedral shell with one numerically short edge.  H1 requires
    # an edge merge: the two incident faces disappear, one vertex disappears,
    # and the remaining two-sided shell has no boundary.
    vertices = np.array([
        [0.0, 0.0, 0.0], [1e-10, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
    ])
    faces = np.array([
        [0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3],
    ])

    out_v, out_f, _out_rest, stats = R.collapse_sliver_faces(
        vertices, faces, min_cross=1e-8)

    assert stats["collapsed_vertices"] == 1
    assert len(out_v) == len(vertices) - 1
    assert len(out_f) == len(faces) - 2
    assert D.boundary_loops_tri(out_f) == []


def test_source_replacement_never_removes_an_interface_ring_face():
    faces = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6]])
    measured_as_covered = np.array([True, True, True])
    protected = D.protect_interface_faces(
        measured_as_covered, faces, ring_vertices={0, 1, 2})
    assert protected.tolist() == [False, False, True]


def test_source_replacement_keeps_one_connected_face_band_around_interface():
    faces = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]])
    measured_as_covered = np.ones(4, bool)
    protected = D.protect_interface_faces(
        measured_as_covered, faces, ring_vertices={0, 1, 2}, neighbor_rings=1)
    assert protected.tolist() == [False, False, False, True]


def test_tail_root_uses_source_xz_but_selects_carrier_posterior_sheet():
    centroids = np.array([
        [0.00, -0.12, 0.87], [0.00, 0.11, 0.87],
        [0.02, 0.14, 0.88], [0.08, 0.20, 0.87],
    ])
    mask, posterior_y = c5_torso.tail_root_face_mask(
        centroids, source_center=[0.0, 0.225, 0.87], radius=0.05)
    assert posterior_y == 0.14
    assert mask.tolist() == [False, False, True, False]


def test_tail_socket_loft_eases_to_a_planar_attachment_ring():
    base = np.array([
        [-.04, .10, .83], [.04, .11, .83],
        [.04, .12, .91], [-.04, .10, .91],
    ])
    vertices, faces, ring = c5_torso.tail_socket_loft(
        base, [], [0, 1, 2, 3], y_plane=.14, rings=4)
    assert len(ring) == 4
    assert np.allclose(vertices[ring, 1], .14)
    assert len(faces) == 16
    # The attachment is distributed over several rows rather than one flap.
    centres = [base[:, 1].mean()]
    for k in range(4):
        centres.append(vertices[4 + 4 * k:8 + 4 * k, 1].mean())
    delta = np.diff(centres)
    assert float(delta.max()) < float(delta.sum()) * .5


def test_capped_tail_socket_has_four_cosine_rings_and_only_one_open_rim():
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    centre = np.array([0.0, 0.13, 0.87])
    ring = centre + np.column_stack((
        0.035 * np.cos(angles), np.zeros(len(angles)),
        0.035 * np.sin(angles)))

    socket = D.capped_tail_socket(
        ring, inward_normal=[0.0, 1.0, 0.0], rings=4, depth_m=0.008)

    points = socket["vertices"]
    faces = socket["faces"]
    assert socket["status"] == "AUTHORED_SOCKET"
    assert socket["construction"] == "four cosine-falloff rings plus fan cap"
    assert points.shape == (5 * len(ring) + 1, 3)
    assert np.array_equal(points[:len(ring)], ring)
    assert len(faces) == 4 * 2 * len(ring) + len(ring)

    rows = points[:-1].reshape(5, len(ring), 3)
    depths = rows.mean(axis=1)[:, 1] - centre[1]
    assert np.allclose(depths, np.linspace(0.0, 0.008, 5))
    radii = np.linalg.norm(rows[:, :, [0, 2]] - centre[[0, 2]], axis=2).mean(axis=1)
    assert np.all(np.diff(radii) < 0.0)
    expected = 0.035 * 0.5 * (1.0 + np.cos(
        np.pi * np.arange(5) / 5.0))
    assert np.allclose(radii, expected)

    faults = D.directed_edge_faults(faces)
    assert faults["non_manifold_edges"] == 0
    edge_counts = {}
    for face in faces:
        for a, b in zip(face, np.roll(face, -1)):
            edge = tuple(sorted((int(a), int(b))))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    boundary = {edge for edge, count in edge_counts.items() if count == 1}
    expected_rim = {tuple(sorted((i, (i + 1) % len(ring))))
                    for i in range(len(ring))}
    assert boundary == expected_rim
    assert c5_torso.planar_dev_mm(points[:len(ring)]) <= 1e-9


def test_authored_cut_clearance_moves_only_authored_non_ring_vertices():
    """X4 removes an authored cut-plane sliver while preserving authority."""
    vertices = np.array([
        [-1.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0], [0.0, -0.2, 0.9995], [0.5, 0.2, 0.9995],
    ])
    # Vertex 5 belongs to the source-derived class but is shared by the
    # authored transition face.  Face authority must never make it movable.
    faces = np.array([[0, 5, 4], [1, 2, 5]], dtype=np.int64)
    authored = np.array([True, False])
    rings = {
        "upper-girdle": {"loop": [0, 1, 2, 3]},
        "hip-left": {"loop": []}, "hip-right": {"loop": []},
        "tail-root": {"loop": []},
    }

    moved, report = D.enforce_authored_cut_clearance(
        vertices, faces, authored, rings,
        x_sh=2.0, z_top=1.0, z_hip=-2.0,
        plane_tolerance_m=0.001, derived_vertices=[5],
    )

    assert np.array_equal(moved[[0, 1, 2, 3, 5]], vertices[[0, 1, 2, 3, 5]])
    assert moved[4, 2] <= 0.9989
    assert report["moved_authored_vertices"] == 1
    assert report["remaining_derived_cut_plane_faces"] == 1


def test_zone_report_declares_tail_socket_and_measures_its_continuity():
    vertices = np.array([
        [-.04, .10, .84], [.04, .10, .84], [.04, .10, .92], [-.04, .10, .92],
        [-.03, .14, .85], [.03, .14, .85], [.03, .14, .91], [-.03, .14, .91],
    ])
    faces = np.array([
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ])
    report = D.zone_report(
        vertices, faces, np.ones(len(faces), bool), waistband_z=1.05,
        tail_center=[.04, .225, .87], tail_radius=.03)
    rows = {row["zone"]: row for row in report["zones"]}
    assert rows["tail_socket"]["status"] == "AUTHORED_SOCKET"
    assert rows["tail_socket"]["continuity"]["boundary_edges"] > 0
    assert rows["tail_socket"]["continuity"]["dihedral_p95_deg"] is not None


def test_incidental_stitch_hole_is_filled_but_declared_ring_is_left_open():
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = np.c_[np.cos(angles), np.sin(angles), np.zeros(24)]
    vertices = np.vstack([rim, [[0., 0., 0.]]])
    faces = np.array([[i, (i + 1) % 24, 24] for i in range(24)])

    filled_v, filled_f, count = D.fill_small_loops(
        vertices, faces, max_len=D.INCIDENTAL_HOLE_MAX_EDGES,
        ring_vertices=set())
    assert count == 1
    assert D.directed_edge_faults(filled_f)["boundary_edges"] == 0

    kept_v, kept_f, count = D.fill_small_loops(
        vertices, faces, max_len=D.INCIDENTAL_HOLE_MAX_EDGES,
        ring_vertices=set(range(24)))
    assert count == 0
    assert D.directed_edge_faults(kept_f)["boundary_edges"] == 24


def test_local_fold_repair_flips_the_bad_diagonal_without_moving_vertices():
    vertices = np.asarray([
        [-0.01, -0.01, 0.029959414568604954],
        [0.01, -0.01, 0.014509027876486744],
        [0.01, 0.01, -0.02853746396738597],
        [-0.01, 0.01, 0.02727396206527664],
    ])
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], np.int64)
    surface = D.SourceSurface(vertices, faces, spacing=0.01)

    repaired = D.repair_local_fold_edges(
        vertices, faces, surface, threshold_deg=60.0,
        min_face_area_m2=1e-7, max_edge_ratio=4.0,
        source_tolerance_m=0.00005, max_operations_per_group=8)

    assert np.array_equal(repaired["vertices"], vertices)
    assert repaired["operations"] == [{
        "kind": "flip", "edge": [0, 2],
        "before_dihedral_deg": pytest.approx(62.2817793727),
        "after_dihedral_deg": pytest.approx(42.2694470079),
    }]
    assert repaired["dihedral_max_deg"] < 60.0


def test_local_fold_repair_refuses_an_edge_vertex_point_one_tenth_mm_off_source():
    source_vertices = np.asarray([
        [-0.01, -0.01, 0.029959414568604954],
        [0.01, -0.01, 0.014509027876486744],
        [0.01, 0.01, -0.02853746396738597],
        [-0.01, 0.01, 0.02727396206527664],
    ])
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], np.int64)
    vertices = source_vertices.copy()
    vertices[0, 1] -= 0.0001
    surface = D.SourceSurface(source_vertices, faces, spacing=0.01)

    with pytest.raises(RuntimeError, match="0.10000 mm off the bound surface"):
        D.repair_local_fold_edges(
            vertices, faces, surface, threshold_deg=60.0,
            source_tolerance_m=0.00005)


def test_socket_winding_is_copied_from_the_already_oriented_pelvis_boundary():
    boundary = [0, 1, 2, 3]
    adjoining = np.asarray([
        [4, 5, 1], [4, 1, 0],
        [5, 6, 2], [5, 2, 1],
        [6, 7, 3], [6, 3, 2],
        [7, 4, 0], [7, 0, 3],
    ], np.int64)
    # Every component boundary edge deliberately has the SAME direction as
    # the adjoining pelvis.  A manifold component must carry the reverse.
    component = np.asarray([
        [1, 0, 8], [2, 1, 9], [3, 2, 10], [0, 3, 11],
    ], np.int64)

    fixed, report = D.copy_component_winding_from_boundary(
        adjoining, boundary, component)

    assert report == {"matched_edges": 4, "same_direction_before": 4,
                      "flipped": True}
    assert D.directed_edge_faults(np.vstack([adjoining, fixed]))[
        "same_direction_twice"] == 0


def test_explicit_socket_zone_excludes_a_pelvis_face_made_only_from_base_vertices():
    vertices = np.asarray([
        [-0.01, 0.10, 0.85], [0.01, 0.10, 0.85],
        [0.00, 0.10, 0.87], [0.00, 0.09, 0.86],
        [0.00, 0.08, 0.86],
    ])
    faces = np.asarray([[0, 1, 2], [0, 1, 3], [1, 2, 4]], np.int64)
    report = D.zone_report(
        vertices, faces, np.ones(len(faces), bool), waistband_z=1.05,
        tail_center=[0.0, 0.10, 0.86], tail_radius=0.03,
        tail_socket_vertices=[0, 1, 2, 3, 4],
        tail_socket_base_loop=[0, 1, 2], tail_root_loop=[0, 1, 2])
    rows = {row["zone"]: row for row in report["zones"]}

    assert rows["tail_socket"]["tris"] == 2


