import numpy as np

from factory.avatar import c007_seamless as C


def _tube(levels, count=8):
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    vertices = np.vstack([
        np.c_[np.cos(theta), np.sin(theta), np.full(count, z)]
        for z in levels
    ])
    faces = []
    for row in range(len(levels) - 1):
        lower = row * count
        upper = (row + 1) * count
        for index in range(count):
            nxt = (index + 1) % count
            faces.extend((
                [lower + index, lower + nxt, upper + nxt],
                [lower + index, upper + nxt, upper + index],
            ))
    return vertices, np.asarray(faces, np.int64)


def test_p2_p3_two_plane_cut_returns_clean_planar_loops_and_removed_ids():
    vertices, faces = _tube([0.0, 0.498, 0.502, 1.0])
    out = C.cut_hem_pocket(
        vertices, faces, np.arange(len(faces)), z_hem=0.5,
        half_gap_m=0.0015, snap_epsilon_m=0.0)
    assert out["skin"]["hem_loop_vertex_count"] == 16
    assert out["cloth"]["hem_loop_vertex_count"] == 16
    assert out["skin"]["hem_planarity_mm"] < 1e-9
    assert out["cloth"]["hem_planarity_mm"] < 1e-9
    assert out["vertical_gap_mm"] == 3.0
    assert out["pocket_removed_face_ids"]
    assert out["pocket_removed_face_ids_sha256"]


def test_p4_offsets_cloth_fully_at_hem_and_feathers_only_at_hips():
    vertices, faces = _tube([0.0, 0.25, 0.5])
    hem = list(range(16, 24))
    hips = list(range(8))
    out = C.offset_cloth_sheet(
        vertices, faces, hem_loop=hem, hip_loops=[hips], t_mm=4.0,
        feather_rings=2, iterations=0)
    movement = np.linalg.norm(out["vertices"][hem] - vertices[hem], axis=1)
    np.testing.assert_allclose(movement, 0.004, atol=1e-9)
    np.testing.assert_allclose(out["vertices"][hips], vertices[hips])
    assert out["report"]["hem_weight_min"] == 1.0
    assert out["report"]["hip_weight_max"] == 0.0


def test_p5_equal_count_bridge_is_one_locked_strip():
    vertices, faces = _tube([0.0, 0.003])
    lower = list(range(8))
    upper = list(range(8, 16))
    out = C.bridge_hem_loops(
        vertices[upper], vertices[lower], max_step_ratio=1.10)
    assert out["report"]["strip_count"] == 1
    assert out["report"]["schedule"] == [8, 8]
    assert len(out["faces"]) == 8
    assert out["report"]["locked"] is True
    assert out["report"]["projection"] == "none"
    np.testing.assert_array_equal(
        out["vertices"][:8], C.parameterize_contour(vertices[upper])["points"])
    np.testing.assert_array_equal(
        out["vertices"][-8:], C.parameterize_contour(vertices[lower])["points"])


def test_p5_alignment_uses_shape_phase_before_physical_loop_offset():
    theta = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    skin = np.c_[2.0 * np.cos(theta), np.sin(theta), np.full(12, 0.003)]
    cloth = np.roll(skin, 4, axis=0) + np.asarray([0.0, 0.010, -0.003])
    aligned_skin, aligned, report, _skin_order, _cloth_order = (
        C._align_closed(skin, cloth))
    assert report["alignment_mean_xy_mm"] < 1e-9
    np.testing.assert_allclose(
        aligned - aligned_skin,
        np.tile(np.asarray([0.0, 0.010, -0.003]), (len(skin), 1)),
        atol=1e-12)


def test_p5_alignment_handles_unequal_nonuniform_loop_sampling():
    a = np.linspace(0.0, 1.0, 40, endpoint=False)
    b = np.linspace(0.0, 1.0, 55, endpoint=False) ** 1.35
    skin = np.c_[2.0 * np.cos(2 * np.pi * a),
                 np.sin(2 * np.pi * a), np.full(len(a), 0.003)]
    cloth = np.c_[2.0 * np.cos(2 * np.pi * b),
                  np.sin(2 * np.pi * b) + 0.004, np.zeros(len(b))]
    cloth = np.roll(cloth, 17, axis=0)
    _skin, _aligned, report, _skin_order, _cloth_order = C._align_closed(
        skin, cloth)
    # With a fixed physical seam, unequal sparse samples can differ by up to
    # one sample interval.  The contract is the back-midline location, not the
    # old arbitrary shape-correlation phase.
    skin_spacing_mm = C.parameterize_contour(skin)["perimeter_m"] * 1000 / len(skin)
    cloth_spacing_mm = C.parameterize_contour(cloth)["perimeter_m"] * 1000 / len(cloth)
    assert report["alignment_mean_xy_mm"] < max(skin_spacing_mm, cloth_spacing_mm)
    assert report["after"]["skin_s0"][1] > 0
    assert report["after"]["cloth_s0"][1] > 0


def test_g2_requires_hem_bridge_instead_of_old_zone_boundary_name():
    rows = {name: {
        "dihedral_p95_deg": 10.0,
        "dihedral_max_deg": 20.0,
        "vertex_edge_ratio_max": 2.0,
        "tiny_face_count": 0,
    } for name in C.G2_BANDS}
    assert "hem-bridge" in C.G2_BANDS
    assert "waistband-zone-boundary" not in C.G2_BANDS
    assert C.source_band_problems({"source_bound_bands": rows}) == []


def test_p5_assembly_closes_both_pocket_cut_loops_without_mesh_faults():
    vertices, faces = _tube([0.0, 0.498, 0.502, 1.0])
    cut = C.cut_hem_pocket(
        vertices, faces, np.arange(len(faces)), z_hem=0.5,
        half_gap_m=0.0015, snap_epsilon_m=0.0)
    assembled = C.assemble_pocket_surface(cut, cut["cloth"]["vertices"])
    assert assembled["report"]["connected_components"] == 1
    assert assembled["report"]["boundary_loop_count"] == 2
    assert assembled["report"]["same_direction_twice"] == 0
    assert assembled["report"]["non_manifold_edges"] == 0
    assert assembled["report"]["hem_bridge_faces"] == 32


def test_g2_band_quality_measures_flat_bridge_as_zero_dihedral():
    vertices = np.asarray([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
    ])
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], np.int64)
    row = C.band_quality(vertices, faces, np.arange(len(faces)))
    assert row["dihedral_p95_deg"] < 1e-9
    assert row["dihedral_max_deg"] < 1e-9
    assert row["tiny_face_count"] == 0


def test_g2_band_quality_exposes_a_fold_above_the_frozen_limit():
    vertices = np.asarray([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    faces = np.asarray([[0, 1, 2], [1, 0, 3]], np.int64)
    row = C.band_quality(vertices, faces, [0, 1])
    assert row["dihedral_max_deg"] == 90.0
    metrics = {"source_bound_bands": {
        name: ({
            "dihedral_p95_deg": 0.0, "dihedral_max_deg": 0.0,
            "vertex_edge_ratio_max": 2.0, "tiny_face_count": 0,
        } if name != "hem-bridge" else row)
        for name in C.G2_BANDS}}
    assert any("hem-bridge" in item for item in C.source_band_problems(metrics))


def test_g2_can_stop_on_one_locked_band_without_fabricating_other_rows():
    row = {
        "dihedral_p95_deg": 80.0, "dihedral_max_deg": 120.0,
        "vertex_edge_ratio_max": 5.0, "tiny_face_count": 1,
    }
    problems = C.source_band_row_problems("hem-bridge", row)
    assert len(problems) == 4
    assert all("hem-bridge" in problem for problem in problems)

def test_c1_parameterization_starts_at_back_midline_and_is_normalized():
    theta = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    loop = np.c_[2.0 * np.cos(theta), np.sin(theta), np.zeros(len(theta))]
    out = C.parameterize_contour(loop)
    assert out["s"][0] == 0.0
    assert np.all(np.diff(out["s"]) > 0.0)
    assert out["s"][-1] < 1.0
    assert out["points"][0, 1] == np.max(loop[:, 1])
    assert out["perimeter_m"] > 0.0


def test_c1_back_midline_prefers_sagittal_point_over_slightly_higher_side():
    loop = np.asarray([
        [0.02, 1.01, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0], [1.0, 0.0, 0.0],
    ])
    out = C.parameterize_contour(loop)
    np.testing.assert_allclose(out["points"][0], [0.0, 1.0, 0.0])


def test_c2_c3_contour_field_matches_varying_radial_thickness_at_hem():
    count = 48
    levels = [-0.050, -0.040, 0.0]
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    skin = np.c_[0.20 * np.cos(theta), 0.16 * np.sin(theta),
                 np.full(count, 0.003)]
    thickness = 0.004 + 0.002 * (0.5 + 0.5 * np.cos(theta))
    rows = []
    for z in levels:
        rows.append(np.c_[(0.20 + thickness) * np.cos(theta),
                          (0.16 + thickness) * np.sin(theta),
                          np.full(count, z)])
    cloth = np.vstack(rows)
    faces = []
    for row in range(len(levels) - 1):
        for index in range(count):
            nxt = (index + 1) % count
            a = row * count + index
            b = row * count + nxt
            c = (row + 1) * count + nxt
            d = (row + 1) * count + index
            faces.extend(([a, b, c], [a, c, d]))
    hem = list(range((len(levels) - 1) * count, len(levels) * count))
    out = C.contour_following_offset(
        cloth, np.asarray(faces, np.int64), hem_loop=hem,
        skin_loop_points=skin, feather_height_m=0.04)
    gap = C.contour_radial_gap(skin, out["vertices"][hem])
    assert gap["absolute_mean_mm"] < 0.3
    assert out["report"]["t_of_s_stats_mm"]["max"] > out["report"]["t_of_s_stats_mm"]["min"]
    assert len(out["report"]["t_of_s"]) == count
    assert out["report"]["feather_height_mm"] == 40.0
    # Forty millimetres below the hem and lower uses the circumference mean.
    lower_move = np.linalg.norm(out["vertices"][:count] - cloth[:count], axis=1)
    assert np.max(lower_move) - np.min(lower_move) < 5e-4

def test_c4_reports_zero_s_offset_for_identical_contours():
    theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    loop = np.c_[0.2 * np.cos(theta), 0.16 * np.sin(theta),
                 np.zeros(len(theta))]
    report = C.contour_s_offset(loop, np.roll(loop, 7, axis=0), samples=256)
    assert abs(report["s_offset"]) < 1e-12
    assert report["best_absolute_mean_mm"] < 1e-9


def test_m8_detect_hem_pocket_finds_tucked_transition_and_gap():
    # A garment/skin interface that descends 30 mm before returning to the
    # visible hem.  The detector owns these measurements; construction must
    # not carry a literal pocket depth.
    vertices = np.asarray([
        [-.02, 0., .47], [0., 0., .47], [-.02, 0., .50],
        [0., 0., .50], [.02, 0., .47], [.02, 0., .50],
    ])
    faces = np.asarray([[0, 1, 3], [0, 3, 2],
                        [1, 4, 5], [1, 5, 3]], np.int64)
    garment = np.asarray([True, True, False, False])
    report = C.detect_hem_pocket(
        {"vertices": vertices, "faces": faces}, garment)
    assert report["present"] is True
    assert 0.49 <= report["hem_z_m"] <= 0.51
    assert report["depth_mm"] >= 20.0
    assert report["two_sheet_gap_mm"] > 0.0
    assert len(report["detector_version"]) > 0


def test_m8_detect_hem_pocket_rejects_plain_single_ring_transition():
    vertices = np.asarray([
        [-.02, 0., .49], [0., 0., .49], [-.02, 0., .50],
        [0., 0., .50], [.02, 0., .49], [.02, 0., .50],
    ])
    faces = np.asarray([[0, 1, 3], [0, 3, 2],
                        [1, 4, 5], [1, 5, 3]], np.int64)
    garment = np.asarray([True, True, False, False])
    report = C.detect_hem_pocket(
        {"vertices": vertices, "faces": faces}, garment)
    assert report["present"] is False
    assert report["depth_mm"] < report["presence_depth_threshold_mm"]


def test_tall_loft_uses_cosine_rows_and_authored_zone():
    count_skin, count_cloth = 32, 28
    a = np.linspace(0.0, 2.0 * np.pi, count_skin, endpoint=False)
    b = np.linspace(0.0, 2.0 * np.pi, count_cloth, endpoint=False)
    skin = np.c_[0.20 * np.cos(a), 0.16 * np.sin(a),
                 np.full(count_skin, 0.5015)]
    cloth = np.c_[0.19 * np.cos(b), 0.15 * np.sin(b),
                  np.full(count_cloth, 0.4700)]
    out = C.loft_hem_pocket(
        skin, cloth, target_edge_length_m=0.006,
        max_step_ratio=1.10)
    assert out["report"]["zone"] == C.AUTHORED_UNDER_GARMENT_LOFT
    assert out["report"]["profile"] == "cosine-z-and-radius"
    assert out["report"]["projection"] == "none"
    assert out["report"]["height_mm"] == 31.5
    assert out["report"]["row_count"] >= 7
    np.testing.assert_array_equal(
        out["vertices"][:count_skin], C.parameterize_contour(skin)["points"])
    np.testing.assert_array_equal(
        out["vertices"][-count_cloth:], C.parameterize_contour(cloth)["points"])
    assert out["report"]["skin_loop_sha256"]
    assert out["report"]["cloth_loop_sha256"]


def test_tall_loft_normalizes_both_loops_to_same_winding_and_back_seam():
    count = 32
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    skin = np.c_[0.20 * np.cos(theta), 0.16 * np.sin(theta),
                 np.full(count, 0.5015)]
    cloth = np.c_[0.19 * np.cos(theta), 0.15 * np.sin(theta),
                  np.full(count, 0.4700)]
    # Reversed and independently rolled reproduces the rev-4 input contract.
    out = C.loft_hem_pocket(
        np.roll(skin, 9, axis=0), np.roll(cloth[::-1], 3, axis=0),
        target_edge_length_m=0.006, max_step_ratio=1.10)
    alignment = out["report"]["alignment"]
    assert alignment["before"]["same_direction"] is False
    assert alignment["after"]["same_direction"] is True
    assert alignment["after"]["skin_s0"][1] > 0.0
    assert alignment["after"]["cloth_s0"][1] > 0.0
    assert abs(alignment["after"]["skin_s0"][0]) < 1e-12
    assert abs(alignment["after"]["cloth_s0"][0]) < 1e-12


def test_rev4d_loft_count_matches_local_density_for_393_point_input_loop():
    # The input sample count is deliberately the rejected raw-loop count.  Its
    # circumference and the frozen 6.3 mm target determine the output count.
    theta = np.linspace(0.0, 2.0 * np.pi, 393, endpoint=False)
    loop = np.c_[0.1203 * np.cos(theta), 0.1203 * np.sin(theta),
                 np.zeros(len(theta))]
    assert 115 <= C.loft_count_from_density((loop, loop), 0.0063) <= 125


def test_rev4d_loft_count_uses_mean_circumference_of_both_loops():
    theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    small = np.c_[0.10 * np.cos(theta), 0.10 * np.sin(theta),
                  np.zeros(len(theta))]
    large = np.c_[0.14 * np.cos(theta), 0.14 * np.sin(theta),
                  np.zeros(len(theta))]
    expected = round((0.20 * np.pi + 0.28 * np.pi) / 2.0 / 0.0063)
    assert C.loft_count_from_density((small, large), 0.0063) == expected


def test_rev4d_ruled_loft_has_density_matched_equal_rows_and_exact_cosine_points():
    theta_a = np.linspace(0.0, 2.0 * np.pi, 41, endpoint=False)
    theta_b = np.linspace(0.0, 2.0 * np.pi, 37, endpoint=False)
    skin = np.c_[0.20 * np.cos(theta_a), 0.16 * np.sin(theta_a),
                 np.full(len(theta_a), 0.5015)]
    cloth = np.c_[0.19 * np.cos(theta_b), 0.15 * np.sin(theta_b),
                  np.full(len(theta_b), 0.4700)]

    out = C.ruled_loft_hem_pocket(
        skin, cloth, target_edge_length_m=0.0063)

    assert out["report"]["profile"] == "ruled-equal-count-cosine"
    expected_n = C.loft_count_from_density((skin, cloth), 0.0063)
    assert out["report"]["N"] == expected_n
    assert out["report"]["K"] == 5
    assert out["report"]["projection"] == "none"
    assert out["row_vertex_counts"] == [expected_n] * 6
    assert len(out["vertices"]) == expected_n * 6
    assert len(out["faces"]) == expected_n * 5 * 2

    rows = out["vertices"].reshape(6, expected_n, 3)
    for k in range(6):
        weight = (1.0 - np.cos(np.pi * k / 5.0)) / 2.0
        np.testing.assert_allclose(
            rows[k], (1.0 - weight) * rows[0] + weight * rows[-1],
            atol=1e-14)


def test_rev4d_ruled_loft_reports_every_row_and_clean_quads():
    theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    skin = np.c_[0.20 * np.cos(theta), 0.16 * np.sin(theta),
                 np.full(len(theta), 0.5015)]
    cloth = np.c_[0.19 * np.cos(theta), 0.15 * np.sin(theta),
                  np.full(len(theta), 0.4700)]

    out = C.ruled_loft_hem_pocket(
        skin, cloth, target_edge_length_m=0.0063)

    table = out["report"]["per_row"]
    assert len(table) == out["report"]["K"] + 1
    assert table[0]["row"] == 0
    assert table[-1]["row"] == out["report"]["K"]
    assert table[-1]["mean_edge_to_next_mm"] is None
    assert all(row["quad_dihedral_gt_60"] == 0 for row in table)
    assert out["report"]["first_crossing"] is None
    assert set(table[0]) == {
        "row", "z_mean_m", "radius_mean_m", "radius_min_m",
        "radius_max_m", "mean_edge_along_row_mm",
        "mean_edge_to_next_mm", "quad_dihedral_gt_60",
    }


def test_rev4d_ruled_assembly_retopologizes_both_sheet_boundaries():
    vertices, faces = _tube([0.0, 0.498, 0.502, 1.0], count=11)
    cut = C.cut_hem_pocket(
        vertices, faces, np.arange(len(faces)), z_hem=0.5,
        half_gap_m=0.0015, snap_epsilon_m=0.0)

    assembled = C.assemble_ruled_pocket_surface(
        cut, cut["cloth"]["vertices"],
        target_edge_length_m=0.5)

    assert assembled["report"]["N"] == C.loft_count_from_density((
        cut["skin"]["vertices"][cut["skin"]["hem_loop"]],
        cut["cloth"]["vertices"][cut["cloth"]["hem_loop"]],
    ), 0.5)
    assert assembled["report"]["profile"] == "ruled-equal-count-cosine"
    assert assembled["report"]["connected_components"] == 1
    assert assembled["report"]["boundary_loop_count"] == 2
    assert assembled["report"]["same_direction_twice"] == 0
    assert assembled["report"]["non_manifold_edges"] == 0
    assert len(assembled["bridge_face_ids"]) == assembled["report"]["N"] * 3 * 2


def test_rev4e_assembly_enables_c1_endpoint_tangents_explicitly():
    vertices, faces = _tube([0.0, 0.498, 0.502, 1.0], count=11)
    cut = C.cut_hem_pocket(
        vertices, faces, np.arange(len(faces)), z_hem=0.5,
        half_gap_m=0.0015, snap_epsilon_m=0.0)

    assembled = C.assemble_ruled_pocket_surface(
        cut, cut["cloth"]["vertices"], target_edge_length_m=0.5,
        c1_endpoint_tangents=True)

    assert assembled["report"]["profile"] == "hermite-equal-count-c1"
    assert assembled["report"]["tangents"]["scale"] == \
        "unit-direction-times-band-height"
    assert assembled["report"]["cloth_boundary_retopology"][
        "adapter_schedule"][-2:] == [assembled["report"]["N"]] * 2


def test_rev4e_loft_tangents_from_neighbours_follow_sloped_join():
    skin = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    cloth = np.asarray([[0.9, 0.0, -0.0315], [0.0, 0.9, -0.0315]])
    skin_neighbour = skin + np.asarray([0.002, 0.0, 0.010])
    cloth_neighbour = cloth + np.asarray([-0.003, 0.0, -0.012])

    out = C.loft_tangents_from_neighbours(
        skin, cloth, skin_neighbour, cloth_neighbour,
        band_height_m=0.0315)

    expected_a = skin - skin_neighbour
    expected_a *= 0.0315 / np.linalg.norm(expected_a, axis=1)[:, None]
    expected_b = cloth_neighbour - cloth
    expected_b *= 0.0315 / np.linalg.norm(expected_b, axis=1)[:, None]
    np.testing.assert_allclose(out["skin"], expected_a)
    np.testing.assert_allclose(out["cloth"], expected_b)
    assert out["report"]["scale"] == "unit-direction-times-band-height"


def test_rev4e_hermite_loft_uses_neighbour_tangents_and_exact_endpoints():
    theta = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    skin = np.c_[0.20 * np.cos(theta), 0.16 * np.sin(theta),
                 np.full(len(theta), 0.5015)]
    cloth = np.c_[0.19 * np.cos(theta), 0.15 * np.sin(theta),
                  np.full(len(theta), 0.4700)]
    skin_neighbour = np.c_[0.202 * np.cos(theta), 0.162 * np.sin(theta),
                           np.full(len(theta), 0.5080)]
    cloth_neighbour = np.c_[0.188 * np.cos(theta), 0.148 * np.sin(theta),
                            np.full(len(theta), 0.4635)]

    out = C.ruled_loft_hem_pocket(
        skin, cloth, target_edge_length_m=0.0063,
        skin_neighbour_points=skin_neighbour,
        cloth_neighbour_points=cloth_neighbour)
    n = out["report"]["N"]
    rows = out["vertices"].reshape((out["report"]["K"] + 1, n, 3))

    assert out["report"]["profile"] == "hermite-equal-count-c1"
    np.testing.assert_allclose(rows[0], C._even_closed(
        C._align_closed(skin, cloth)[0], n), atol=1e-12)
    np.testing.assert_allclose(rows[-1], C._even_closed(
        C._align_closed(skin, cloth)[1], n), atol=1e-12)
    assert out["report"]["tangents"]["scale"] == \
        "unit-direction-times-band-height"


def test_rev4f_relax_join_rows_spreads_synthetic_step_along_band_only():
    count = 24
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    def ring(radius, z):
        return np.c_[radius * np.cos(theta), radius * np.sin(theta),
                     np.full(count, z)]

    # Above is the fixed loft K-1 row.  Join row zero carries the abrupt
    # radial step into three rows of offset-cloth authority below it.
    source_rows = [ring(1.20, z) for z in (2.0, 1.33, 0.67, 0.0)]
    vertices = np.vstack([ring(1.00, 3.0), *source_rows])
    above = np.arange(count, dtype=np.int64)
    rows = [np.arange((index + 1) * count, (index + 2) * count,
                      dtype=np.int64) for index in range(4)]
    reference_vertices, reference_faces = _tube(
        [0.0, 0.67, 1.33, 2.0], count=count)
    reference_vertices[:, :2] *= 1.20
    before = vertices.copy()

    out = C.relax_join_rows(
        vertices, zone=C.UNDER_GARMENT_ZONE, above_row=above,
        join_rows=rows, reference_vertices=reference_vertices,
        reference_faces=reference_faces, rows=2, iterations=10)

    np.testing.assert_array_equal(out["vertices"][above], before[above])
    np.testing.assert_array_equal(out["vertices"][rows[3]], before[rows[3]])
    assert np.linalg.norm(out["vertices"][rows[0]] - before[rows[0]]) > 0.0
    # Reprojected rows 1-2 stay on the triangulated offset-cloth authority.
    assert out["report"]["reprojection_residual_max_mm"] < 1e-8
    # The relaxation itself has no circumferential component; exact
    # triangulated-surface reprojection is reported separately.
    assert out["report"][
        "preprojection_circumferential_displacement_max_mm"] < 1e-8
    assert out["report"]["zone"] == C.UNDER_GARMENT_ZONE
    assert out["report"]["relaxed_rows"] == 2
    assert out["report"]["iterations"] == 10


def test_uniform_radial_offset_preserves_cut_plane():
    vertices = np.asarray([
        [-.2, -.2, .50], [.2, -.2, .50], [.2, .2, .50], [-.2, .2, .50],
        [-.2, -.2, .40], [.2, -.2, .40], [.2, .2, .40], [-.2, .2, .40],
    ])
    faces = np.asarray([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    out = C.offset_cloth_sheet(
        vertices, faces, hem_loop=[0, 1, 2, 3], hip_loops=[[4, 5, 6, 7]],
        t_mm=3.0, iterations=0, feather_rings=1, radial_only=True)
    np.testing.assert_allclose(out["vertices"][:, 2], vertices[:, 2])
    assert out["report"]["direction"] == "radial-xy-cut-plane-preserving"
