import copy
import json
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C


ROOT = Path(__file__).resolve().parents[3]


def test_s1_requires_seamless_undersheet_exclusion_before_decimation():
    good = {"boundary_loop_count": 4,
            "under_sheet_status": "EXCLUDED_SEAMLESSLY",
            "unexpected_waist_boundary_edges": 0}
    assert C.extraction_problems(good) == []
    retained = good | {"under_sheet_status": "RETAINED_SECOND_SHEET"}
    assert "not excluded" in C.extraction_problems(retained)[0]
    opened = good | {"boundary_loop_count": 5,
                     "unexpected_waist_boundary_edges": 558}
    problems = C.extraction_problems(opened)
    assert any("loop count" in problem for problem in problems)
    assert any("558 unexpected" in problem for problem in problems)


def _ring(planarity=0.2):
    return {
        "construction_profile": C.PROFILE,
        "chirality_ok": True,
        "interfaces": {"tail-root": {
            "planar_dev_mm": planarity, "closed": True,
            "vertex_count": 12, "boundary_edges": 12,
        }},
    }


def test_x1_open_tail_ring_has_no_socket_collar_subject():
    metrics = _ring()
    metrics["authored_socket"] = {
        "collar_dihedral_p95_deg": 179.0,
        "status": "NOT_APPLICABLE_OPEN_INTERFACE",
    }
    assert C.tail_ring_problems(metrics) == []


def test_x1_nonplanar_tail_ring_fails():
    problems = C.tail_ring_problems(_ring(planarity=3.0))
    assert problems == ["tail-root ring planarity 3.0 mm > 1.0 mm"]


def test_x1_c004_crumpled_record_still_fails_by_ring_planarity():
    path = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c006-blocker/metrics-c006-plan-c6s.json"
    metrics = json.loads(path.read_text("utf-8"))["metrics"]
    metrics["construction_profile"] = C.PROFILE
    metrics["interfaces"]["tail-root"]["boundary_edges"] = metrics["interfaces"]["tail-root"]["vertex_count"]
    assert any("5.1066" in problem for problem in C.tail_ring_problems(metrics))


def test_x2_smooth_offset_zone_passes_below_half_adjacent_skin_rms():
    metrics = {"garment_zone_smoothness": {
        "zone_highpass_rms_mm": 0.24,
        "hem_adjacent_exposed_rms_mm": 0.50,
    }}
    assert C.garment_zone_smoothness_problems(metrics) == []


def test_x2_unremoved_hem_ridge_fails():
    metrics = {"garment_zone_smoothness": {
        "zone_highpass_rms_mm": 0.41,
        "hem_adjacent_exposed_rms_mm": 0.50,
    }}
    assert "hem ridge" in C.garment_zone_smoothness_problems(metrics)[0]


def test_x2_unmeasured_zone_fails_closed():
    assert C.garment_zone_smoothness_problems({}) == [
        "garment-zone smoothness was not measured"]


def test_rev4h_under_garment_zone_outside_cloth_fails():
    metrics = {"under_garment_zone_bounds": {
        "max_signed_outside_mm": 2.0,
        "max_inward_deviation_from_raw_offset_mm": 3.0,
        "measured_wrinkle_depth_mm": 4.0,
    }}
    assert C.under_garment_zone_bounds_problems(metrics) == [
        "under-garment skin protrudes 2.000000 mm outside source cloth"]


def test_rev4h_under_garment_zone_inward_limit_is_wrinkle_depth_plus_one_mm():
    metrics = {"under_garment_zone_bounds": {
        "max_signed_outside_mm": 0.0,
        "max_inward_deviation_from_raw_offset_mm": 5.1,
        "measured_wrinkle_depth_mm": 4.0,
    }}
    assert C.under_garment_zone_bounds_problems(metrics) == [
        "under-garment inward deviation 5.100000 mm > measured wrinkle depth "
        "4.000000 mm + 1.0 mm"]


def test_rev4h_under_garment_zone_inside_and_within_measured_depth_passes():
    metrics = {"under_garment_zone_bounds": {
        "max_signed_outside_mm": -0.01,
        "max_inward_deviation_from_raw_offset_mm": 4.9,
        "measured_wrinkle_depth_mm": 4.0,
    }}
    assert C.under_garment_zone_bounds_problems(metrics) == []


def _rev4h_wrinkled_strip():
    rows, columns = 9, 12
    vertices = []
    for row in range(rows):
        for column in range(columns):
            z = (0.020 * np.sin(column * 1.7) * np.sin((row + 1) * 1.3)
                 if 0 < row < 4 else
                 (0.004 * np.sin(column * 0.8) if row > 4 else 0.0))
            vertices.append([column * 0.05, row * 0.05, z])
    faces, zones = [], []
    for row in range(rows - 1):
        for column in range(columns - 1):
            a = row * columns + column
            b, c, d = a + 1, a + columns + 1, a + columns
            faces.extend(([a, b, c], [a, c, d]))
            zone = C.UNDER_GARMENT_ZONE if row <= 3 else C.EXPOSED_ZONE
            zones.extend((zone, zone))
    zone_vertices = np.zeros(len(vertices), bool)
    zone_vertices[:5 * columns] = True
    protected = np.zeros(len(vertices), bool)
    protected[:columns] = True
    protected[4 * columns:5 * columns] = True
    return (np.asarray(vertices, float), np.asarray(faces, np.int64),
            np.asarray(zones, object), zone_vertices, protected)


def test_rev4h_smooth_authored_zone_reaches_target_in_twenty_iteration_blocks():
    vertices, faces, zones, zone, protected = _rev4h_wrinkled_strip()
    out = C.smooth_authored_zone(
        vertices, faces, zone, face_zones=zones,
        protected_vertices=protected, target_ratio=0.5, max_iters=200)
    assert out["report"]["iterations_used"] % 20 == 0
    assert out["report"]["before_ratio"] > 0.5
    assert out["report"]["after_ratio"] <= 0.5


def test_rev4h_smooth_authored_zone_never_moves_exposed_or_protected_vertices():
    vertices, faces, zones, zone, protected = _rev4h_wrinkled_strip()
    out = C.smooth_authored_zone(
        vertices, faces, zone, face_zones=zones,
        protected_vertices=protected, target_ratio=0.5, max_iters=200)
    np.testing.assert_array_equal(out["vertices"][~zone], vertices[~zone])
    np.testing.assert_array_equal(out["vertices"][protected], vertices[protected])


def test_m8_measures_raw_wrinkles_then_smooths_before_inward_offset():
    rows, columns = 7, 10
    vertices = []
    for row in range(rows):
        for column in range(columns):
            angle = 2.0 * np.pi * column / columns
            radius = 1.0 + (0.012 * np.sin(3.0 * angle)
                            if 0 < row < rows - 1 else 0.0)
            vertices.append([
                radius * np.cos(angle), radius * np.sin(angle), row * 0.05])
    faces = []
    for row in range(rows - 1):
        for column in range(columns):
            nxt = (column + 1) % columns
            a, b = row * columns + column, row * columns + nxt
            c, d = (row + 1) * columns + column, (row + 1) * columns + nxt
            faces.extend(([a, b, d], [a, d, c]))
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    hem = list(range((rows - 1) * columns, rows * columns))
    hip = [list(range(columns))]

    out = C.smooth_then_offset_cloth_sheet(
        vertices, faces, hem_loop=hem, hip_loops=hip,
        t_mean_mm=2.9, iterations=20, feather_rings=0,
        allow_irregular_taubin=True)       # legacy M8 measurement on an irregular fixture; rev 10 D6 refuses it by default

    report = out["report"]
    assert report["stage_order"] == [
        "measure_raw_cloth_highpass",
        "smooth_raw_cloth",
        "offset_smoothed_cloth_inward",
    ]
    assert report["raw_wrinkle_amplitude_p95_mm"] > 0.0
    assert report["t_zone_mm"] == max(
        2.9, report["raw_wrinkle_amplitude_p95_mm"] + 1.0)
    np.testing.assert_array_equal(out["smoothed_reference"][hem], vertices[hem])
    assert np.linalg.norm(
        out["vertices"] - out["smoothed_reference"], axis=1).max() > 0.0


def test_x2_measurement_reports_zone_and_adjacent_exposed_rms():
    # Two face-labelled halves of one gently bent strip.  This verifies the
    # measurement subject and boundary partition; the separate frozen-gate
    # tests above own the acceptance limit.
    count = 12
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    vertices = np.vstack([
        np.c_[np.cos(theta), np.sin(theta), np.full(count, z)]
        for z in (0.0, 0.1, 0.2, 0.3)])
    faces = []
    for row in range(3):
        for index in range(count):
            nxt = (index + 1) % count
            a, b = row * count + index, row * count + nxt
            c, d = (row + 1) * count + index, (row + 1) * count + nxt
            faces.extend(([a, b, d], [a, d, c]))
    faces = np.asarray(faces, np.int64)
    face_zones = np.asarray([
        C.EXPOSED_ZONE if vertices[face].mean(axis=0)[2] >= 0.2
        else C.AUTHORED_UNDER_GARMENT_LOFT
        for face in faces], object)

    row = C.garment_zone_smoothness_metrics_v1(
        vertices, faces, face_zones, boundary_rings=2)

    assert row["zone_vertices"] > 0
    assert row["hem_adjacent_exposed_vertices"] > 0
    assert row["zone_highpass_rms_mm"] >= 0.0
    assert row["hem_adjacent_exposed_rms_mm"] >= 0.0


def test_h3_boundary_census_reports_count_sizes_and_zones():
    vertices = np.asarray([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
    ])
    faces = np.asarray([[0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int64)
    rows = C._boundary_loop_census(
        vertices, faces,
        vertex_zones=np.asarray(["skin", "skin", "skin", "other"], object),
        declared_interface_count=0)
    assert [(row["size"], row["zone"], row["declared_interface"])
            for row in rows] == [(3, "skin", False)]


def _g2_row(maximum=20.0):
    return {"dihedral_p95_deg": 10.0, "dihedral_max_deg": maximum,
            "vertex_edge_ratio_max": 2.0, "tiny_face_count": 0}


def test_x3_scores_all_four_rims_and_the_zone_boundary():
    metrics = {"source_bound_bands": {name: _g2_row() for name in C.G2_BANDS}}
    assert C.source_band_problems(metrics) == []


def test_x3_unmeasured_band_fails_closed():
    metrics = {"source_bound_bands": {
        name: _g2_row() for name in C.G2_BANDS if name != "tail-root"}}
    assert C.source_band_problems(metrics) == ["G2 band tail-root: unmeasured"]


def test_x3_c006_eighty_degree_fold_still_fails():
    metrics = {"source_bound_bands": {name: _g2_row() for name in C.G2_BANDS}}
    metrics["source_bound_bands"]["waistband-zone-boundary"] = _g2_row(80.390954)
    assert C.source_band_problems(metrics) == [
        "G2 band waistband-zone-boundary: dihedral max 80.390954 > 60.0"]


def test_s1_extracts_skin_and_shorts_and_drops_opposed_hem_sheet():
    vertices = np.asarray([
        [-1., -1., .90], [1., -1., .90], [0., 1., .90],
        [-1., -1., 1.10], [1., -1., 1.10], [0., 1., 1.10],
        [-1., -1., .998], [0., 1., .998], [1., -1., .998],
    ])
    faces = np.asarray([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    skin = np.asarray([False, False, False, True, True, True,
                       False, False, False])
    out = C.extract_whole_surface(
        vertices, faces, skin, z_min=.8, z_max=1.2, x_max=2.0,
        waistband_z=1.0)
    assert out["face_ids"].tolist() == [0, 1]
    assert out["skin_face_ids"].tolist() == [1]
    assert out["shorts_face_ids"].tolist() == [0]
    assert out["hem_undersheet_faces_dropped"].tolist() == [2]
    assert len(out["skin_face_ids_sha256"]) == 64


def test_s2_exact_shrinkwrap_and_allocation_are_recorded():
    vertices = np.asarray([[0., 0., 0.], [1., 0., 0.],
                           [1., 1., 0.], [0., 1., 0.]])
    faces = np.asarray([[0, 1, 2], [0, 2, 3]])
    out = C.derive_whole_surface(vertices, faces, target_faces=1)
    assert out["faces"].shape == (2, 3)
    assert out["report"]["allocation_floor"] == 20000
    assert out["report"]["allocation_ceiling"] == 35000
    assert out["report"]["exact_shrinkwrap_max_mm"] == 0.0


def test_h2_close_small_holes_ear_clips_three_vertex_loop_without_moving_vertices():
    vertices = np.asarray([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
    ])
    # Closed tetrahedron with the [0, 2, 1] face absent.
    faces = np.asarray([[0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int64)

    out = C.close_small_holes(
        vertices, faces, max_vertices=6, declared_interface_count=0)

    np.testing.assert_array_equal(out["vertices"], vertices)
    assert len(out["faces"]) == len(faces) + 1
    assert out["report"]["closed_count"] == 1
    assert out["report"]["closed"][0]["vertex_ids"] == [0, 1, 2]
    assert C._boundary_loop_census(
        out["vertices"], out["faces"], declared_interface_count=0) == []


def test_h2_close_small_holes_refuses_seven_vertex_loop():
    count = 7
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    top = np.c_[np.cos(theta), np.sin(theta), np.ones(count)]
    bottom = np.c_[np.cos(theta), np.sin(theta), np.zeros(count)]
    vertices = np.vstack([top, bottom, [[0., 0., 0.]]])
    centre = 2 * count
    faces = []
    for index in range(count):
        nxt = (index + 1) % count
        faces.extend(([index, nxt, count + nxt],
                      [index, count + nxt, count + index],
                      [centre, count + index, count + nxt]))

    with np.testing.assert_raises_regex(RuntimeError, "7 vertices"):
        C.close_small_holes(
            vertices, np.asarray(faces, np.int64), max_vertices=6,
            declared_interface_count=0)


def test_s3_resamples_on_the_exact_fitted_plane():
    theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = np.c_[np.cos(theta), np.sin(theta), np.zeros(8)]
    ring[1, :2] *= .4
    out = C.resample_rings(ring, {"tail-root": list(range(8))})
    row = out["rings"]["tail-root"]
    assert row["closed"] is True
    assert row["source_bound_rows"] == 3
    assert row["planar_dev_mm"] < 1e-9
    assert row["edge_max_mm"] / row["edge_min_mm"] < 2.0


def test_s3_resamples_composite_upper_girdle_without_bridging_loops():
    theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    a = np.c_[np.cos(theta), np.sin(theta), np.zeros(8)]
    b = a + np.asarray([3.0, 0.0, 0.0])
    out = C.resample_rings(
        np.vstack([a, b]),
        {"upper-girdle": [list(range(8)), list(range(8, 16))]})
    row = out["rings"]["upper-girdle"]
    assert row["loop_count"] == 2
    assert row["vertex_count"] == 16
    assert isinstance(row["loop"][0], list)
    assert np.max(out["vertices"][:8, 0]) < 2.0
    assert np.min(out["vertices"][8:, 0]) >= 2.0


def test_s4_offsets_only_garment_and_keeps_exposed_skin_exact():
    vertices = np.asarray([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.],
                           [0., 1., 0.], [2., 0., 0.], [2., 1., 0.]])
    faces = np.asarray([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]])
    garment = np.asarray([False, False, False, False, True, True])
    out = C.offset_garment_zone(vertices, faces, garment, t_mm=3.0,
                                iterations=0, feather_rings=1)
    np.testing.assert_array_equal(out["vertices"][:4], vertices[:4])
    assert out["report"]["exposed_skin_max_displacement_mm"] == 0.0
    assert out["report"]["t_mm"] == 3.0


def test_s5_zone_report_has_no_authored_seam_or_socket():
    points = np.zeros((6, 3))
    faces = np.asarray([[0, 1, 2], [3, 4, 5]])
    garment = np.asarray([False, False, False, True, True, True])
    rings = {name: {"vertex_count": 8, "source_bound_rows": 3}
             for name in ("upper-girdle", "hip-left", "hip-right", "tail-root")}
    report = C.zone_report(points, faces, garment, rings, {"t_mm": 3.0})
    assert report["authored_faces"] == 0
    assert report["authored_socket"] is None
    assert [row["zone"] for row in report["zones"]].count(C.RIM_ZONE) == 4
    assert report["zones"][1]["zone"] == C.UNDER_GARMENT_ZONE

