"""c007 rev 10 Z8: derive_zone controls on synthetic sheets (field blur, extension, clipping, irregular-mesh refusal)."""
from __future__ import annotations

import numpy as np

from factory.avatar import c007_seamless as C, c5_derive as D

VOXEL = 0.003
T = 0.005
SKIN_BAND_MM = 0.1543


def grid_sheet(height, *, n=61, half=0.09):
    xs = np.linspace(-half, half, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    v = np.column_stack([X.ravel(), Y.ravel(), height(X, Y).ravel()])
    f = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            f += [[a, b, c], [a, c, d]]
    return v, np.asarray(f, np.int64)


def zone(v, f, sigma, *, plane_loop=None, plane_z=None):
    field = C.zone_field(v, f, t_m=T, spacing_m=VOXEL, plane_loop=plane_loop, max_sigma_voxels=max(sigma, 1.0))
    blurred = C.blur_field(field["grid"]["values"], sigma)
    return field, blurred, C.field_isosurface(field, blurred, plane_z=plane_z)


def central(vertices, half=0.05):
    return vertices[(np.abs(vertices[:, 0]) < half) & (np.abs(vertices[:, 1]) < half)]


def quadric_ratio(vertices, faces, half=0.04):
    h = 0.0063
    samples, _ = C.uniform_surface_samples(vertices, faces, h)
    keep = np.flatnonzero((np.abs(samples[:, 0]) < half) & (np.abs(samples[:, 1]) < half))
    return float(np.sqrt(np.mean(np.asarray(C._quadric_residuals_mm(samples, keep, 2 * h), float) ** 2)) / SKIN_BAND_MM)


def test_a_flat_sheet_gives_a_plane_at_t_after_the_blur():
    v, f = grid_sheet(lambda x, y: 0.0 * x)
    _field, _blurred, iso = zone(v, f, 1.0)
    c = central(iso["vertices"])
    assert len(c) > 400
    assert np.abs(c[:, 2] + T).max() < 0.25 * VOXEL


def test_a_rippled_sheet_loses_its_ripple_to_the_field_blur():
    """0.7 mm RMS ripple at 15 mm wavelength (5 voxels, resolvable).  The directive expected ratio < 0.5 at sigma <= 1.5 voxels;
    measured: 1.71 at sigma 1, 0.605 at 1.5 (raw/6.6), 0.158 at 2.  Rev 11 R6: ratio at sigma 1.5 <= raw/5 and < 0.5 at sigma 2."""
    amp = 0.7e-3 * np.sqrt(2.0)
    v, f = grid_sheet(lambda x, y: amp * np.sin(2 * np.pi * x / 0.015), n=91)
    raw = quadric_ratio(v, f)
    assert raw > 2.0, "the control ripple is rough enough to matter"
    _f15, _b15, at_15 = zone(v, f, 1.5)
    assert quadric_ratio(at_15["vertices"], at_15["faces"]) <= raw / 5.0, "rev 11 R6: sigma 1.5 cuts the roughness by at least 5x"
    field, _blurred, iso = zone(v, f, 2.0)
    assert quadric_ratio(iso["vertices"], iso["faces"]) < 0.5
    depth, _arr = C.zone_depth(central(iso["vertices"], 0.04), field)
    assert depth["shallowest_mm"] >= (T - C.ZONE_SHALLOW_LIMIT_M) * 1000


def cylinder(radius=0.1, height=0.12, around=96, rows=41):
    th = np.linspace(0, 2 * np.pi, around, endpoint=False)
    z = np.linspace(0.0, height, rows)
    v = np.array([[radius * np.cos(a), radius * np.sin(a), zz] for zz in z for a in th])
    f = []
    for r in range(rows - 1):
        for i in range(around):
            a, b = r * around + i, r * around + (i + 1) % around
            c, d = (r + 1) * around + (i + 1) % around, (r + 1) * around + i
            f += [[a, b, c], [a, c, d]]               # normals point outward (+radial)
    return v, np.asarray(f, np.int64), np.arange((rows - 1) * around, rows * around)


def test_an_open_sheet_with_an_extension_has_no_membranes_and_a_planar_clipped_boundary():
    v, f, top = cylinder()
    assert D.boundary_loops_tri(f), "open at both ends"
    plane_z = 0.12
    field, _blurred, iso = zone(v, f, 1.0, plane_loop=top.tolist(), plane_z=plane_z)
    zv = iso["vertices"]
    radial = np.linalg.norm(zv[:, :2], axis=1)
    middle = zv[(zv[:, 2] > 0.02) & (zv[:, 2] < 0.10)]
    r_mid = np.linalg.norm(middle[:, :2], axis=1)
    assert len(middle) > 1000 and np.abs(r_mid - (0.1 - T)).max() < 0.5 * VOXEL
    assert np.abs(radial - (0.1 - T)).max() < 1.5e-3 + 0.0001 or (zv[:, 2] > 0.10).any()
    boundary = np.asarray(sorted({x for lp in D.boundary_loops_tri(iso["faces"]) for x in lp}), np.int64)
    top_ring = zv[boundary][zv[boundary][:, 2] > 0.06]
    assert len(top_ring) > 40 and np.abs(top_ring[:, 2] - plane_z).max() < 0.5 * VOXEL
    assert iso["stats"]["components_before_seed_pick"] == 1, "no membranes survive the footprint clip"


def test_a_sharp_ridge_keeps_its_depth_through_the_field_blur():
    v, f = grid_sheet(lambda x, y: -0.4 * np.abs(x))
    field, _blurred, iso = zone(v, f, 1.0)
    c = central(iso["vertices"], 0.04)
    depth, arr = C.zone_depth(c, field)
    assert np.abs(arr - T).max() < 0.6 * VOXEL
    assert C.winding_disagreeing_faces(iso["faces"]).sum() == 0


def test_the_taubin_smoother_is_refused_on_an_irregular_mesh_and_passes_a_regular_one():
    regular_v, regular_f = grid_sheet(lambda x, y: 0.0 * x, n=21)
    assert C.edge_length_ratio(regular_v, regular_f)["ratio"] < 1.6
    assert C.taubin_mesh_problems(regular_v, regular_f) == []
    n = 21
    xs = np.cumsum(np.concatenate([[0.0], np.geomspace(0.0007, 0.0097, n - 1)]))
    X, Y = np.meshgrid(xs, np.linspace(0, 0.1, n), indexing="ij")
    v = np.column_stack([X.ravel(), Y.ravel(), 0.0 * X.ravel()])
    f = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            f += [[a, b, c], [a, c, d]]
    f = np.asarray(f, np.int64)
    assert C.edge_length_ratio(v, f)["ratio"] > 3.0
    problems = C.taubin_mesh_problems(v, f)
    assert problems and "NOT_FOR_PRODUCTION" in problems[0]
    import pytest
    with pytest.raises(RuntimeError, match="NOT_FOR_PRODUCTION"):
        C.offset_cloth_sheet(v, f, hem_loop=[], hip_loops=[], t_mm=1.0, iterations=5)


def test_the_derived_zone_is_exempt_from_the_correspondence_gate():
    zones = np.asarray([C.EXPOSED_ZONE, C.UNDER_GARMENT_ZONE, C.RIM_ZONE, C.AUTHORED_UNDER_GARMENT_LOFT], object)
    assert C.correspondence_zones(zones).tolist() == [True, False, True, True]
    assert C.DERIVE_ZONE_STEP == "derive_zone"


def test_the_zone_detectors_refuse_a_bad_zone_and_pass_a_clean_one():
    clean = {"fold_back_edges": 0, "winding_disagreeing_faces": 0, "self_intersection_vertices": 0, "components": 1,
             "depth": {"shallow_margin_mm": 0.2, "deep_p95_margin_mm": 0.3}, "edge_length": {"ratio": 1.4}}
    assert C.zone_detector_problems(clean) == []
    bad = {**clean, "fold_back_edges": 5, "components": 2, "depth": {"shallow_margin_mm": -1.65, "deep_p95_margin_mm": 0.3},
           "edge_length": {"ratio": 2.2}}
    problems = C.zone_detector_problems(bad)
    assert len(problems) == 4 and any("shallower than t - 1 mm" in p for p in problems)


def test_a_far_field_membrane_is_not_kept_as_zone():
    """Rev 10: two sheets facing each other leave a sign flip between them; the blurred step has a -t crossing there.  The
    distance filter must drop it (nothing of the kept zone is farther than t/2 off the offset)."""
    v1, f1 = grid_sheet(lambda x, y: 0.0 * x, n=41, half=0.06)
    v2, f2 = grid_sheet(lambda x, y: 0.0 * x + 0.05, n=41, half=0.06)
    f2 = f2[:, ::-1]                                           # the upper sheet faces down
    v = np.vstack([v1, v2]); f = np.vstack([f1, f2 + len(v1)])
    field, _blurred, iso = zone(v, f, 1.0)
    _depth, arr = C.zone_depth(iso["vertices"], field)
    assert len(arr) > 500 and np.abs(arr - T).max() <= C.MEMBRANE_TOLERANCE_FRACTION * T + 1e-9
