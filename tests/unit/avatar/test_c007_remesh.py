"""c007 rev 11 Z10 controls: the isotropic remesher on analytic surfaces (sphere, torus) and the R2 depth spec."""
from __future__ import annotations

import numpy as np
import pytest

from factory.avatar import c007_seamless as C

pytest.importorskip("pymeshlab")

VOXEL = 0.003155
TARGET = 0.00631


def analytic_grid(sdf, half):
    axes = np.arange(-half, half + VOXEL, VOXEL)
    X, Y, Z = np.meshgrid(axes, axes, axes, indexing="ij")
    values = sdf(X, Y, Z)
    return values, {"origin": np.array([axes[0]] * 3), "spacing": VOXEL}


def remesh_of(sdf, half):
    values, grid = analytic_grid(sdf, half)
    v, f = C.surface_nets(values, grid["origin"], grid["spacing"])
    out = C.isotropic_remesh(v, f, target_edge_m=TARGET, blurred=values, grid=grid, level=0.0)
    return v, f, out


def test_a_sphere_is_remeshed_isotropically_within_a_quarter_voxel_of_the_sphere():
    r = 0.08
    _v, _f, out = remesh_of(lambda x, y, z: np.sqrt(x * x + y * y + z * z) - r, 0.1)
    ov, of = out["vertices"], out["faces"]
    assert C.edge_length_ratio(ov, of)["ratio"] < 1.6
    assert C.fold_back_edge_count(ov, of) == 0
    assert np.abs(np.linalg.norm(ov, axis=1) - r).max() < 0.25 * VOXEL


def test_a_torus_is_remeshed_isotropically_within_a_quarter_voxel_of_the_torus():
    R, r = 0.07, 0.03
    def sdf(x, y, z):
        return np.sqrt((np.sqrt(x * x + y * y) - R) ** 2 + z * z) - r
    _v, _f, out = remesh_of(sdf, 0.11)
    ov, of = out["vertices"], out["faces"]
    assert C.edge_length_ratio(ov, of)["ratio"] < 1.6
    assert C.fold_back_edge_count(ov, of) == 0
    assert np.abs(sdf(ov[:, 0], ov[:, 1], ov[:, 2])).max() < 0.25 * VOXEL


def test_the_surface_nets_input_is_not_already_isotropic_so_the_remesher_does_work():
    v, f, out = remesh_of(lambda x, y, z: np.sqrt(x * x + y * y + z * z) - 0.08, 0.1)
    assert C.edge_length_ratio(v, f)["ratio"] > C.edge_length_ratio(out["vertices"], out["faces"])["ratio"]


def test_the_shallow_side_depth_spec_is_the_wrinkle_envelope_not_a_window_around_t():
    t = 0.005335
    wrinkle = 0.000251
    ok = np.full(100, t)
    assert C.zone_depth_problems_v2(ok, wrinkle_p95_m=wrinkle, t_m=t) == []
    trough_bridging = np.concatenate([ok, [0.0028]])              # 2.5 mm shallower than t, well above the 1.25 mm floor
    assert C.zone_depth_problems_v2(trough_bridging, wrinkle_p95_m=wrinkle, t_m=t) == []
    poking = np.concatenate([ok, [0.0011]])                       # a wrinkle pokes through
    assert any("wrinkle envelope" in p for p in C.zone_depth_problems_v2(poking, wrinkle_p95_m=wrinkle, t_m=t))
    too_deep = np.full(100, t + 0.0015)
    assert any("deep side" in p for p in C.zone_depth_problems_v2(too_deep, wrinkle_p95_m=wrinkle, t_m=t))


def test_the_depth_sign_comes_from_the_field_not_from_a_coplanar_face_normal():
    """Rev 11: a point in the plane of a flat ledge triangle has a face-normal dot of exactly 0, so np.sign gave depth 0 for a
    real distance of several mm (the hem shelf).  The field sign gives a non-zero, correctly signed depth."""
    n = 31
    xs = np.linspace(-0.06, 0.06, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    v = np.column_stack([X.ravel(), Y.ravel(), 0.0 * X.ravel()])
    f = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            f += [[a, b, c], [a, c, d]]
    f = np.asarray(f, np.int64)
    g = C.sheet_signed_distance_grid(v, f, spacing_m=0.003, band_m=0.02)
    pts = np.array([[0.0, 0.0, -0.005], [0.0, 0.0, 0.005], [0.07, 0.0, 0.0]])
    depth = C.zone_raw_depth(pts, v, f, g["values"], g)
    assert abs(depth[0] - 0.005) < 1e-6 and abs(depth[1] + 0.005) < 1e-6
    assert abs(abs(depth[2]) - 0.01) < 1e-6, "in the sheet plane, beyond its edge: a real distance, not 0"


def test_a_hem_loop_off_the_cut_plane_is_refused():
    v = np.array([[0.1, 0.0, 1.0], [0.0, 0.1, 1.0], [-0.1, 0.0, 1.0], [0.0, -0.1, 0.993]])
    problems = C.hem_loop_planarity_problems(v, [0, 1, 2, 3], 1.0)
    assert problems and "1 of 4" in problems[0]
    assert C.hem_loop_planarity_problems(v[:3], [0, 1, 2], 1.0) == []
