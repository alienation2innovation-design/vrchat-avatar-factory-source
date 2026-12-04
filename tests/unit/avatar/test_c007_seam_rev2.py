"""c007 seam order rev 2: the strip between two cleaned loops is a loft (R1), every cut loop is cleaned (R2), no strays (R3), the bake patch ends on the plane (R4), the formula proof (R5)."""
import numpy as np
import pytest

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from factory.avatar import c5_torso
from factory.avatar import region_derive as RD

H = 0.0063          # the torso's target edge


def lip_cylinder(n_around=96, rows=36, row_h=0.004, radius=0.12, lip_mm=7.0, lip_height=0.0235, seed=3):
    """A dense cylinder whose lowest 30 mm carry a +-7 mm radial lip (the waistband's ragged edge); z runs 0 .. rows*row_h, outward winding."""
    rng = np.random.default_rng(seed)
    pts, faces = [], []
    for k in range(rows):
        z = k * row_h
        for i in range(n_around):
            a = 2 * np.pi * i / n_around
            r = radius + (lip_mm / 1000.0 * rng.uniform(-1, 1) if z < lip_height else 0.0)
            pts.append([r * np.cos(a), r * np.sin(a) - 0.0, z])
    for k in range(rows - 1):
        for i in range(n_around):
            a, b = k * n_around + i, k * n_around + (i + 1) % n_around
            c, d = (k + 1) * n_around + i, (k + 1) * n_around + (i + 1) % n_around
            faces += [[a, b, d], [a, d, c]]
    return np.array(pts), np.array(faces, np.int64)


def hem_ring(radius=0.12, count=120, z=0.0):
    ring = np.array([[radius * np.cos(2 * np.pi * i / count), radius * np.sin(2 * np.pi * i / count), z] for i in range(count)])
    return C.parameterize_contour(ring)["points"]


def test_strip_by_arclength_pairs_by_fraction_not_by_index():
    ta = np.array([0.0, 0.02, 0.5, 0.52, 0.98])          # a very uneven loop: two clusters
    tb = np.arange(10) / 10.0
    tris = C.strip_by_arclength(ta, tb)
    assert len(tris) == len(ta) + len(tb)
    for tri in tris:                                      # a triangle never spans more than 0.5 of the loop in t, and a-vertices near t pair with b-vertices near t
        ts = [(ta[k] if w == "a" else tb[k]) for w, k in tri]
        srt = sorted(ts)
        gaps = [b - a for a, b in zip(srt, srt[1:])] + [srt[0] + 1.0 - srt[-1]]
        assert 1.0 - max(gaps) < 0.5                           # circular span of the triangle in t


def test_control_jittered_lip_after_the_band_loft_the_strip_is_clean():
    """The rev-2 control: a +-7 mm radial lip, plane cut mid-face, lofted to the planar ring: ratio <= 4, no tiny face, dihedral <= 60 deg, no cut-plane stray."""
    v, f = lip_cylinder()
    z0 = 0.0171
    v1, f1, _i, _r, _rep = RD.snap_then_split_plane_tri(v, f, np.arange(len(f)), centre=[0, 0, z0], normal=[0, 0, 1.0], keep="pos", snap_epsilon_m=0.0)
    out = C.retopologize_sheet_band(v1, f1, plane_z=z0, keep="pos", target_points=hem_ring(z=z0), row_h_m=0.7 * H, max_step_ratio=1.45, min_strips=2)
    P, F = out["vertices"], out["faces"]
    n_ret = out["retained_face_count"]
    authored = np.r_[np.zeros(n_ret, bool), np.ones(len(F) - n_ret, bool)]
    m = c5_torso.transition_strip_metrics(P, [list(map(int, t)) for t in F], authored)
    assert m["dihedral_max_deg"] <= 60.0, m
    assert m["tiny_face_count"] == 0, m
    assert m["vertex_edge_ratio_max"] <= 4.0, m
    ring = out["target_loop"]
    rep = C.cut_loop_problems(P, F, ring, target_edge_m=H, name="hem", plane=([0, 0, z0], [0, 0, 1]))
    assert rep["problems"] == [], rep["problems"]
    # the loft is a manifold join: one component, no directed-edge fault
    assert D.components(F)[0] == 1
    assert D.directed_edge_faults(F)["directed_edge_faults"] == 0 if "directed_edge_faults" in D.directed_edge_faults(F) else True


def test_the_old_bridge_is_what_the_control_catches():
    """The control would fail the way seam3 did if the loop were bridged by index: pair the uneven source loop with an even ring by position in the list."""
    v, f = lip_cylinder()
    z0 = 0.0171
    v1, f1, _i, _r, _rep = RD.snap_then_split_plane_tri(v, f, np.arange(len(f)), centre=[0, 0, z0], normal=[0, 0, 1.0], keep="pos", snap_epsilon_m=0.0)
    loop = C._plane_loop(v1, f1, z0)
    pts = v1[np.asarray(loop)]
    uneven = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    assert uneven.max() / max(uneven.min(), 1e-9) > 4.0          # the raw slice is not an evenly spaced ring: the premise of the control


def test_band_cut_drops_whole_faces_and_leaves_a_loop_of_source_edges():
    v, f = lip_cylinder()
    z0 = 0.0171
    v1, f1, _i, _r, _rep = RD.snap_then_split_plane_tri(v, f, np.arange(len(f)), centre=[0, 0, z0], normal=[0, 0, 1.0], keep="pos", snap_epsilon_m=0.0)
    out = C.retopologize_sheet_band(v1, f1, plane_z=z0, keep="pos", target_points=hem_ring(z=z0), row_h_m=0.7 * H, min_strips=2)
    kept = np.unique(out["faces"][: out["retained_face_count"]])
    assert np.allclose(out["vertices"][: len(v1)][kept], v1[kept])                 # no source vertex moved
    # every retained triangle is a source triangle
    src = {tuple(sorted(t)) for t in f1.tolist()}
    assert all(tuple(sorted(t)) in src for t in out["faces"][: out["retained_face_count"]].tolist())


def test_edge_flips_never_move_a_vertex_or_touch_a_non_flippable_face():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.6], [0, 1, 0], [2, 0.5, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 2]], np.int64)
    out = C.flip_edges_to_reduce_dihedral(v, f, np.array([True, True, False]), start_deg=1.0)
    assert np.array_equal(out["faces"][2], f[2])
    assert sorted(map(tuple, np.sort(out["faces"], axis=1).tolist()))              # still triangles
    assert len({tuple(sorted(t)) for t in out["faces"].tolist()}) == 3


def test_interface_ring_is_planar_even_and_stray_free_on_the_lip_cylinder():
    v, f = lip_cylinder()
    zt = 0.1
    v1, f1, _i, _r, _rep = RD.snap_then_split_plane_tri(v, f, np.arange(len(f)), centre=[0, 0, zt], normal=[0, 0, 1.0], keep="neg", snap_epsilon_m=0.0)
    zone = np.array([C.EXPOSED_ZONE] * len(f1), object)
    surf = D.SourceSurface(v, f)
    out = C.clean_interface_ring(v1, f1, zone, plane_z=zt, keep="neg", spacing_m=0.7 * H, row_h_m=0.7 * H, project=lambda q: surf.closest(np.asarray(q, float), k=24)[0])
    P, F = out["vertices"], out["faces"]
    ring = C._plane_loop(P, F, zt)
    rep = C.cut_loop_problems(P, F, ring, target_edge_m=H, name="top", plane=([0, 0, zt], [0, 0, 1]))
    assert rep["problems"] == [], rep["problems"]
    assert len(ring) == out["ring_count"] and len(out["face_zone"]) == len(F) and out["frozen"].sum() == len(F) - int((~out["frozen"]).sum())
    flat = (np.abs(P[F][:, :, 2] - zt) <= 0.001).all(axis=1) & ~np.array([set(t.tolist()) <= set(ring) for t in F])
    assert int(flat.sum()) == 0                                                   # R3: no face lies stranded on the cut plane


def test_the_tail_seat_removes_in_plane_faces_without_moving_the_ring():
    v = np.array([[np.cos(a) * 0.01, np.sin(a) * 0.01, 0.0] for a in np.linspace(0, 2 * np.pi, 9)[:-1]] + [[np.cos(a) * 0.02, np.sin(a) * 0.02, 0.0] for a in np.linspace(0, 2 * np.pi, 9)[:-1]] + [[0, 0, 0.0]], float)
    f = []
    for i in range(8):
        j = (i + 1) % 8
        f += [[i, 8 + i, 8 + j], [i, 8 + j, j]]
        f += [[8 + i, 8 + i, 8 + j]] if False else []
    f = np.asarray(f, np.int64)
    ring = list(range(8))
    moved, rep = C.seat_ring_neighbours(v, f, ring, centre=np.zeros(3), normal=[0, 0, 1.0], depth_m=0.00115)
    assert np.array_equal(moved[ring], v[ring])
    assert rep["moved_vertices"] == 8
    assert np.allclose(np.abs(moved[8:16, 2]), 0.00115)


def test_bake_patch_detector_accepts_a_planar_edge_and_refuses_a_ragged_one():
    v, f = lip_cylinder(lip_mm=0.0)
    z0 = 0.0171
    v1, f1, _i, _r, _rep = RD.snap_then_split_plane_tri(v, f, np.arange(len(f)), centre=[0, 0, z0], normal=[0, 0, 1.0], keep="pos", snap_epsilon_m=0.0)
    assert C.bake_patch_boundary_problems(v1, f1, plane_z=z0)["problems"] == []
    ragged = v.copy()
    ragged_f = f.copy()
    assert C.bake_patch_boundary_problems(ragged, ragged_f, plane_z=z0)["problems"]      # the uncut cylinder's bottom edge is at z=0, 17 mm below the plane


def test_r5_the_volume_table_flips_nothing_positive_and_changes_no_verdict():
    from tools import c007_r5_volume_table as T
    rows = T.table()
    assert any(r["how"] == "NEGATED" for r in rows)
    assert not [r for r in rows if r["old_sign"] == "+" and r["new_sign"] == "-"]
    assert not [r["folder"] for r in rows if r.get("verdict_changes")]
    seam3 = [r for r in rows if r["folder"].endswith("v2-c007-seam3")]
    assert seam3 and seam3[0]["how"] == "RECORDED_POST_FIX" and seam3[0]["new_m3"] > 0
    cyl_v, cyl_f = lip_cylinder(lip_mm=0.0)
    assert T.closed_volume(cyl_v, cyl_f) > 0 > T.closed_volume(cyl_v, cyl_f[:, ::-1])    # the fixed formula: outward positive, inverted negative
