"""c007 rev 12 controls: wall-plane detector (W1), loft rows from span (W2), S2 leaves frozen faces alone (W3), bounds v2 (W4), X2 sample set (W5)."""
from __future__ import annotations

import numpy as np
import pytest

from factory.avatar import c007_seamless as C


def _tube(radius, z0, z1, *, segments=48, dz=0.01, skip_wedge=None):
    zs = np.arange(z0, z1 + 1e-9, dz)
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    v = np.array([[radius * np.cos(a), radius * np.sin(a), z] for z in zs for a in ang])
    f = []
    for r in range(len(zs) - 1):
        for i in range(segments):
            j = (i + 1) % segments
            a0, a1, b0, b1 = r * segments + i, r * segments + j, (r + 1) * segments + i, (r + 1) * segments + j
            if skip_wedge is not None and skip_wedge[0] <= i < skip_wedge[1]:
                continue
            f += [[a0, a1, b1], [a0, b1, b0]]
    return v, np.asarray(f, np.int64)


def _shelved_tube(shelves, *, segments=48):
    """Upper tube r=0.20 above, lower tube r=0.25 below, a flat annulus at every z in `shelves` bridging them (a horizontal ledge)."""
    parts_v, parts_f, base = [], [], 0
    zs = [0.0] + sorted(shelves) + [2.0]
    for k in range(len(zs) - 1):
        r = 0.25 if k < len(zs) - 2 else 0.20
        v, f = _tube(r, zs[k], zs[k + 1], dz=0.005, segments=segments)
        parts_v.append(v); parts_f.append(f + base); base += len(v)
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    rings = 8
    for z in shelves:
        radii = np.linspace(0.20, 0.25, rings + 1)
        pts = np.array([[r * np.cos(a), r * np.sin(a), z] for r in radii for a in ang])
        f = []
        for k in range(rings):
            for i in range(segments):
                j = (i + 1) % segments
                a0, a1, b0, b1 = k * segments + i, k * segments + j, (k + 1) * segments + i, (k + 1) * segments + j
                f += [[a0, a1, b1], [a0, b1, b0]]
        parts_v.append(pts); parts_f.append(np.asarray(f, np.int64) + base); base += len(pts)
    return np.vstack(parts_v), np.vstack(parts_f)


def test_w1_plain_wall_does_not_move_the_cut():
    v, f = _tube(0.25, 0.0, 2.0)
    r = C.wall_cut_plane(v, f, start_z=1.0, centre_xy=(0.0, 0.0))
    assert r["found"] and r["moved_mm"] == 0.0 and C.wall_cut_problems(r) == []


def test_w1_shelf_moves_the_cut_below_the_window():
    v, f = _shelved_tube([1.0])
    r = C.wall_cut_plane(v, f, start_z=1.0, centre_xy=(0.0, 0.0))
    assert r["found"]
    assert 3.0 <= r["moved_mm"] <= 5.0, r["moved_mm"]          # first plane whose +-3 mm window no longer reaches the ledge
    assert r["scan"][0]["bad_sectors"] == list(range(24))      # every sector is shelf at the start
    assert r["shelf_height_mm"] >= 3.0


def test_w1_no_wall_within_40mm_stops():
    v, f = _shelved_tube([1.0 - 0.005 * k for k in range(0, 12)])  # ledges every 5 mm: a 6 mm-wide window never clears in 40 mm
    r = C.wall_cut_plane(v, f, start_z=1.0, centre_xy=(0.0, 0.0))
    assert not r["found"]
    assert "no wall-like cut plane within 40 mm" in C.wall_cut_problems(r)[0]


def test_w1_an_empty_sector_is_no_evidence():
    v, f = _tube(0.25, 0.0, 2.0, skip_wedge=(0, 4))              # 4 of 48 columns missing = 30 degrees = at least one empty 15-degree sector
    r = C.wall_cut_plane(v, f, start_z=1.0, centre_xy=(0.0, 0.0))
    assert not r["found"]


def test_w1_one_bad_sector_is_enough_to_reject():
    """A ledge over only part of the circumference (the real shelf covers 17 % of the loop) still blocks the plane."""
    v, f = _tube(0.25, 0.0, 2.0)
    base = len(v)
    angles = np.linspace(0, np.pi / 2, 9)
    radii = np.linspace(0.25, 0.30, 9)
    pts = np.array([[r * np.cos(a), r * np.sin(a), 1.0] for r in radii for a in angles])
    ff = []
    for k in range(8):
        for i in range(8):
            a0, a1, b0, b1 = k * 9 + i, k * 9 + i + 1, (k + 1) * 9 + i, (k + 1) * 9 + i + 1
            ff += [[base + a0, base + a1, base + b1], [base + a0, base + b1, base + b0]]
    v2 = np.vstack([v, pts])
    f2 = np.vstack([f, np.asarray(ff, np.int64)])
    r = C.wall_cut_plane(v2, f2, start_z=1.0, centre_xy=(0.0, 0.0))
    assert r["scan"][0]["bad_sectors"] and len(r["scan"][0]["bad_sectors"]) < 24
    assert r["found"] and r["moved_mm"] > 0.0


def test_w2_k_derives_from_span_and_never_below_five():
    ang = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    skin = np.array([[0.2 * np.cos(a), 0.2 * np.sin(a), 1.0515] for a in ang])
    cloth_far = np.array([[0.2 * np.cos(a), 0.2 * np.sin(a), 1.0515 - 0.0425] for a in ang])
    cloth_near = np.array([[0.2 * np.cos(a), 0.2 * np.sin(a), 1.0515 - 0.010] for a in ang])
    far = C.loft_row_count_from_span(skin, cloth_far, target_edge_length_m=0.0063)
    near = C.loft_row_count_from_span(skin, cloth_near, target_edge_length_m=0.0063)
    assert far["K"] == 7 and set(far["K_per_sector"]) == {7}
    assert near["K"] == 5


def test_w2_loft_honours_an_explicit_k():
    ang = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    a = np.array([[0.2 * np.cos(t), 0.2 * np.sin(t), 1.0] for t in ang])
    b = np.array([[0.2 * np.cos(t), 0.2 * np.sin(t), 0.95] for t in ang])
    assert C.ruled_loft_hem_pocket(a, b, target_edge_length_m=0.0063, _legacy_count=60, k_count=7)["report"]["K"] == 7
    assert C.ruled_loft_hem_pocket(a, b, target_edge_length_m=0.0063, _legacy_count=60)["report"]["K"] == 5


def _dome(n=110):
    xs = np.linspace(-0.3, 0.3, n)
    v = np.array([[x, y, 0.02 * np.cos(10 * x) * np.cos(10 * y)] for y in xs for x in xs])
    f = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1
            f += [[a, b, d], [a, d, c]]
    return v, np.asarray(f, np.int64)


@pytest.mark.slow
def test_w3_s2_never_collapses_frozen_faces():
    v, f = _dome()
    centre = v[f].mean(axis=1)
    frozen = (np.abs(centre[:, 0]) < 0.12) & (np.abs(centre[:, 1]) < 0.12)
    out = C.derive_whole_surface(v, f, target_faces=20000, frozen_face_mask=frozen)
    rep = out["report"]["frozen_faces"]
    assert rep["ok"] and rep["frozen_faces_missing"] == 0 and rep["frozen_faces_before"] == int(frozen.sum())
    assert len(out["faces"]) <= 20000 + 50                          # collapse reached the budget elsewhere


def test_w3_s2_refuses_when_the_frozen_faces_exceed_the_budget():
    v, f = _dome()
    with pytest.raises(RuntimeError, match="S2 refuses"):
        C.derive_whole_surface(v, f, target_faces=20000, frozen_face_mask=np.ones(len(f), bool))


def test_w3_detector_catches_a_collapsed_frozen_face():
    v, f = _dome(20)
    ids = np.arange(0, 40)
    assert C.frozen_faces_untouched(v, f, ids, v, f)["ok"]
    after = np.delete(f, 5, axis=0)                                 # S2 removed a frozen face
    bad = C.frozen_faces_untouched(v, f, ids, v, after)
    assert not bad["ok"] and bad["frozen_faces_missing"] == 1


# W4 bounds v2 -- depth in metres, positive inside the raw cloth; t = 10.26 mm, wrinkle p95 0.25 mm
T, W = 0.01026, 0.00025


def _reference_depths(n=2000):
    rng = np.random.default_rng(3)
    return T + rng.normal(0.0, 0.0004, n)


def test_w4_reference_zone_passes():
    out = C.zone_bounds_v2(_reference_depths(), wrinkle_p95_m=W, t_m=T)
    assert out["problems"] == [] and out["measurements"]["vertices_outside_raw_cloth"] == 0


def test_w4_a_vertex_poked_half_a_millimetre_outside_fails():
    d = _reference_depths(); d[17] = -0.0005
    out = C.zone_bounds_v2(d, wrinkle_p95_m=W, t_m=T)
    assert out["problems"] and out["measurements"]["vertices_outside_raw_cloth"] == 1


def test_w4_a_one_millimetre_shallow_spot_fails():
    d = _reference_depths(); d[17] = 0.0010                       # inside, but below wrinkle_p95 + 1 mm = 1.25 mm
    out = C.zone_bounds_v2(d, wrinkle_p95_m=W, t_m=T)
    assert out["measurements"]["vertices_outside_raw_cloth"] == 0
    assert any("below the wrinkle envelope floor" in p for p in out["problems"])


def test_w4_a_uniformly_too_deep_zone_fails_on_the_deep_side():
    out = C.zone_bounds_v2(_reference_depths() + 0.003, wrinkle_p95_m=W, t_m=T)
    assert out["problems"] and all("deep side" in p for p in out["problems"])


def test_w4_a_few_deep_pockets_are_reported_not_gated():
    d = _reference_depths(); d[:20] = 0.030                      # the hem notch / crotch: 1 % of vertices far deeper, p95 unchanged
    assert C.zone_bounds_v2(d, wrinkle_p95_m=W, t_m=T)["problems"] == []


# depth sign repair
def _grid(n, spacing):
    xs = np.arange(n) * spacing
    v = np.array([[x, y, 0.0] for y in xs for x in xs])
    f = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1
            f += [[a, b, d], [a, d, c]]
    return v, np.asarray(f, np.int64)


def test_depth_sign_flip_with_matching_magnitude_is_repaired():
    v, f = _grid(8, 0.006)
    d = np.full(len(v), 0.024); d[27] = -0.024                    # the crotch: neighbours +24 mm, one vertex -24 mm, 6 mm apart
    out = C.consistent_depth_sign(v, f, d)
    assert out["report"]["signs_repaired"] == 1 and out["depth"][27] > 0
    assert out["report"]["impossible_edges_remaining"] == 0


def test_depth_sign_real_poke_is_not_repaired():
    v, f = _grid(8, 0.02)                                         # a poked vertex has proportionally longer edges: 0.5 + 10 mm <= 20 mm
    d = np.full(len(v), 0.010); d[27] = -0.0005
    out = C.consistent_depth_sign(v, f, d)
    assert out["report"]["signs_repaired"] == 0 and out["depth"][27] < 0


# W5 X2 sample set
def test_w5_zone_names_restrict_x2_to_the_derived_faces():
    n = 90
    v, f = _grid(n, 0.003)
    centre = v[f].mean(axis=1)
    zones = np.where(centre[:, 0] < 0.09, C.EXPOSED_ZONE, np.where(centre[:, 0] < 0.18, C.UNDER_GARMENT_ZONE, C.RIM_ZONE)).astype(object)
    v = v.copy()
    rim_x = v[:, 0] >= 0.18
    v[rim_x, 2] = 0.0006 * np.sin(v[rim_x, 1] * 900.0)             # relief only in the transition rows
    whole = C.garment_zone_smoothness_metrics(v, f, zones, spacing_m=0.003)
    derived = C.garment_zone_smoothness_metrics(v, f, zones, spacing_m=0.003, zone_names=(C.UNDER_GARMENT_ZONE,))
    assert derived["zone_vertices"] < whole["zone_vertices"]
    assert derived["zone_highpass_rms_mm"] <= whole["zone_highpass_rms_mm"]
