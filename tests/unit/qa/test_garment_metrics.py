"""UV measurements for the garment record: overlap, island padding, density and density spread (negative fixtures: overlapping layouts, touching islands, stretched faces)."""
from __future__ import annotations

import numpy as np

from factory.avatar import garment_metrics as GM


def quad_strip(n=4, uv0=(0.1, 0.1), size=0.2):
    """a flat unit-square (1 m x 1 m) split into two triangles, laid out in UV at `uv0` with edge `size`"""
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    t = np.array([[0, 1, 2], [0, 2, 3]])
    u = np.array([[uv0[0], uv0[1]], [uv0[0] + size, uv0[1]], [uv0[0] + size, uv0[1] + size], [uv0[0], uv0[1] + size]])
    return v, t, u[t]


def two_islands(gap_px, N=512, size=0.2):
    v, t, uv_a = quad_strip(uv0=(0.1, 0.1), size=size)
    v2 = v + np.array([5, 0, 0])
    t2 = t + 4
    x0 = 0.1 + size + gap_px / N
    uv_b = quad_strip(uv0=(x0, 0.1), size=size)[2]
    return np.vstack([v, v2]), np.vstack([t, t2]), np.concatenate([uv_a, uv_b])


def test_clean_uniform_islands_have_no_overlap_uniform_density_and_the_measured_padding():
    V, T, UV = two_islands(gap_px=10, N=512)
    m = GM.uv_metrics(V, T, UV, N=512, padding_search=24)
    assert m["overlap_texels"] == 0 and m["island_count"] == 2 and m["texel_density_cv"] < 1e-6
    assert 8.5 <= m["padding_texels_min"] <= 11.5
    assert abs(m["texel_density_per_m2"] - (0.2 * 512) ** 2 * 2 / 2) < 1.0       # (0.2*512)^2 texels per 1 m^2 face


def test_must_fail__overlapping_uvs_are_counted():
    v, t, uv = quad_strip()
    V = np.vstack([v, v + 5])
    T = np.vstack([t, t + 4])
    UV = np.concatenate([uv, uv])                                              # the second quad sits exactly on the first
    m = GM.uv_metrics(V, T, UV, N=512)
    assert m["overlap_texels"] > 1000


def test_must_fail__islands_that_touch_have_zero_padding_and_bleed():
    V, T, UV = two_islands(gap_px=0, N=512)
    m = GM.uv_metrics(V, T, UV, N=512, padding_search=24)
    assert m["padding_texels_min"] < 2.0


def test_must_fail__stretched_faces_show_as_density_spread():
    v, t, uv = quad_strip(size=0.2)
    uv2 = uv.copy()
    uv2[1] = uv[1] * np.array([0.5, 1.0]) + np.array([0.05, 0.0])              # the second triangle is squeezed to half width
    m = GM.uv_metrics(v, t, uv2, N=512)
    assert m["texel_density_cv"] > 0.2


def test_the_hidden_inner_wall_swatch_is_excluded_and_counted_separately():
    V, T, UV = two_islands(gap_px=10, N=512)
    UV = UV.copy()
    UV[2:] = 0.995                                                              # the second quad collapses into the reserved swatch corner
    m = GM.uv_metrics(V, T, UV, N=512)
    assert m["hidden_swatch_faces"] == 2 and m["n_visible_faces"] == 2 and m["overlap_texels"] == 0 and m["island_count"] == 1
