"""Part F F1: the authored-zone blend band and its C1 row."""
import numpy as np

from factory.avatar import blend_band as B
from factory.avatar import c5_derive as D


def _plate(n=61, size=0.12, drop=0.0):
    """A flat sheet (z = 0) over x in [0, size], with its open edge at x = 0; the 'master' is the sheet raised by `drop` (the authored skin lies `drop` below it)."""
    xs = np.linspace(0, size, n)
    ys = np.linspace(0, size, n)
    xx, yy = np.meshgrid(xs, ys)
    v = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, -drop)])
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    f = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    master = D.SourceSurface(np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)]), f)
    return v, f, idx[:, 0], master


def test_smoothstep_weight_is_one_at_the_ring_zero_at_the_edge_and_flat_at_both_ends():
    w = B.smoothstep_weight(np.array([0.0, 0.03, 0.05]))
    assert w[0] == 1.0 and w[1] == 0.0 and w[2] == 0.0
    eps = 1e-5
    assert abs(B.smoothstep_weight(eps) - 1.0) < 1e-6 and abs(B.smoothstep_weight(0.03 - eps)) < 1e-6      # zero slope at both ends


def test_blend_band_lands_the_ring_on_the_master_and_leaves_everything_past_the_band():
    v, f, ring, master = _plate(drop=0.010)
    out = B.apply_blend_band(v, f, {"ring": ring}, master, ["ring"], nonplanar=("ring",))
    nv = out["vertices"]
    assert np.abs(nv[ring][:, 2]).max() < 1e-4                       # the ring is on the master
    far = out["distance"] >= B.BAND_M
    assert np.array_equal(nv[far], v[far])                           # outside the band nothing moved
    assert out["report"]["vertices_moved"] > 0


def test_blend_band_c1_row_passes_a_smooth_blend_and_fails_the_linear_negative_control():
    v, f, ring, master = _plate(drop=0.010)
    smooth = B.apply_blend_band(v, f, {"ring": ring}, master, ["ring"], nonplanar=("ring",))["vertices"]
    linear = B.apply_blend_band(v, f, {"ring": ring}, master, ["ring"], weight=B.linear_weight, nonplanar=("ring",))["vertices"]
    sm, ln = B.blend_band_c1_row(smooth, f, ring, v, sector=10), B.blend_band_c1_row(linear, f, ring, v, sector=10)
    assert sm["pass"], sm
    assert not ln["pass"] and ln["max_deg"] > 2.0 * sm["max_deg"], (sm, ln)       # the linear profile's slope jump at the band edge (about 18 deg) is seen


def test_authored_zone_declaration_names_the_rings_that_sit_inside_it():
    v, f, ring, master = _plate(drop=0.010)
    d = B.authored_zone_declaration(v, f, {"ring": ring.tolist()}, master)
    assert d["rings_inside"] == ["ring"] and abs(d["offset_from_master_mm"]["median"] - 10.0) < 0.01
    v0, f0, ring0, master0 = _plate(drop=0.0)
    assert B.authored_zone_declaration(v0, f0, {"ring": ring0.tolist()}, master0)["rings_inside"] == []
