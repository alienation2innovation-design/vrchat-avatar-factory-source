"""factory.limbs.garment: the Blender-free core of a garment component
sampled from the source surface it was fused into."""
from __future__ import annotations

import numpy as np
import pytest

from factory.limbs import garment as G


def _band(stations, a0, a1, base=40.0, proud=3.0):
    """A limb of radius `base` wearing a band [a0, a1] that stands `proud`."""
    s = np.asarray(stations)
    r = np.full(len(s), base)
    on = (s >= a0) & (s <= a1)
    r[on] += proud
    return on, r


def test_longest_run_picks_the_longest_not_the_first():
    assert G.longest_run([1, 1, 0, 1, 1, 1, 0]) == (3, 5)
    assert G.longest_run([0, 0]) is None


def test_borders_move_onto_the_geometric_step_when_colour_is_ragged():
    s = np.arange(0.0, 100.0, 0.5)
    on, r = _band(s, 20.0, 80.0)
    garment = np.tile(on, (8, 1))
    radius = np.tile(r, (8, 1))
    # colour bleeds 2 mm past the real edge at every angle
    garment[:, (s > 80.0) & (s <= 82.0)] = True
    b = G.borders(s, garment, radius, min_run=10.0, step_window=4.0, step_drop=1.0,
                  smooth_half=1)
    assert np.allclose(b.distal, 80.0)          # the step, not the colour
    assert np.allclose(b.proximal, 20.0)
    assert b.to_json()["distal_from_step"] == 8


def test_borders_follow_a_tilted_edge_per_angle():
    s = np.arange(0.0, 100.0, 0.5)
    A = 16
    garment, radius = [], []
    for a in range(A):
        edge = 80.0 + 4.0 * np.sin(2 * np.pi * a / A)
        on, r = _band(s, 20.0, edge)
        garment.append(on)
        radius.append(r)
    b = G.borders(s, np.array(garment), np.array(radius), min_run=10.0,
                  step_window=4.0, step_drop=1.0, smooth_half=0)
    assert b.distal.max() - b.distal.min() > 6.0   # a clean non-planar rim


def test_borders_refuse_an_angle_with_no_garment():
    s = np.arange(0.0, 50.0, 1.0)
    on, r = _band(s, 10, 40)
    garment = np.tile(on, (4, 1))
    garment[2] = False
    with pytest.raises(G.GarmentError):
        G.borders(s, garment, np.tile(r, (4, 1)), min_run=5.0, step_window=3.0,
                  step_drop=1.0, smooth_half=0)


def test_rings_gather_where_the_profile_bends():
    v = np.linspace(0, 1, 401)
    R = np.tile(40.0 + np.where(np.abs(v - 0.5) < 0.02, 3.0, 0.0), (6, 1))   # a ridge
    rings = G.ring_parameters(R, 20, uniform_share=0.3)
    assert rings[0] == 0.0 and rings[-1] == 1.0
    near = np.sum(np.abs(rings - 0.5) < 0.05)
    assert near >= 4                                 # uniform would give ~2
    flat = G.ring_parameters(np.full((6, 401), 40.0), 11, uniform_share=0.3)
    assert np.allclose(np.diff(flat), 0.1)


def test_grid_quads_close_around():
    q = G.grid_quads(3, 4)
    assert q.shape == (8, 4)
    assert (0, 1, 5, 4) in map(tuple, q)
    assert (3, 0, 4, 7) in map(tuple, q)


def test_inner_wall_stays_inside_the_local_minimum():
    R = np.array([[40.0] * 4, [37.0] * 4, [40.0] * 4])   # a groove in the middle ring
    inner = G.inner_radius(R, 1.5, window=1)
    assert np.all(inner <= 37.0 - 1.5 + 1e-12)
    with pytest.raises(G.GarmentError):
        G.inner_radius(R, 50.0, 1)


def test_lip_profile_runs_outer_to_inner_and_bulges_outward():
    lip = G.lip_profile(3)
    insets = [p[0] for p in lip]
    assert insets == sorted(insets) and 0 < insets[0] and insets[-1] < 1
    assert max(p[1] for p in lip) == pytest.approx(0.5)


def test_grid_point_is_bilinear_and_periodic():
    rings, cols = 3, 4
    P = np.zeros((rings, cols, 3))
    for i in range(rings):
        for j in range(cols):
            P[i, j] = (i, j, 0.0)
    island = (0.0, 1.0, [0.0, 0.5, 1.0])
    pt, _ = G.grid_point(island, np.array([0.125, 0.875]), np.array([0.25, 0.75]), P)
    assert pt[0] == pytest.approx((0.5, 0.5, 0.0))
    # the last column interpolates back to column 0 (periodic)
    assert pt[1] == pytest.approx((1.5, 1.5, 0.0))


def test_dilate_fills_a_gutter_from_the_island():
    img = np.zeros((5, 5, 3))
    filled = np.zeros((5, 5), dtype=bool)
    img[2, 2] = (1.0, 0.5, 0.25)
    filled[2, 2] = True
    out, f = G.dilate_island(img, filled, 1)
    assert f.sum() == 5
    assert out[2, 3] == pytest.approx((1.0, 0.5, 0.25))


def test_close_gaps_bridges_short_misreads_only():
    m = [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1]
    assert list(G.close_gaps(m, 2)) == [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
    assert list(G.close_gaps([0, 0, 1], 5)) == [0, 0, 1]      # ends untouched


def test_borders_survive_a_misclassified_stripe_inside_the_band():
    s = np.arange(0.0, 100.0, 0.5)
    on, r = _band(s, 20.0, 80.0)
    garment = np.tile(on, (4, 1))
    garment[:, (s > 48.0) & (s < 50.0)] = False            # dark gold read as "other"
    b = G.borders(s, garment, np.tile(r, (4, 1)), min_run=40.0, step_window=4.0,
                  step_drop=1.0, smooth_half=0, close_gap=3.0)
    assert np.allclose(b.proximal, 20.0) and np.allclose(b.distal, 80.0)
