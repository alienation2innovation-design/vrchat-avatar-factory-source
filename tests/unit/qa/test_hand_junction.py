"""Pure-numpy cores of the junction finish (2026-09-27): the handover choice
and the zip alignment in `hand/hand_attach.py`, the band weight and the UV
rasteriser in `hand/hand_junction_texture.py`, and the census roughness in
`qa/wrist_junction_census.py`."""
import numpy as np
import pytest

from blender_scripts.authoring.hand.hand_attach import handover_length, start_near, zip_twist
from blender_scripts.authoring.hand.hand_junction_texture import band_weight, raster_triangle
from blender_scripts.qa.wrist_junction_census import roughness


def test_handover_is_where_the_two_girths_agree_inside_the_window():
    offs = np.arange(0.002, 0.042, 0.002)
    part = 0.270 + offs * 2.4           # the donor rises faster than the original
    orig = 0.298 + offs * 1.0
    L, d = handover_length(offs, part, orig, 0.014, 0.040)
    assert L == pytest.approx(0.020, abs=0.0021)
    assert d < 0.003


def test_handover_never_leaves_its_window_even_when_they_agree_outside_it():
    offs = np.arange(0.002, 0.042, 0.002)
    part = 0.300 + 0 * offs
    orig = 0.300 + 0.01 * (offs > 0.008)     # agree only at 2..8 mm, below the window
    L, _d = handover_length(offs, part, orig, 0.014, 0.040)
    assert 0.014 - 1e-9 <= L <= 0.040 + 1e-9


def test_handover_refuses_when_no_station_in_the_window_has_both_sections():
    offs = np.arange(0.002, 0.042, 0.002)
    part = np.full(len(offs), np.nan)
    with pytest.raises(ValueError):
        handover_length(offs, part, part, 0.014, 0.040)


def test_a_loop_starts_at_the_angle_of_its_predecessors_first_vertex():
    # a ring of 12 starting at 0 deg; the reference points at 95 deg
    th = np.radians(np.arange(0, 360, 30))
    ring = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=1)
    ref = np.array([np.cos(np.radians(95)), np.sin(np.radians(95)), 0.0])
    k = start_near(ring, ref, np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    assert k == 3                           # 90 deg


def test_zip_twist_reads_a_rotated_zip_as_systematic_and_a_jittered_one_as_local():
    u, v, c = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.zeros(3)
    th = np.radians(np.arange(0, 360, 10))
    P = lambda t: np.array([np.cos(t), np.sin(t), 0.0])     # noqa: E731
    wound = [(P(t), P(t + np.radians(20))) for t in th]
    sys_, worst = zip_twist(wound, c, u, v)
    assert sys_ == pytest.approx(20.0, abs=1e-6) and worst == pytest.approx(20.0, abs=1e-6)
    jitter = [(P(t), P(t + np.radians(8 if i % 2 else -8))) for i, t in enumerate(th)]
    sys_, worst = zip_twist(jitter, c, u, v)
    assert sys_ == pytest.approx(0.0, abs=1e-6) and worst == pytest.approx(8.0, abs=1e-6)


def test_band_weight_is_one_at_the_rim_and_before_and_zero_past_the_handover():
    w = band_weight([-0.005, 0.0, 0.017, 0.034, 0.05], 0.0, 0.034)
    assert w[0] == 1.0 and w[1] == 1.0
    assert w[2] == pytest.approx(0.5)
    assert w[3] == 0.0 and w[4] == 0.0


def test_raster_covers_the_triangle_and_its_gutter_only():
    tri = np.array([[10.0, 10.0], [30.0, 10.0], [10.0, 30.0]])
    pix, L = raster_triangle(tri)
    assert len(pix) > 150 and np.allclose(L.sum(axis=1), 1.0) and (L >= 0).all()
    inside = {tuple(p) for p in pix}
    assert (15, 15) in inside and (29, 29) not in inside
    pix2, _ = raster_triangle(tri, pad=2)
    grown = {tuple(p) for p in pix2}
    assert inside <= grown
    assert (8, 20) in grown and (5, 20) not in grown          # 2 px of gutter, no more


def test_raster_of_a_degenerate_uv_triangle_is_empty():
    pix, L = raster_triangle(np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]]))
    assert len(pix) == 0 and len(L) == 0


def test_roughness_is_zero_on_a_smooth_field_and_finds_a_ridge():
    s = np.arange(0, 60.0)[:, None]
    field = 40.0 + 0.3 * s + np.zeros((60, 72))
    # the kernel reaches 9 stations: the edge-padded ends are not the interior
    assert np.nanmax(np.abs(roughness(field, 1.0, 5.0)[10:-10])) < 1e-6
    field[30, :] += 3.0
    r = roughness(field, 1.0, 5.0)
    assert np.abs(r[30]).max() > 2.0
