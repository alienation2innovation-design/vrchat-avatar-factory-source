"""uv_raster: footprint, islands, gutter and the product skin-hue rule (pure numpy; the texture writer and its independent measurement share them)."""
import numpy as np

from tools.phase import uv_raster as UR

RULE = {"order": ["B", "R", "G"], "min_step": [15, 8]}


def test_footprint_covers_a_triangle_and_not_the_far_corner():
    m = UR.footprint([[(0.1, 0.1), (0.5, 0.1), (0.1, 0.5)]], 64, 64)
    assert m[10, 10] and m[10, 20] and not m[50, 50]
    assert 0.05 < m.mean() < 0.15                                      # roughly the triangle's 0.08 of the image


def test_quad_is_fan_triangulated_and_two_islands_stay_separate():
    m = UR.footprint([[(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)], [(0.6, 0.6), (0.8, 0.6), (0.8, 0.8), (0.6, 0.8)]], 64, 64)
    comps = UR.components(m)
    assert len(comps) == 2
    assert min(len(c) for c in comps) > 100


def test_dilate_grows_by_n_texels_only():
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    assert UR.dilate(m, 1).sum() == 5 and UR.dilate(m, 2).sum() == 13 and UR.dilate(m, 0).sum() == 1


def test_off_hue_flags_a_red_speck_on_purple_skin_but_not_dark_purple_shading():
    skin = np.array([150, 120, 200], float)          # purple: B > R > G
    shade = np.array([70, 50, 100], float)           # darker, same hue order and steps
    speck = np.array([120, 40, 60], float)           # red-brown: R > B
    px = np.stack([skin, shade, speck])[None]
    assert UR.off_hue(px, RULE).tolist() == [[False, False, True]]


def test_a_grey_texel_is_not_skin_whatever_its_brightness():
    px = np.array([[[128, 128, 128], [255, 255, 255]]], float)
    assert UR.off_hue(px, RULE).all()
