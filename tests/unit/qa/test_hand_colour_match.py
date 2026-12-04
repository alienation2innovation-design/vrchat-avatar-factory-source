"""Pure-numpy core of `hand/hand_colour_match.py`: the HSV round trip is exact,
and `solve` lands a sample population on a target's mean hue, saturation and
linear luminance -- the three numbers the Sept 8 comparison was measured in."""
from __future__ import annotations

import numpy as np

from blender_scripts.authoring.hand.hand_colour_match import (
    hsv_to_rgb, rgb_to_hsv, solve, stats, transform)


def test_hsv_round_trip_is_exact():
    rng = np.random.default_rng(3)
    rgb = rng.random((500, 3))
    assert np.allclose(hsv_to_rgb(rgb_to_hsv(rgb)), rgb, atol=1e-9)


def test_the_measured_p8k_purple_reads_as_the_diagnosis_says():
    s = stats(np.array([[114.9, 60.3, 119.9]]) / 255.0, np.array([1.0]))
    assert abs(s["hue_deg"] - 295.0) < 0.5 and abs(s["saturation"] - 0.497) < 0.002


def test_solve_puts_a_saturated_population_on_the_sept8_hand():
    rng = np.random.default_rng(7)
    base = np.array([114.9, 60.3, 119.9]) / 255.0
    samples = np.clip(base + rng.normal(0, 0.02, (2000, 3)), 0, 1)
    w = rng.random(2000) + 0.5
    target = stats(np.array([[98.7, 73.0, 94.3]]) / 255.0, np.array([1.0]))
    target["lum_linear"] = 0.0821
    dh, ss, vs = solve(samples, w, target)
    after = stats(transform(samples, dh, ss, vs), w)
    assert abs(((after["hue_deg"] - target["hue_deg"] + 180) % 360) - 180) < 2.0
    assert abs(after["saturation"] - target["saturation"]) < 0.02
    assert abs(after["lum_linear"] - target["lum_linear"]) < 0.003


# --- the sliver rotation (hand/hand_sliver_flip.py) --------------------------
from blender_scripts.authoring.hand.hand_sliver_flip import flip_improves, min_angle_deg  # noqa: E402


def test_min_angle_of_an_equilateral_triangle_is_60():
    assert abs(min_angle_deg([0, 0, 0], [1, 0, 0], [0.5, 3 ** 0.5 / 2, 0]) - 60.0) < 1e-9


def test_a_long_diagonal_across_a_thin_quad_is_rotated():
    # quad p(0,0) r(1,0.05) q(2,0) s(1,-0.05): pq cuts it into two slivers
    p, q, r, s = [0, 0, 0], [2, 0, 0], [1, 0.05, 0], [1, -0.05, 0]
    assert flip_improves(p, q, r, s, 12.0)


def test_healthy_triangles_are_left_alone():
    p, q = [0, 0, 0], [1, 0, 0]
    r, s = [0.5, 0.9, 0], [0.5, -0.9, 0]
    assert not flip_improves(p, q, r, s, 12.0)


from blender_scripts.authoring.hand.hand_sliver_flip import rotation_is_convex  # noqa: E402


def test_a_convex_quad_may_rotate_in_uv_and_3d():
    p, q, r, s = [0, 0], [2, 0], [1, 0.3], [1, -0.3]
    assert rotation_is_convex(p, q, r, s)
    assert rotation_is_convex([0, 0, 0], [2, 0, 0], [1, 0.3, 0], [1, -0.3, 0], up=[0, 0, 1])


def test_a_non_convex_quad_is_not_rotated():
    # s pulled across the diagonal's extension: the new triangles would fold
    p, q, r, s = [0, 0], [2, 0], [1, 0.3], [2.6, -0.1]
    assert not rotation_is_convex(p, q, r, s)
