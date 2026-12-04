"""c16 arm silhouette: pure profile maths, no Blender.

After c13 lengthens the arm bones by ~1.327x and LBS carries the mesh,
the limb is longer with a stretched cross-section. These tests pin the
helpers that restore deltoid mass and forearm taper without seams.
"""
from __future__ import annotations

import math

import pytest

from blender_scripts.authoring.lb_correct import c16_arm_silhouette as c16


def test_arm_length_scale_matches_c13():
    """Defaults are derived from c13's measured lengthening, not invented."""
    assert c16.ARM_LENGTH_SCALE == pytest.approx(572.115 / 431.084, rel=0, abs=1e-9)
    assert c16.DEFAULT_DELTOID_GAIN == pytest.approx(
        (c16.ARM_LENGTH_SCALE - 1.0) * 0.35, rel=0, abs=1e-12)
    assert c16.DEFAULT_FOREARM_TAPER == pytest.approx(
        (c16.ARM_LENGTH_SCALE - 1.0) * 0.20, rel=0, abs=1e-12)


def test_smoothstep_plateaus_and_is_smooth_in_the_middle():
    assert c16.smoothstep(0.0, 1.0, -0.5) == 0.0
    assert c16.smoothstep(0.0, 1.0, 0.0) == 0.0
    assert c16.smoothstep(0.0, 1.0, 1.0) == 1.0
    assert c16.smoothstep(0.0, 1.0, 1.5) == 1.0
    mid = c16.smoothstep(0.0, 1.0, 0.5)
    assert mid == pytest.approx(0.5, abs=1e-12)
    # Monotone in the open interval.
    samples = [c16.smoothstep(0.2, 0.8, x) for x in (0.3, 0.4, 0.5, 0.6, 0.7)]
    assert samples == sorted(samples)


def test_boundary_falloff_is_zero_at_threshold_and_one_inside():
    threshold = 0.35
    width = 0.15
    assert c16.boundary_falloff(0.20, threshold, width) == 0.0
    assert c16.boundary_falloff(threshold, threshold, width) == 0.0
    assert c16.boundary_falloff(threshold + width, threshold, width) == 1.0
    assert c16.boundary_falloff(0.90, threshold, width) == 1.0
    # Soft edge: strictly between at the midpoint of the falloff band.
    mid = c16.boundary_falloff(threshold + 0.5 * width, threshold, width)
    assert 0.0 < mid < 1.0


def test_boundary_falloff_reaches_zero_so_region_edge_has_no_seam():
    """A vertex exactly at the weight threshold must not move."""
    shoulder = (0.0, 0.0, 1.4)
    wrist = (0.45, 0.0, 1.4)
    point = (0.20, 0.03, 1.42)
    params = c16.ProfileParams(
        deltoid_gain=0.5,
        forearm_taper=0.3,
        weight_threshold=0.35,
        falloff_width=0.15,
    )
    out = c16.correct_point(point, shoulder, wrist, arm_weight=0.35, params=params)
    assert out == pytest.approx(point, abs=1e-12)


def test_zero_gain_is_exactly_identity():
    shoulder = (0.0, 0.0, 1.4)
    wrist = (0.45, 0.0, 1.4)
    points = [
        (0.05, 0.04, 1.41),
        (0.20, -0.03, 1.38),
        (0.40, 0.02, 1.42),
    ]
    params = c16.ProfileParams(
        deltoid_gain=0.0,
        forearm_taper=0.0,
        weight_threshold=0.2,
        falloff_width=0.1,
    )
    for p in points:
        out = c16.correct_point(p, shoulder, wrist, arm_weight=0.9, params=params)
        assert out == pytest.approx(p, abs=1e-12)


def test_profile_gain_peaks_near_shoulder_and_tapers_toward_wrist():
    params = c16.ProfileParams(
        deltoid_gain=0.2,
        forearm_taper=0.1,
        weight_threshold=0.35,
        falloff_width=0.15,
    )
    near_shoulder = c16.profile_gain(0.12, params)
    mid = c16.profile_gain(0.45, params)
    near_wrist = c16.profile_gain(0.95, params)
    assert near_shoulder > mid
    assert near_wrist < mid
    assert near_wrist < 0.0  # taper is a reduction


def test_radial_correction_scales_only_off_axis_component():
    """A point on the limb axis must not move; an off-axis point moves radially."""
    shoulder = (0.0, 0.0, 0.0)
    wrist = (1.0, 0.0, 0.0)
    on_axis = (0.4, 0.0, 0.0)
    off_axis = (0.4, 0.05, 0.0)
    params = c16.ProfileParams(
        deltoid_gain=0.5,
        forearm_taper=0.0,
        weight_threshold=0.1,
        falloff_width=0.05,
    )
    assert c16.correct_point(on_axis, shoulder, wrist, 1.0, params) == pytest.approx(
        on_axis, abs=1e-12)

    moved = c16.correct_point(off_axis, shoulder, wrist, 1.0, params)
    # Still at the same axial station.
    assert moved[0] == pytest.approx(0.4, abs=1e-12)

    deltoid_station = (0.15, 0.05, 0.0)
    moved_d = c16.correct_point(deltoid_station, shoulder, wrist, 1.0, params)
    assert math.hypot(moved_d[1], moved_d[2]) > math.hypot(
        deltoid_station[1], deltoid_station[2])
    assert moved_d[0] == pytest.approx(0.15, abs=1e-12)


def test_deformation_is_mirror_symmetric():
    """Left and right corrections agree under X mirror to 0.01 mm."""
    left_shoulder = (-0.2, 0.0, 1.4)
    left_wrist = (-0.65, 0.0, 1.4)
    right_shoulder = (0.2, 0.0, 1.4)
    right_wrist = (0.65, 0.0, 1.4)
    params = c16.ProfileParams(
        deltoid_gain=c16.DEFAULT_DELTOID_GAIN,
        forearm_taper=c16.DEFAULT_FOREARM_TAPER,
        weight_threshold=c16.DEFAULT_WEIGHT_THRESHOLD,
        falloff_width=c16.DEFAULT_FALLOFF_WIDTH,
    )
    left_pts = [
        (-0.30, 0.03, 1.42),
        (-0.45, -0.02, 1.38),
        (-0.58, 0.01, 1.41),
    ]
    for lp in left_pts:
        rp = c16.mirror_x(lp)
        left_out = c16.correct_point(lp, left_shoulder, left_wrist, 0.8, params)
        right_out = c16.correct_point(rp, right_shoulder, right_wrist, 0.8, params)
        mirrored_left = c16.mirror_x(left_out)
        err_mm = c16.distance_mm(mirrored_left, right_out)
        assert err_mm <= 0.01, f"mirror gap {err_mm} mm for {lp}"


def test_displacement_ceiling_helper_flags_overmove():
    before = (0.0, 0.0, 0.0)
    after = (0.020, 0.0, 0.0)  # 20 mm
    assert c16.displacement_mm(before, after) == pytest.approx(20.0, abs=1e-9)
    problems = c16.check_displacement_ceiling(
        [("v0", before, after)], ceiling_mm=15.0)
    assert problems and "v0" in problems[0]
    assert not c16.check_displacement_ceiling(
        [("v0", before, (0.010, 0.0, 0.0))], ceiling_mm=15.0)


def test_collect_problems_is_all_errors_at_once():
    problems = c16.collect_problems([
        (False, "triangle count changed"),
        (True, "should be ignored"),
        (False, "n-gon present"),
    ])
    assert problems == ["triangle count changed", "n-gon present"]


# --------------------------------------------------------------------
# the hand is not part of the forearm taper
# --------------------------------------------------------------------

def test_a_hand_vertex_is_excluded_from_the_taper():
    """THE DEFECT THIS FIXES. Selection summed arm weights only and
    never asked whether a vertex was also hand geometry. Skinning blends
    across the wrist, so palm and digit vertices carry real LowerArm
    weight; each one selected was clamped to t=1.0, given the maximum
    forearm taper, and scaled toward the single shoulder-to-wrist line.
    Four digits closed into each other and a hole opened mid-palm."""
    assert c16.is_hand_vertex(arm_weight=0.4, hand_weight=0.6) is True
    assert c16.is_hand_vertex(arm_weight=0.9, hand_weight=0.1) is False


def test_a_wrist_boundary_tie_goes_to_the_hand():
    """A vertex the forearm and the hand claim equally sits on the
    boundary. Leaving it alone cannot collapse a digit; tapering it
    can."""
    assert c16.is_hand_vertex(arm_weight=0.5, hand_weight=0.5) is True


def test_a_pure_arm_vertex_is_still_corrected():
    """The fix must not disable the stage it is protecting."""
    assert c16.is_hand_vertex(arm_weight=0.8, hand_weight=0.0) is False


def test_digit_suffixes_come_from_the_anatomy_contract():
    """Not a hardcoded list: this factory builds a four-digit hand and
    the next avatar may not."""
    suffixes = c16._digit_suffixes()
    assert suffixes, "no digit suffixes resolved from contracts/anatomy"
    joined = " ".join(suffixes)
    for digit in ("Thumb", "Index", "Middle", "Little"):
        assert digit in joined
    # the permanent product decision, asserted where it would break
    assert "Ring" not in joined


def test_the_hand_root_is_excluded_too():
    """Digits alone are not enough -- palm vertices weighted to the hand
    bone are the ones that open a hole mid-palm."""
    assert c16.HAND_ROOT_SUFFIX == "Hand"
