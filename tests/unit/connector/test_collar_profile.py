"""The adapter's radial profile, and the ridge it is not allowed to build.

EVERY NEGATIVE HERE IS A CURVE THAT WOULD HAVE PASSED THE EXISTING
GATE. `assembly_refusals` counts shells, boundary edges, non-manifold
edges, internal caps and drift outside the mask; a ballooned collar
scores zero on all five, which is precisely how the straight-loft
version reached Gary. So these tests are about the one property none of
those numbers carry: what the surface DOES between the two rings it
joins.

The pivotal fixture is `test_a_naive_c1_collar_would_have_ballooned`.
It is the same slope the real body carries at the seam (+0.9560 mm/mm
on the worst vertex, measured from the live right connector), fed to a
plain tangent-matched Hermite, and asserted to overshoot. Without it,
"we made the collar C1" reads as an unambiguous improvement, and on
this geometry it is the defect.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from factory.connector import profile as P

#: The body's own slope at the seam, right side, from the live
#: connector's stored tangents and normals. Positive is WIDENING
#: distally, which is the direction that builds a ridge.
LIVE_WORST_BODY_SLOPE = 0.9560
LIVE_MEAN_BODY_SLOPE = 0.2305

#: A representative wide-sector column: the body's seam ring at 53.64
#: mm falling to the hand's contour at 30.73 mm across the 46 mm mask.
SPAN_MM = 46.0
R_SEAM = 53.64
R_CONTOUR = 30.73

RINGS = 6
TS = [P.hermite(0.0, 1.0, 0.0, 0.0, 1.0, k / RINGS) for k in range(RINGS + 1)]


def _smoothstep_ts(rings=RINGS):
    return [(k / rings) ** 2 * (3.0 - 2.0 * (k / rings)) for k in range(rings + 1)]


# --- the endpoints, which are welded by exact lookup ----------------

def test_the_end_rows_come_back_exactly():
    """A rounding error at either end is a raise, not a seam.

    The assembler welds row 0 and row N by exact coordinate lookup at
    `round(c, 7)`. If the interpolant returns 53.639999 for t=0 the
    weld does not fail loudly -- it fails with "no vertex at ...".
    """
    radii, _ = P.collar_radii(R_SEAM, R_CONTOUR, -0.2, -0.1, SPAN_MM,
                              _smoothstep_ts())
    assert radii[0] == pytest.approx(R_SEAM, abs=0.0)
    assert radii[-1] == pytest.approx(R_CONTOUR, abs=0.0)


# --- the ridge, ruled out arithmetically ----------------------------

def test_no_ring_is_wider_than_both_of_its_neighbours_at_the_ends():
    radii, _ = P.collar_radii(R_SEAM, R_CONTOUR, LIVE_WORST_BODY_SLOPE,
                              -0.11, SPAN_MM, _smoothstep_ts())
    assert radii.max() <= max(R_SEAM, R_CONTOUR) + 1e-12
    assert radii.min() >= min(R_SEAM, R_CONTOUR) - 1e-12


def test_the_profile_is_monotone_for_every_admissible_slope_pair():
    rng = np.random.default_rng(20260909)
    ts = np.linspace(0.0, 1.0, 61)
    for _ in range(400):
        r0, r1 = rng.uniform(20.0, 60.0, 2)
        d0, d1 = rng.uniform(-2.0, 2.0, 2)
        radii, _ = P.collar_radii(r0, r1, d0, d1, SPAN_MM, ts)
        step = np.diff(radii)
        assert step.min() >= -1e-9 or step.max() <= 1e-9, (
            "the profile reversed direction: r0=%r r1=%r d0=%r d1=%r"
            % (r0, r1, d0, d1))
        assert radii.max() <= max(r0, r1) + 1e-9
        assert radii.min() >= min(r0, r1) - 1e-9


def test_a_naive_c1_collar_would_have_ballooned():
    """THE NEGATIVE THAT NAMES THE TRAP.

    Matching the body's tangent exactly -- the obvious reading of "make
    the join smooth" -- continues an outward flare into an adapter that
    has to narrow, and the surface has nowhere to go but out first.
    """
    ts = np.linspace(0.0, 1.0, 61)
    naive = np.array([P.hermite(R_SEAM, R_CONTOUR, LIVE_WORST_BODY_SLOPE,
                                -0.11, SPAN_MM, t) for t in ts])
    assert naive.max() > R_SEAM + 1.0, (
        "this fixture is meant to overshoot; if it stopped overshooting "
        "the suppression it justifies is no longer justified by it")

    guarded, detail = P.collar_radii(R_SEAM, R_CONTOUR,
                                     LIVE_WORST_BODY_SLOPE, -0.11,
                                     SPAN_MM, ts)
    assert guarded.max() <= R_SEAM + 1e-9
    assert detail["body_slope_suppressed"] is True
    assert detail["d0_used"] == 0.0


def test_an_inward_body_slope_is_followed_not_suppressed():
    """Suppression is not a blanket refusal to be tangent.

    Where the body is already narrowing, following it removes material,
    so it is followed exactly -- five of the fifty-five live seam
    vertices are in this case and they are the ones that get a true C1
    join.
    """
    _, detail = P.collar_radii(R_SEAM, R_CONTOUR, -0.0265, -0.11,
                               SPAN_MM, _smoothstep_ts())
    assert detail["body_slope_suppressed"] is False
    assert detail["d0_used"] == pytest.approx(-0.0265, abs=1e-9)


def test_the_straight_loft_is_still_reachable():
    """The old shape is a special case, not a different formula.

    Slopes equal to the secant reproduce the linear profile exactly, so
    a comparison against the rejected candidate is a comparison of two
    settings of one function rather than of two implementations.
    """
    secant = (R_CONTOUR - R_SEAM) / SPAN_MM
    ts = np.linspace(0.0, 1.0, 21)
    radii, _ = P.collar_radii(R_SEAM, R_CONTOUR, secant, secant, SPAN_MM, ts)
    straight = R_SEAM + (R_CONTOUR - R_SEAM) * ts
    assert radii == pytest.approx(straight, abs=1e-9)


def test_the_new_profile_leaves_the_seam_flatter_than_the_straight_loft():
    """The measurable form of "no abrupt shoulder".

    The straight loft leaves the seam at the secant -- about -0.50
    mm/mm on this column -- against a body arriving at +0.96. The
    guarded profile leaves it at 0.0, so the tangent change across the
    edge loop falls from ~1.46 mm/mm to ~0.96.
    """
    secant = (R_CONTOUR - R_SEAM) / SPAN_MM
    _, detail = P.collar_radii(R_SEAM, R_CONTOUR, LIVE_WORST_BODY_SLOPE,
                               -0.11, SPAN_MM, _smoothstep_ts())
    old_break = abs(LIVE_WORST_BODY_SLOPE - secant)
    new_break = abs(LIVE_WORST_BODY_SLOPE - detail["d0_used"])
    assert new_break < old_break
    assert old_break > 1.4


# --- the limiter itself ---------------------------------------------

def test_a_slope_pointing_against_the_change_is_zeroed():
    d0, d1, note = P.fritsch_carlson(50.0, 30.0, +0.5, -0.1, SPAN_MM)
    assert d0 == 0.0
    assert "sign" in note


def test_an_oversized_slope_pair_is_scaled_not_dropped():
    secant = (30.0 - 50.0) / SPAN_MM
    d0, d1, note = P.fritsch_carlson(50.0, 30.0, 8.0 * secant, 8.0 * secant,
                                     SPAN_MM)
    assert "magnitude" in note
    assert d0 / secant == pytest.approx(3.0 / math.sqrt(2.0), rel=1e-9)
    assert d0 != 0.0


def test_equal_radii_flatten_completely():
    d0, d1, note = P.fritsch_carlson(40.0, 40.0, 0.3, -0.3, SPAN_MM)
    assert (d0, d1) == (0.0, 0.0)
    assert note == "flat"


def test_an_unmeasured_slope_becomes_flat_not_a_guess():
    radii, detail = P.collar_radii(R_SEAM, R_CONTOUR, float("nan"),
                                   float("nan"), SPAN_MM, _smoothstep_ts())
    assert detail["body_slope"] is None
    assert detail["part_slope"] is None
    assert detail["d0_used"] == 0.0 and detail["d1_used"] == 0.0
    assert radii.max() <= R_SEAM + 1e-12


# --- reading a slope off a surface ----------------------------------

def _cone_ring(half_angle_deg, radius, count=48):
    """A ring on a cone of known half-angle, with its own tangents and
    normals, in a frame whose axis is +Z."""
    ang = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    radial = np.stack([np.cos(ang), np.sin(ang), np.zeros(count)], axis=1)
    tangent = np.stack([-np.sin(ang), np.cos(ang), np.zeros(count)], axis=1)
    slope = math.tan(math.radians(half_angle_deg))
    # Outward normal of a cone widening at `slope` per unit of +Z.
    normal = radial - np.array([0.0, 0.0, slope])
    normal = normal / np.linalg.norm(normal, axis=1)[:, None]
    return radial * radius, tangent, normal, radial, slope


def test_a_known_cone_reports_its_own_half_angle():
    for half_angle in (-25.0, -5.0, 0.0, 12.0, 40.0):
        _, tangent, normal, radial, slope = _cone_ring(half_angle, 30.0)
        got, axial = P.limb_surface_slope(tangent, normal,
                                          np.array([0.0, 0.0, 1.0]), radial)
        assert got == pytest.approx(np.full(48, slope), abs=1e-9)
        assert np.all(np.abs(axial) > 0.5)


def test_the_loop_winding_does_not_change_the_answer():
    """`cross(tangent, normal)` flips with the stored loop direction,
    and which way round a loop was written is not a statement about
    which way is toward the hand."""
    _, tangent, normal, radial, slope = _cone_ring(18.0, 30.0)
    forward, _ = P.limb_surface_slope(tangent, normal,
                                      np.array([0.0, 0.0, 1.0]), radial)
    backward, _ = P.limb_surface_slope(-tangent, normal,
                                       np.array([0.0, 0.0, 1.0]), radial)
    assert forward == pytest.approx(backward, abs=1e-12)
    assert forward == pytest.approx(np.full(48, slope), abs=1e-9)


def test_a_slope_fitted_from_a_point_cloud_matches_the_cone_it_came_from():
    rng = np.random.default_rng(7)
    slope = math.tan(math.radians(-9.0))
    z = rng.uniform(0.0, 0.004, 40000)
    ang = rng.uniform(-np.pi, np.pi, 40000)
    r = 0.030 + slope * z
    pts = np.stack([r * np.cos(ang), r * np.sin(ang), z], axis=1)
    ring_angles = np.linspace(-np.pi, np.pi, 55, endpoint=False)
    got, counts = P.surface_slope_from_cloud(
        pts, np.zeros(3), np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
        ring_angles, -1e-9, 0.004)
    assert counts.min() >= 8
    assert np.nanmax(np.abs(got - slope)) < 1e-6


def test_an_underpopulated_bin_reports_nothing_rather_than_noise():
    """Two points define a slope perfectly and measure nothing.

    A bin the surface barely reaches must be distinguishable from one
    it fills, or the profile silently takes its shape from three
    stray vertices.
    """
    pts = np.array([[0.03, 0.0, 0.001], [0.0301, 0.0, 0.002]])
    ring_angles = np.linspace(-np.pi, np.pi, 55, endpoint=False)
    got, counts = P.surface_slope_from_cloud(
        pts, np.zeros(3), np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
        ring_angles, -1e-9, 0.004)
    assert counts.max() == 2
    assert np.all(np.isnan(got))


@pytest.mark.connector_control
def test_the_live_seam_slopes_are_the_ones_this_module_was_built_for():
    """A guard on the premise, not on the arithmetic.

    The suppression rule exists because the body flares OUTWARD at the
    seam on most vertices. If a future body did not, the rule would be
    solving a problem that had gone away, and this fixture -- the
    measured live distribution -- is what says so.
    """
    assert LIVE_MEAN_BODY_SLOPE > 0.0
    assert LIVE_WORST_BODY_SLOPE > 0.5
    radii, detail = P.collar_radii(R_SEAM, R_CONTOUR, LIVE_MEAN_BODY_SLOPE,
                                   -0.11, SPAN_MM, _smoothstep_ts())
    assert detail["body_slope_suppressed"] is True
    assert np.all(np.diff(radii) <= 1e-12)
