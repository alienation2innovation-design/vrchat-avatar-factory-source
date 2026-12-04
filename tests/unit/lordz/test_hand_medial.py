# -*- coding: utf-8 -*-
"""The digit medial axis, pinned (Gary's ruling, 2026-09-24).

The chain this replaces was not wrong by a little: it turned by a median of
68.8-102.5 degrees per step on real digits. So the fixtures here are not
"does it run" -- each one is a property that failure had:

  * a NOISY tube must still yield a smooth path (the bin-centroid chain did not);
  * a curved tube must be followed, not straightened away;
  * a reversal, an unenclosed sample, a coincident landmark, a thin digit and
    an undefined hinge must RAISE, because the ruling forbids a fallback;
  * the hinge family must be coherent by construction.
"""
import numpy as np
import pytest

from blender_scripts.authoring.lord_z import hand_medial as hm


def tube(axis_points, radius, rings=28, per_ring=12, jitter=0.0, seed=0):
    """A closed-ish tube of vertices about a given centre path."""
    rng = np.random.default_rng(seed)
    A = np.asarray(axis_points, dtype=np.float64)
    # resample the axis to `rings`
    cum, total = hm._arc(A)
    s = np.linspace(0, total, rings)
    C = np.array([hm._resample(A, rings)[i] for i in range(rings)])
    out = []
    for i in range(rings):
        d = C[min(i + 1, rings - 1)] - C[max(i - 1, 0)]
        d = d / max(np.linalg.norm(d), 1e-12)
        u = np.cross(d, [0, 0, 1.0])
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(d, [0, 1.0, 0])
        u = u / np.linalg.norm(u); v = np.cross(d, u)
        for k in range(per_ring):
            a = 2 * np.pi * k / per_ring
            p = C[i] + radius * (np.cos(a) * u + np.sin(a) * v)
            if jitter:
                p = p + rng.normal(0.0, jitter, 3)
            out.append(p)
    return np.array(out), C


def test_a_noisy_tube_still_yields_a_smooth_path():
    """The defect that caused this module: per-bin centroids on a noisy tube
    turned ~90 degrees per step. The principal curve must not."""
    axis = np.stack([np.linspace(0, 0.10, 30), np.zeros(30), np.zeros(30)], axis=1)
    V, _C = tube(axis, 0.011, jitter=0.004, seed=3)
    path = hm.derive_medial_path(V, axis[0], axis[-1], 0.011)
    rep = hm.path_report(path, V, axis[-1] - axis[0], 0.0075)
    assert rep["turn_deg_median"] < hm.MAX_MEDIAN_TURN_DEG
    assert rep["turn_deg_max"] < hm.MAX_TURN_DEG
    # and it is straight, because the underlying axis is
    assert rep["straight_line_rms_mm"] < 1.5
    hm.validate_path(rep, "noisy")


def test_a_curved_tube_is_followed_not_straightened():
    t = np.linspace(0, 1, 30)
    axis = np.stack([0.10 * t, 0.012 * np.sin(np.pi * t), np.zeros_like(t)], axis=1)
    V, _C = tube(axis, 0.010, jitter=0.001, seed=5)
    path = hm.derive_medial_path(V, axis[0], axis[-1], 0.010)
    rep = hm.path_report(path, V, axis[-1] - axis[0], 0.0075)
    hm.validate_path(rep, "curved")
    # the bend is real and must survive: a straight line does not fit it
    assert rep["straight_line_max_mm"] > 3.0
    assert rep["turn_deg_max"] < hm.MAX_TURN_DEG


def test_endpoints_are_the_measured_landmarks_not_a_fit():
    axis = np.stack([np.linspace(0, 0.09, 26), np.zeros(26), np.zeros(26)], axis=1)
    V, _C = tube(axis, 0.010, jitter=0.002, seed=7)
    web = axis[0] + np.array([0.0, 0.0005, 0.0])
    tip = axis[-1] + np.array([0.001, 0.0, 0.0])
    path = hm.derive_medial_path(V, web, tip, 0.010)
    assert np.allclose(path[0], web, atol=1e-12)
    assert np.allclose(path[-1], tip, atol=1e-12)


def test_a_reversal_is_refused():
    rep = {"turn_deg_max": 5.0, "turn_deg_median": 2.0, "min_advance_mm": -0.4,
           "max_angular_gap_deg": 40.0, "gap_excess_over_achievable_deg": 5.0, "straight_line_rms_mm": 0.2, "straight_line_max_mm": 0.4}
    with pytest.raises(hm.MedialAxisError) as e:
        hm.validate_path(rep, "Index")
    assert "reversal" in str(e.value)


def test_an_unenclosed_sample_is_refused():
    rep = {"turn_deg_max": 5.0, "turn_deg_median": 2.0, "min_advance_mm": 1.0,
           "max_angular_gap_deg": 300.0, "gap_excess_over_achievable_deg": 90.0, "straight_line_rms_mm": 0.2, "straight_line_max_mm": 0.4}
    with pytest.raises(hm.MedialAxisError) as e:
        hm.validate_path(rep, "Little")
    assert "less centred" in str(e.value)


def test_a_corkscrewing_path_is_refused_on_its_median_turn():
    rep = {"turn_deg_max": 24.0, "turn_deg_median": 70.0, "min_advance_mm": 1.0,
           "max_angular_gap_deg": 40.0, "gap_excess_over_achievable_deg": 5.0, "straight_line_rms_mm": 4.4, "straight_line_max_mm": 7.1}
    with pytest.raises(hm.MedialAxisError) as e:
        hm.validate_path(rep, "Ring")
    assert "median turn" in str(e.value)


@pytest.mark.parametrize("bad", ["few", "coincident", "no_radius"])
def test_missing_or_ambiguous_evidence_raises_instead_of_falling_back(bad):
    axis = np.stack([np.linspace(0, 0.09, 26), np.zeros(26), np.zeros(26)], axis=1)
    V, _C = tube(axis, 0.010, seed=1)
    if bad == "few":
        with pytest.raises(hm.MedialAxisError):
            hm.derive_medial_path(V[:4], axis[0], axis[-1], 0.010)
    elif bad == "coincident":
        with pytest.raises(hm.MedialAxisError):
            hm.derive_medial_path(V, axis[0], axis[0], 0.010)
    else:
        with pytest.raises(hm.MedialAxisError):
            hm.derive_medial_path(V, axis[0], axis[-1], 0.0)


def test_the_hinge_family_is_coherent_by_construction():
    """The figure this replaces was 167.9 degrees of disagreement inside ONE digit."""
    web = np.array([0.0, 0.0, 0.0]); tip = np.array([0.10, 0.0, 0.0])
    palm = np.array([0.0, 0.0, 1.0])
    h = hm.hinge_axis(web, tip, palm)
    # three segment directions that differ, as a real chain's do
    dirs = [np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.12, -0.05]), np.array([1.0, -0.08, 0.10])]
    rep = hm.axis_family_report(h, dirs)
    assert rep["worst_axis_disagreement_deg"] < 15.0
    for d in dirs:
        hm.roll_target(h, d)          # must not raise


def test_the_hinge_is_oriented_toward_the_palm():
    web = np.array([0.0, 0.0, 0.0]); tip = np.array([0.10, 0.0, 0.0])
    palm = np.array([0.0, 0.0, 1.0])
    h = hm.hinge_axis(web, tip, palm)
    theta = np.radians(-30.0)
    v = tip - web
    rot = v * np.cos(theta) + np.cross(h, v) * np.sin(theta) + h * float(h @ v) * (1 - np.cos(theta))
    assert float((rot - v) @ palm) < 0.0, "a negative rotation must carry the tip toward the palm"


def test_a_bone_along_its_hinge_raises():
    with pytest.raises(hm.MedialAxisError):
        hm.roll_target(np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]))


def test_joints_are_monotone_and_span_the_path():
    axis = np.stack([np.linspace(0, 0.09, 26), np.zeros(26), np.zeros(26)], axis=1)
    V, _C = tube(axis, 0.010, seed=2)
    path = hm.derive_medial_path(V, axis[0], axis[-1], 0.010)
    j = hm.joints_on_path(path, (0.42, 0.30, 0.28))
    assert len(j) == 4
    assert np.allclose(j[0], path[0]) and np.allclose(j[-1], path[-1])
    chord = hm._unit(path[-1] - path[0])
    s = [float((p - path[0]) @ chord) for p in j]
    assert all(b > a for a, b in zip(s[:-1], s[1:])), "joints must advance web -> tip"


def test_joint_fractions_must_be_three_and_positive():
    axis = np.stack([np.linspace(0, 0.09, 26), np.zeros(26), np.zeros(26)], axis=1)
    V, _C = tube(axis, 0.010, seed=2)
    path = hm.derive_medial_path(V, axis[0], axis[-1], 0.010)
    with pytest.raises(hm.MedialAxisError):
        hm.joints_on_path(path, (0.5, 0.5))
    with pytest.raises(hm.MedialAxisError):
        hm.joints_on_path(path, (0.5, 0.0, 0.5))


# ---------------------------------------------------------------------
# the proximal two-sided section (Gary's ruling, authorisation A)
# ---------------------------------------------------------------------
def test_a_closed_tube_yields_a_stable_two_sided_proximal_section():
    axis = np.stack([np.linspace(0, 0.09, 26), np.zeros(26), np.zeros(26)], axis=1)
    V, _C = tube(axis, 0.010, jitter=0.0008, seed=11)
    geo = V[:, 0].copy()                      # a monotone proxy for the wrist geodesic
    sec = hm.proximal_section(V, geo, axis[-1], 0.010)
    assert sec["proof"]["two_sided"] is True
    assert sec["proof"]["max_angular_gap_deg"] < hm.SECTION_MAX_GAP_DEG
    assert sec["proof"]["stable_under_band_change_mm"] <= sec["proof"]["stability_limit_mm"]
    # the fitted centre sits on the tube's own axis, not on its wall
    assert float(np.linalg.norm(sec["centre"][1:])) < 0.0025


def test_a_one_sided_section_is_refused_not_averaged():
    """The exact defect on the outer digits: half the ring is missing, so a
    centroid sits off toward the surviving side. It must RAISE."""
    axis = np.stack([np.linspace(0, 0.09, 26), np.zeros(26), np.zeros(26)], axis=1)
    V, _C = tube(axis, 0.010, seed=13)
    keep = V[:, 1] > -0.0005                  # shear off one lateral half, every station
    V = V[keep]
    geo = V[:, 0].copy()
    with pytest.raises(hm.MedialAxisError) as e:
        hm.proximal_section(V, geo, axis[-1], 0.010)
    assert "two-sided" in str(e.value) or "stable" in str(e.value)


def test_the_section_is_proximal_and_scans_only_the_proximal_window():
    axis = np.stack([np.linspace(0, 0.09, 26), np.zeros(26), np.zeros(26)], axis=1)
    V, _C = tube(axis, 0.010, jitter=0.0008, seed=17)
    geo = V[:, 0].copy()
    sec = hm.proximal_section(V, geo, axis[-1], 0.010)
    span = float(geo.max() - geo.min())
    assert sec["level_m"] - float(geo.min()) <= hm.SECTION_SCAN_FRACTION * span + 1e-9
    # and it is proximal to every joint derived from a path starting there
    path = hm.derive_medial_path(V, sec["centre"], axis[-1], 0.010)
    j = hm.joints_on_path(path, (0.42, 0.30, 0.28))
    chord = hm._unit(path[-1] - path[0])
    s = [float((p - path[0]) @ chord) for p in j]
    assert all(x >= -1e-9 for x in s), "the section must be proximal to every joint"


def test_too_few_vertices_raises_rather_than_widening_the_band():
    V = np.random.default_rng(0).normal(0, 0.001, (5, 3))
    with pytest.raises(hm.MedialAxisError):
        hm.proximal_section(V, V[:, 0].copy(), np.array([0.09, 0.0, 0.0]), 0.010)
