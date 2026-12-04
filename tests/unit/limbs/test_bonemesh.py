"""bonemesh: analytic controls (a bent tube with a KNOWN elbow and a KNOWN
hinge), and the negatives that would read a wrong answer as a measurement."""
from __future__ import annotations

import numpy as np
import pytest

from factory.limbs import bonemesh as B


def bent_tube(bend_deg, elbow=(0.0, 0.0, 0.0), r=0.04, n_ring=24, n_len=60, upper_len=0.3, fore_len=0.3,
              upper_dir=(1.0, 0.0, 0.0), plane_normal=(0.0, 0.0, 1.0), ellipse=None):
    """A tube: upper segment ends at `elbow`, forearm leaves it bent by `bend_deg`
    about `plane_normal`. Returns (vertices, elbow, shoulder, wrist, hinge)."""
    u = np.asarray(upper_dir, float)
    u /= np.linalg.norm(u)
    nrm = np.asarray(plane_normal, float)
    nrm /= np.linalg.norm(nrm)
    th = np.radians(bend_deg)
    f = u * np.cos(th) + np.cross(nrm, u) * np.sin(th) + nrm * (nrm @ u) * (1 - np.cos(th))
    e = np.asarray(elbow, float)
    shoulder, wrist = e - u * upper_len, e + f * fore_len
    verts = []
    for seg_a, seg_dir, length in ((shoulder, u, upper_len), (e, f, fore_len)):
        a1 = np.cross(seg_dir, [0.3, 0.5, 0.8])
        a1 /= np.linalg.norm(a1)
        a2 = np.cross(seg_dir, a1)
        for s in np.linspace(0, 1, n_len):
            for phi in np.linspace(0, 2 * np.pi, n_ring, endpoint=False):
                e1, e2 = (ellipse if ellipse else (1.0, 1.0))
                verts.append(seg_a + seg_dir * length * s + r * (e1 * np.cos(phi) * a1 + e2 * np.sin(phi) * a2))
    return np.array(verts), e, shoulder, wrist, _unit(np.cross(u, f))


def _unit(v):
    return v / np.linalg.norm(v)


def test_the_centreline_elbow_finds_a_known_elbow_within_its_own_uncertainty():
    co, elbow, sh, wr, _ = bent_tube(25.0)
    W = np.ones((len(co), 1))
    mask, t = B.arm_mask(co, W, ["LeftUpperArm"], "Left", sh, wr, max_radius_m=0.2, min_weight=0.5,
                         segment_groups=["LeftUpperArm"])
    cents = B.ring_centroids(co, mask, t, np.linspace(0.05, 0.95, 19))
    r = B.centreline_elbow(cents, sh, wr)
    assert r["status"] == "MEASURED"
    err_mm = 1000 * np.linalg.norm(r["point"] - elbow)
    assert err_mm < 10.0, err_mm
    assert abs(r["bend_deg"] - 25.0) < 3.0


def test_a_straight_arm_has_no_elbow_and_says_so():
    co, elbow, sh, wr, _ = bent_tube(0.0)
    W = np.ones((len(co), 1))
    mask, t = B.arm_mask(co, W, ["LeftUpperArm"], "Left", sh, wr, max_radius_m=0.2, segment_groups=["LeftUpperArm"])
    cents = B.ring_centroids(co, mask, t, np.linspace(0.05, 0.95, 19))
    r = B.centreline_elbow(cents, sh, wr)
    # either UNDEFINED (parallel fits) or a ~0 deg bend: never a confident elbow
    assert r["status"] == "UNDEFINED" or r["bend_deg"] < 1.0


def test_too_few_rings_is_unmeasured_not_a_zero():
    r = B.centreline_elbow([(0.5, np.zeros(3), 30)] * 3, np.zeros(3), np.array([1.0, 0, 0]))
    assert r["status"] == "UNMEASURED"


def test_the_hinge_report_separates_the_bind_hinge_from_the_anatomical_one():
    # upper arm pointing outward-down in the coronal plane, forearm bent within the coronal plane:
    # the bind hinge is the forward axis; the anatomical forward-flexion hinge is NOT.
    U = np.array([0.0, 0.0, 0.0])
    L = np.array([0.86, 0.0, -0.51]) * 0.3
    H = L + np.array([0.65, 0.0, -0.76]) * 0.3
    forward = np.array([0.0, -1.0, 0.0])
    r = B.hinge_report(U, L, H, forward)
    assert r["status"] == "MEASURED"
    assert B.angle_between_axes_deg(r["bind_hinge"], forward) < 1.0            # coronal bend: hinge along forward
    assert r["angle_between_hinges_deg"] > 45.0
    # a genuinely forward flexion (forearm = upper cos + forward-perpendicular sin) has them agree
    u = L / np.linalg.norm(L)
    fp = forward - (forward @ u) * u
    fp /= np.linalg.norm(fp)
    th = np.radians(40.0)
    H2 = L + (u * np.cos(th) + fp * np.sin(th)) * 0.3
    r2 = B.hinge_report(U, L, H2, forward)
    assert r2["angle_between_hinges_deg"] < 1.0


def test_a_straight_elbow_has_no_bind_hinge():
    r = B.hinge_report(np.zeros(3), np.array([0.3, 0, 0]), np.array([0.6, 0, 0]), np.array([0, -1.0, 0]))
    assert r["status"] == "UNDEFINED"


def test_section_axes_recover_an_elliptical_sections_major_axis_and_a_round_one_has_ratio_one():
    co, elbow, sh, wr, hinge = bent_tube(20.0, ellipse=(1.6, 1.0))
    W = np.ones((len(co), 1))
    mask, t = B.arm_mask(co, W, ["LeftUpperArm"], "Left", sh, wr, max_radius_m=0.2, segment_groups=["LeftUpperArm"])
    s = B.section_axes(co, mask, t, 0.1, 0.4, wr - sh)
    assert s["status"] == "MEASURED" and s["ratio"] > 1.3
    co2, *_ = bent_tube(20.0)
    mask2, t2 = B.arm_mask(co2, np.ones((len(co2), 1)), ["LeftUpperArm"], "Left", sh, wr, max_radius_m=0.2,
                           segment_groups=["LeftUpperArm"])
    s2 = B.section_axes(co2, mask2, t2, 0.1, 0.4, wr - sh)
    assert s2["ratio"] < 1.1                                                     # round: axis is not evidence


def test_axes_ignore_sign():
    assert B.angle_between_axes_deg([1, 0, 0], [-1, 0, 0]) == pytest.approx(0.0, abs=1e-9)
    assert B.angle_between_axes_deg([1, 0, 0], [0, 1, 0]) == pytest.approx(90.0)
