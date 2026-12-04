"""Must-fail controls for the volumetric cuff-versus-hand clearance (Gary 2026-10-12: the cuff ran over the back of the hand).

Synthetic geometry in millimetres: a forearm tube (radius 30) whose protected hand begins at a per-angle crease c(theta) and then flares; the dorsal side begins early.
"""
import copy
import math

import numpy as np
import pytest

from factory.avatar import cuff_hand_clearance as H
from factory.avatar import cuff_inspection as CI

HAND_SHA = "b328e3823647d664a506a498e42eacf83237ebe5536e0608994bd9a02f170293"
AXIS, ORIGIN = np.array([0.0, 0.0, 1.0]), np.zeros(3)
_ax, _h, _k = H._basis(AXIS)
NTH = 72
THETAS = np.arange(NTH) * 2 * math.pi / NTH
DORSAL, PALM, THUMB = 0.0, math.pi, math.pi / 2
AVG_PLANE = -6.0


def crease(th):
    """The protected boundary, mm along the axis: the dorsal side (theta 0) begins 12 mm early, the palm side at 0 (smooth, 6 mm amplitude)."""
    return -6.0 - 6.0 * np.cos(th - DORSAL)


def skin_r(z, th):
    c = crease(th)
    return 30.0 + np.where(z > c, 0.6 * (z - c), 0.0)


def point(r, th, z):
    return r * (math.cos(th) * _h + math.sin(th) * _k) + z * _ax


def grid(zs, thetas, rfun, flip=False):
    V = np.array([[point(rfun(z, th), th, z) for th in thetas] for z in zs]).reshape(-1, 3)
    nz, nt = len(zs), len(thetas)
    F = []
    for j in range(nz - 1):
        for i in range(nt):
            i2 = (i + 1) % nt
            a, b, c, d = j * nt + i, j * nt + i2, (j + 1) * nt + i2, (j + 1) * nt + i
            F += [(a, b, c), (a, c, d)] if not flip else [(a, c, b), (a, d, c)]
    return V, np.array(F)


def outward(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    cen = V[F].mean(1)
    rad = cen - np.outer(cen @ _ax, _ax)
    return float(np.mean(np.einsum("ij,ij->i", n, rad)))


def build_hand():
    zs = np.arange(-100.0, 80.0, 1.0)
    V, F = grid(zs, THETAS, skin_r)
    if outward(V, F) < 0:
        V, F = grid(zs, THETAS, skin_r, flip=True)
    cen = V[F].mean(1)
    q = cen - ORIGIN
    z = q @ _ax
    th = np.arctan2(q @ _k, q @ _h)
    c = crease(th)
    cls = np.zeros(len(F), int)
    prot = z >= c
    ang = np.mod(th, 2 * math.pi)
    names = H.PROTECTED_CLASSES
    for i in np.where(prot)[0]:
        a = ang[i]
        if z[i] < c[i] + 2.0:
            n = "wrist_crease"
        elif abs(math.remainder(a - THUMB, 2 * math.pi)) < math.radians(30):
            n = "thumb_root"
        elif abs(math.remainder(a - PALM, 2 * math.pi)) < math.radians(45):
            n = "palm_heel"
        elif abs(math.remainder(a - DORSAL, 2 * math.pi)) < math.radians(60):
            n = "dorsal_hand"
        else:
            n = "fingers"
        cls[i] = names.index(n) + 1
    return V, F, cls


HAND = build_hand()


def build_cuff(zend, radius):
    """A two-shell band from z=-75 to zend(theta) per angle; `radius(z, theta)` is the OUTER shell, the inner shell is 3 mm below it."""
    rows = 76
    t = np.linspace(0.0, 1.0, rows)

    def shell(off):
        V = np.array([[point(radius(-75.0 + tt * (zend(th) + 75.0), th) - off, th, -75.0 + tt * (zend(th) + 75.0)) for th in THETAS] for tt in t]).reshape(-1, 3)
        F = []
        for j in range(rows - 1):
            for i in range(NTH):
                i2 = (i + 1) % NTH
                a, b, c, d = j * NTH + i, j * NTH + i2, (j + 1) * NTH + i2, (j + 1) * NTH + i
                F += [(a, b, c), (a, c, d)]
        return V, np.array(F)
    Vo, Fo = shell(0.0)
    Vi, Fi = shell(3.0)
    return np.concatenate([Vo, Vi]), np.concatenate([Fo, Fi + len(Vo)])


def fitted_radius(z, th):
    return skin_r(z, th) + 4.0                                     # inner shell 1 mm off the skin


def analysis(cuff, overlap=0):
    V, F = cuff
    return H.analyse(V, F, HAND[0], HAND[1], HAND[2], AXIS, ORIGIN, bvh_overlap_pairs=overlap)


def report(rest, poses=True, **binding):
    cl = {n: {"triangles": int((HAND[2] == i + 1).sum()), "sha256": "a" * 64} for i, n in enumerate(H.PROTECTED_CLASSES)}
    b = {"fixture_kind": H.FIXTURE_KIND, "hand_geometry_sha256": HAND_SHA, "protected_classes": cl, "sectors": H.SECTORS, "wrist_profile_sampling_mm": 1.0, "sectors_interpolated": 0}
    b.update(binding)
    pose_rec = {n: copy.deepcopy(rest) for n in H.POSES if n != "rest"} if poses else {}
    return {"binding": b, "rest": rest, "poses": pose_rec}


def problems(rep):
    return H.clearance_problems(rep, [HAND_SHA])


GOOD = build_cuff(lambda th: crease(th) - 2.0, fitted_radius)
GOOD_REST = analysis(GOOD)


def test_a_cuff_that_stops_within_the_gap_window_before_the_protected_boundary_all_the_way_round_passes():
    r = GOOD_REST
    assert r["intersecting_cuff_faces_total"] == 0 and r["covered_protected_samples_total"] == 0 and r["sectors_measured"] == H.SECTORS
    assert H.GAP_MIN_MM <= r["gap_min_mm"] and r["gap_max_mm"] <= H.GAP_MAX_MM
    assert problems(report(r)) == []


def test_a_cuff_over_the_dorsal_hand_is_refused_and_named():
    cuff = build_cuff(lambda th: crease(th) - 2.0 + (16.0 if abs(th - DORSAL) < math.radians(50) else 0.0), lambda z, th: 35.0)
    r = analysis(cuff, overlap=40)
    assert r["intersecting_cuff_faces"]["dorsal_hand"] > 0 and r["intersecting_cuff_faces"]["palm_heel"] == 0
    probs = problems(report(r))
    assert any("penetrate the protected hand" in p and "dorsal_hand" in p for p in probs) and any("BVH" in p for p in probs)


def test_a_cuff_over_the_palm_heel_is_refused_and_named():
    cuff = build_cuff(lambda th: crease(th) - 2.0 + (16.0 if abs(math.remainder(th - PALM, 2 * math.pi)) < math.radians(40) else 0.0), lambda z, th: 35.0)
    r = analysis(cuff, overlap=40)
    assert r["intersecting_cuff_faces"]["palm_heel"] > 0
    assert any("palm_heel" in p for p in problems(report(r)))


def test_a_cuff_colliding_with_the_thumb_root_is_refused_and_named():
    cuff = build_cuff(lambda th: crease(th) - 2.0 + (16.0 if abs(math.remainder(th - THUMB, 2 * math.pi)) < math.radians(25) else 0.0), lambda z, th: 35.0)
    r = analysis(cuff, overlap=40)
    assert r["intersecting_cuff_faces"]["thumb_root"] > 0 or r["intersecting_cuff_faces"]["wrist_crease"] > 0
    assert any("thumb_root" in p or "wrist_crease" in p for p in problems(report(r)))


def test_a_wide_bell_flare_that_clears_the_axial_plane_but_covers_the_dorsal_hand_is_refused():
    """The rim is 1 mm proximal of the single calculated plane (z=-6: the OLD gate passes it) but the dorsal hand begins 12 mm early and the flare sits over it."""
    cuff = build_cuff(lambda th: AVG_PLANE - 1.0, lambda z, th: skin_r(z, th) + 4.0 + 12.0 * max(0.0, (z + 40.0) / 34.0) ** 2)
    r = analysis(cuff)
    old = {"cuff_distal_edge_proximal_of_wrist_plane_mm": 1.0, "exposed_purple_forearm_gap_mm": 1.0}
    assert CI.placement_problems(old) == [], "the single-plane surrogate is satisfied"
    assert r["covered_protected_samples"]["dorsal_hand"] > 0 or r["intersecting_cuff_faces"]["dorsal_hand"] > 0
    probs = problems(report(r))
    assert probs and any("dorsal_hand" in p or "overrun" in p for p in probs)
    assert r["gap_min_mm"] < H.GAP_MIN_MM


def test_separate_intersecting_meshes_with_zero_fused_faces_are_refused():
    cuff = build_cuff(lambda th: crease(th) - 2.0 + (16.0 if abs(th - DORSAL) < math.radians(50) else 0.0), lambda z, th: 35.0)
    assert CI.fusion_problems({"fused_hand_or_finger_faces": 0}) == [], "no faces are shared: topology sees nothing"
    r = analysis(cuff, overlap=0)                                               # even if the exact overlap were not run, the sampled volume catches it
    assert r["intersecting_cuff_faces_total"] > 0
    assert any("penetrate the protected hand" in p for p in problems(report(r)))


def test_a_standalone_cuff_proxy_without_the_approved_hand_is_refused():
    assert any("without the exact approved hand" in p or "no hand-clearance report" in p for p in H.clearance_problems(None, [HAND_SHA]))
    probs = problems(report(GOOD_REST, fixture_kind="standalone_proxy", hand_geometry_sha256=None))
    assert any("only 'approved_hand_and_wrist'" in p for p in probs) and any("does not name the approved hand" in p for p in probs)


def test_a_single_sector_overrun_hidden_by_a_good_average_is_refused():
    notch = lambda th: crease(th) - 2.0 + (2.6 if abs(math.remainder(th - PALM, 2 * math.pi)) < math.radians(7) else 0.0)
    r = analysis(build_cuff(notch, fitted_radius))
    assert r["gap_min_mm"] < H.GAP_MIN_MM and r["gap_max_mm"] <= H.GAP_MAX_MM
    assert any("only" in p and "violated in" in p for p in problems(report(r)))


def test_a_visible_forearm_gap_in_any_sector_is_refused():
    r = analysis(build_cuff(lambda th: crease(th) - 6.0, fitted_radius))
    assert any("forearm gap shows" in p for p in problems(report(r)))


def test_a_rest_pass_alone_is_insufficient_and_a_failing_pose_fails_the_report():
    assert any("rest-pose pass alone is insufficient" in p for p in problems(report(GOOD_REST, poses=False)))
    rep = report(GOOD_REST)
    rep["poses"]["wrist_extension_55"]["intersecting_cuff_faces_total"] = 31
    rep["poses"]["wrist_extension_55"]["intersecting_cuff_faces"] = {"dorsal_hand": 31}
    rep["poses"]["fist"]["covered_protected_samples_total"] = 9
    probs = problems(rep)
    assert any(p.startswith("wrist_extension_55") and "penetrate" in p for p in probs) and any(p.startswith("fist") and "lies over" in p for p in probs)


@pytest.mark.parametrize("pose", [p for p in H.POSES if p != "rest"])
def test_every_required_pose_must_be_measured(pose):
    rep = report(GOOD_REST)
    rep["poses"].pop(pose)
    assert any(p.startswith(pose) and "not measured" in p for p in problems(rep))


def test_coarse_sampling_a_coarse_wrist_profile_and_half_a_circumference_are_refused():
    r = copy.deepcopy(GOOD_REST)
    r["sampling_mm"] = 5.0
    assert any("1 mm or finer" in p for p in problems(report(r)))
    assert any("wrist profile was sampled at 10" in p for p in problems(report(GOOD_REST, wrist_profile_sampling_mm=10.0)))
    assert any("36 sectors" in p for p in problems(report(GOOD_REST, sectors=36)))
    r = copy.deepcopy(GOOD_REST)
    r["sectors_measured"] = 40
    assert any("only 40 of 72" in p for p in problems(report(r)))


def test_unbound_protected_classes_and_unmeasured_values_are_failures():
    rep = report(GOOD_REST)
    rep["binding"]["protected_classes"]["palm_heel"] = {"triangles": 0}
    assert any("'palm_heel' is not classified and bound" in p for p in problems(rep))
    rep = report({"error": "no protected hand triangle"})
    assert any("rest: not measured" in p for p in problems(rep))
    r = copy.deepcopy(GOOD_REST)
    r.pop("bvh_overlap_pairs")
    r.pop("covered_protected_samples_total")
    probs = problems(report(r))
    assert any("exact BVH triangle overlap was not measured" in p for p in probs) and any("projected over the protected hand was not measured" in p for p in probs)


def test_a_wrist_boundary_that_was_mostly_interpolated_rather_than_measured_is_refused():
    assert any("could not be measured in 29 wrist sectors" in p for p in problems(report(GOOD_REST, sectors_interpolated=29)))
    assert any("interpolated (not measured) is not recorded" in p for p in problems(report(GOOD_REST, sectors_interpolated=None)))


def test_on_a_body_with_thin_sheets_the_exact_bvh_overlap_is_the_penetration_verdict_not_the_one_sided_sampled_sign():
    cuff = build_cuff(lambda th: crease(th) - 2.0 + (16.0 if abs(th - DORSAL) < math.radians(50) else 0.0), lambda z, th: 35.0)
    V, F = cuff
    r = H.analyse(V, F, HAND[0], HAND[1], HAND[2], AXIS, ORIGIN, bvh_overlap_pairs=0, trust_sign=False)
    assert r["intersecting_cuff_faces_total"] > 0 and r["sampled_sign_trusted"] is False
    assert not any("penetrate the protected hand" in p for p in problems(report(r)))                     # diagnostic only for such a body ...
    r2 = H.analyse(V, F, HAND[0], HAND[1], HAND[2], AXIS, ORIGIN, bvh_overlap_pairs=40, trust_sign=False)
    assert any("(BVH)" in p for p in problems(report(r2)))                                               # ... the exact overlap still refuses


def test_a_cuff_whose_distal_edge_lies_beyond_the_protected_boundary_is_refused():
    r = analysis(build_cuff(lambda th: crease(th) + 1.5, fitted_radius))
    assert r["gap_max_mm"] < 0 and r["covered_protected_samples_total"] > 0
    probs = problems(report(r))
    assert any("overrun if negative" in p and "violated in 72" in p for p in probs) and any("lies over" in p for p in probs)


def test_the_swept_interface_measures_in_the_cuffs_own_frame_so_a_forearm_twist_that_moves_cuff_and_hand_together_is_not_a_retreat():
    from tools.lordz_cuff_placement_diagnostic import kabsch
    rng = np.random.default_rng(3)
    P = rng.normal(size=(200, 3)) * 30
    th = math.radians(50)
    Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    Q = P @ Rz.T + np.array([5.0, -3.0, 2.0])
    R, t = kabsch(P, Q)
    assert np.allclose(R, Rz, atol=1e-9) and np.allclose(t, [5, -3, 2], atol=1e-9)
    hand = rng.normal(size=(50, 3)) * 20
    assert np.allclose((hand @ Rz.T + t - t) @ R, hand, atol=1e-9)
