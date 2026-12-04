"""Independent controls for AMENDMENT 1 of the placement contract: the pose-swept contoured distal rim (Codex/Gary 2026-10-12).

Synthetic geometry (millimetres, from test_cuff_hand_clearance): the protected hand reaches proximally in two poses - the dorsum in 'flexion' (9 mm, a 60 degree window) and the thumb
side in 'radial deviation' (7 mm, a 50 degree window).  Written and passing BEFORE any smooth-contour interface was generated for the real hand.
"""
import copy
import math

import numpy as np
import pytest

from factory.avatar import cuff_hand_clearance as H
from factory.avatar import cuff_inspection as CI
from tests.unit.qa import test_cuff_hand_clearance as T

V0, F0, CLS = T.HAND
FLEX, RADIAL = "wrist_flexion_55", "wrist_deviation_radial_20"


def bump(th, centre, half_deg):
    d = abs(math.remainder(th - centre, 2 * math.pi))
    x = max(0.0, 1.0 - d / math.radians(half_deg))
    return x * x * (3 - 2 * x)


def swept_hand(centre, half_deg, delta):
    """The protected hand with its dorsum/thumb side swung `delta` mm proximally inside a window (a pose, in the cuff's own frame)."""
    V = V0.copy()
    q = V - T.ORIGIN
    z = q @ T._ax
    th = np.arctan2(q @ T._k, q @ T._h)
    for i in range(len(V)):
        if z[i] >= T.crease(th[i]) - 1.0:
            V[i] = V[i] - T._ax * delta * bump(th[i], centre, half_deg)
    return V


VF, VR = swept_hand(T.DORSAL, 30, 9.0), swept_hand(T.THUMB, 25, 7.0)
POSE_V = {"rest": V0, FLEX: VF, RADIAL: VR}
SW = H.swept_requirement(POSE_V, F0, CLS, T.AXIS, T.ORIGIN)
FIT = H.fit_swept_contour(SW["requirement_mm"])
BIN_CENTRES = (np.arange(H.CONTOUR_BINS) + 0.5) * 2 * math.pi / H.CONTOUR_BINS - math.pi


def zend_from(contour):
    return lambda th: float(np.interp(th, BIN_CENTRES, contour, period=2 * math.pi))


def measured(cuff, hands=None, overlap=0):
    V, F = cuff
    hands = hands or {FLEX: VF, RADIAL: VR}
    rest = H.analyse(V, F, V0, F0, CLS, T.AXIS, T.ORIGIN, bvh_overlap_pairs=overlap)
    rep = T.report(rest)
    for name, Vh in hands.items():
        rep["poses"][name] = H.analyse(V, F, Vh, F0, CLS, T.AXIS, T.ORIGIN, bvh_overlap_pairs=overlap)
    return rep


def with_swept(rep, sw=SW, fit=FIT):
    rep = copy.deepcopy(rep)
    rep["swept"] = H.build_swept_record(sw, fit)
    return rep


GOOD_CUFF = T.build_cuff(zend_from(FIT["contour_mm"]), T.fitted_radius)
GOOD = with_swept(measured(GOOD_CUFF))


def problems(rep):
    return H.clearance_problems(rep, [T.HAND_SHA])


# ---- the amendment is declared and bound ---------------------------------------------------------------------------------------------------------------
def test_the_declared_amendment_binds_the_enforced_limits_and_lists_its_independent_controls():
    import json
    from pathlib import Path
    c = json.loads((Path(__file__).resolve().parents[3] / "avatar-projects/lord-z/placement-contract.json").read_text("utf-8"))
    a = c["amendments"][-1]
    assert a["id"] == "A1" and a["declared_before_candidate"] is True and a["limits_after_sha256"] == H.limits_digest() and a["limits_after"] == H.frozen_limits()
    assert H.contract_problems(c) == []
    assert len(a["independent_controls"]["negative"]) == 7 and a["independent_controls"]["positive"]
    assert a["non_conflict_sectors"].startswith("the neutral window 0.5-3.5 mm") and a["motion"]["weights"].startswith("rigid LowerArm")
    assert a["shape_regularity"]["left_right"].startswith("measured and fitted separately")


def test_the_swept_requirement_is_real_localized_and_names_its_poses_and_regions():
    ret = np.array(H.build_swept_record(SW, FIT)["required_retreat_mm"])
    assert ret.max() >= 8.0 and np.median(ret) < 3.0                              # localized: most sectors are not in conflict
    rel = H.build_swept_record(SW, FIT)["relaxed_sectors"]
    assert rel and all(e["poses"] and e["regions"] for e in rel)
    assert {p for e in rel for p in e["poses"]} <= {FLEX, RADIAL}


# ---- positive control -------------------------------------------------------------------------------------------------------------------------------------
def test_a_smooth_localized_cutaway_that_stays_close_elsewhere_and_clears_the_whole_swept_volume_passes():
    assert FIT["max_violation_mm"] <= 1e-6 and H.smoothing_problems(SW["requirement_mm"], FIT["contour_mm"]) == []
    rest = GOOD["rest"]
    assert rest["covered_protected_samples_total"] == 0 and GOOD["poses"][FLEX]["covered_protected_samples_total"] == 0 and GOOD["poses"][RADIAL]["covered_protected_samples_total"] == 0
    assert H.contour_regularity_problems(rest["sector_rim_mm"]) == []
    gaps = np.array(rest["sector_gap_mm"], float)
    ret = np.array(GOOD["swept"]["required_retreat_mm"], float)
    quiet = np.array([max(ret[(i + d) % H.SECTORS] for d in range(-H.TRANSITION_SECTORS - 2, H.TRANSITION_SECTORS + 3)) < 1.0 for i in range(H.SECTORS)])
    assert quiet.sum() >= 20, "the fixture has a real non-conflict region"
    assert np.median(gaps) < H.MEDIAN_GAP_MAX_MM and float(gaps[quiet].max()) <= H.GAP_MAX_MM, "close in the non-conflict sectors"
    assert problems(GOOD) == []


def test_the_contour_is_periodic_smooth_and_has_few_control_regions():
    assert FIT["control_points"] == H.CONTOUR_CONTROL_POINTS == 18
    c = FIT["contour_mm"]
    assert abs(c[0] - c[-1]) < 1.0                                                  # periodic: no seam
    assert np.abs(np.diff(c)).max() < 1.5                                           # no 2.5-degree jump (a 9 mm cutaway ramps over ~30 degrees)


# ---- negative controls -------------------------------------------------------------------------------------------------------------------------------------
def test_a_jagged_raw_sector_rim_is_refused():
    per = H.CONTOUR_BINS // H.SECTORS
    raw = np.array([SW["requirement_mm"][s * per:(s + 1) * per].min() for s in range(H.SECTORS)]) - H.SWEPT_MARGIN_MM
    raw = raw - 2.5 * (np.arange(H.SECTORS) % 2)                                    # alternating depth, the raw per-sector samples used as the edge
    sector_c = (np.arange(H.SECTORS) + 0.5) * 2 * math.pi / H.SECTORS - math.pi
    cuff = T.build_cuff(lambda th: float(np.interp(th, sector_c, raw, period=2 * math.pi)), T.fitted_radius)
    rep = with_swept(measured(cuff))
    probs = problems(rep)
    assert any("saw tooth" in p or "jumps" in p or "single-sector spike" in p for p in probs), probs


def test_a_global_15_5_mm_retreat_is_refused_because_it_leaves_a_large_uniform_gap():
    cuff = T.build_cuff(lambda th: T.crease(th) - 15.5, T.fitted_radius)
    probs = problems(with_swept(measured(cuff)))
    assert any("exceeds what its measured swept requirement permits" in p for p in probs)
    assert any("median neutral gap" in p or "sit beyond the neutral window" in p for p in probs)


def test_a_bell_flare_is_still_refused_even_with_a_contoured_rim():
    flare = lambda z, th: T.skin_r(z, th) + 4.0 + 12.0 * max(0.0, (z + 40.0) / 34.0) ** 2
    cuff = T.build_cuff(zend_from(FIT["contour_mm"]), flare)
    rep = with_swept(measured(cuff))
    assert any("lies over" in p or "penetrate" in p or "(BVH)" in p for p in problems(rep)) or rep["rest"]["intersecting_cuff_faces_total"] > 0


def test_a_cuff_with_hand_bone_deformation_is_refused():
    m = {"weight_summary": {"hand_bone_max_weight": 0.3, "lowerarm_min_weight": 0.7}}
    probs = CI.weights_problems(m)
    assert any("Hand-bone weight 0.30" in p for p in probs) and any("fully weighted to LowerArm" in p for p in probs)
    assert CI.weights_problems({"weight_summary": {"hand_bone_max_weight": 0.0, "lowerarm_min_weight": 1.0}}) == []
    assert CI.weights_problems({})


def test_a_cuff_that_passes_neutral_but_collides_in_flexion_is_refused():
    cuff = T.build_cuff(lambda th: T.crease(th) - 2.0, T.fitted_radius)             # tracks the neutral boundary closely
    rep = with_swept(measured(cuff))
    assert rep["rest"]["covered_protected_samples_total"] == 0 and rep["rest"]["intersecting_cuff_faces_total"] == 0
    probs = problems(rep)
    assert any(p.startswith(FLEX) for p in probs)


def test_a_cuff_that_passes_flexion_but_collides_in_radial_deviation_is_refused():
    sw2 = H.swept_requirement({"rest": V0, FLEX: VF}, F0, CLS, T.AXIS, T.ORIGIN)       # a contour fitted without the radial pose
    fit2 = H.fit_swept_contour(sw2["requirement_mm"])
    cuff = T.build_cuff(zend_from(fit2["contour_mm"]), T.fitted_radius)
    rep = with_swept(measured(cuff), sw2, fit2)
    probs = problems(rep)
    assert not any(p.startswith(FLEX) for p in probs) and any(p.startswith(RADIAL) for p in probs)


def test_a_smoothed_rim_that_reintroduces_collision_is_refused_by_the_binding_and_by_the_poses():
    req = SW["requirement_mm"] - H.SWEPT_MARGIN_MM
    k = np.exp(-0.5 * (np.arange(-24, 25) / 8.0) ** 2)
    k /= k.sum()
    blurred = np.convolve(np.pad(req, (24, 24), mode="wrap"), k, mode="valid")        # a plain blur, no constraint
    assert any("reintroduced a collision" in p for p in H.smoothing_problems(SW["requirement_mm"], blurred))
    cuff = T.build_cuff(zend_from(blurred), T.fitted_radius)
    fit_bad = dict(FIT, contour_mm=blurred, max_violation_mm=float((blurred - req).max()))
    rep = with_swept(measured(cuff), SW, fit_bad)
    probs = problems(rep)
    assert any("reintroduced a collision" in p for p in probs) and any(p.startswith((FLEX, RADIAL)) for p in probs)


def test_relaxation_without_recorded_poses_and_regions_or_with_a_candidate_derived_margin_is_refused():
    rep = copy.deepcopy(GOOD)
    rep["swept"]["relaxed_sectors"][0]["poses"] = []
    assert any("without the responsible poses and protected hand regions recorded" in p for p in problems(rep))
    rep = copy.deepcopy(GOOD)
    rep["swept"]["margin_mm"] = 0.1
    assert any("never derived from a candidate" in p for p in problems(rep))
    rep = copy.deepcopy(GOOD)
    rep["swept"].pop("smoothing")
    assert any("not bound back to the raw measured requirements" in p for p in problems(rep))
