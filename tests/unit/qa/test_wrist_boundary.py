"""Synthetic positive and negative controls for the wrist-boundary estimator (factory/avatar/wrist_boundary.py).  None of them touches a real hand or a candidate cuff."""
import math

import numpy as np

from factory.avatar import wrist_boundary as WB

S = WB.SECTORS


def synthetic(crease_by_sector, *, flare_a=0.02, neck_r=22.0, missing=(), noise=0.0, seed=0, ds=1.0, dth=2.0):
    """Triangle-centroid samples of a surface of revolution: the forearm tapers slowly to a neck at crease(sector), then flares quadratically.  Returns st, rad, nz, sec, outward."""
    rng = np.random.default_rng(seed)
    st, rad, nz, sec = [], [], [], []
    for th in np.arange(-180, 180, dth):
        j = int(((math.radians(th) + math.pi) / (2 * math.pi) * S)) % S
        if j in missing:
            continue
        c = crease_by_sector[j]
        for s in np.arange(-70, 60, ds):
            if c is None:
                r, dr = neck_r + 0.0 * s, 0.0                    # a pure cylinder: no neck, no flare
            elif s < c:
                r, dr = neck_r + 0.03 * (c - s), -0.03
            else:
                r, dr = neck_r + flare_a * (s - c) ** 2, 2 * flare_a * (s - c)
            n_ax = -dr / math.sqrt(1 + dr * dr)
            st.append(s)
            rad.append(r + rng.normal(0, noise))
            nz.append(n_ax)
            sec.append(j)
    n = len(st)
    return np.array(st), np.array(rad), np.array(nz), np.array(sec), np.ones(n, bool)


def seed(values, offset=0.0):
    return [None if v is None else v + offset for v in values]


FLAT10 = [10.0] * S


def test_positive_control_recovers_a_known_crease_in_every_sector():
    r = WB.calibrate(*synthetic(FLAT10), seed(FLAT10, 1.0))
    assert r["resolved_count"] == S and r["unresolved"] == []
    assert all(abs(v - 10.0) <= 3.0 for v in r["boundary_mm"])
    assert r["visible_resolved_count"] >= S - 2


def test_positive_control_follows_a_varying_crease_like_the_thumb_side_cutaway():
    cr = [10.0 - 25.0 * math.exp(-((j - 50) / 6.0) ** 2) for j in range(S)]
    r = WB.calibrate(*synthetic(cr), seed(cr, 1.0))
    ok = [j for j in range(S) if r["boundary_mm"][j] is not None]
    assert len(ok) >= S - 6
    assert max(abs(r["boundary_mm"][j] - cr[j]) for j in ok) <= 4.5


def test_negative_control_a_pure_cylinder_has_no_geometric_boundary_and_the_seed_alone_does_not_resolve_it():
    r = WB.calibrate(*synthetic([None] * S), seed(FLAT10, 0.0))
    assert r["resolved_count"] == 0 and len(r["unresolved"]) == S


def test_negative_control_a_seed_that_disagrees_with_the_geometry_never_wins():
    r = WB.calibrate(*synthetic(FLAT10), seed(FLAT10, 30.0))               # rig says 40; the surface says 10
    assert r["resolved_count"] >= S - 2
    assert all(abs(v - 10.0) <= 3.5 for v in r["boundary_mm"] if v is not None)
    assert all("weight" not in m for m in r["agreeing"] if m)


def test_negative_control_missing_surface_is_UNRESOLVED_never_interpolated():
    missing = set(range(20, 30))
    r = WB.calibrate(*synthetic(FLAT10, missing=missing), seed(FLAT10, 1.0))
    centre = [24, 25]                                       # the wedge pools +-3 sectors of REAL surface; the centre of a 10-sector gap has none
    assert all(r["boundary_mm"][j] is None for j in centre)
    assert set(centre) <= set(r["unresolved"])
    # the resolved count is smaller than 72: nothing manufactured to make 72 answers
    assert r["resolved_count"] < S


def test_negative_control_noise_does_not_manufacture_all_72_answers():
    st, rad, nz, sec, out = synthetic([None] * S, noise=1.5, seed=3)
    nz = nz + np.random.default_rng(4).normal(0, 0.2, nz.shape)
    r = WB.calibrate(st, rad, nz, sec, out, seed(FLAT10))
    assert r["resolved_count"] <= 8


def test_isolated_spike_is_rejected_and_a_supported_run_is_kept():
    v = [10.0] * S
    v[30] = 40.0                                           # one isolated spike
    kept, rej = WB.reject_spikes(v)
    assert 30 in rej and kept[30] is None and kept[29] == 10.0
    lone = [None] * S
    lone[5] = 10.0                                         # unsupported: no neighbours to check against
    kept, rej = WB.reject_spikes(lone)
    assert kept[5] is None and rej == [5]
    run = [None] * S
    for j in range(10, 18):
        run[j] = 12.0
    kept, _ = WB.reject_spikes(run)
    assert all(kept[j] == 12.0 for j in range(10, 18))


def test_consensus_needs_two_independent_families_one_geometric_and_the_seed_never_decides_alone():
    assert WB.consensus({"profile": None, "flare": None, "weight": 5.0}) == (None, [])
    assert WB.consensus({"profile": None, "flare": 6.0, "weight": None}) == (None, [])                   # one family alone
    assert WB.consensus({"profile": 6.0, "flare": 30.0, "weight": 80.0}) == (None, [])                   # three families that disagree
    v, m = WB.consensus({"profile": 6.0, "flare": 8.0, "weight": 5.0})
    assert abs(v - 6.0) < 1e-9 and m == ["flare", "profile", "weight"]
    assert WB.consensus({"profile": 20.0, "flare": 21.0, "weight": None})[0] == 20.5
    assert WB.consensus({"profile": 20.0, "flare": None, "weight": 21.0})[0] == 20.5


def test_profile_family_counts_neck_and_curvature_once_and_only_when_they_agree():
    assert WB.profile_candidate({"neck": 10.0, "curvature": 12.0}) == 11.0
    assert WB.profile_candidate({"neck": 10.0, "curvature": 30.0}) is None
    assert WB.profile_candidate({"neck": 10.0, "curvature": None}) is None


def test_left_and_right_are_independent_calls_with_their_own_creases():
    left, right = [10.0] * S, [-5.0] * S
    rl = WB.calibrate(*synthetic(left), seed(left, 1.0))
    rr = WB.calibrate(*synthetic(right), seed(right, 1.0))
    assert abs(np.median([v for v in rl["boundary_mm"] if v is not None]) - 10.0) <= 3
    assert abs(np.median([v for v in rr["boundary_mm"] if v is not None]) + 5.0) <= 3
    again = WB.calibrate(*synthetic(left), seed(left, 1.0))
    assert again["boundary_mm"] == rl["boundary_mm"]        # a right-hand call changed nothing
