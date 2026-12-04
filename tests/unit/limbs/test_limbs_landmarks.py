"""Landmark cues on analytic controls with KNOWN answers, and on the real arm's excerpt.

Every UNDEFINED test is as important as the MEASURED ones: an instrument that
returns a number when its own validity says no is the failure this module
exists to prevent. Tolerances are stated where they are asserted.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from factory.limbs import landmark_cues as cues
from factory.limbs import landmarks as lm
from limb_meshes import tube

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "limbs" / "landmarks"


# --------------------------------------------------------------------------
# a bent tube with a KNOWN elbow (mitred joint), closed and manifold
# --------------------------------------------------------------------------

def bent_tube(radius, s_break, bend_deg, length, n_around=48, step=2.0):
    """Circular tube along +Z for s_break, then bent by `bend_deg` toward +Y.

    Rings are perpendicular to the local axis; the ring AT the joint lies in the
    mitre (bisector) plane and is an ellipse stretched by 1/cos(bend/2) in the bend
    plane, so both legs keep exactly `radius`. Returns (V, F, centre_line(s)->xyz).
    """
    b = math.radians(bend_deg)
    d1 = np.array([0.0, 0.0, 1.0])
    d2 = np.array([0.0, math.sin(b), math.cos(b)])
    joint = d1 * s_break
    def centre(s):
        return d1 * s if s <= s_break else joint + d2 * (s - s_break)
    ss = list(np.arange(0.0, s_break - 1e-9, step)) + [s_break] + \
        list(np.arange(s_break + step, length + 1e-9, step))
    ex = np.array([1.0, 0.0, 0.0])
    th = np.linspace(0.0, 2 * math.pi, n_around, endpoint=False)
    rows = []
    for s in ss:
        if abs(s - s_break) < 1e-9:
            n = (d1 + d2) / np.linalg.norm(d1 + d2)
            e2 = np.cross(n, ex)
            e2 = e2 / np.linalg.norm(e2)
            k = 1.0 / math.cos(b / 2.0)
            rows.append([joint + radius * (math.cos(t) * ex + k * math.sin(t) * e2) for t in th])
        else:
            n = d1 if s < s_break else d2
            e2 = np.cross(n, ex)
            rows.append([centre(s) + radius * (math.cos(t) * ex + math.sin(t) * e2) for t in th])
    V = np.array([p for r in rows for p in r])
    F = []
    for r in range(len(rows) - 1):
        for i in range(n_around):
            j = (i + 1) % n_around
            a, bb = r * n_around + i, r * n_around + j
            c, dd = (r + 1) * n_around + i, (r + 1) * n_around + j
            F.append((a, bb, dd))
            F.append((a, dd, c))
    c0 = len(V)
    c1 = c0 + 1
    V = np.vstack([V, centre(0.0), centre(length)])
    top = (len(rows) - 1) * n_around
    for i in range(n_around):
        j = (i + 1) % n_around
        F.append((c0, j, i))
        F.append((c1, top + i, top + j))
    return V, np.array(F, dtype=np.int64), centre


def census_of(V, F, seed_polyline, s_lo, s_hi, step=3.0, tube_r=120.0):
    total = float(np.linalg.norm(np.diff(seed_polyline, axis=0), axis=1).sum())
    iso = lm.isolate_arm(V, F, seed_polyline, tube_r, 0.5)
    return lm.census_along_arm(V, F, iso.mask, seed_polyline, s_lo, s_hi, step=step, hint=(1.0, 0.0, 0.0))


# --------------------------------------------------------------------------
# elbow corner: known break, and the refusals
# --------------------------------------------------------------------------

def test_bent_tube_corner_at_the_known_break_and_plane_normal():
    V, F, centre = bent_tube(30.0, 150.0, 25.0, 300.0)
    # a WRONG seed (a straight chord) on purpose: the bones are only a search region
    seed = np.array([[0.0, 0.0, 0.0], [0.0, 25.0, 300.0]])
    st = census_of(V, F, seed, 12.0, 250.0)
    good = [s for s in st if s.valid]
    assert len(good) > 60
    C = np.array([s.centre for s in good])
    plane = lm.bend_plane(C)
    assert plane.status == "MEASURED"
    # the hinge of a bend in the y-z plane is the X axis
    assert abs(plane.normal @ np.array([1.0, 0.0, 0.0])) > math.cos(math.radians(5))
    assert plane.bend_deg == pytest.approx(25.0 * (1 - 0.35), abs=15.0) or plane.bend_deg > 10.0
    # centreline corner, in the fitted plane, s = station arc
    sc = np.array([s.arc for s in good])
    v = (C - plane.origin) @ plane.in_plane
    cue = cues.corner_two_line(sc, v, name="centreline", guard=8.0, min_side=30.0)
    assert cue.status == cues.MEASURED, cue.reason
    # stated tolerance: 8 mm on a 25 deg mitre, ring spacing 3 mm, guard 8 mm
    true_s = 150.0 - 12.0        # arcs start at s_lo = 12 on the axis
    assert abs(cue.value - true_s) <= 8.0
    assert cue.spread[0] <= cue.value <= cue.spread[1]


def test_bent_tube_silhouette_corner_within_tolerance():
    V, F, _c = bent_tube(30.0, 150.0, 25.0, 300.0)
    seed = np.array([[0.0, 0.0, 0.0], [0.0, 25.0, 300.0]])
    st = census_of(V, F, seed, 12.0, 250.0)
    good = [s for s in st if s.valid]
    plane = lm.bend_plane(np.array([s.centre for s in good]))
    u, vmax, vmin = lm.silhouette_curves([s.ring for s in good], plane, bin_mm=3.0)
    out = [cues.corner_two_line(u, vv, name=n, guard=10.0, min_side=30.0)
           for n, vv in (("outer", vmax), ("inner", vmin))]
    hits = [c for c in out if c.status == cues.MEASURED]
    assert hits, [c.reason for c in out]
    # u is along the fitted chord from its origin; the joint's chord coordinate
    joint_u = (np.array([0.0, 0.0, 150.0]) - plane.origin) @ plane.chord
    assert any(abs(c.value - joint_u) <= 10.0 for c in hits)


def test_straight_tube_every_elbow_cue_is_undefined():
    V, F = tube(lambda z: (30.0, 30.0), 300.0, n_around=48, n_along=100)
    seed = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 300.0]])
    st = census_of(V, F, seed, 12.0, 250.0)
    good = [s for s in st if s.valid]
    C = np.array([s.centre for s in good])
    plane = lm.bend_plane(C)
    assert plane.status == "UNDEFINED" and plane.normal is None
    sc = np.array([s.arc for s in good])
    per = np.array([s.perimeter for s in good])
    assert cues.waist_minimum(sc, per, np.ones(len(sc), bool)).status == cues.UNDEFINED
    line = 0.3 * sc + 5.0
    c = cues.corner_two_line(sc, line)
    assert c.status == cues.UNDEFINED and c.value is None
    b = cues.breadth_peak(sc, np.full(len(sc), 60.0), np.ones(len(sc), bool))
    assert b.status == cues.UNDEFINED


def test_a_smooth_arc_is_not_a_corner():
    """Two lines fit any circular arc far better than one line does; the corner cue
    must beat a SMOOTH CURVE too, or it reports a corner at the middle of every arc."""
    R = 600.0
    x = np.linspace(0.0, 300.0, 120)
    y = R - np.sqrt(R * R - x * x)
    c = cues.corner_two_line(x, y, name="arc")
    assert c.status == cues.UNDEFINED
    assert "smooth" in c.reason or "one line" in c.reason or "boundary" in c.reason


def test_a_kinked_line_is_a_corner_and_a_pinned_break_is_not():
    x = np.linspace(0.0, 300.0, 150)
    y = np.where(x < 140.0, 0.0, 0.45 * (x - 140.0))
    c = cues.corner_two_line(x, y, guard=8.0, min_side=30.0)
    assert c.status == cues.MEASURED and abs(c.value - 140.0) <= 4.0
    # a one-sided ramp whose best 'break' would sit on the edge of the search range
    ramp = np.where(x < 45.0, 0.0, 0.5 * (x - 45.0))
    p = cues.corner_two_line(x, ramp, guard=8.0, min_side=30.0)
    assert p.status == cues.UNDEFINED or p.value > 45.0 - 1.0


# --------------------------------------------------------------------------
# girth waist: the minimum itself, never the band middle; garment band excluded
# --------------------------------------------------------------------------

def _profile_tube(fn, length=300.0, n_along=150):
    return tube(lambda z: (fn(z), fn(z)), length, n_around=64, n_along=n_along)


def _waist_of(fn, lo=12.0, hi=288.0, **kw):
    V, F = _profile_tube(fn)
    seed = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 300.0]])
    st = census_of(V, F, seed, lo, hi, step=2.0)
    s = np.array([x.arc + lo for x in st])       # straight tube: arc = z - lo
    per = np.array([x.perimeter for x in st])
    ok = np.array([x.valid for x in st])
    return s, per, ok, cues.waist_minimum(s, per, ok, step=2.0, **kw)


def _gauss(z, c, w, a):
    return a * math.exp(-((z - c) / w) ** 2)


def test_waist_is_at_the_constriction_within_the_stated_tolerance():
    fn = lambda z: 45.0 + _gauss(z, 70, 30, 3) + _gauss(z, 230, 30, 3) - _gauss(z, 150, 25, 10)
    zs = np.linspace(0, 300, 3001)
    true_min = float(zs[int(np.argmin([fn(z) for z in zs]))])
    s, per, ok, cue = _waist_of(fn)
    assert cue.status == cues.MEASURED, cue.reason
    assert abs(cue.value - true_min) <= 4.0            # station step 2 + smoothing 12
    assert cue.detail["proximal_belly_station"] < cue.value < cue.detail["distal_belly_station"]


def test_asymmetric_band_reports_the_minimum_not_the_band_middle():
    def fn(z):
        w = 7.0 if z < 150 else 45.0
        return 45.0 + _gauss(z, 70, 30, 3) + _gauss(z, 240, 30, 3) - 10.0 * math.exp(-((z - 150) / w) ** 2)
    zs = np.linspace(0, 300, 3001)
    true_min = float(zs[int(np.argmin([fn(z) for z in zs]))])
    s, per, ok, cue = _waist_of(fn, min_prominence_rel=0.02)
    assert cue.status == cues.MEASURED, cue.reason
    assert abs(cue.value - true_min) <= 5.0
    mid = 0.5 * (cue.spread[0] + cue.spread[1])
    assert abs(cue.value - mid) > 4.0, "the value must not be the band midpoint"
    assert cue.detail["band_asymmetric"] is True
    assert "ASYMMETRIC" in cue.reason


def test_a_taper_and_a_cylinder_have_no_waist():
    for fn in (lambda z: 45.0 - 0.05 * z, lambda z: 30.0):
        *_x, cue = _waist_of(fn)
        assert cue.status == cues.UNDEFINED and cue.value is None


def test_garment_rim_band_cannot_create_the_waist():
    """A skin taper that meets a raised cuff at s=200 has a girth 'waist' just
    proximal of the rim (the real arm's case). Unrestricted it is found; with the
    rim band excluded there is no waist: the garment made it."""
    def fn(z):
        step = 1.0 / (1.0 + math.exp(-(z - 203.0) / 2.0))          # +8 over ~6 mm at 200
        return (47.0 - 0.06 * z + 8.0 * step - (0.03 * (z - 203.0) if z > 203 else 0.0)
                + _gauss(z, 90.0, 40.0, 6.0))
    s, per, ok, free = _waist_of(fn, min_prominence_rel=0.01)
    assert free.status == cues.MEASURED
    assert 185.0 <= free.value <= 205.0
    excl = s >= 200.0 - 12.0
    *_x, banded = _waist_of(fn, min_prominence_rel=0.01, exclude=excl)
    assert banded.status == cues.UNDEFINED


def test_breadth_peak_needs_both_flanks():
    x = np.arange(0.0, 200.0, 2.0)
    ok = np.ones_like(x, bool)
    bump = (40.0 + 6.0 * np.exp(-((x - 100.0) / 20.0) ** 2) - 3.0 * np.exp(-((x - 45.0) / 12.0) ** 2)
            - 3.0 * np.exp(-((x - 155.0) / 12.0) ** 2))
    c = cues.breadth_peak(x, bump, ok)
    assert c.status == cues.MEASURED and abs(c.value - 100.0) <= 3.0
    assert cues.breadth_peak(x, 40.0 + 0.05 * x, ok).status == cues.UNDEFINED


def test_curvature_extremum_finds_a_crest_and_refuses_a_line():
    u = np.arange(0.0, 300.0, 1.0)
    v = 25.0 * np.exp(-((u - 140.0) / 22.0) ** 2)
    c = cues.curvature_extremum(u, v, sign=+1)
    assert c.status == cues.MEASURED and abs(c.value - 140.0) <= 6.0
    assert cues.curvature_extremum(u, 0.2 * u, sign=+1).status == cues.UNDEFINED


def test_compare_cues_reports_disagreement_and_never_averages():
    a = cues.Cue("a", cues.MEASURED, 100.0)
    b = cues.Cue("b", cues.MEASURED, 104.0)
    c = cues.Cue("c", cues.MEASURED, 190.0)
    d = cues.undefined("d", "no")
    r = cues.compare_cues([a, b, c, d], tolerance=10.0)
    assert r["groups"] == [["a", "b"], ["c"]]
    assert r["agree"] is False
    assert r["undefined"] == ["d"]
    assert set(r["values"]) == {"a", "b", "c"}
    assert "mean" not in r and "value" not in r
    assert cues.compare_cues([a, b], 10.0)["agree"] is True


# --------------------------------------------------------------------------
# isolation, welding, rulers
# --------------------------------------------------------------------------

def test_split_vertices_are_open_shells_until_welded():
    V, F = tube(lambda z: (30.0, 30.0), 100.0, n_around=32, n_along=20)
    # split every vertex: each triangle owns three private copies
    V2 = V[F].reshape(-1, 3)
    F2 = np.arange(len(V2)).reshape(-1, 3)
    from factory.limbs.sections import plane_cut
    _r, opens, _c = plane_cut(V2, F2, np.array([0.0, 0.0, 51.3]), np.array([0.0, 0.0, 1.0]))
    assert len(opens) > 0                                  # a cut that cannot chain
    Vw, Fw, inv = lm.weld_by_position(V2, F2, tol=1e-6)
    assert len(Vw) == len(V)
    rings, opens, _c = plane_cut(Vw, Fw, np.array([0.0, 0.0, 51.3]), np.array([0.0, 0.0, 1.0]))
    assert len(rings) == 1 and not opens


def test_grown_arm_excludes_a_disconnected_component_inside_the_tube():
    V, F = tube(lambda z: (30.0, 30.0), 200.0, n_around=32, n_along=40)
    V2, F2 = tube(lambda z: (10.0, 10.0), 100.0, n_around=16, n_along=10)
    V2 = V2 + np.array([45.0, 0.0, 50.0])                 # inside the tube of the first, unconnected
    Vj = np.vstack([V, V2])
    Fj = np.vstack([F, F2 + len(V)])
    pl = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 200.0]])
    iso = lm.isolate_arm(Vj, Fj, pl, 60.0, 0.5)
    assert iso.mask[: len(V)].all()
    assert not iso.mask[len(V):].any()
    with pytest.raises(lm.LandmarkError):
        lm.grow_region(Fj, len(Vj), [len(V) + 3], np.zeros(len(Vj), bool))


def test_polyline_coordinate_is_arc_length_and_overshoot_is_signed():
    pl = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0], [0.0, 50.0, 100.0]])
    s, d = lm.polyline_coordinate(np.array([[3.0, 0.0, 40.0], [0.0, 30.0, 104.0]]), pl)
    assert s[0] == pytest.approx(40.0) and d[0] == pytest.approx(3.0)
    assert s[1] == pytest.approx(130.0) and d[1] == pytest.approx(4.0)
    o = lm.polyline_overshoot(np.array([[0.0, 0.0, -20.0], [0.0, 80.0, 100.0]]), pl)
    assert o[0] == pytest.approx(-20.0) and o[1] == pytest.approx(180.0)


def test_ring_concavity_flags_a_crotch():
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    circle = np.stack([50 * np.cos(th), 50 * np.sin(th)], axis=1)
    ratio, _i, depth, _d = lm.ring_concavity(circle)
    assert ratio == pytest.approx(1.0, abs=0.01) and depth < 1.0
    notched = circle.copy()
    near = np.abs(th - 0.0) < 0.35                        # push a patch inward: a crotch
    notched[near] *= 0.6
    ratio, i, depth, _d = lm.ring_concavity(notched)
    assert ratio > 1.03 and depth > 10.0 and near[i]


def test_silhouette_gap_apex_finds_the_top_of_the_notch():
    pts = []
    for z in np.arange(-30.0, 200.0, 1.0):                # a wall at x=0 (the torso)
        pts.append((0.0, 0.0, z))
    for x in np.arange(0.0, 300.0, 1.0):                  # the arm's underside, sloping down and out
        pts.append((x, 0.0, 120.0 - 0.5 * x))
    V = np.array(pts, float)
    apex, cells, ok, why = lm.silhouette_gap_apex(V, (100.0, 20.0), slab_centre=0.0, slab_half=10.0,
                                                  cell=3.0, dilate=1, x_range=(-20.0, 240.0),
                                                  z_range=(-20.0, 220.0))
    assert ok, why
    # stated tolerance: the wedge narrows to nothing, so the highest EMPTY cell sits below the
    # true corner (0, 120) by up to ~ (dilate + 1) cells x slope: within 12 mm, never above it
    assert abs(apex[0] - 0.0) <= 12.0 and 108.0 <= apex[1] <= 121.0


# --------------------------------------------------------------------------
# registration: source frame -> candidate frame, and a negative control
# --------------------------------------------------------------------------

def test_registration_residual_recovers_the_translation_and_flags_a_wrong_one():
    scipy = pytest.importorskip("scipy")
    from tools.af.arm_landmarks import registration_residual
    rng = np.random.default_rng(3)
    th = rng.uniform(0, 2 * np.pi, 60000)
    z = rng.uniform(1000.0, 1200.0, 60000)
    dense = np.stack([320.0 + 40 * np.cos(th), 50.0 + 40 * np.sin(th), z], axis=1)    # candidate frame
    t = np.array([0.0, 124.3, 950.9])
    source_native = dense - t                                    # the source's own frame: source + t = candidate
    cand = dense[:4000] + rng.normal(0.0, 0.05, (4000, 3))       # a sparser mesh of the same surface
    good = registration_residual(cand, source_native + t, 1.0)["arm"]
    assert good["median_mm"] < 1.0
    assert np.abs(good["mean_vector_mm"]).max() < 0.3
    bad = registration_residual(cand, source_native + t + np.array([4.0, 0.0, 0.0]), 1.0)["arm"]
    # nearest-surface residuals see the NORMAL component of a wrong offset (a tube hides a slide
    # along its axis: the cuff rim check in the report covers that direction)
    assert bad["mean_vector_mm"][0] > 1.0
    assert bad["median_mm"] > 3.0 * good["median_mm"] and bad["median_mm"] > 1.5


# --------------------------------------------------------------------------
# the REAL arm, from the committed excerpt (provenance: provenance.json)
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def excerpt():
    return json.loads((FIX / "arm-profiles-excerpt.json").read_text())


def test_excerpt_provenance_hash_matches():
    import hashlib
    prov = json.loads((FIX / "provenance.json").read_text())
    entry = prov["files"]["arm-profiles-excerpt.json"]
    body = (FIX / "arm-profiles-excerpt.json").read_text()
    assert hashlib.sha256(body.encode()).hexdigest() == entry["excerpt_sha256"]
    assert len(entry["source"]) == len(entry["source_sha256"]) == 2


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_real_arm_waist_is_the_cuff_rim_and_disappears_when_the_band_is_excluded(excerpt, side):
    d = excerpt["sides"][side]
    e = d["surfaces"]["source"]
    s = np.array(e["s"])
    per = np.array([np.nan if p is None else p for p in e["perimeter"]])
    ok = np.array(e["valid"]) & (s >= 70.0)
    rim = d["cuff"]["proximal_rim_s"]
    free = cues.waist_minimum(s, per, ok, name="a", step=3.0)
    assert free.status == cues.MEASURED
    # the earlier campaign's 'elbow waist' sits within 10 mm PROXIMAL of the cuff rim ...
    assert 0.0 < rim - free.value < 10.0
    # ... and is not a bare-arm feature: with the rim band excluded there is none
    banded = cues.waist_minimum(s, per, ok, name="a", step=3.0, exclude=s >= rim - 12.0)
    assert banded.status == cues.UNDEFINED
    # the bone elbow lies at the rim, not at a surface feature of the bare arm
    assert abs(d["rig"]["elbow_s"] - rim) < 10.0


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_real_arm_weak_centreline_corner_is_a_stated_band_not_a_point(excerpt, side):
    d = excerpt["sides"][side]
    e = d["surfaces"]["source"]
    s = np.array(e["s"])
    ok = np.array(e["valid"])
    C = np.array(e["centre"])
    rim = d["cuff"]["proximal_rim_s"]
    per = np.array([np.nan if p is None else p for p in e["perimeter"]])
    bare = ok & (s >= 70.0) & (s <= rim - 12.0)
    plane = lm.bend_plane(C[bare])
    assert plane.status == "MEASURED"
    belly = float(s[bare][int(np.argmax(per[bare]))])
    m = bare & (s >= belly + 10.0)
    vc = (C[m] - plane.origin) @ plane.in_plane
    c = cues.corner_two_line(s[m], vc, name="e", guard=8.0, min_side=20.0)
    # the excerpt keeps every 2nd station, so this need not equal the full-resolution result;
    # what is asserted is the honest band: a corner (when admitted) lies in 150-175 and is
    # never the upper-arm belly (~115-125) or the cuff rim (~231+)
    if c.status == cues.MEASURED:
        assert 150.0 <= c.value <= 175.0
    else:
        assert c.value is None


def test_cue_json_round_trip_has_no_numpy_types():
    c = cues.Cue("x", cues.MEASURED, np.float64(3.5), (np.float64(1.0), np.float64(2.0)), "",
                 {"a": np.array([1.0, 2.0]), "b": np.int64(3)})
    json.dumps(c.to_json())
