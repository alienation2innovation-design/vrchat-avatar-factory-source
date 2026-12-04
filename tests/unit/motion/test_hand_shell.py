"""The hand author's arithmetic, tested where it can be tested.

`handgeom` and the pure half of `handshell` import no `bpy`, which is
the whole reason they are separate from the driver: every number in
`docs/r14/ZYVRAX-HAND-SHELL.md` is produced by a function this file
exercises against a shape whose right answer is known by construction.

EVERY GATE-SHAPED TEST CARRIES A KNOWN-BAD, following
`test_limb_instruments.py`. A test that cannot fail proves nothing, and
this lane's central claim -- "the fingertip is measurable now" -- is
exactly the kind of claim that a one-sided test would wave through. So
the tip-window tests assert both that the authored schedule passes and
that the schedule the mesh HAD fails, on the same code path.

WHAT IS DELIBERATELY NOT TESTED HERE. Nothing in this file opens
Blender, so it does not prove that the authored candidate carries the
vertices these functions predict. That is `handverify`'s job and its
measured output is quoted in the report; a unit test that asserted it
would be asserting a number it had not measured.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from blender_scripts.authoring.hand import handgeom as hg
from blender_scripts.authoring.hand import handshell as hsh

REPO_ROOT = Path(__file__).resolve().parents[3]

#: The measured tip radii the driver solved on the six fingers of
#: `8.0.0-pc-limb-candidate/c2-balanced.blend`. Quoted so the ring
#: schedule is proved over the range this character actually has,
#: rather than over a range chosen to make it pass.
MEASURED_TIP_RADII_MM = (5.855, 6.983, 7.184, 7.488, 7.889, 8.021)

#: What `handtipprobe` measured in the terminal window BEFORE this
#: lane, per the contract's own selector: dominant weight on one of the
#: digit's three bones, within +/-3.5 mm of `s = 1.00`.
TIP_WINDOW_BEFORE = {
    ("Left", "Index"): 6, ("Left", "Middle"): 2, ("Left", "Little"): 3,
    ("Right", "Index"): 2, ("Right", "Middle"): 1, ("Right", "Little"): 4,
}


# ---------------------------------------------------------------------
# vectors and stations
# ---------------------------------------------------------------------

def test_axial_and_radial_split_a_point_exactly():
    root, tip = (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)
    p = (0.03, 0.004, 0.003)
    assert hg.axial_t(p, root, tip) == pytest.approx(0.03)
    assert hg.radial_r(p, root, tip) == pytest.approx(0.005)


def test_axial_t_is_unclamped_past_the_tail():
    """Half the tip window lies PAST `s = 1.00`, and the plan records
    that nothing had ever reported whether mesh is there. A clamped
    projection could not answer that question at all."""
    root, tip = (0.0, 0.0, 0.0), (0.05, 0.0, 0.0)
    assert hg.axial_t((0.06, 0.0, 0.0), root, tip) == pytest.approx(0.06)
    assert hg.axial_t((-0.01, 0.0, 0.0), root, tip) == pytest.approx(-0.01)


def test_frame_is_orthonormal_even_along_the_up_hint():
    for tip in ((0.0, 0.0, 0.1), (0.1, 0.0, 0.0), (0.03, 0.04, 0.05)):
        u, v, w = hg.frame((0.0, 0.0, 0.0), tip)
        for a in (u, v, w):
            assert hg.length(a) == pytest.approx(1.0)
        assert hg.dot(u, v) == pytest.approx(0.0, abs=1e-12)
        assert hg.dot(u, w) == pytest.approx(0.0, abs=1e-12)
        assert hg.dot(v, w) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------
# the ring census
# ---------------------------------------------------------------------

def _tube(rings, per_ring, pitch, radius):
    """A closed quad tube: `rings` rings of `per_ring` vertices."""
    coords, edges, idx = [], [], {}
    for k in range(rings):
        for j in range(per_ring):
            a = 2.0 * math.pi * j / per_ring
            idx[(k, j)] = len(coords)
            coords.append((k * pitch, radius * math.cos(a),
                           radius * math.sin(a)))
    for k in range(rings):
        for j in range(per_ring):
            edges.append((idx[(k, j)], idx[(k, (j + 1) % per_ring)]))
            if k + 1 < rings:
                edges.append((idx[(k, j)], idx[(k + 1, j)]))
    return coords, edges, list(range(len(coords)))


def test_ring_census_counts_the_rings_a_tube_was_built_with():
    coords, edges, indices = _tube(7, 12, 0.006, 0.004)
    adj = hg.adjacency(len(coords), edges)
    census = hg.ring_census(indices, coords, adj,
                            (0.0, 0.0, 0.0), (0.042, 0.0, 0.0))
    assert census["ring_count"] == 7
    assert {r["n"] for r in census["rings"]} == {12}
    assert census["median_pitch_mm"] == pytest.approx(6.0, abs=1e-6)
    assert census["rings_at_or_above_min_resolution"] == 7
    assert census["max_valence"] == 4


def test_ring_census_refuses_to_call_a_coarse_tube_resolved():
    """The known-bad. A ring of 6 is below `MIN_RING_RESOLUTION = 8`,
    and the census must say so rather than reporting seven happy rings.
    This is the case the right Middle's distal segment is in."""
    coords, edges, indices = _tube(7, 6, 0.006, 0.004)
    adj = hg.adjacency(len(coords), edges)
    census = hg.ring_census(indices, coords, adj,
                            (0.0, 0.0, 0.0), (0.042, 0.0, 0.0))
    assert census["ring_count"] == 7
    assert census["rings_at_or_above_min_resolution"] == 0


def test_circumferential_test_uses_no_millimetre():
    """A direction test, so it transfers unchanged from a 49 mm Index
    to a 104 mm redesigned Middle. Scaling every coordinate must not
    change a single classification."""
    axis = (1.0, 0.0, 0.0)
    around = ((0.0, 0.004, 0.0), (0.0, 0.0, 0.004))
    along = ((0.0, 0.0, 0.0), (0.006, 0.0, 0.0))
    for k in (0.5, 1.0, 10.0, 1000.0):
        a = tuple(hg.scale(p, k) for p in around)
        b = tuple(hg.scale(p, k) for p in along)
        assert hg.is_circumferential(a[0], a[1], axis)
        assert not hg.is_circumferential(b[0], b[1], axis)


# ---------------------------------------------------------------------
# the tip criterion, as the window it is
# ---------------------------------------------------------------------

def test_the_tip_window_is_absolute_so_a_longer_digit_is_harder():
    """Plan §2b, reproduced. The window is +/-3.5 mm whatever the digit
    is, so the redesign's 1.5577x length change SHRINKS it as a
    fraction, identically on every finger."""
    now = {"Index": 49.5331, "Middle": 67.1665, "Little": 57.2321}
    target = {"Index": 77.2, "Middle": 104.6, "Little": 89.2}
    factors = []
    for d in now:
        f = hg.window_fraction(target[d]) / hg.window_fraction(now[d])
        factors.append(f)
        assert f < 1.0
    assert max(factors) - min(factors) < 0.001
    assert factors[0] == pytest.approx(0.6416, abs=0.0006)


def test_a_seven_millimetre_pitch_misses_the_window_by_a_factor_of_two():
    """The known-bad, and it is the mesh's own state. One ring 7 mm
    proximal of the tail plus a one-vertex cap is 1 vertex in the
    window against a floor of 8."""
    schedule = [(21.0, 12), (14.0, 12), (7.0, 12)]
    out = hg.schedule_window_count(schedule, 12, cap_interior=0)
    assert out["rings_inside"] == 0
    assert out["count"] == 0
    assert out["meets_floor"] is False


def test_the_authored_dome_meets_the_floor_at_every_measured_radius():
    """The positive, over the radii the driver actually solved on this
    character rather than over a convenient one."""
    for R in MEASURED_TIP_RADII_MM:
        schedule = hg.tip_schedule(11.0, 7.0, R)
        out = hg.schedule_window_count(schedule, 6, cap_interior=0)
        assert out["rings_inside"] >= 3, R
        assert out["count"] >= hg.MIN_TIP_VERTS, R
        assert out["count"] >= 2 * hg.MIN_TIP_VERTS, R


def test_four_dome_rings_would_not_have_been_enough():
    """Why `DOME_ANGLES_DEG` has five entries. At the smallest measured
    tip radius, dropping to four equal-angle rings puts only two inside
    the window -- 12 vertices at a rim of 6, which clears the floor of
    8 but not the 2x margin the dominance caveat needs."""
    four = (90.0, 67.5, 45.0, 22.5)
    small = min(MEASURED_TIP_RADII_MM)
    got = hg.schedule_window_count(
        hg.tip_schedule(11.0, 7.0, small, angles_deg=four), 6)
    want = hg.schedule_window_count(
        hg.tip_schedule(11.0, 7.0, small), 6)
    assert got["rings_inside"] == 2
    assert want["rings_inside"] == 3


def test_every_before_measurement_fails_the_floor_it_is_measured_against():
    for key, n in TIP_WINDOW_BEFORE.items():
        assert n < hg.MIN_TIP_VERTS, key


# ---------------------------------------------------------------------
# the tip sphere
# ---------------------------------------------------------------------

def test_the_tip_sphere_is_the_OUTER_crossing_not_the_apex():
    """The defect this function was rewritten to avoid. The right
    Middle's raw profile crosses `r = x` twice: once at its own 1.4 mm
    apex and once out on the shaft. Taking the first crossing authors a
    fingertip sphere smaller than the mesh's 4.93 mm median vertex
    spacing."""
    profile = [(1.82, 1.50), (5.77, 5.95), (6.67, 4.94), (10.51, 6.74),
               (12.99, 8.46), (14.27, 9.12)]
    R = hg.solve_tip_radius(profile)
    assert R is not None
    assert R > 5.0
    assert hg.interp_profile(profile, R) == pytest.approx(R, abs=0.02)
    # and the apex crossing really is there, so this is not a trivial pass
    assert hg.interp_profile(profile, 1.2) - 1.2 > 0.0
    assert hg.interp_profile(profile, 1.82) - 1.82 < 0.0


def test_bin_profile_turns_an_oval_scatter_into_a_profile():
    """A cross-section is an oval, so a raw scatter has several radii
    at one station and is not a profile at all."""
    scatter = [(3.0, 2.0), (3.1, 6.0), (3.2, 5.0), (9.0, 7.0), (9.1, 3.0)]
    prof = hg.bin_profile(scatter, bin_mm=1.5)
    assert len(prof) == 2
    assert prof[0][1] == pytest.approx(6.0)
    assert prof[1][1] == pytest.approx(7.0)


def test_sphere_radius_matches_its_own_definition_at_the_equator():
    for R in MEASURED_TIP_RADII_MM:
        assert hg.sphere_radius_at(R, R) == pytest.approx(R)
        assert hg.sphere_radius_at(0.0, R) == pytest.approx(0.0)
        half = hg.sphere_radius_at(R / 2.0, R)
        assert half == pytest.approx(math.sqrt(0.75) * R)


def test_tip_schedule_refuses_a_sphere_that_reaches_past_its_own_cut():
    with pytest.raises(ValueError):
        hg.tip_schedule(6.0, 7.0, 8.0)


def test_tip_schedule_is_continuous_at_the_rim():
    schedule = hg.tip_schedule(12.0, 7.0, 6.0, target_pitch_mm=3.0)
    xs = [x for x, _ in schedule]
    assert xs == sorted(xs, reverse=True)
    assert max(xs) < 12.0
    assert min(xs) > 0.0
    assert schedule[-1][1] < schedule[0][1]


# ---------------------------------------------------------------------
# the cap, and the pole it must not be
# ---------------------------------------------------------------------

def test_a_grid_cap_has_no_pole():
    for n in (8, 12, 16, 20):
        assert hg.cap_valences(n) == 4


def test_grid_cap_is_all_quads_and_closes_the_ring_it_is_given():
    for n in (8, 12, 16):
        boundary, interior, quads = hg.grid_cap(n)
        assert len(boundary) == n
        assert len({b for b in boundary}) == n
        assert all(len(q) == 4 for q in quads)
        assert len(quads) == (n // 4) ** 2
        used = {v for q in quads for v in q}
        assert used == set(range(n + interior))


def test_grid_cap_refuses_a_ring_it_cannot_close():
    with pytest.raises(ValueError):
        hg.grid_cap(14)


def test_even_grid_dims_exist_for_every_even_rim_and_never_for_an_odd_one():
    for n in range(4, 40, 2):
        dims = hg.even_grid_dims(n)
        assert dims is not None, n
        a, b = dims
        assert 2 * (a + b) == n
        assert (a - 1) * (b - 1) == hg.grid_interior_count(n)
    for n in (5, 7, 9, 11):
        assert hg.even_grid_dims(n) is None


def test_the_named_negative_control_is_still_named():
    """`faceparts.cap_ring` is a triangle fan to one apex.
    `ZYVRAX-HAND-PIPELINE.md` H9 names it as the port for the fingertip
    and forbids a pole four lines later. It is kept as the negative
    control and this asserts the file it points at still says so."""
    path, line = hg.POLE_CAP_IS_THE_NEGATIVE_CONTROL.rsplit(":", 1)
    src = (REPO_ROOT / path).read_text(encoding="utf-8").split("\n")
    window = "\n".join(src[int(line) - 2:int(line) + 8])
    assert "def cap_ring" in window
    assert "apex" in window


# ---------------------------------------------------------------------
# girth and the palm -- the parts topology cannot buy
# ---------------------------------------------------------------------

def test_isometric_girth_is_outside_the_feasible_set_at_every_spread():
    """Plan §5(a), recomputed rather than quoted. The binding pair is
    Index-Middle at the measured `p90` MCP radii, and the clearance is
    the measured `rest_web_clearance_sufficiency_mm.uncut_min`."""
    r_index, r_middle = 14.5022, 16.7288
    isometric = 1.5577
    for spread in (66.0, 70.0, 74.9426):
        k = hg.girth_ceiling(spread, r_index, r_middle, 2.3502)
        assert k < isometric
    assert hg.girth_ceiling(74.9426, r_index, r_middle, 2.3502) == \
        pytest.approx(1.1246, abs=0.0001)
    assert hg.girth_ceiling(66.0, r_index, r_middle, 2.3502) == \
        pytest.approx(0.9814, abs=0.0001)


def test_electing_the_band_floor_costs_present_girth():
    """The ceiling at 66.0 mm is BELOW 1.0, so at the band floor the
    fingers cannot keep the girth they already have."""
    assert hg.girth_ceiling(66.0, 14.5022, 16.7288, 2.3502) < 1.0
    assert hg.girth_ceiling(74.9426, 14.5022, 16.7288, 2.3502) > 1.0


def test_the_mcp_joint_audit_window_closes_at_the_band_floor():
    """Plan §6.4. A spherical filter cannot both contain a 16.8 mm
    digit ring and exclude a neighbour 16.5 mm away."""
    assert hg.mcp_audit_window(74.9426, 16.8150) == pytest.approx(1.9206,
                                                                  abs=1e-4)
    assert hg.mcp_audit_window(66.0, 16.8150) < 0.0
    assert hg.mcp_audit_window(66.0, 17.0812) < 0.0


def test_nine_palmar_samples_carry_either_candidate_arch():
    """`transverse_arch_mm` is CONFLICTED at 8.29 measured against 15.0
    authored. Nine samples face both under a quarter of a millimetre,
    so the loop count is not blocked on that ruling."""
    for arch in (8.29, 15.0):
        assert hg.chord_error_mm(arch, 103.39, 9) < 0.25
    assert hg.chord_error_mm(15.0, 103.39, 5) > 0.9


def test_the_palm_width_lower_bound_refutes_the_full_width_reading():
    bound = hg.palm_width_lower_bound_mm(74.9426, 14.5022, 13.9483)
    assert bound == pytest.approx(103.3931, abs=1e-4)
    assert abs(bound - 100.0) / bound < 0.04     # half-extent reading
    assert bound - 50.0 > 25.0                   # full-width reading


def test_split_ring_resolution_is_set_by_the_digits_not_the_palm():
    assert hg.split_ring_resolution(4, 16) == 58
    assert hg.split_ring_resolution(4, 12) == 42


# ---------------------------------------------------------------------
# the driver's pure helpers
# ---------------------------------------------------------------------

def test_affine_uv_fit_reproduces_an_affine_map_exactly():
    def truth(p):
        return (0.3 * p[0] - 0.1 * p[1] + 0.02,
                0.05 * p[1] + 0.4 * p[2] - 0.11)
    pts = [(0.0, 0.0, 0.0), (0.01, 0.0, 0.0), (0.0, 0.01, 0.0),
           (0.0, 0.0, 0.01), (0.007, 0.003, 0.002)]
    fit = hsh.affine_uv_fit([(p, truth(p)) for p in pts])
    assert fit is not None
    got = fit((0.004, 0.006, 0.001))
    want = truth((0.004, 0.006, 0.001))
    assert got[0] == pytest.approx(want[0], abs=1e-9)
    assert got[1] == pytest.approx(want[1], abs=1e-9)


def test_affine_uv_fit_returns_none_rather_than_zeros_when_degenerate():
    """A UV fit that silently returned (0, 0) would put every new
    fingertip loop on one texel and nothing would refuse it."""
    assert hsh.affine_uv_fit([]) is None
    assert hsh.affine_uv_fit([((0.0, 0.0, 0.0), (0.0, 0.0))]) is None
    collinear = [((t, 0.0, 0.0), (t, 0.0)) for t in (0.0, 1.0, 2.0, 3.0)]
    assert hsh.affine_uv_fit(collinear) is None


def test_blended_weights_sum_to_one_and_keep_the_nearest_dominant():
    rim = [((0.0, 0.0, 0.0), {"LeftMiddleDistal": 0.9, "LeftHand": 0.1}),
           ((0.02, 0.0, 0.0), {"LeftMiddleIntermediate": 1.0})]
    w = hsh.blend_weights(rim, (0.001, 0.0, 0.0))
    assert sum(w.values()) == pytest.approx(1.0)
    assert hsh.dominant(w) == "LeftMiddleDistal"


def test_a_blend_of_a_distal_rim_is_distal_dominant():
    """The criterion counts DOMINANT weight (plan §2a), so a dome
    blended off a Distal-dominant rim has to stay Distal-dominant or
    the vertices exist and do not count."""
    rim = [((0.0, float(i), 0.0), {"RightIndexDistal": 0.8,
                                   "RightHand": 0.2}) for i in range(6)]
    for p in ((0.0, 2.5, 0.0), (0.005, 0.0, 0.0), (0.01, 5.0, 0.01)):
        assert hsh.dominant(hsh.blend_weights(rim, p)) == "RightIndexDistal"


def test_dominant_of_nothing_is_not_a_group():
    assert hsh.dominant({}) == ""


# ---------------------------------------------------------------------
# the authored candidate's own record, when it exists
# ---------------------------------------------------------------------

#: `builds/` is gitignored and a worktree does not have one, so this
#: record is present for the lane that produced it and absent
#: everywhere else. It is looked for in the worktree and in the main
#: repository beside it, and the test SKIPS rather than inventing a
#: number -- creating a `builds/` here would also un-skip two unrelated
#: `needs_builds` tests, which is a trap this repository has paid for.
def _author_record():
    for root in (REPO_ROOT, REPO_ROOT.parent.parent):
        p = root / "builds" / "_agents" / "z11-hand-shell" / "author-h1.json"
        if p.is_file():
            return p
    return None


@pytest.mark.skipif(_author_record() is None,
                    reason="the authoring record lives under gitignored "
                           "builds/ and is absent in a fresh checkout")
def test_the_authored_record_moved_nothing_it_did_not_own():
    rec = json.loads(_author_record().read_text(encoding="utf-8"))
    assert rec["untouched_vertices_that_moved"] == 0
    assert rec["candidate_vertices"] > rec["base_vertices"]
    assert rec["shape_key_blocks_after"] == rec["shape_key_blocks"] == 62
    for name, d in rec["digits"].items():
        assert d["predicted_window"]["meets_floor"] is True, name
        assert d["cap"] != "fan", name


# ---------------------------------------------------------------------
# the claw taper -- the candidate this lane actually shipped
# ---------------------------------------------------------------------

#: What `handshell` fitted on the six fingers of the adopted arm
#: candidate. Four of six are BELOW 0.5, the hemisphere, which is why
#: the clamp exists and why the report says the contract's "claw-like,
#: not a rounded pad" is not met by the base mesh either.
FITTED_EXPONENTS = {
    ("Left", "Index"): 0.1992, ("Left", "Middle"): 0.3222,
    ("Left", "Little"): 0.7764, ("Right", "Index"): 0.3936,
    ("Right", "Middle"): 0.8689, ("Right", "Little"): 0.3087,
}


def test_fit_taper_exponent_recovers_an_exponent_it_was_given():
    for p in (0.35, 0.5, 0.75, 1.0, 1.2):
        samples = [(x, 6.0 * (x / 10.0) ** p)
                   for x in (0.5, 1.0, 2.0, 4.0, 7.0, 10.0)]
        assert hg.fit_taper_exponent(samples) == pytest.approx(p, abs=1e-9)


def test_fit_taper_exponent_refuses_rather_than_guessing():
    assert hg.fit_taper_exponent([]) is None
    assert hg.fit_taper_exponent([(1.0, 1.0), (2.0, 2.0)]) is None
    # everything at or below the floor is discarded, so this is 2 usable
    assert hg.fit_taper_exponent([(0.1, 1.0), (0.2, 1.0),
                                  (1.0, 1.0), (2.0, 2.0)]) is None


def test_four_of_the_six_fingers_are_blunter_than_a_hemisphere():
    """p = 0.5 IS the sphere. A finger fitting below it tapers more
    bluntly than a rounded pad, which is the shape the fingertips
    feature refuses -- so the clamp makes those four SHARPER, toward
    the requirement, never blunter."""
    below = [k for k, v in FITTED_EXPONENTS.items() if v < 0.5]
    assert len(below) == 4
    for k, v in FITTED_EXPONENTS.items():
        used = max(hg.CLAW_EXPONENT_MIN, min(hg.CLAW_EXPONENT_MAX, v))
        assert used >= v, k


def test_the_claw_schedule_meets_the_floor_at_every_fitted_exponent():
    for key, fitted in FITTED_EXPONENTS.items():
        p = max(hg.CLAW_EXPONENT_MIN, min(hg.CLAW_EXPONENT_MAX, fitted))
        for rim_x in (9.88, 11.0, 13.20):        # the measured range
            sched = hg.claw_schedule(rim_x, 7.0, p)
            got = hg.schedule_window_count(sched, 10, cap_interior=2)
            assert got["rings_inside"] >= 3, (key, rim_x)
            assert got["count"] >= hg.MIN_TIP_VERTS, (key, rim_x)


def test_the_claw_schedule_is_monotone_and_ends_short_of_the_rim():
    sched = hg.claw_schedule(11.0, 7.0, 0.6)
    xs = [x for x, _ in sched]
    rs = [r for _, r in sched]
    assert xs == sorted(xs, reverse=True)
    assert rs == sorted(rs, reverse=True)
    assert max(xs) < 11.0
    assert min(rs) > 0.0


def test_the_claw_schedule_refuses_a_rim_at_the_tip_plane():
    with pytest.raises(ValueError):
        hg.claw_schedule(0.0, 7.0, 0.6)


def test_power_axial_at_inverts_the_taper_it_is_paired_with():
    for p in (0.5, 0.7, 1.0):
        for x, r in hg.claw_schedule(11.0, 7.0, p):
            assert hg.power_axial_at(r, 11.0, 7.0, p) == pytest.approx(
                x, abs=1e-9)
    assert hg.power_axial_at(0.0, 11.0, 7.0, 0.6) == 0.0


def test_a_general_grid_cap_closes_every_even_rim_with_quads_and_no_pole():
    for n in range(6, 40, 2):
        a, b = hg.even_grid_dims(n)
        walk, interior, quads = hg.grid_cap_dims(a, b)
        assert len(walk) == n
        assert len(set(walk)) == n
        assert interior == (a - 1) * (b - 1)
        assert all(len(q) == 4 for q in quads)
        assert len(quads) == a * b
        assert {v for q in quads for v in q} == set(range(n + interior))
        val = {}
        for q in quads:
            for k in range(4):
                val.setdefault(q[k], set()).add(q[(k + 1) % 4])
                val.setdefault(q[(k + 1) % 4], set()).add(q[k])
        for idx in range(n, n + interior):
            assert len(val[idx]) == 4, (n, idx)


def test_the_grid_cap_walk_starts_the_way_its_quads_wind():
    """The band below the cap traverses its last ring forwards, so the
    cap must traverse it backwards or the fingertip is inside out. The
    walk and the quads agree by construction, which is why the caller
    hands it the rim REVERSED -- and the driver measured 0 faces
    needing a flip on all six fingers."""
    walk, _, quads = hg.grid_cap_dims(2, 3)
    assert walk[0] == (0, 0) and walk[1] == (0, 1)
    assert quads[0][:2] == (0, 1)


def test_grid_cap_dims_refuses_a_degenerate_patch():
    with pytest.raises(ValueError):
        hg.grid_cap_dims(0, 3)
    with pytest.raises(ValueError):
        hg.grid_cap_dims(2, 0)


def test_coons_reproduces_its_own_boundary():
    def left(v):
        return (0.0, v, 0.0)

    def right(v):
        return (1.0, v, 0.0)

    def bottom(u):
        return (u, 0.0, 0.0)

    def top(u):
        return (u, 1.0, 0.0)
    edges = (left, right, bottom, top)
    for uv, want in (((0.0, 0.0), (0.0, 0.0, 0.0)),
                     ((1.0, 0.0), (1.0, 0.0, 0.0)),
                     ((0.0, 1.0), (0.0, 1.0, 0.0)),
                     ((1.0, 1.0), (1.0, 1.0, 0.0)),
                     ((0.5, 0.5), (0.5, 0.5, 0.0))):
        got = hg.coons(uv, edges)
        for a, b in zip(got, want):
            assert a == pytest.approx(b, abs=1e-12)


# ---------------------------------------------------------------------
# the palm's sampling requirement does not depend on the palm's width
# ---------------------------------------------------------------------

def test_the_arch_chord_error_is_independent_of_the_width():
    """The measured `mcp_outer_width_mm` is 57.85 mm and the plan
    DERIVED a 103.39 mm lower bound. It does not matter: substituting
    `d = w/(n-1)` cancels the width, so nine samples face a 15 mm arch
    to 0.234 mm at either. A table that varies the width and holds the
    sample count reports the same number twice."""
    for arch in (8.29, 15.0):
        for n in (5, 7, 9, 11):
            a = hg.chord_error_mm(arch, 57.8529, n)
            b = hg.chord_error_mm(arch, 103.3931, n)
            assert a == pytest.approx(b, rel=1e-12)
            assert a == pytest.approx(arch / (n - 1) ** 2, rel=1e-12)
    assert hg.chord_error_mm(15.0, 57.8529, 9) == pytest.approx(0.2344,
                                                                abs=1e-4)


def test_the_measured_palm_width_cannot_contain_its_own_knuckles():
    """The finding this lane could not have had before running the
    fixed probe: a palm 57.85 mm wide does not enclose knuckle centres
    74.94 mm apart, so one of the two numbers is wrong."""
    measured_width, spread = 57.8529, 74.9426
    assert measured_width < spread
    assert spread - measured_width == pytest.approx(17.0897, abs=1e-4)
    assert hg.palm_width_lower_bound_mm(spread, 14.5022, 13.9483) > \
        measured_width


# ---------------------------------------------------------------------
# the crest ring the plan wants to name does not exist
# ---------------------------------------------------------------------

def test_components_finds_the_pieces_it_is_given():
    from blender_scripts.authoring.hand import handpalm as hp
    adj = hg.adjacency(6, [(0, 1), (1, 2), (3, 4)])
    comps = hp.components([0, 1, 2, 3, 4, 5], adj)
    assert [len(c) for c in comps] == [3, 2, 1]


def test_a_slab_of_a_ring_tube_is_one_component_when_the_loop_is_aligned():
    """The positive control for the crest scan. If the mesh HAD an
    axis-aligned loop, a slab through it would be one component -- which
    is what makes "every one of 29 stations fragments" a finding about
    this mesh rather than about the method."""
    from blender_scripts.authoring.hand import handpalm as hp
    coords, edges, _ = _tube(5, 12, 0.006, 0.004)
    adj = hg.adjacency(len(coords), edges)
    ring0 = list(range(12))
    assert len(hp.components(ring0, adj)) == 1
    # the known-bad: two disjoint arcs of the same ring are two pieces
    assert len(hp.components(ring0[1:5] + ring0[7:11], adj)) == 2
