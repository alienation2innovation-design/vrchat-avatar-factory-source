"""The palm author's arithmetic, tested where it can be tested.

`palmgeom` imports no `bpy`, which is the whole reason it is separate
from the drivers: every number in `docs/r14/ZYVRAX-PALM-SHELL.md` that is
arithmetic rather than measurement is produced by a function this file
exercises against a shape whose right answer is known by construction.

EVERY GATE-SHAPED TEST CARRIES A KNOWN-BAD, following
`test_hand_shell.py` and `test_limb_instruments.py`. A test that cannot
fail proves nothing, and this lane's central claims -- "the arch cups
volar", "the field reaches exactly zero outside its ROI", "the width
cancels out of the sampling requirement" -- are exactly the kind that a
one-sided test waves through.

WHAT IS DELIBERATELY NOT TESTED HERE. Nothing in this file opens
Blender, so it does not prove that the authored candidate carries the
displacements these functions predict. That is `palmverify`'s job, and
its measured output is quoted in the report and committed as
`freeze.json`. A unit test that asserted a mesh number would be
asserting a number it had not measured.
"""
from __future__ import annotations

import math

import pytest

from blender_scripts.authoring.hand import handgeom as hg
from blender_scripts.authoring.palm import palmgeom as pg


# ---------------------------------------------------------------------
# The measured row this lane authored against. Quoted from
# `builds/_agents/z11-palm-shell/palm-probe-h2.json`, which is
# gitignored, so the numbers live here as a committed fixture -- the
# same reason the hand lane hash-indexes its frames.
# ---------------------------------------------------------------------

KNUCKLE_S_MM = {"Index": -37.3377, "Middle": 0.4349, "Little": 36.9028}
SURFACE_S_MIN_MM = -48.4721
SURFACE_S_MAX_MM = 48.7075

#: `index_little_mcp_spread_mm` and the two widths it is compared to.
SPREAD_MM = 74.9426
CONTRACT_INSTRUMENT_WIDTH_MM = 57.8529      # `mcp_outer_width_mm`, 8 verts
SURFACE_WIDTH_MM = 97.1796                  # same slab, whole surface


# ---------------------------------------------------------------------
# Falloff: the property the freeze depends on.
# ---------------------------------------------------------------------

def test_band_weight_is_exactly_zero_outside_and_one_inside():
    w = pg.band_weight
    assert w(0.54, 0.55, 1.12, 0.30, 0.10) == 0.0
    assert w(0.55, 0.55, 1.12, 0.30, 0.10) == 0.0
    assert w(1.12, 0.55, 1.12, 0.30, 0.10) == 0.0
    assert w(1.13, 0.55, 1.12, 0.30, 0.10) == 0.0
    assert w(0.95, 0.55, 1.12, 0.30, 0.10) == pytest.approx(1.0)


def test_band_weight_is_asymmetric_when_asked_and_symmetric_when_not():
    # KNOWN-BAD for the symmetric form: with one falloff of 0.30 the band
    # would not reach full strength until 0.82 and would already be
    # falling by 0.82, so the knuckle row at u = 1.00 would be authored
    # at partial weight. That is the defect the second parameter fixes.
    symmetric = pg.band_weight(1.00, 0.55, 1.12, 0.30)
    asymmetric = pg.band_weight(1.00, 0.55, 1.12, 0.30, 0.10)
    assert symmetric < 1.0
    assert asymmetric == pytest.approx(1.0)


def test_band_weight_is_monotone_across_the_rise():
    vals = [pg.band_weight(0.55 + 0.01 * i, 0.55, 1.12, 0.30, 0.10)
            for i in range(31)]
    assert vals == sorted(vals)


def test_bump_is_zero_and_flat_at_both_ends():
    assert pg.bump(-1.0) == 0.0
    assert pg.bump(1.0) == 0.0
    assert pg.bump(-1.5) == 0.0
    assert pg.bump(0.0) == pytest.approx(1.0)
    # flat: the derivative vanishes, so two samples just inside the end
    # differ by far less than two samples at the middle
    edge = abs(pg.bump(0.99) - pg.bump(0.98))
    mid = abs(pg.bump(0.51) - pg.bump(0.50))
    assert edge < mid / 10.0


def test_knuckle_field_is_zero_outside_its_own_half_width():
    assert pg.knuckle_field(18.9, 18.88, 2.5) == 0.0
    assert pg.knuckle_field(-18.9, 18.88, 2.5) == 0.0
    assert pg.knuckle_field(0.0, 18.88, 2.5) == pytest.approx(2.5)


# ---------------------------------------------------------------------
# The arch instrument. Nothing in the repository measured an arch before
# this; `#/features/palm_arch` records that as its own third defect.
# ---------------------------------------------------------------------

def _parabolic_cup(width_mm, depth_mm, samples):
    """A half-period cup, sampled. `depth` positive means it bows +y."""
    out = []
    for i in range(samples):
        t = i / (samples - 1)
        out.append((-width_mm / 2 + t * width_mm, pg.arch_profile(t, depth_mm)))
    return out


def test_arch_depth_recovers_the_depth_of_a_known_cup():
    cup = _parabolic_cup(97.18, 15.0, 21)
    got = pg.arch_depth(cup)
    assert got["depth_mm"] == pytest.approx(15.0, abs=1e-6)
    assert got["cup_sign"] == +1


def test_arch_depth_is_invariant_to_tilting_the_frame():
    # THE REASON THE CHORD IS THE BASELINE. The palm frame's N is derived
    # from bone directions; the shell need not be square to it. A tilt
    # must not change the arch.
    cup = _parabolic_cup(97.18, 15.0, 21)
    tilted = [(x, y + 0.37 * x + 12.0) for x, y in cup]
    assert (pg.arch_depth(tilted)["depth_mm"]
            == pytest.approx(pg.arch_depth(cup)["depth_mm"], abs=1e-6))


def test_arch_depth_reports_the_opposite_sign_for_an_inverted_cup():
    # KNOWN-BAD. `#/features/palm_arch`: "PRESERVE THE SIGN. Do not
    # invert the cup." An instrument that cannot tell the two apart
    # cannot enforce that.
    cup = _parabolic_cup(97.18, 15.0, 21)
    inverted = [(x, -y) for x, y in cup]
    assert pg.arch_depth(cup)["cup_sign"] == +1
    assert pg.arch_depth(inverted)["cup_sign"] == -1


def test_arch_depth_of_a_flat_profile_is_zero():
    flat = [(x, 4.0) for x in range(-40, 41, 8)]
    got = pg.arch_depth(flat)
    assert got["depth_mm"] == pytest.approx(0.0)
    assert got["cup_sign"] == 0


def test_arch_depth_of_an_empty_or_single_sample_is_None_not_zero():
    assert pg.arch_depth([])["depth_mm"] is None
    assert pg.arch_depth([(0.0, 1.0)])["depth_mm"] is None


# ---------------------------------------------------------------------
# The sampling arithmetic, and the claim that the width cancels.
# ---------------------------------------------------------------------

def test_the_width_cancels_out_of_the_chord_error():
    # `ZYVRAX-HAND-SHELL.md` 5 derives this and the plan's 4.1 table
    # quotes two widths side by side as if the comparison were
    # informative. It is the same number twice, and this proves it
    # against the hand lane's own function rather than by assertion.
    for width in (57.8529, 97.1796, 103.3931):
        for arch in (8.29, 15.0):
            for n in (5, 7, 9, 11):
                assert (pg.chord_error_mm(arch, n)
                        == pytest.approx(hg.chord_error_mm(arch, width, n),
                                         rel=1e-9))


def test_nine_samples_clear_a_quarter_millimetre_under_both_arch_values():
    assert pg.chord_error_mm(8.29, 9) == pytest.approx(0.1295, abs=1e-4)
    assert pg.chord_error_mm(15.0, 9) == pytest.approx(0.2344, abs=1e-4)
    assert pg.chord_error_mm(15.0, 9) < pg.MAX_ARCH_CHORD_ERROR_MM
    # KNOWN-BAD: five samples do not, and the plan's own table says so.
    assert pg.chord_error_mm(15.0, 5) > pg.MAX_ARCH_CHORD_ERROR_MM


def test_samples_for_chord_error_agrees_with_chord_error():
    for arch in (0.5, 8.29, 15.0, 40.0):
        n = pg.samples_for_chord_error(arch)
        assert pg.chord_error_mm(arch, n) <= pg.MAX_ARCH_CHORD_ERROR_MM
        assert pg.chord_error_mm(arch, n - 1) > pg.MAX_ARCH_CHORD_ERROR_MM


def test_chord_error_refuses_fewer_than_two_samples():
    with pytest.raises(ValueError):
        pg.chord_error_mm(15.0, 1)


def test_the_measured_palm_carries_more_columns_than_the_arch_needs():
    # The lane's reason for adding NO topology, as arithmetic. The probe
    # measures 12-14 columns per sheet in the knuckle-row face band.
    need = pg.samples_for_chord_error(15.0)
    assert need <= pg.MIN_TRANSVERSE_SAMPLES
    assert pg.MIN_TRANSVERSE_SAMPLES <= 12


# ---------------------------------------------------------------------
# The knuckle finder.
# ---------------------------------------------------------------------

def test_convex_heads_finds_three_heads_on_a_three_head_profile():
    prof = []
    for x in range(-56, 57, 4):
        y = sum(pg.knuckle_field(x - c, 18.0, 4.0)
                for c in KNUCKLE_S_MM.values())
        prof.append((float(x), y))
    heads = pg.convex_heads(prof, min_prominence_mm=2.5)
    assert len(heads) == pg.DORSAL_KNUCKLE_HEADS
    for head, want in zip(heads, sorted(KNUCKLE_S_MM.values())):
        assert head["across_mm"] == pytest.approx(want, abs=4.0)


def test_convex_heads_rejects_heads_below_the_prominence_floor():
    # KNOWN-BAD. A 1.0 mm relief must not satisfy a 2.5 mm requirement,
    # or `mcp_knuckle_convexity_mm` is decorative.
    prof = []
    for x in range(-56, 57, 4):
        y = sum(pg.knuckle_field(x - c, 18.0, 1.0)
                for c in KNUCKLE_S_MM.values())
        prof.append((float(x), y))
    assert pg.convex_heads(prof, min_prominence_mm=2.5) == []
    assert len(pg.convex_heads(prof, min_prominence_mm=0.5)) == 3


def test_convex_heads_ignores_a_bump_riding_on_a_slope():
    # Topographic prominence, not a local maximum test: a shoulder on a
    # rising ramp is not a knuckle.
    prof = [(float(x), 0.2 * x) for x in range(-40, 41, 4)]
    assert pg.convex_heads(prof, min_prominence_mm=2.5) == []


def test_convex_heads_needs_three_samples():
    assert pg.convex_heads([(0.0, 1.0), (4.0, 2.0)]) == []


# ---------------------------------------------------------------------
# Slope: why the contract's own amplitude did not read.
# ---------------------------------------------------------------------

def test_max_lobe_slope_matches_the_closed_form():
    for amp, sigma in ((2.5, 18.8863), (2.5, 9.443), (5.0, 18.8863)):
        want = math.degrees(math.atan(math.pi * amp / (2.0 * sigma)))
        assert pg.max_lobe_slope_deg(amp, sigma) == pytest.approx(want)


def test_narrowing_a_lobe_raises_its_tilt_without_touching_its_amplitude():
    wide = pg.max_lobe_slope_deg(2.5, 18.8863)
    narrow = pg.max_lobe_slope_deg(2.5, 9.44315)
    assert wide == pytest.approx(11.746, abs=1e-2)
    assert narrow == pytest.approx(22.58, abs=1e-2)
    assert narrow > wide


# ---------------------------------------------------------------------
# The site layout, and the mirror.
# ---------------------------------------------------------------------

def test_palm_sites_puts_a_head_on_every_knuckle_and_a_valley_between():
    sites = pg.palm_sites(KNUCKLE_S_MM, SURFACE_S_MIN_MM, SURFACE_S_MAX_MM)
    assert [h["name"] for h in sites["heads"]] == ["Index", "Middle", "Little"]
    assert [round(h["s_mm"], 4) for h in sites["heads"]] == [
        -37.3377, 0.4349, 36.9028]
    assert len(sites["valleys"]) == 2
    for v, (a, b) in zip(sites["valleys"],
                         (("Index", "Middle"), ("Middle", "Little"))):
        assert v["s_mm"] == pytest.approx(
            0.5 * (KNUCKLE_S_MM[a] + KNUCKLE_S_MM[b]))


def test_adjacent_head_lobes_meet_at_exactly_zero_between_them():
    # Each head's half-width is half the distance to its nearest
    # neighbour, so at the valley both are identically zero and the
    # head-to-valley relief IS the authored amplitude.
    sites = pg.palm_sites(KNUCKLE_S_MM, SURFACE_S_MIN_MM, SURFACE_S_MAX_MM)
    index = sites["heads"][0]
    valley = sites["valleys"][0]
    assert pg.knuckle_field(valley["s_mm"] - index["s_mm"],
                            index["sigma_mm"], 2.5) == 0.0


def test_eminences_sit_outside_the_knuckles_and_die_before_the_centre():
    sites = pg.palm_sites(KNUCKLE_S_MM, SURFACE_S_MIN_MM, SURFACE_S_MAX_MM)
    thenar, hypo = sites["eminences"]
    assert thenar["s_mm"] < KNUCKLE_S_MM["Index"]
    assert hypo["s_mm"] > KNUCKLE_S_MM["Little"]
    for lobe in (thenar, hypo):
        assert pg.knuckle_field(0.0 - lobe["s_mm"], lobe["sigma_mm"],
                                2.5) == 0.0


def test_mirror_x_is_exact():
    p = (0.10728466666666667, 0.018993650000000015, 0.46440197222222224)
    assert pg.mirror_x(p) == (-p[0], p[1], p[2])
    assert pg.mirror_x(pg.mirror_x(p)) == p


# ---------------------------------------------------------------------
# The authored field.
# ---------------------------------------------------------------------

def _sites():
    return pg.palm_sites(KNUCKLE_S_MM, SURFACE_S_MIN_MM, SURFACE_S_MAX_MM)


def test_the_field_is_identically_zero_outside_the_knuckle_band():
    sites = _sites()
    for u in (0.0, 0.30, 0.54, 0.55, 1.12, 1.20, 2.0):
        for s in (-45.0, -37.3, 0.0, 18.7, 36.9, 45.0):
            for sheet in (-1, 0, 1):
                assert pg.palm_displacement_mm(u, s, sheet, sites) == 0.0


def test_a_flat_sheet_vertex_is_never_moved():
    # `sheet == 0` is a vertex whose normal is exactly perpendicular to
    # N. It belongs to neither surface, and guessing which would author
    # a step.
    sites = _sites()
    assert pg.palm_displacement_mm(1.00, -37.3377, 0, sites) == 0.0


def test_the_dorsal_head_displaces_outward_at_the_contract_amplitude():
    sites = _sites()
    got = pg.palm_displacement_mm(1.00, KNUCKLE_S_MM["Index"], -1, sites)
    assert got == pytest.approx(-pg.PALM_AMPLITUDES_MM["head_mm"], abs=1e-9)


def test_the_volar_term_is_never_negative_so_the_cup_cannot_invert():
    # `#/features/palm_arch`: "PRESERVE THE SIGN. Do not invert the cup."
    # Enforced structurally rather than checked afterwards.
    sites = _sites()
    for i in range(0, 121):
        u = i / 100.0
        for j in range(-60, 61):
            got = pg.palm_displacement_mm(u, float(j), +1, sites)
            assert got >= 0.0


def test_the_dorsal_sheet_is_never_pushed_volar_at_a_knuckle():
    sites = _sites()
    for i in range(85, 116):
        u = i / 100.0
        for name, s in KNUCKLE_S_MM.items():
            assert pg.palm_displacement_mm(u, s, -1, sites) <= 0.0


def test_the_palm_centre_line_is_untouched_on_the_volar_sheet():
    # The cup deepens because its RIM rises, which is how an arch works
    # on a hand, and it means the palm is never thinned.
    sites = _sites()
    for i in range(0, 121):
        assert pg.palm_displacement_mm(i / 100.0, 0.0, +1, sites) == 0.0


def test_scaling_every_amplitude_scales_the_field_linearly():
    sites = _sites()
    base = {k: v for k, v in pg.PALM_AMPLITUDES_MM.items()}
    doubled = {k: v * 2 for k, v in base.items()}
    for u in (0.80, 0.90, 1.00, 1.05):
        for s in (-42.9, -37.3, -18.5, 0.4, 18.7, 36.9, 42.8):
            for sheet in (-1, 1):
                a = pg.palm_displacement_mm(u, s, sheet, sites,
                                            amplitudes=base)
                b = pg.palm_displacement_mm(u, s, sheet, sites,
                                            amplitudes=doubled)
                assert b == pytest.approx(2.0 * a, abs=1e-12)


def test_the_field_is_a_pure_function_of_frame_coordinates():
    # This is what makes the right hand the left hand's mirror: both
    # sides are evaluated by the same function on the same sites, so the
    # only thing that can differ is the frame, and the frame is checked
    # to be a reflection by `palmshell`.
    sites = _sites()
    a = pg.palm_displacement_mm(0.97, -22.5, -1, sites)
    b = pg.palm_displacement_mm(0.97, -22.5, -1, sites)
    assert a == b


# ---------------------------------------------------------------------
# The width contradiction this lane was sent to resolve.
# ---------------------------------------------------------------------

def test_the_contract_requires_the_outer_width_to_exceed_the_spread():
    # `#/features/mcp_topology`: "mcp_outer_width_mm >
    # index_little_mcp_spread_mm, strictly, for any spread." The
    # inequality is arithmetic; which measurement satisfies it is the
    # finding.
    assert CONTRACT_INSTRUMENT_WIDTH_MM < SPREAD_MM     # KNOWN-BAD, measured
    assert SURFACE_WIDTH_MM > SPREAD_MM


def test_the_surface_instrument_agrees_across_the_midline_and_the_other_does_not():
    # The rig's bones mirror to 0.0001 mm, so bilateral disagreement is
    # the discriminator between a measurement and an under-sampling.
    contract = pg.bilateral_disagreement_mm(57.8529, 46.6552)
    surface = pg.bilateral_disagreement_mm(97.1796, 97.7981)
    assert contract == pytest.approx(11.1977, abs=1e-4)
    assert surface == pytest.approx(0.6185, abs=1e-4)
    assert surface < contract / 10.0


def test_bilateral_disagreement_is_None_when_a_side_is_missing():
    assert pg.bilateral_disagreement_mm(None, 46.6552) is None
    assert pg.bilateral_disagreement_mm(57.8529, None) is None


def test_monotone_helpers_catch_the_direction_they_are_named_for():
    assert pg.monotone_non_increasing([10.0, 9.0, 9.0, 8.0]) == []
    bad = pg.monotone_non_increasing([10.0, 9.0, 11.0])
    assert len(bad) == 1 and bad[0]["rise_mm"] == pytest.approx(2.0)
    assert pg.monotone_non_decreasing([1.0, 1.0, 2.0]) == []
    assert len(pg.monotone_non_decreasing([2.0, 1.0])) == 1


def test_ramanujan_perimeter_matches_a_circle():
    assert pg.ramanujan_perimeter_mm(10.0, 10.0) == pytest.approx(
        2 * math.pi * 10.0, rel=1e-9)
