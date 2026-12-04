"""AF-R2 — the Kairo anatomy CONTRACT.

The contract is what says a face has planes. These tests hold it to
that, and — the part that matters — they prove the two anti-slab
instruments can FAIL, by aiming them at a generated ellipsoid control
built on Kairo's own levels and widths.

That control is the whole point. `feline-head-1.0.0` and `1.1.0` both
reached a visual gate and were both rejected for being smooth slabs,
and a suite a slab passes is what let them get that far. A measurement
that has never rejected anything is not evidence.
"""

from __future__ import annotations

import math

import pytest

from builder.v2 import kairo_anatomy as ka


# ---------------------------------------------------------------------
# THE CONTROL: an ellipsoid wearing Kairo's dimensions
# ---------------------------------------------------------------------

def ellipsoid_sections() -> dict:
    """Kairo's levels and Kairo's overall size, rebuilt as a true
    ELLIPSOID — precisely the architecture that got two heads
    rejected.

    A FIRST ATTEMPT AT THIS CONTROL WAS WRONG AND IS WORTH RECORDING.
    It rebuilt each horizontal slice as an ellipse but kept each
    level's authored front and back depth. That control scored SEVEN
    midline reversals — identical to Kairo — because a per-slice
    ellipse leaves the vertical profile untouched, and the vertical
    profile is where the chin, the lips, the nose and the brow live.
    It would have passed the very test it exists to fail.

    So the depth profile is replaced too: front and back sweep a
    single smooth arc in z. That is what "a head made of ellipses can
    only ever be a smooth slab" actually means.

    Anti-strawman, and `test_the_control_really_is_the_same_head_size`
    enforces both: every level keeps its EXACT authored max
    half-width, and the ellipsoid's overall forward/back extent
    matches Kairo's exactly. It is the same head volume with the
    anatomy smoothed out of it, not a smaller or rounder object
    chosen to lose.
    """
    levels = [name for name in ka.LEVEL_ORDER if name in ka.SECTIONS]
    zs = [ka.LEVELS[name] for name in levels]
    # a margin so the end levels are not degenerate points
    z_lo, z_hi = min(zs) - 0.03, max(zs) + 0.03
    z_c, z_h = (z_lo + z_hi) * 0.5, (z_hi - z_lo) * 0.5

    def arc(z: float) -> float:
        return math.sqrt(max(0.0, 1.0 - ((z - z_c) / z_h) ** 2))

    front = min(p[1] for row in ka.SECTIONS.values() for p in row)
    back = max(p[1] for row in ka.SECTIONS.values() for p in row)
    y_c = (front + back) * 0.5
    depth = (back - front) * 0.5 / max(arc(z) for z in zs)

    out = {}
    for name in levels:
        z = ka.LEVELS[name]
        half_w = max(pair[0] for pair in ka.SECTIONS[name])
        half_d = depth * arc(z)
        built = []
        for station in ka.STATIONS:
            # t = 0 at the front midline, 1 at the rear midline
            theta = math.pi * ka.STATION_T[station]
            built.append((half_w * math.sin(theta),
                          y_c - half_d * math.cos(theta)))
        # the midline and occiput stations sit exactly on the axis,
        # the same structural requirement the authored sections meet
        built[0] = (0.0, built[0][1])
        built[-1] = (0.0, built[-1][1])
        out[name] = built
    return out


@pytest.fixture(scope="module")
def control():
    return ellipsoid_sections()


# ---------------------------------------------------------------------
# The contract's own self-checks
# ---------------------------------------------------------------------

def test_the_contract_validates_clean():
    checks = ka.validate()
    failed = [c for c in checks if not c["ok"]]
    assert failed == [], failed
    assert len(checks) > 80, len(checks)


def test_versions_and_provenance():
    assert ka.ANATOMY_VERSION == "kairo-anatomy-1.0.0"
    assert ka.MILESTONE == "AF-R2"
    assert ka.REFERENCE_GENERATION == "kairo-ref-f282bfcbb5d452b9"
    # Kairo3 is SECONDARY effects language and is barred from driving
    # geometry, per contracts/anatomy/kairo.json
    assert "assets/reference/kairo/Kairo3.png" in ka.REFERENCE_EXCLUDED
    assert all(sheet not in ka.REFERENCE_SHEETS
               for sheet in ka.REFERENCE_EXCLUDED)


def test_the_report_is_serialisable_and_complete():
    import json
    report = ka.report()
    json.dumps(report)          # must not raise
    for key in ("levels_m", "cross_sections", "eye", "nose", "mouth",
                "jaw", "ear", "crown", "targets", "derived"):
        assert key in report, key


def test_levels_are_strictly_ascending():
    values = [ka.LEVELS[n] for n in ka.LEVEL_ORDER]
    assert values == sorted(values)
    assert len(set(values)) == len(values)


def test_every_section_is_authored_at_full_station_width():
    for level, row in ka.SECTIONS.items():
        assert len(row) == len(ka.STATIONS), level
        assert row[0][0] == 0.0, level          # midline on the axis
        assert row[-1][0] == 0.0, level         # occiput on the axis
        assert all(pair[0] >= 0.0 for pair in row), level


# ---------------------------------------------------------------------
# THE ANTI-SLAB MEASUREMENTS, EACH PROVEN AGAINST THE CONTROL
# ---------------------------------------------------------------------

def test_the_midline_profile_is_not_an_ellipse(control):
    """The headline test.

    Kairo's centreline reverses direction many times on the way up --
    chin out, mentolabial in, lip out, subnasal in, nose tip out hard,
    dorsum back, nasion in, glabella out. An ellipsoid's centreline
    reverses at most once, at its widest point.
    """
    kairo = ka.midline_reversals()
    slab = ka.midline_reversals(control)

    lo, hi = ka.TARGETS["midline_reversals"]
    assert lo <= kairo <= hi, kairo

    # THE PART THAT MAKES THIS EVIDENCE: the control fails.
    assert slab <= 1, slab
    assert not lo <= slab <= hi
    assert kairo >= slab + 4


def test_the_eye_section_has_a_real_orbital_hollow(control):
    """The medial canthus sits behind the chord from the nasal bridge
    to the orbital rim. An ellipse is strictly convex, so it has no
    point behind any chord, anywhere."""
    kairo = ka.orbital_hollow_mm()
    slab = ka.orbital_hollow_mm(control)

    lo, hi = ka.TARGETS["orbital_hollow_mm"]
    assert lo <= kairo <= hi, kairo
    assert slab <= 0.0, slab


def test_no_section_of_the_control_is_concave_anywhere(control):
    """Not just the eye: an ellipsoid has NO facial hollow at any
    level, which is the structural reason it can have no brow, no
    nasal root and no cheekbone either."""
    for level in ka.SECTIONS:
        assert ka.facial_concavity_mm(level, control) == 0.0, level
    assert ka.facial_concavity_mm("eye") > 4.0


def test_the_control_really_is_the_same_head_size(control):
    """Guards the control against being a strawman: if the ellipsoid
    were simply smaller or rounder, failing it would prove nothing.

    Same levels, the same EXACT max half-width at every one of them,
    and the same overall forward/back extent. What differs is only
    that the anatomy has been smoothed away.
    """
    assert sorted(control) == sorted(ka.SECTIONS)
    for level, row in ka.SECTIONS.items():
        authored = max(p[0] for p in row)
        sampled = max(p[0] for p in control[level])
        # The ellipsoid is BUILT from `authored`, so it is exactly as
        # wide. What is compared here is the SAMPLED width, and the
        # stations sit at t = 0.48 and 0.60 -- neither lands on the
        # ellipse's equator at t = 0.5, so the sample misses the true
        # maximum by sin(0.48*pi) = 0.998. Requiring 99% is comparing
        # a sampled curve honestly, not granting the control slack:
        # any genuinely shrunken strawman fails this by far more.
        assert sampled >= authored * 0.99, (level, authored, sampled)
        assert sampled <= authored, (level, authored, sampled)

    def extent(rows):
        ys = [p[1] for row in rows.values() for p in row]
        return round(min(ys), 9), round(max(ys), 9)

    assert extent(control) == extent(ka.SECTIONS)


# ---------------------------------------------------------------------
# The character read
# ---------------------------------------------------------------------

def test_the_face_is_masculine_not_an_inverted_triangle():
    """Kairo is not the feline, and must not be scored as one.

    The feline contract wants a cheek/jaw ratio of 1.18..1.75 — an
    inverted triangle tapering hard to a small muzzle. Kairo's band is
    1.10..1.35: lower, and less than a quarter as wide, because a
    defined masculine jaw sits close to the cheekbone. The bands
    overlap at the bottom, which is the point — the two faces agree
    only where a masculine jaw is at its most tapered, and everything
    the feline band additionally allows is a face Kairo may not have.
    """
    ratio = (ka.level_half_width("eye")
             / ka.level_half_width("jaw_angle"))
    lo, hi = ka.TARGETS["cheek_to_jaw_ratio"]
    assert lo <= ratio <= hi, ratio

    feline_lo, feline_hi = 1.18, 1.75
    assert hi < feline_hi, (hi, "must not admit the feline taper")
    assert lo < feline_lo
    assert (hi - lo) < (feline_hi - feline_lo) * 0.5
    # and Kairo sits in the bottom third of what the feline permits
    assert ratio < feline_lo + (feline_hi - feline_lo) / 3.0, ratio


def test_the_nose_projects_and_is_straight():
    tip = ka.SECTIONS["nose_tip"][0][1]
    sub = ka.SECTIONS["subnasal"][0][1]
    assert (sub - tip) * 1000.0 >= ka.TARGETS["nose_projection_mm"][0]

    # "straight nose": the dorsum must not bow away from the line
    # joining the tip to the nasion
    z0, y0 = ka.LEVELS["nose_tip"], ka.SECTIONS["nose_tip"][0][1]
    z1, y1 = ka.LEVELS["nasion"], ka.SECTIONS["nasion"][0][1]
    zm, ym = ka.LEVELS["midface"], ka.SECTIONS["midface"][0][1]
    frac = (zm - z0) / (z1 - z0)
    bow = abs(ym - (y0 + (y1 - y0) * frac)) * 1000.0
    assert bow <= 6.0, bow


def test_the_brow_ridge_stands_forward_of_the_nasion():
    """No ridge, nothing for 'dark level brows' to sit on."""
    forward = (ka.SECTIONS["nasion"][0][1]
               - ka.SECTIONS["brow"][0][1]) * 1000.0
    assert forward >= 3.0, forward


def test_the_chin_projects_beyond_the_jaw():
    forward = (ka.SECTIONS["jaw_angle"][0][1]
               - ka.SECTIONS["chin"][0][1]) * 1000.0
    lo, hi = ka.TARGETS["chin_projection_mm"]
    assert lo <= forward <= hi, forward


def test_the_ears_are_swept_back_rather_than_upright():
    """Sweep must dominate rise. An ear with the rise dominant is an
    upright elf spike, which is a different character."""
    ratio = ka.EAR["sweep_y"] / ka.EAR["rise_z"]
    lo, hi = ka.TARGETS["ear_sweep_over_rise"]
    assert lo <= ratio <= hi, ratio
    assert ka.EAR["sweep_y"] > ka.EAR["rise_z"]


def test_the_smug_set_is_not_baked_into_the_neutral_mouth():
    """A one-corner-up neutral mesh is a permanent asymmetry no
    blendshape can undo, and it would give the head a second source of
    asymmetry besides the crown — which would make the crown's
    departure unmeasurable."""
    assert "EXPRESSION LANE" in ka.MOUTH["smug_set"]
    assert "corner_drop" not in ka.MOUTH
    assert ka.MOUTH["corner_lift"] > 0.0


# ---------------------------------------------------------------------
# Scale: the 7.5-head canon is reported, never silently dropped
# ---------------------------------------------------------------------

def test_the_canon_head_unit_is_recorded_not_quietly_lost():
    assert ka.CANON_STATURE_M == 1.875
    assert ka.CANON_HEAD_COUNT == 7.5
    assert round(ka.CANON_HEAD_UNIT_M, 6) == 0.25

    gap = ka.canon_scale_shortfall()
    # the head is authored against the canonical ring, so it is
    # SMALLER than Kairo's own 0.250 m head unit and says so
    assert gap["authored_chin_to_crown_m"] < ka.CANON_HEAD_UNIT_M
    assert gap["height_scale_to_reach_canon"] > 1.0
    assert round(gap["authored_chin_to_crown_m"]
                 * gap["height_scale_to_reach_canon"], 6) == 0.25


def test_head_height_is_in_band():
    lo, hi = ka.TARGETS["chin_to_crown_mm"]
    assert lo <= ka.head_height() * 1000.0 <= hi


# ---------------------------------------------------------------------
# GD-K-4: the crown ladder, and the decision this module must not make
# ---------------------------------------------------------------------

def test_the_crown_magnitude_is_still_garys_decision():
    """This lane converts a blocking decision into a picture. It does
    NOT answer it."""
    assert ka.CROWN_DECISION == "GD-K-4"
    assert ka.CROWN_ASYMMETRY_DECIDED is False
    assert "OPEN" in ka.CROWN_DECISION_STATUS
    assert "Gary" in ka.CROWN_DECISION_STATUS


def test_the_ladder_spans_subtle_to_pronounced():
    values = [step["asymmetry"] for step in ka.CROWN_LADDER]
    assert len(values) >= 3
    assert values == sorted(values)
    assert len(set(values)) == len(values)
    assert values[0] <= 0.20
    assert values[-1] >= 0.70
    for step in ka.CROWN_LADDER:
        assert step["id"].startswith("K-CROWN-")
        assert step["reads_as"].strip()


def test_the_default_is_a_rung_and_carries_no_approval():
    values = [step["asymmetry"] for step in ka.CROWN_LADDER]
    assert ka.CROWN_ASYMMETRY_DEFAULT in values
    assert ka.CROWN_ASYMMETRY_DECIDED is False


def test_zero_asymmetry_is_an_exact_mirror():
    """The basis of the whole ladder being measurable: at 0 the two
    sides get identical multipliers, exactly 1.0, not approximately."""
    scales = ka.crown_scales(0.0)
    assert scales["dominant"] == 1.0
    assert scales["recessive"] == 1.0
    assert scales["dominant_splay"] == 1.0
    assert scales["recessive_splay"] == 1.0


def test_crown_scales_diverge_monotonically():
    previous = 0.0
    for step in ka.CROWN_LADDER:
        s = ka.crown_scales(step["asymmetry"])
        spread = s["dominant"] - s["recessive"]
        assert spread > previous
        previous = spread


def test_crown_scales_refuse_an_out_of_range_magnitude():
    for bad in (-0.01, 1.01, 2.0):
        with pytest.raises(ValueError):
            ka.crown_scales(bad)


def test_the_dominant_side_assumption_is_recorded_as_an_assumption():
    """"Right side dominant" does not say whose right. Reading it as
    the character's right is an ASSUMPTION and a front-view render
    flips it, so it has to be visible rather than buried."""
    assert ka.DOMINANT_SIDE_ASSUMPTION == "character_right"
    assert ka.DOMINANT_SIDE_X_SIGN == -1.0


def test_the_crown_sits_behind_and_above_the_hairline():
    assert ka.CROWN["root_z_lo"] > ka.LEVELS["forehead"]
    assert ka.CROWN["root_z_hi"] <= ka.LEVELS["crown"]


def test_the_crown_spur_spans_do_not_overlap():
    spans = [(s["t_lo"], s["t_hi"]) for s in ka.CROWN["spurs"]]
    for i in range(len(spans) - 1):
        assert spans[i][1] < spans[i + 1][0], spans


# ---------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------

def test_the_contract_is_a_pure_value():
    assert ka.report() == ka.report()
    assert ka.validate() == ka.validate()
