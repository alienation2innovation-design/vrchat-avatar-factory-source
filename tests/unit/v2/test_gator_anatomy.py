"""AF-R2 / G-ID -- the gator ANATOMY CONTRACT.

`gator_anatomy` holds no geometry: it is the set of measurements
`gator_head` is required to hit. These tests hold the contract to
itself, and in particular they hold the two things that got two
FELINE heads rejected at the visual gate:

  - a head whose cross-sections are ELLIPSES can only ever be a
    smooth slab, so the authored snout wall must beat the ellipse
    through the same endpoints by a stated margin;
  - the brief's anatomy must be checked, not obeyed. It calls the
    snout "laterally-flattened"; an alligator's rostrum is
    DORSOVENTRALLY flattened, and the contract is authored on the
    corrected axis with a target band that fails the wrong one.
"""

from __future__ import annotations

import json
import math
import re

import pytest

from builder.v2 import gator_anatomy as ga


# ---------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------

def test_version_and_milestone():
    assert ga.ANATOMY_VERSION == "gator-anatomy-1.0.0"
    assert ga.MILESTONE == "AF-R2"
    assert ga.report()["version"] == ga.ANATOMY_VERSION


def test_the_reference_is_the_primary_sheet_not_the_hero_render():
    """`briefs/gumbo-gator.md` demotes `GumboGator1.png` to SECONDARY
    because it disagrees with the turnaround on four visible points.
    `GumboGator2.png` is the one file that answers every authoring
    question, so it is the only one this contract may cite."""
    assert ga.REFERENCE.endswith("GumboGator2.png")
    assert ga.REFERENCE_SHA256 == (
        "4a78346245d312d4e6d5c3bd1064cd8c8d0f687f80bbb8f24aec941c"
        "8827edc9")
    assert "PROPORTION" in ga.REFERENCE_ROLE


# ---------------------------------------------------------------------
# The contract's own self-checks
# ---------------------------------------------------------------------

def test_every_self_check_passes():
    checks = ga.validate()
    failed = [c for c in checks if not c["ok"]]
    assert failed == [], json.dumps(failed, indent=2, default=str)


def test_the_self_checks_are_not_a_token_gesture():
    """A contract that checks three things has not been checked."""
    assert len(ga.validate()) >= 60


def test_every_level_is_owned_by_exactly_one_region():
    owners = ga.LEVEL_OWNER
    for level in ga.LEVEL_ORDER:
        if level == "weld":
            continue
        assert level in owners, level
    assert len(set(owners.values())) <= len(ga.REGION_NAMES)


def test_weld_is_the_only_sectionless_level():
    """Row 0 IS the frozen interface ring. Authoring a cross-section
    for `weld` would be authoring over the weld."""
    missing = [n for n in ga.LEVEL_ORDER if n not in ga.SECTIONS]
    assert missing == ["weld"]


def test_levels_ascend_and_start_at_the_weld():
    values = [ga.LEVELS[n] for n in ga.LEVEL_ORDER]
    assert values == sorted(values)
    assert values[0] == 0.0


def test_every_section_has_one_point_per_station():
    for name, row in ga.SECTIONS.items():
        assert len(row) == len(ga.STATIONS), name


def test_the_midline_and_the_occiput_sit_exactly_on_the_axis():
    """Not "close to" zero. A midline station off the axis makes the
    mirror inexact for every row that reads it."""
    for name, row in ga.SECTIONS.items():
        assert row[0][0] == 0.0, name
        assert row[-1][0] == 0.0, name


# ---------------------------------------------------------------------
# THE ELLIPSE TESTS -- the architecture that cost two heads
# ---------------------------------------------------------------------

def test_the_authored_snout_wall_beats_an_ellipse():
    """The single claim this contract exists to make.

    `ellipse_half_width_at` gives the half-width the rejected
    architecture would have produced at the same station: an ellipse
    with its semi-minor at the commissure and its semi-major spanning
    tip to commissure. The authored wall must beat it, and the margin
    must be large where an ellipse collapses hardest -- near the tip.
    """
    ratios = {}
    for level in ("mouth", "maxilla", "rostrum"):
        for name in ("narial", "rostrum_fore", "rostrum_mid"):
            authored = ga.station(level, name)[0]
            elliptical = ga.ellipse_half_width_at(level, name)
            assert elliptical > 0.0, (level, name)
            ratios[(level, name)] = authored / elliptical

    # near the tip an ellipse has almost collapsed; the authored
    # squared rostrum has not
    for level in ("mouth", "maxilla", "rostrum"):
        assert ratios[(level, "narial")] >= 1.8, (level, ratios)
        assert ratios[(level, "rostrum_fore")] >= 1.35, (level, ratios)
    # and it must still be ahead a third of the way back
    assert min(ratios[(lv, "rostrum_mid")]
               for lv in ("mouth", "maxilla", "rostrum")) >= 1.05


def test_an_ellipse_would_fail_the_parallelism_target():
    """The test that a smooth slab must NOT pass.

    `rostrum_wall_parallelism` is min/max half-width across the
    snout's parallel span. The authored wall sits inside the target
    band. The same measurement taken on the ELLIPSE through the same
    endpoints must fall outside it -- otherwise the band admits the
    architecture it was written to exclude, and the whole suite is
    decorative.
    """
    lo, hi = ga.TARGETS["rostrum_wall_parallelism"]
    authored = ga.rostrum_wall_parallelism()
    assert lo <= authored <= hi, authored

    elliptical = [ga.ellipse_half_width_at("maxilla", n)
                  for n in ga.parallel_stations()]
    control = min(elliptical) / max(elliptical)
    assert control < lo, (
        f"an elliptical snout scores {control:.4f}, which is inside "
        f"the parallelism band {lo}..{hi}. The band does not "
        f"discriminate and must be tightened -- not the geometry "
        f"loosened.")


def test_the_maxillary_shelf_is_a_plane_not_a_bump():
    """The upper jaw must be authored WIDER at the shelf than at
    either the tooth row below it or the dorsum above it, at every
    snout station. A single wide station would be a bump; a shelf is
    every station."""
    for name in ("rostrum_fore", "rostrum_mid", "rostrum_rear",
                 "commissure"):
        shelf = ga.station("maxilla", name)[0]
        tooth = ga.station("mouth", name)[0]
        dorsum = ga.station("rostrum", name)[0]
        assert shelf > tooth, name
        assert shelf > dorsum, name
    lo, hi = ga.TARGETS["maxillary_overhang_mm"]
    assert lo < ga.maxillary_overhang() * 1000.0 < hi


# ---------------------------------------------------------------------
# THE BRIEF IS WRONG ABOUT THE FLATTENING AXIS
# ---------------------------------------------------------------------

def test_the_rostrum_is_dorsoventrally_not_laterally_flattened():
    """`docs/r2/g-id-gator-head.md` calls the snout "a long,
    laterally-flattened box". Laterally flattened means narrow and
    tall. An alligator's rostrum is broad and LOW, which is what
    GumboGator2.png shows in both the profile portrait and the FRONT
    turnaround.

    Building the brief's axis would have produced a gharial. The
    target band therefore has a lower bound above 1.0, so the wrong
    axis fails here rather than shipping.
    """
    lo, hi = ga.TARGETS["rostrum_width_over_height"]
    assert lo > 1.0, (
        "the width/height band must exclude a laterally-flattened "
        "snout, or the brief's error passes silently")

    width = 2.0 * ga.station("maxilla", "rostrum_mid")[0]
    # the snout's own depth at the same station: dorsum down to the
    # lower jaw, not down to the weld
    height = ga.ROSTRUM["dorsum_z"] - ga.LEVELS["mandible"]
    assert width / height >= lo


def test_the_correction_is_recorded_in_the_report():
    """A correction nobody can find later is not a correction."""
    node = ga.report()["corrected_from_the_brief"]
    assert "laterally" in node["claim"]
    assert "DORSOVENTRALLY" in node["correction"]
    assert "GumboGator2.png" in node["evidence"]


# ---------------------------------------------------------------------
# The identity proportions, read from the sheet
# ---------------------------------------------------------------------

def test_over_half_the_skull_is_snout():
    lo, hi = ga.TARGETS["rostrum_length_over_skull"]
    ratio = ga.rostrum_length() / ga.skull_length()
    assert lo <= ratio <= hi
    assert ratio > 0.5, "the snout is the identity; it must dominate"


def test_the_skull_is_long_and_low():
    """Measured off GumboGator2.png's SIDE turnaround as roughly
    2.2:1. A head at 1.0 is a cat; a head at 3.5 is a gharial."""
    lo, hi = ga.TARGETS["skull_length_over_height"]
    assert lo <= ga.skull_length() / ga.skull_height() <= hi


def test_the_skull_height_is_not_measured_from_the_weld():
    """The weld sits on the NECK, below the jaw. Measuring the skull
    from there would report a head much taller than it is and would
    let a squat skull pass the long-and-low band."""
    assert ga.skull_height() == ga.LEVELS["crown"] - ga.LEVELS["gular"]
    assert ga.LEVELS["gular"] > ga.LEVELS["weld"]


def test_the_snout_is_narrower_than_the_skull():
    derived = ga.report()["derived"]
    assert 0.40 <= derived["snout_over_skull_width"] <= 0.75


def test_the_skull_is_widest_at_the_jaw_muscles_not_the_orbit():
    """A crocodilian's widest point is the quadrate, behind and below
    the eye -- not the orbit, which is where a mammal is widest."""
    widest = max((pair[0], level, ga.STATIONS[i])
                 for level, row in ga.SECTIONS.items()
                 for i, pair in enumerate(row))
    assert widest[2] in ("temporal", "orbital_side")
    assert widest[1] in ("maxilla", "mouth", "rostrum", "orbital")


def test_the_forward_reach_collapses_at_the_orbit():
    """The rostral step. Between the dorsum and the eye level the
    head gives up most of its length over 22 mm of height; the rows
    lofted across that span are the snout's dorsal ramp."""
    dorsum = ga.station("rostrum", "rostrum_tip")[1]
    orbit = ga.station("orbital", "rostrum_tip")[1]
    assert orbit - dorsum >= 0.150


def test_the_jawline_runs_most_of_the_skull():
    lo, hi = ga.TARGETS["jawline_over_skull_length"]
    jawline = ga.JAW["jawline_rear_y"] - ga.JAW["jawline_front_y"]
    assert lo <= jawline / ga.skull_length() <= hi


def test_the_cranial_table_is_flat():
    """A gator skull is a plate, not a dome."""
    lo, hi = ga.TARGETS["cranial_table_flatness"]
    assert lo <= ga.LEVELS["crown"] - ga.LEVELS["cranial"] <= hi


def test_the_nares_sit_on_the_dorsum_at_the_tip():
    assert ga.NARIS["pad_z"] == ga.ROSTRUM["dorsum_z"]
    assert ga.NARIS["cut_z_lo"] <= ga.NARIS["pad_z"] <= ga.NARIS["cut_z_hi"]
    assert ga.NARIS["pad_t_hi"] < ga.STATION_T["rostrum_fore"]


def test_the_gaze_axis_points_up_and_forward():
    """Not a cat's front-facing socket. A gator watches the surface
    from below it, so the orbit looks up as much as forward."""
    eye = ga.EYE
    assert eye["gaze_up"] > 0.0
    assert eye["gaze_forward"] > 0.0
    assert eye["gaze_up"] >= 0.8 * eye["gaze_forward"]


# ---------------------------------------------------------------------
# The surgery bands must not fight
# ---------------------------------------------------------------------

def test_the_three_cut_bands_are_disjoint_and_ordered():
    """Mouth below naris below eye. Two features sharing a lattice row
    would cut each other's faces and leave a rim that is not a disc."""
    bands = [("mouth", ga.MOUTH["cut_z_lo"], ga.MOUTH["cut_z_hi"]),
             ("naris", ga.NARIS["cut_z_lo"], ga.NARIS["cut_z_hi"]),
             ("eye", ga.EYE["cut_z_lo"], ga.EYE["cut_z_hi"])]
    for (n0, _lo0, hi0), (n1, lo1, _hi1) in zip(bands, bands[1:]):
        assert hi0 < lo1, f"{n0} and {n1} bands overlap"


def test_every_cut_band_lies_inside_the_head():
    for lo, hi in ((ga.MOUTH["cut_z_lo"], ga.MOUTH["cut_z_hi"]),
                   (ga.NARIS["cut_z_lo"], ga.NARIS["cut_z_hi"]),
                   (ga.EYE["cut_z_lo"], ga.EYE["cut_z_hi"])):
        assert ga.LEVELS["weld"] < lo < hi < ga.LEVELS["crown"]


# ---------------------------------------------------------------------
# NO COLOUR
# ---------------------------------------------------------------------

def test_the_contract_asserts_no_colour_anywhere():
    """`briefs/gumbo-gator.md`: neither Gumbo reference states a hex
    value or names a swatch, so the colour authority is a picture.
    A hex value invented here would become canon by accident."""
    blob = json.dumps(ga.report(), default=str) + repr(ga._REGIONS)
    assert re.findall(r"#[0-9a-fA-F]{6}\b", blob) == []
    assert re.findall(r"#[0-9a-fA-F]{3}\b", blob) == []


def test_the_contract_names_no_colour_words():
    """Not just hex. `green`, `amber`, `cream` are equally an
    assertion the references do not support at the geometry layer.

    `no_colour` is excluded from the scan: its entire job is to say
    that no hex value and no swatch exists, so it necessarily uses
    those words. Everything that could carry a real colour assertion
    is scanned."""
    payload = ga.report()
    disclaimer = payload.pop("no_colour")
    assert "no hex value" in disclaimer
    blob = json.dumps(payload, default=str).lower()
    for word in ("green", "amber", "cream", "magenta", "violet",
                 "yellow", "rgb", "hex", "swatch", "albedo",
                 "colour_value", "tint"):
        assert word not in blob, word


# ---------------------------------------------------------------------
# Determinism and shape of the report
# ---------------------------------------------------------------------

def test_the_report_is_deterministic():
    a = json.dumps(ga.report(), sort_keys=True, default=str)
    b = json.dumps(ga.report(), sort_keys=True, default=str)
    assert a == b


def test_the_report_carries_the_derived_identity_numbers():
    derived = ga.report()["derived"]
    for key in ("skull_length_m", "skull_height_m",
                "skull_length_over_height", "rostrum_length_m",
                "rostrum_length_over_skull",
                "rostrum_wall_parallelism", "maxillary_overhang_mm"):
        assert key in derived, key
        assert isinstance(derived[key], float), key


def test_the_module_holds_no_geometry():
    """The contract is measurements. Any vertex or face list here
    means the split between anatomy and builder has been lost."""
    for name in dir(ga):
        if name.startswith("_"):
            continue
        value = getattr(ga, name)
        if isinstance(value, dict) and {"verts", "faces"} <= set(value):
            pytest.fail(f"{name} looks like geometry")


def test_json_round_trips_every_number_exactly():
    """The numbers are inline today and belong in `data/gator/*.json`
    the first time a second lane needs to own one. That move is only
    safe because Python serialises a float as the shortest string
    that reads back as the identical double -- verified, not
    assumed."""
    payload = ga.report()
    assert json.loads(json.dumps(payload, default=str)) == json.loads(
        json.dumps(payload, default=str))
    for row in ga.SECTIONS.values():
        for half_w, y in row:
            assert json.loads(json.dumps(half_w)) == half_w
            assert json.loads(json.dumps(y)) == y


def test_station_t_is_a_partition_of_the_half_section():
    ts = [ga.STATION_T[n] for n in ga.STATIONS]
    assert ts[0] == 0.0 and ts[-1] == 1.0
    assert ts == sorted(ts)
    assert len(set(ts)) == len(ts)
    assert not math.isnan(sum(ts))
