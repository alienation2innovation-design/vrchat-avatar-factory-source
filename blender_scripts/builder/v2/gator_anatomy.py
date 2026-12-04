"""AF-R2 / G-ID -- the GATOR ANATOMY CONTRACT (measurements, no geometry).

The anatomy-target report `gator_head` is held to. Every number is a
named measurement in metres or a unit ratio, in HEAD-LOCAL space:

    origin  = the frozen neck-interface centroid
    +z      = up          -y = forward (the character faces -y)
    +x      = the character's LEFT

WHY THIS EXISTS

Gumbo's first blockout built clean and expressed nothing: it was a
humanoid proxy whose entire difference from Kairo's was build, height
and colour. He reads as Gumbo when he has a SNOUT, and nothing before
that matters.

Two FELINE head architectures were already rejected at the visual
gate for the same root cause, and the second rejection named it:

    every horizontal slice was an ELLIPSE with smooth radial bumps
    added, and an ellipse has no brow, no cheekbone, no nasal bridge
    and no chin. A head made of ellipses can only ever be a smooth
    slab.

That applies with more force to a crocodilian. So this contract, like
`feline_anatomy`, is written as PLANES and LANDMARKS -- authored
lateral stations lofted into cross-sections -- and `gator_head` is
required to hit them.

THE READ THIS CONTRACT ENCODES

  - a LONG rostrum: over half the skull length is snout;
  - a BROAD, LOW rostrum -- a box with near-parallel side walls and a
    squared-off blunt tip, NOT a taper and NOT an ellipse;
  - a MAXILLARY SHELF: the upper jaw is widest just above the tooth
    row and overhangs it;
  - a JAWLINE running most of the skull's length, over a real oral
    cavity, with separate upper and lower lip loops;
  - ORBITAL BOSSES standing proud ON TOP of the skull table, gaze
    up-and-forward, not a cat's front-facing sockets;
  - a FLAT cranial table stepping up behind the snout;
  - a raised NARIAL PAD carrying the nares at the very tip.

THE BRIEF SAYS "LATERALLY-FLATTENED". THAT IS THE WRONG AXIS.

`docs/r2/g-id-gator-head.md` describes the snout as "a long,
laterally-flattened box". Laterally flattened means flattened
side-to-side -- narrow and tall, like a fish. An alligator's rostrum
is DORSOVENTRALLY flattened: flattened top-to-bottom, so it is BROAD
and LOW. `assets/reference/gumbo-gator/GumboGator2.png` is
unambiguous on this in both the profile portrait and the FRONT
turnaround: the snout is visibly wider than it is deep, with a flat
dorsum carrying the nares on top.

Building a narrow, tall snout would have produced a gharial or a
dragon, not Gumbo. The contract is authored on the corrected axis and
`TARGETS["rostrum_width_over_height"]` is a lower bound above 1.0, so
the wrong axis fails the suite rather than shipping quietly.

WHAT THE NUMBERS ARE, AND ARE NOT

Proportions were read off the tracked PRIMARY sheet
(`GumboGator2.png`) as RATIOS -- rostrum vs skull length, skull
length vs skull depth, the position of the eye along the skull -- and
re-expressed as original geometry sized to the frozen neck interface.
The sheet supplies art direction; no pixel is traced.

NO COLOUR IS ASSERTED ANYWHERE IN THIS MODULE. The Gumbo references
state no hex value and name no swatch; the colour authority is a
picture, and `briefs/gumbo-gator.md` records that any hex a lane
produces is that lane's derivation, never canon. This module makes
geometry.
"""

from __future__ import annotations

import math
import re

ANATOMY_VERSION = "gator-anatomy-1.0.0"
MILESTONE = "AF-R2"
REFERENCE = "assets/reference/gumbo-gator/GumboGator2.png"
REFERENCE_SHA256 = ("4a78346245d312d4e6d5c3bd1064cd8c8d0f687f"
                    "80bbb8f24aec941c8827edc9")
REFERENCE_ROLE = ("PRIMARY CHARACTER / PRODUCT SHEET -- used for "
                  "PROPORTION direction only; shapes are original")
REFERENCE_GENERATION = "gumbo-gator-ref-2238c3147373e811"

# ---------------------------------------------------------------------------
# WHY THE NUMBERS ARE INLINE AND NOT IN data/gator/*.json
#
# `feline_anatomy` keeps its numbers in per-region JSON files because
# AF-RC1 dispatched six PARALLEL regional correction workers at one
# head, and while the numbers sat in one module the concurrency was a
# fiction -- every worker would have collided on the same lines.
#
# This lane is ONE worker authoring ONE head from nothing, and it owns
# no data directory: `blender_scripts/builder/v2/data/` is outside its
# owned paths, so it could not write region files even if a split were
# useful. There is no concurrency here to protect.
#
# The split is therefore deliberately NOT performed, and the module is
# shaped so that performing it later is mechanical: every number lives
# in the single `_REGIONS` literal below, keyed by exactly the region
# names a future split would use as filenames. Moving each value into
# `data/gator/<region>.json` is a copy, not a redesign.
# ---------------------------------------------------------------------------

#: Region name -> the levels, sections, landmarks and targets it owns.
#: One region is one future file and one future correction lane.
REGION_NAMES = ("neck", "jaw", "rostrum", "orbital", "cranium")

#: Lateral stations, front midline (t=0) to rear midline (t=1). Named
#: for crocodilian landmarks, because a station exists to make a plane
#: exist: `rostrum_fore/mid/rear` are the near-parallel snout walls
#: that an ellipse cannot produce, and `commissure` is where the
#: mouth ends and the face begins.
STATIONS = (
    "rostrum_tip",    # the blunt squared front of the snout
    "narial",         # the flank of the narial pad
    "rostrum_fore",   # snout side wall, forward third
    "rostrum_mid",    # snout side wall, middle -- the parallel span
    "rostrum_rear",   # snout side wall, rear
    "commissure",     # the corner of the mouth
    "jugal",          # the cheek bar below the eye
    "orbital_side",   # the lateral orbital boss -- the skull's widest
    "temporal",       # the quadrate / jaw-muscle mass
    "nuchal",         # behind the skull table
    "occiput",        # the rear midline
)

STATION_T = {
    "rostrum_tip": 0.0,
    "narial": 0.05,
    "rostrum_fore": 0.11,
    "rostrum_mid": 0.19,
    "rostrum_rear": 0.27,
    "commissure": 0.34,
    "jugal": 0.45,
    "orbital_side": 0.57,
    "temporal": 0.72,
    "nuchal": 0.86,
    "occiput": 1.0,
}

#: The vertical order of the head, weld upward. This is a property of
#: the head, not of the region layout, so it is shared and belongs to
#: no region -- the same role `data/feline/common.json` plays.
LEVEL_ORDER = (
    "weld",       # z=0, the frozen interface ring itself
    "throat",
    "gular",      # the underjaw / throat plate: the jaw's ventral edge
    "mandible",   # the body of the lower jaw
    "mouth",      # the tooth row and commissure -- max forward reach
    "maxilla",    # the maxillary shelf, overhanging the tooth row
    "rostrum",    # the flat dorsum of the snout
    "orbital",    # eye level: the snout has ENDED, cranium only
    "brow",
    "cranial",    # the flat cranial table
    "crown",
)

#: THE ROSTRAL STEP is the most important discontinuity in the head.
#: Between `rostrum` (z=0.140, reaching y=-0.284) and `orbital`
#: (z=0.162, reaching y=-0.100) the forward reach collapses by 184 mm
#: over 22 mm of height. That is not a cliff: the rows interpolated
#: between those two levels ARE the snout's dorsal ramp, and
#: `LEVEL_SUBDIV` in `gator_head` gives that span the most rows in the
#: head so the ramp is a surface rather than a crease.

_REGIONS = {
    # -------------------------------------------------------------------
    "neck": {
        "levels": {"throat": 0.020},
        "sections": {
            "throat": [
                (0.000, -0.050), (0.011, -0.049), (0.021, -0.047),
                (0.031, -0.042), (0.041, -0.034), (0.049, -0.022),
                (0.055, -0.005), (0.056, +0.014), (0.053, +0.031),
                (0.038, +0.045), (0.000, +0.053),
            ],
        },
        "landmarks": {
            "NECK": {
                "weld_blend_z": 0.038,
                "note": "the interface's own shape fades out over the "
                        "weld band so the head continues the body's "
                        "surface instead of stepping",
            },
        },
        "targets": {},
    },
    # -------------------------------------------------------------------
    "jaw": {
        "levels": {"gular": 0.038, "mandible": 0.072, "mouth": 0.098},
        "sections": {
            # The gular plate: the jaw's ventral edge reaches only a
            # third of the way to the tip, because the underside of a
            # gator's jaw RISES as it runs forward.
            "gular": [
                (0.000, -0.132), (0.013, -0.131), (0.026, -0.126),
                (0.038, -0.112), (0.047, -0.090), (0.055, -0.062),
                (0.065, -0.029), (0.069, +0.006), (0.067, +0.035),
                (0.049, +0.053), (0.000, +0.063),
            ],
            "mandible": [
                (0.000, -0.242), (0.016, -0.239), (0.034, -0.224),
                (0.042, -0.190), (0.045, -0.148), (0.049, -0.102),
                (0.067, -0.056), (0.077, -0.010), (0.079, +0.031),
                (0.057, +0.057), (0.000, +0.069),
            ],
            # The tooth row: maximum forward reach in the whole head.
            "mouth": [
                (0.000, -0.300), (0.021, -0.297), (0.040, -0.280),
                (0.046, -0.232), (0.048, -0.172), (0.052, -0.106),
                (0.069, -0.058), (0.081, -0.010), (0.083, +0.032),
                (0.059, +0.059), (0.000, +0.071),
            ],
        },
        "landmarks": {
            "MOUTH": {
                "line_z": 0.098,
                "cut_z_lo": 0.0865,
                "cut_z_hi": 0.1080,
                "corner_t": 0.335,
                "lip_rings": 2,
                "cavity_depth": 0.052,
                # The cavity is a long SLOT, so it may not be shrunk
                # isotropically toward a centroid: that would collapse
                # a 200 mm mouth into a marble. y is preserved far more
                # than x and z.
                "cavity_shrink": [
                    [0.55, 0.90, 0.55],
                    [0.20, 0.62, 0.20],
                ],
            },
            "JAW": {
                "gular_z": 0.038,
                "jawline_front_y": -0.297,
                "jawline_rear_y": -0.106,
                "note": "the commissure sits at the snout base, so the "
                        "jawline runs most of the skull's length",
            },
        },
        "targets": {
            "jawline_over_skull_length": (0.45, 0.70),
        },
    },
    # -------------------------------------------------------------------
    "rostrum": {
        "levels": {"maxilla": 0.120, "rostrum": 0.140},
        "sections": {
            # THE MAXILLARY SHELF. Wider at every snout station than
            # the tooth row below it and the dorsum above it, so the
            # upper jaw OVERHANGS -- a plane, not a bump.
            "maxilla": [
                (0.000, -0.296), (0.026, -0.293), (0.045, -0.276),
                (0.051, -0.229), (0.053, -0.170), (0.057, -0.105),
                (0.072, -0.057), (0.083, -0.009), (0.085, +0.034),
                (0.061, +0.061), (0.000, +0.073),
            ],
            # THE FLAT DORSUM. Near-parallel walls: half-width holds
            # 0.036..0.042 across rostrum_fore..rostrum_rear, a span
            # over which an ellipse through the same endpoints would
            # have fallen by more than half.
            "rostrum": [
                (0.000, -0.284), (0.019, -0.281), (0.036, -0.265),
                (0.040, -0.222), (0.042, -0.166), (0.046, -0.103),
                (0.060, -0.057), (0.073, -0.009), (0.077, +0.035),
                (0.055, +0.062), (0.000, +0.074),
            ],
        },
        "landmarks": {
            "ROSTRUM": {
                "tip_y": -0.300,
                "base_y": -0.100,
                "dorsum_z": 0.140,
                "shelf_z": 0.120,
                "parallel_t_lo": 0.11,
                "parallel_t_hi": 0.27,
            },
            # The cut band is TWO rows wide and no more. The dorsum
            # between `rostrum` and `orbital` is a ramp that gives up
            # 184 mm of forward reach, so a three-row band would put
            # the pad's centroid a quarter of the way back down the
            # snout instead of at the tip -- measured, not assumed.
            "NARIS": {
                "pad_z": 0.140,
                "cut_z_lo": 0.1380,
                "cut_z_hi": 0.1450,
                "pad_t_hi": 0.085,
                "pad_lift": 0.0035,
                "pad_inset": 0.34,
                "crest_lift": 0.0055,
                "crest_inset": 0.62,
                "naris_depth": 0.0060,
                "naris_x": 0.0090,
            },
        },
        "targets": {
            "rostrum_length_over_skull": (0.45, 0.62),
            "rostrum_width_over_height": (1.05, 1.85),
            "rostrum_wall_parallelism": (0.80, 1.00),
            "maxillary_overhang_mm": (2.0, 12.0),
        },
    },
    # -------------------------------------------------------------------
    "orbital": {
        "levels": {"orbital": 0.162, "brow": 0.176},
        "sections": {
            # The snout has ENDED. Forward reach collapses from -0.284
            # to -0.100; `orbital_side` is the skull's widest station.
            "orbital": [
                (0.000, -0.100), (0.010, -0.100), (0.021, -0.098),
                (0.033, -0.094), (0.046, -0.086), (0.057, -0.072),
                (0.069, -0.049), (0.079, -0.012), (0.077, +0.033),
                (0.055, +0.062), (0.000, +0.075),
            ],
            "brow": [
                (0.000, -0.096), (0.010, -0.096), (0.021, -0.094),
                (0.033, -0.090), (0.046, -0.082), (0.057, -0.068),
                (0.068, -0.046), (0.076, -0.009), (0.073, +0.034),
                (0.051, +0.062), (0.000, +0.075),
            ],
        },
        "landmarks": {
            # The eye is placed by the CUT, not by an (x, y): the
            # aperture is built on the centroid of the patch the cut
            # actually leaves, so the landmark states the band.
            "EYE": {
                "cut_z_lo": 0.1510,
                "cut_z_hi": 0.1790,
                "cut_t_lo": 0.14,
                "cut_t_hi": 0.40,
                "aperture_width": 0.036,
                "aperture_height": 0.021,
                "slant_deg": 11.0,
                "lid_rings": 2,
                "socket_depth": 0.021,
                "reserved_eye_radius": 0.0135,
                "lid_clearance": 0.0035,
                # The boss: the orbital rim is pushed OUT along the
                # up-and-forward gaze axis before the lids are built,
                # so the orbit stands proud of the skull table. A
                # horizontal-slice lattice cannot express two dorsal
                # bumps with a valley between them as cross-sections,
                # so the boss is made by the orbital surgery instead.
                "boss_lift": 0.0088,
                "orbit_rim_lift": 0.0042,
                "gaze_out": 0.46,
                "gaze_forward": 0.60,
                "gaze_up": 0.66,
            },
        },
        "targets": {
            "eye_along_skull_from_tip": (0.48, 0.68),
            "orbital_boss_proud_mm": (3.0, 16.0),
        },
    },
    # -------------------------------------------------------------------
    "cranium": {
        "levels": {"cranial": 0.194, "crown": 0.205},
        "sections": {
            # The cranial TABLE. Flat: only 11 mm of height separates
            # it from the crown ring, and the crown is closed by a fan
            # at its own z, so the top of the skull is a plate rather
            # than a dome.
            "cranial": [
                (0.000, -0.084), (0.009, -0.084), (0.019, -0.082),
                (0.030, -0.079), (0.042, -0.072), (0.052, -0.060),
                (0.062, -0.040), (0.067, -0.007), (0.064, +0.032),
                (0.045, +0.058), (0.000, +0.071),
            ],
            "crown": [
                (0.000, -0.062), (0.007, -0.062), (0.014, -0.060),
                (0.022, -0.058), (0.030, -0.053), (0.037, -0.044),
                (0.044, -0.029), (0.047, -0.005), (0.045, +0.022),
                (0.031, +0.041), (0.000, +0.051),
            ],
        },
        "landmarks": {
            "CRANIUM": {
                "table_z": 0.194,
                "crown_z": 0.205,
                "occiput_y": +0.075,
            },
        },
        "targets": {
            "skull_length_over_height": (1.90, 2.60),
            "cranial_table_flatness": (0.000, 0.020),
        },
    },
}

# ---------------------------------------------------------------------------
# Assembly. Exactly the shape `feline_anatomy` exposes, so a consumer
# written against one contract reads the other without special cases.
# ---------------------------------------------------------------------------

LEVEL_OWNER = {level: name for name in REGION_NAMES
               for level in _REGIONS[name]["levels"]}
LANDMARK_OWNER = {key: name for name in REGION_NAMES
                  for key in _REGIONS[name]["landmarks"]}
TARGET_OWNER = {key: name for name in REGION_NAMES
                for key in _REGIONS[name]["targets"]}

_levels: dict = {"weld": 0.0}
_sections: dict = {}
_landmarks: dict = {}
_targets: dict = {}
for _name in REGION_NAMES:
    _region = _REGIONS[_name]
    for _key, _value in _region["levels"].items():
        if _key in _levels:
            raise ValueError(f"level {_key!r} is owned by two regions")
        _levels[_key] = _value
    for _key, _rows in _region["sections"].items():
        _sections[_key] = [tuple(pair) for pair in _rows]
    for _key, _value in _region["landmarks"].items():
        if _key in _landmarks:
            raise ValueError(
                f"landmark set {_key!r} is owned by two regions")
        _landmarks[_key] = dict(_value)
    for _key, _value in _region["targets"].items():
        if _key in _targets:
            raise ValueError(f"target {_key!r} is owned by two regions")
        _targets[_key] = tuple(_value)

#: Ordered by LEVEL_ORDER, never by which region was read first.
LEVELS = {name: _levels[name] for name in LEVEL_ORDER}
SECTIONS = {name: _sections[name] for name in LEVEL_ORDER
            if name in _sections}
TARGETS = dict(_targets)

MOUTH = _landmarks["MOUTH"]
JAW = _landmarks["JAW"]
ROSTRUM = _landmarks["ROSTRUM"]
NARIS = _landmarks["NARIS"]
EYE = _landmarks["EYE"]
CRANIUM = _landmarks["CRANIUM"]
NECK = _landmarks["NECK"]

_missing = [name for name in LEVEL_ORDER if name not in LEVELS]
if _missing:
    raise ValueError(
        f"the regions do not cover level(s) {_missing}; every level in "
        f"LEVEL_ORDER must be owned by exactly one region")

#: `weld` carries no section on purpose: row 0 IS the frozen interface
#: ring, so authoring a cross-section for it would be authoring over
#: the weld. `throat` is the lowest authored section.
_no_section = [n for n in LEVEL_ORDER
               if n not in SECTIONS and n != "weld"]
if _no_section:
    raise ValueError(
        f"level(s) {_no_section} have no cross-section; only `weld` "
        f"may be sectionless")


def station_index(name: str) -> int:
    return STATIONS.index(name)


def station(level: str, name: str) -> tuple[float, float]:
    """The authored (half-width, y) of one station on one level."""
    return SECTIONS[level][STATIONS.index(name)]


def skull_length() -> float:
    """Rostrum tip to occiput, along the forward axis."""
    return CRANIUM["occiput_y"] - ROSTRUM["tip_y"]


def skull_height() -> float:
    """Crown to the ventral edge of the jaw -- NOT to the weld, which
    is on the neck and would report the head as taller than it is."""
    return LEVELS["crown"] - LEVELS["gular"]


def rostrum_length() -> float:
    return ROSTRUM["base_y"] - ROSTRUM["tip_y"]


def parallel_stations() -> tuple[str, ...]:
    """The snout stations the near-parallel wall claim is about."""
    lo, hi = ROSTRUM["parallel_t_lo"], ROSTRUM["parallel_t_hi"]
    return tuple(n for n in STATIONS if lo <= STATION_T[n] <= hi)


def rostrum_wall_parallelism() -> float:
    """min/max authored half-width across the parallel span of the
    maxillary shelf. 1.0 is a perfect box; an ellipse through the same
    endpoints scores far lower. This is the number that says the snout
    is a BOX and not a taper."""
    widths = [station("maxilla", n)[0] for n in parallel_stations()]
    return min(widths) / max(widths)


def maxillary_overhang() -> float:
    """How far the maxillary shelf stands proud of the tooth row and
    the dorsum, laterally, at the widest snout station."""
    shelf = station("maxilla", "rostrum_rear")[0]
    tooth = station("mouth", "rostrum_rear")[0]
    dorsum = station("rostrum", "rostrum_rear")[0]
    return shelf - max(tooth, dorsum)


def ellipse_half_width_at(level: str, name: str) -> float:
    """What the half-width at `name` would be if this snout level were
    the ELLIPSE the rejected architectures used -- semi-minor at the
    commissure, semi-major spanning tip to commissure.

    This lives in the contract rather than being improvised in a test:
    the authored wall must beat it by a stated margin, and that margin
    is the whole difference between a snout and a bump."""
    tip_y = station(level, "rostrum_tip")[1]
    com_x, com_y = station(level, "commissure")
    semi = com_y - tip_y
    y = station(level, name)[1]
    u = (y - com_y) / semi if semi > 1e-12 else 0.0
    u = max(-1.0, min(1.0, u))
    return com_x * math.sqrt(max(0.0, 1.0 - u * u))


def report() -> dict:
    """The versioned anatomy-target document."""
    return {
        "version": ANATOMY_VERSION,
        "milestone": MILESTONE,
        "reference": {"path": REFERENCE, "sha256": REFERENCE_SHA256,
                      "role": REFERENCE_ROLE,
                      "generation": REFERENCE_GENERATION,
                      "usage": "PROPORTION DIRECTION ONLY -- shapes are "
                               "original; no pixel is traced"},
        "frame": {"origin": "neck-interface centroid", "up": "+z",
                  "forward": "-y", "left": "+x"},
        "levels_m": dict(LEVELS),
        "stations": list(STATIONS),
        "station_t": dict(STATION_T),
        "cross_sections": {name: [list(pair) for pair in row]
                           for name, row in SECTIONS.items()},
        "mouth": dict(MOUTH),
        "jaw": dict(JAW),
        "rostrum": dict(ROSTRUM),
        "naris": dict(NARIS),
        "eye": dict(EYE),
        "cranium": dict(CRANIUM),
        "neck": dict(NECK),
        "targets": {k: list(v) for k, v in TARGETS.items()},
        "derived": {
            "skull_length_m": round(skull_length(), 6),
            "skull_height_m": round(skull_height(), 6),
            "skull_length_over_height": round(
                skull_length() / skull_height(), 4),
            "rostrum_length_m": round(rostrum_length(), 6),
            "rostrum_length_over_skull": round(
                rostrum_length() / skull_length(), 4),
            "rostrum_wall_parallelism": round(
                rostrum_wall_parallelism(), 4),
            "maxillary_overhang_mm": round(
                maxillary_overhang() * 1000.0, 3),
            "snout_half_width_m": station("maxilla", "rostrum_mid")[0],
            "orbital_half_width_m": station("orbital",
                                            "orbital_side")[0],
            # The widest authored point in the whole head. For a
            # crocodilian this is the TEMPORAL station at the maxillary
            # shelf -- the jaw-muscle mass -- not the orbit.
            "skull_half_width_m": max(
                pair[0] for row in SECTIONS.values() for pair in row),
            "snout_over_skull_width": round(
                station("maxilla", "rostrum_mid")[0]
                / max(pair[0] for row in SECTIONS.values()
                      for pair in row), 4),
        },
        "corrected_from_the_brief": {
            "claim": "the brief calls the snout 'laterally-flattened'",
            "correction": "an alligator rostrum is DORSOVENTRALLY "
                          "flattened -- broad and low, not narrow and "
                          "tall",
            "evidence": "GumboGator2.png profile portrait and FRONT "
                        "turnaround both show the snout wider than "
                        "deep with the nares on a flat dorsum",
            "enforced_by": "TARGETS['rostrum_width_over_height'] has a "
                           "lower bound above 1.0",
        },
        "rejected_architectures": {
            "feline-head-1.0.0": "REJECTED -- capsule skull, face "
                                 "pasted on the front",
            "feline-head-1.1.0": "REJECTED -- elliptical cross-sections "
                                 "cannot produce facial planes",
        },
        "why_planes": "an ellipse has no maxillary shelf, no parallel "
                      "snout wall, no squared rostrum and no cranial "
                      "table. gator-head-1.0.0 lofts authored "
                      "cross-sections through named lateral stations "
                      "so those planes exist by construction",
        "no_colour": "the Gumbo references state no hex value and name "
                     "no swatch; this contract asserts no colour",
    }


def validate() -> list[dict]:
    """Internal consistency of the contract itself."""
    checks = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    for name in LEVEL_ORDER:
        check(f"level_{name}_defined", name in LEVELS, True,
              name in LEVELS)
    ordered = [LEVELS[n] for n in LEVEL_ORDER]
    check("levels_ascend", ordered == sorted(ordered), "ascending",
          ordered)
    check("weld_is_zero", LEVELS["weld"] == 0.0, 0.0, LEVELS["weld"])

    ts = [STATION_T[n] for n in STATIONS]
    check("stations_ascend", ts == sorted(ts), "ascending", ts)
    check("station_t_spans_the_half", ts[0] == 0.0 and ts[-1] == 1.0,
          "0.0 .. 1.0", (ts[0], ts[-1]))

    for name, row in SECTIONS.items():
        check(f"section_{name}_station_count",
              len(row) == len(STATIONS), len(STATIONS), len(row))
        check(f"section_{name}_midline_on_axis", row[0][0] == 0.0, 0.0,
              row[0][0])
        check(f"section_{name}_occiput_on_axis", row[-1][0] == 0.0,
              0.0, row[-1][0])
        check(f"section_{name}_widths_nonnegative",
              all(pair[0] >= 0.0 for pair in row), ">= 0",
              min(pair[0] for pair in row))
        # y must run monotonically front-to-back around the half
        # section, or the loft self-intersects
        ys = [pair[1] for pair in row]
        check(f"section_{name}_y_runs_front_to_back",
              ys == sorted(ys), "ascending", ys)

    # --- the identity checks ------------------------------------------
    lo, hi = TARGETS["rostrum_length_over_skull"]
    ratio = rostrum_length() / skull_length()
    check("over_half_the_skull_is_snout", lo <= ratio <= hi,
          f"{lo}..{hi}", round(ratio, 4))

    lo, hi = TARGETS["skull_length_over_height"]
    ratio = skull_length() / skull_height()
    check("the_skull_is_long_and_low", lo <= ratio <= hi,
          f"{lo}..{hi}", round(ratio, 4))

    lo, hi = TARGETS["rostrum_wall_parallelism"]
    par = rostrum_wall_parallelism()
    check("the_snout_walls_are_near_parallel", lo <= par <= hi,
          f"{lo}..{hi}", round(par, 4))

    # the authored wall must beat the ellipse it replaced, at the
    # station where an ellipse collapses hardest
    authored = station("maxilla", "rostrum_fore")[0]
    elliptical = ellipse_half_width_at("maxilla", "rostrum_fore")
    check("the_snout_wall_beats_an_ellipse",
          authored >= elliptical * 1.35,
          f">= {round(elliptical * 1.35, 5)} (1.35x the ellipse)",
          round(authored, 5))

    lo, hi = TARGETS["maxillary_overhang_mm"]
    over = maxillary_overhang() * 1000.0
    check("the_maxilla_overhangs_the_tooth_row", lo <= over <= hi,
          f"{lo}..{hi} mm", round(over, 3))

    # the rostral step: the dorsum must sit well below the table, and
    # the forward reach must collapse across it
    step = LEVELS["cranial"] - ROSTRUM["dorsum_z"]
    check("the_cranial_table_steps_up_behind_the_snout",
          step * 1000.0 >= 40.0, ">= 40 mm", round(step * 1000.0, 2))
    collapse = (station("rostrum", "rostrum_tip")[1]
                - station("orbital", "rostrum_tip")[1])
    check("the_forward_reach_collapses_at_the_orbit",
          collapse * 1000.0 <= -150.0, "<= -150 mm",
          round(collapse * 1000.0, 2))

    lo, hi = TARGETS["jawline_over_skull_length"]
    jawline = JAW["jawline_rear_y"] - JAW["jawline_front_y"]
    ratio = jawline / skull_length()
    check("the_jawline_runs_most_of_the_skull", lo <= ratio <= hi,
          f"{lo}..{hi}", round(ratio, 4))

    # the cranial table is FLAT: the crown ring sits close under it
    lo, hi = TARGETS["cranial_table_flatness"]
    flat = LEVELS["crown"] - LEVELS["cranial"]
    check("the_cranial_table_is_flat", lo <= flat <= hi,
          f"{lo}..{hi} m", round(flat, 4))

    # the eye lands in the front half of the cranium, where a gator's
    # orbit actually is
    eye_y = 0.5 * (station("orbital", "rostrum_fore")[1]
                   + station("orbital", "commissure")[1])
    lo, hi = TARGETS["eye_along_skull_from_tip"]
    along = (eye_y - ROSTRUM["tip_y"]) / skull_length()
    check("the_eye_sits_just_behind_the_snout_base",
          lo <= along <= hi, f"{lo}..{hi}", round(along, 4))

    # the nares are AT the tip, on the dorsum, not somewhere on the
    # side of the muzzle
    tip = ROSTRUM["tip_y"]
    check("the_naris_pad_is_inside_its_own_cut_band",
          NARIS["cut_z_lo"] <= NARIS["pad_z"] <= NARIS["cut_z_hi"],
          "pad inside its own cut band",
          (NARIS["cut_z_lo"], NARIS["pad_z"], NARIS["cut_z_hi"]))
    check("the_naris_pad_is_on_the_dorsum",
          NARIS["pad_z"] == ROSTRUM["dorsum_z"], ROSTRUM["dorsum_z"],
          NARIS["pad_z"])
    forwardmost = min(pair[1] for row in SECTIONS.values()
                      for pair in row)
    check("the_tip_is_the_forwardmost_point", tip == forwardmost, tip,
          forwardmost)

    # the surgery bands must not fight over rows
    check("naris_and_eye_bands_are_disjoint",
          NARIS["cut_z_hi"] < EYE["cut_z_lo"], "naris hi < eye lo",
          (NARIS["cut_z_hi"], EYE["cut_z_lo"]))
    check("mouth_and_naris_bands_are_disjoint",
          MOUTH["cut_z_hi"] < NARIS["cut_z_lo"], "mouth hi < naris lo",
          (MOUTH["cut_z_hi"], NARIS["cut_z_lo"]))
    check("the_mouth_band_contains_the_mouth_line",
          MOUTH["cut_z_lo"] <= MOUTH["line_z"] <= MOUTH["cut_z_hi"],
          "line inside its own band",
          (MOUTH["cut_z_lo"], MOUTH["line_z"], MOUTH["cut_z_hi"]))
    check("the_eye_cut_is_above_the_snout",
          EYE["cut_z_lo"] > ROSTRUM["dorsum_z"],
          f"> {ROSTRUM['dorsum_z']}", EYE["cut_z_lo"])

    # NO COLOUR. A hex value in this contract is a contract violation.
    hexes = re.findall(r"#[0-9a-fA-F]{6}\b", repr(_REGIONS) + repr(report()))
    check("the_contract_asserts_no_colour", hexes == [], [], hexes)

    return checks
