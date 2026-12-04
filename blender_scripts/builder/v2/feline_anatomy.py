"""LB-2R2 — the FELINE ANATOMY CONTRACT (measurements, no geometry).

The anatomy-target report the head builder is held to. Every number
is a named measurement in metres or a unit ratio, in HEAD-LOCAL space:

    origin  = the frozen neck-interface centroid
    +z      = up          -y = forward (the character faces -y)
    +x      = the character's LEFT

WHY THIS EXISTS

Two head architectures were rejected at the visual gate. 1.0.0 read as
a capsule with a face pasted on it; 1.1.0 corrected the gross
proportions but still read as a blunt pig/bat creature, because every
cross-section was an ELLIPSE and an ellipse cannot produce a facial
plane. A head made of ellipses has no brow, no cheekbone, no nasal
bridge and no chin — only a smooth radial slab.

So the contract is written in terms of the PLANES and LANDMARKS a
face actually has, and the builder is required to hit them. The
measurements below are read off the tracked PRIMARY concept sheet
(`assets/reference/lord-beeruz/...09_58_36 PM.png`) as PROPORTIONS and
re-expressed as original geometry: the sheet supplies the art
direction (regal lean cosmic Sphynx: inverted-triangle face, wide
cheekbones, small muzzle, huge upright ears), never traced anatomy.
No protected Beerus facial identity is reproduced.

THE READ THE CONTRACT ENCODES

  - an INVERTED TRIANGLE face: widest at the cheekbones, narrowing
    hard to a small muzzle and a defined chin;
  - a tall elegant cranium, NOT a ball;
  - large almond eyes with a strong outer-upward slant;
  - a narrow nasal bridge running down to a small feline nose;
  - a short muzzle that still clearly PROJECTS, flanked by real
    whisker-pad masses;
  - a visible mandibular line, jaw angle and chin;
  - ears nearly as tall as the skull, broad at the root, tapering to
    a point and flared slightly outward.
"""

from __future__ import annotations

ANATOMY_VERSION = "feline-anatomy-1.0.0"
MILESTONE = "LB-2R2"
REFERENCE = ("assets/reference/lord-beeruz/"
             "ChatGPT Image Aug 25, 2026, 09_58_36 PM.png")
REFERENCE_SHA256 = ("a3fe17f08a18e0435b25213ff3daea7a81093d00"
                    "acb8f43e66d8055406add27d")
REFERENCE_ROLE = ("PRIMARY MODELING / CHARACTER SHEET — used for "
                  "PROPORTION direction only; shapes are original")

# ---------------------------------------------------------------------------
# THE REGION FILES — per-region parameter ownership (AF-RC1)
#
# The anatomy used to be one block of numbers in this module. AF-RC1
# dispatches PARALLEL regional correction workers (cranium / orbital /
# nose-muzzle / jaw-chin / ears / neck), and if they all had to edit
# this file the concurrency would be a fiction: every worker would
# collide with every other on the same lines.
#
# So the numbers live in `data/feline/<region>.json`, one file per
# region, and this module reassembles them into exactly the same
# module-level names it always exposed. Nothing that imports
# `feline_anatomy` changes, and no consumer needs to know the split
# happened.
#
#   data/feline/common.json        the lateral stations and the level
#                                  order — shared by every section, so
#                                  NOT region-owned: the Avatar Lead
#                                  edits it, never a regional worker
#   data/feline/cranium.json       forehead, cranium, crown
#   data/feline/orbital.json       midface, eye, brow + EYE
#   data/feline/nose_muzzle.json   muzzle, nose_tip, nose_root + NOSE
#   data/feline/jaw_chin.json      jaw_base, jaw_angle, chin,
#                                  lip_lower, mouth + JAW, MOUTH
#   data/feline/ears.json          EAR
#   data/feline/neck.json          weld, throat + NECK
#
# THIS IS AN ARCHITECTURE-ONLY TRANSFORMATION. It moved no number and
# changed no geometry: `tests/unit/v2/test_feline_anatomy_regions.py`
# pins the assembled avatar's geometry hash, this module's `report()`
# digest and the 84 self-checks against the pre-split values. JSON is
# safe to round-trip through because Python serialises a float as the
# shortest string that reads back as the identical double — a property
# the test suite verifies rather than assumes.
# ---------------------------------------------------------------------------

import json as _json
import os as _os
from pathlib import Path as _Path

CANONICAL_REGION_DIR = (_Path(__file__).resolve().parent / "data"
                        / "feline")

#: A CANDIDATE region set may be supplied through this variable. That
#: is how AF-RC1 evaluates a regional correction: a challenger writes
#: its own copy of the region files into its own namespace, changes
#: only the file it owns, and builds against that — without ever
#: writing into the canonical set. Unset (the normal case) means the
#: canonical directory, so nothing about a default build depends on the
#: environment.
REGION_DIR_ENV = "AF_RC1_FELINE_REGION_DIR"
REGION_DIR = _Path(_os.environ.get(REGION_DIR_ENV)
                   or CANONICAL_REGION_DIR)
USING_CANDIDATE_REGIONS = (
    REGION_DIR.resolve() != CANONICAL_REGION_DIR.resolve())

#: Region file -> what a worker owning it may change. Order is the
#: assembly order and is part of the contract: LEVEL_ORDER comes from
#: common.json, so a region file cannot reorder the head by accident.
REGION_FILES = ("neck", "jaw_chin", "nose_muzzle", "orbital",
                "cranium", "ears")


def _load_region(name: str) -> dict:
    path = REGION_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"anatomy region file {path} is missing; the contract "
            f"cannot be assembled without every region")
    return _json.loads(path.read_text(encoding="utf-8"))


def load_regions() -> dict:
    """Every region file, keyed by region name."""
    return {name: _load_region(name) for name in REGION_FILES}


_COMMON = _json.loads(
    (REGION_DIR / "common.json").read_text(encoding="utf-8"))
_REGIONS = load_regions()

# ---------------------------------------------------------------------------
# Assembled contract. These names, and their values, are exactly what
# this module exposed before the split.
# ---------------------------------------------------------------------------

STATIONS = tuple(_COMMON["stations"])
STATION_T = dict(_COMMON["station_t"])
LEVEL_ORDER = tuple(_COMMON["level_order"])

#: Which region file owns each level — the map a correction worker
#: needs in order to know which file is its own.
LEVEL_OWNER = {level: name for name in REGION_FILES
               for level in _REGIONS[name]["levels"]}
LANDMARK_OWNER = {key: name for name in REGION_FILES
                  for key in _REGIONS[name]["landmarks"]}
TARGET_OWNER = {key: name for name in REGION_FILES
                for key in _REGIONS[name]["targets"]}

_levels: dict = {}
_sections: dict = {}
_landmarks: dict = {}
_targets: dict = {}
for _name in REGION_FILES:
    _region = _REGIONS[_name]
    for _key, _value in _region["levels"].items():
        if _key in _levels:
            raise ValueError(
                f"level {_key!r} is owned by two region files")
        _levels[_key] = _value
    for _key, _rows in _region["sections"].items():
        _sections[_key] = [tuple(pair) for pair in _rows]
    for _key, _value in _region["landmarks"].items():
        if _key in _landmarks:
            raise ValueError(
                f"landmark set {_key!r} is owned by two region files")
        _landmarks[_key] = dict(_value)
    for _key, _value in _region["targets"].items():
        if _key in _targets:
            raise ValueError(
                f"target {_key!r} is owned by two region files")
        _targets[_key] = tuple(_value)

# LEVELS and SECTIONS are ordered by LEVEL_ORDER, not by which region
# file happened to be read first: the vertical order of the head is a
# property of the head, not of the file layout.
LEVELS = {name: _levels[name] for name in LEVEL_ORDER}
SECTIONS = {name: _sections[name] for name in LEVEL_ORDER
            if name in _sections}
TARGETS = dict(_targets)

EYE = _landmarks["EYE"]
NOSE = _landmarks["NOSE"]
MOUTH = _landmarks["MOUTH"]
JAW = _landmarks["JAW"]
EAR = _landmarks["EAR"]
NECK = _landmarks["NECK"]

_missing = [name for name in LEVEL_ORDER if name not in LEVELS]
if _missing:
    raise ValueError(
        f"the region files do not cover level(s) {_missing}; every "
        f"level in LEVEL_ORDER must be owned by exactly one region")


def head_height() -> float:
    return LEVELS["crown"] - LEVELS["jaw_base"]


def report() -> dict:
    """The versioned anatomy-target document (Agent A's deliverable)."""
    return {
        "version": ANATOMY_VERSION,
        "milestone": MILESTONE,
        "reference": {"path": REFERENCE, "sha256": REFERENCE_SHA256,
                      "role": REFERENCE_ROLE,
                      "usage": "PROPORTION DIRECTION ONLY — shapes are "
                               "original; no protected Beerus facial "
                               "identity is reproduced"},
        "frame": {"origin": "neck-interface centroid", "up": "+z",
                  "forward": "-y", "left": "+x"},
        "levels_m": dict(LEVELS),
        "stations": list(STATIONS),
        "station_t": dict(STATION_T),
        "cross_sections": {name: [list(pair) for pair in row]
                           for name, row in SECTIONS.items()},
        "eye": dict(EYE),
        "nose": dict(NOSE),
        "mouth": dict(MOUTH),
        "jaw": dict(JAW),
        "ear": dict(EAR),
        "neck": dict(NECK),
        "targets": {k: list(v) for k, v in TARGETS.items()},
        "derived": {
            "head_height_m": round(head_height(), 6),
            "cheek_half_width_m": SECTIONS["midface"][5][0],
            "jaw_half_width_m": SECTIONS["jaw_angle"][5][0],
            "cheek_to_jaw_ratio": round(
                SECTIONS["midface"][5][0]
                / SECTIONS["jaw_angle"][5][0], 4),
            "ear_height_over_head": round(
                EAR["height"] / head_height(), 4),
        },
        "rejected_architectures": {
            "feline-head-1.0.0": "REJECTED — capsule skull, face "
                                 "pasted on the front, rabbit ears",
            "feline-head-1.1.0": "REJECTED — proportions corrected but "
                                 "elliptical cross-sections cannot "
                                 "produce facial planes; read as a "
                                 "blunt pig/bat creature with no chin, "
                                 "slit eyes and blocky ears",
        },
        "why_planes": "an ellipse has no brow, cheekbone, nasal bridge "
                      "or chin. 2.0.0 lofts authored anatomical "
                      "cross-sections through named lateral stations "
                      "so those planes exist by construction",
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
    # the inverted triangle is the defining read: cheeks wider than jaw
    ratio = SECTIONS["midface"][5][0] / SECTIONS["jaw_angle"][5][0]
    lo, hi = TARGETS["cheek_to_jaw_ratio"]
    check("inverted_triangle_face", lo <= ratio <= hi,
          f"{lo}..{hi}", round(ratio, 4))
    # the muzzle must be much narrower than the cheeks
    muzzle_ratio = (SECTIONS["muzzle"][3][0]
                    / SECTIONS["midface"][5][0])
    check("muzzle_narrower_than_face", muzzle_ratio <= 0.70, "<= 0.70",
          round(muzzle_ratio, 4))
    # The chin must be a VISIBLE body: it projects forward of the jaw
    # below it. (It is NOT compared to the mouth: in feline anatomy
    # the mouth sits tucked under a muzzle that projects further than
    # either, so a chin-vs-mouth test would demand a human profile.)
    chin_over_jaw = (SECTIONS["jaw_angle"][0][1]
                     - SECTIONS["chin"][0][1])
    lo, hi = TARGETS["chin_projection_mm"]
    check("chin_projects_beyond_the_jaw",
          lo <= chin_over_jaw * 1000.0 <= hi,
          f"{lo}..{hi} mm forward of the jaw angle",
          round(chin_over_jaw * 1000.0, 2))
    # the nasal bridge must be narrow
    check("narrow_nasal_bridge",
          SECTIONS["nose_root"][1][0] <= 0.014, "<= 0.014",
          SECTIONS["nose_root"][1][0])
    # ears must rival the skull in height
    lo, hi = TARGETS["ear_height_over_skull"]
    over = EAR["height"] / head_height()
    check("ears_rival_the_skull", lo <= over <= hi, f"{lo}..{hi}",
          round(over, 4))
    check("eye_slant_present", EYE["slant_deg"] >= 10.0, ">= 10",
          EYE["slant_deg"])
    check("eye_aperture_large",
          EYE["aperture_width"] * 1000.0
          >= TARGETS["eye_aperture_width_mm"][0],
          f">= {TARGETS['eye_aperture_width_mm'][0]}",
          EYE["aperture_width"] * 1000.0)
    return checks
