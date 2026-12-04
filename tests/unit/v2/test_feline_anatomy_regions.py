"""The anatomy contract is split into per-region files so AF-RC1 can
dispatch parallel regional correction workers without them all editing
one module.

This is an ARCHITECTURE-ONLY transformation. Its acceptance is that it
moved no number and changed no geometry, and these tests are what
holds that. The three pinned values below were measured on the
pre-split module at the LB-2R2 WIP checkpoint (bd2f9de).
"""

from __future__ import annotations

import hashlib
import json
import struct

import pytest

from builder.v2 import feline_anatomy as fa

#: Measured on the pre-split module. A change to any of these means
#: the split moved something, which is a stop condition, not a
#: rounding detail.
PRE_SPLIT_GEOMETRY_HASH = (
    "0023f660397dcf29b2cdb52a0cef26b00c43d91bc6eb4cc0ce64a645fe2f42a0")
PRE_SPLIT_REPORT_DIGEST = (
    "23a79510710262edafb48bcfecd4cb5417252d66e41050a29b219e7341e85068")
PRE_SPLIT_CHECK_COUNT = 84


def _digest(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------
# The acceptance criterion
# ---------------------------------------------------------------------


def test_the_assembled_geometry_is_byte_identical():
    """The headline test. Reorganising parameters may not move a
    vertex."""
    from builder.v2 import beeruz_assembly, feline_head2

    avatar = beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2)
    payload = {"verts": [[round(c, 9) for c in v]
                         for v in avatar["verts"]],
               "faces": [list(f) for f in avatar["faces"]]}
    assert _digest(payload) == PRE_SPLIT_GEOMETRY_HASH


def test_the_contract_report_is_unchanged():
    assert _digest(fa.report()) == PRE_SPLIT_REPORT_DIGEST


def test_the_self_checks_are_unchanged():
    checks = fa.validate()
    assert len(checks) == PRE_SPLIT_CHECK_COUNT
    assert [c for c in checks if not c["ok"]] == []


def test_json_round_trips_floats_exactly():
    """The split is only safe because Python serialises a float as the
    shortest string that reads back as the identical double. Verified,
    not assumed — including on adversarial bit patterns."""
    values = []
    for row in fa.SECTIONS.values():
        for pair in row:
            values.extend(pair)
    values.extend(fa.LEVELS.values())
    values.extend(fa.STATION_T.values())
    for landmark in (fa.EYE, fa.NOSE, fa.MOUTH, fa.JAW, fa.EAR):
        values.extend(v for v in landmark.values()
                      if isinstance(v, (int, float)))
    assert values
    for value in values:
        assert json.loads(json.dumps(value)) == value

    import random
    rng = random.Random(20260827)
    for _ in range(5000):
        bits = rng.getrandbits(64)
        candidate = struct.unpack("d", struct.pack("Q", bits))[0]
        if candidate != candidate or candidate in (float("inf"),
                                                   float("-inf")):
            continue
        assert json.loads(json.dumps(candidate)) == candidate


# ---------------------------------------------------------------------
# The partition is complete and disjoint
# ---------------------------------------------------------------------


def test_every_level_is_owned_by_exactly_one_region():
    assert set(fa.LEVEL_OWNER) == set(fa.LEVELS)
    assert set(fa.LEVEL_OWNER) == set(fa.LEVEL_ORDER)


def test_every_landmark_set_is_owned_by_exactly_one_region():
    assert set(fa.LANDMARK_OWNER) == {"EYE", "NOSE", "MOUTH", "JAW",
                                      "EAR", "NECK"}


def test_every_target_is_owned_by_exactly_one_region():
    assert set(fa.TARGET_OWNER) == set(fa.TARGETS)


def test_no_datum_is_owned_twice():
    regions = fa.load_regions()
    for kind in ("levels", "landmarks", "targets"):
        seen = set()
        for name, region in regions.items():
            for key in region[kind]:
                assert key not in seen, (
                    f"{kind} {key!r} is owned by more than one region")
                seen.add(key)


def test_a_region_worker_touches_only_its_own_file():
    """The point of the split: an ear worker must not have to open the
    cranium's numbers."""
    regions = fa.load_regions()
    assert set(regions["ears"]["landmarks"]) == {"EAR"}
    assert set(regions["cranium"]["levels"]) == {"forehead", "cranium",
                                                 "crown"}
    assert not set(regions["ears"]["levels"]) & \
        set(regions["cranium"]["levels"])


def test_every_region_file_is_present():
    regions = fa.load_regions()
    assert set(regions) == set(fa.REGION_FILES)
    assert len(fa.REGION_FILES) == 6


def test_a_missing_region_file_is_a_loud_failure(tmp_path,
                                                 monkeypatch):
    monkeypatch.setattr(fa, "REGION_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="missing"):
        fa.load_regions()


# ---------------------------------------------------------------------
# The assembled surface is the same surface
# ---------------------------------------------------------------------


def test_the_public_names_still_exist_with_the_same_types():
    assert isinstance(fa.LEVELS, dict)
    assert isinstance(fa.SECTIONS, dict)
    assert isinstance(fa.STATIONS, tuple)
    assert isinstance(fa.LEVEL_ORDER, tuple)
    assert isinstance(fa.STATION_T, dict)
    assert isinstance(fa.TARGETS, dict)
    for landmark in (fa.EYE, fa.NOSE, fa.MOUTH, fa.JAW, fa.EAR,
                     fa.NECK):
        assert isinstance(landmark, dict)


def test_levels_are_ordered_by_the_head_not_by_the_file_layout():
    """A region file must not be able to reorder the head by being
    read first."""
    assert list(fa.LEVELS) == list(fa.LEVEL_ORDER)
    assert list(fa.LEVELS.values()) == sorted(fa.LEVELS.values())


def test_sections_follow_the_same_order():
    assert list(fa.SECTIONS) == [name for name in fa.LEVEL_ORDER
                                 if name in fa.SECTIONS]


def test_every_section_row_is_a_tuple_of_pairs():
    for name, row in fa.SECTIONS.items():
        assert len(row) == len(fa.STATIONS), name
        for pair in row:
            assert isinstance(pair, tuple) and len(pair) == 2


def test_only_the_weld_level_has_no_authored_section():
    """Row 0 IS the frozen interface ring, so it is an input, never an
    authored cross-section."""
    assert set(fa.LEVELS) - set(fa.SECTIONS) == {"weld"}


def test_the_stations_are_shared_not_region_owned():
    """Changing a station changes every row, so it belongs to no
    single regional worker."""
    regions = fa.load_regions()
    for region in regions.values():
        assert "stations" not in region
        assert "station_t" not in region


def test_the_version_and_reference_binding_are_unchanged():
    assert fa.ANATOMY_VERSION == "feline-anatomy-1.0.0"
    assert fa.REFERENCE_SHA256 == (
        "a3fe17f08a18e0435b25213ff3daea7a81093d00"
        "acb8f43e66d8055406add27d")
