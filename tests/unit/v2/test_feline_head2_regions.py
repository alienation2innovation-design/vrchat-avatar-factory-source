"""The head-BUILDER knobs are split into per-region files so AF-RC1G
can dispatch parallel regional correction workers without them all
editing one dict.

AF-RC1 already did this for the anatomy CONTRACT
(`data/feline/`, `test_feline_anatomy_regions.py`). This is the other
half: `feline_head2.PARAMS` was one flat dict of builder knobs, and
while it stayed flat five correction lanes could not own disjoint
parameters -- they would all have edited the same eleven lines and the
concurrency would have been a fiction.

This is an ARCHITECTURE-ONLY transformation. Its acceptance is that it
moved no number and changed no geometry, and these tests are what
holds that. The three pinned values below are the same ones
`test_feline_anatomy_regions.py` pins, measured on the pre-split
module at fafa542.
"""

from __future__ import annotations

import hashlib
import json
import struct

import pytest

from builder.v2 import feline_anatomy as fa
from builder.v2 import feline_head2 as fh

#: Measured on the pre-split module. A change to any of these means
#: the split moved something, which is a mission stop condition, not a
#: rounding detail.
PRE_SPLIT_GEOMETRY_HASH = (
    "0023f660397dcf29b2cdb52a0cef26b00c43d91bc6eb4cc0ce64a645fe2f42a0")
PRE_SPLIT_REPORT_DIGEST = (
    "23a79510710262edafb48bcfecd4cb5417252d66e41050a29b219e7341e85068")
PRE_SPLIT_CHECK_COUNT = 84

#: The flat dict as it stood before the split -- keys, values AND
#: order. Written out literally on purpose: it is the independent
#: witness the reassembly is checked against, so it must not be
#: derived from the thing it is checking.
PRE_SPLIT_PARAMS = {
    "width_scale": 1.0,
    "depth_scale": 1.0,
    "height_scale": 1.0,
    "brow_lift": 1.0,
    "cheek_gain": 1.0,
    "muzzle_gain": 1.0,
    "chin_gain": 1.0,
    "eye_gain": 1.0,
    "ear_gain": 1.0,
}

#: Whole-head scales. They act on every row in `build_rows()`, so they
#: are owned by NO region.
SHARED_KNOBS = ("width_scale", "depth_scale", "height_scale")


def _digest(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------
# The acceptance criterion
# ---------------------------------------------------------------------


def test_the_assembled_geometry_is_byte_identical():
    """The headline test. Reorganising builder parameters may not move
    a vertex."""
    from builder.v2 import beeruz_assembly

    avatar = beeruz_assembly.build_beeruz_avatar(head_module=fh)
    payload = {"verts": [[round(c, 9) for c in v]
                         for v in avatar["verts"]],
               "faces": [list(f) for f in avatar["faces"]]}
    assert _digest(payload) == PRE_SPLIT_GEOMETRY_HASH


def test_the_anatomy_contract_report_is_unchanged():
    """This lane touched no anatomy file. Pinned anyway: a builder
    split that somehow perturbed the contract it reads would be just
    as much a stop condition."""
    assert _digest(fa.report()) == PRE_SPLIT_REPORT_DIGEST


def test_the_anatomy_self_checks_are_unchanged():
    checks = fa.validate()
    assert len(checks) == PRE_SPLIT_CHECK_COUNT
    assert [c for c in checks if not c["ok"]] == []


def test_params_is_the_same_dict_it_always_was():
    assert fh.PARAMS == PRE_SPLIT_PARAMS
    assert list(fh.PARAMS) == list(PRE_SPLIT_PARAMS)


def test_every_default_is_the_identical_double():
    """Not `==` on a rounded value -- the identical bit pattern."""
    for knob, value in PRE_SPLIT_PARAMS.items():
        assert struct.pack("d", fh.PARAMS[knob]) == struct.pack(
            "d", value), knob


def test_json_round_trips_the_defaults_exactly():
    """The split is only safe because Python serialises a float as the
    shortest string that reads back as the identical double. Verified,
    not assumed -- including on adversarial bit patterns. Same
    argument `test_feline_anatomy_regions.py` makes, applied to the
    values this lane actually moved into JSON."""
    for value in fh.PARAMS.values():
        assert json.loads(json.dumps(value)) == value

    import random
    rng = random.Random(20260828)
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


def test_every_knob_is_owned_by_exactly_one_file():
    assert set(fh.PARAM_OWNER) == set(PRE_SPLIT_PARAMS)
    assert set(fh.PARAM_ORDER) == set(PRE_SPLIT_PARAMS)


def test_no_knob_is_owned_twice():
    groups = fh.load_param_groups()
    seen = set(fh.SHARED_PARAMS)
    for name, group in groups.items():
        for knob in group["params"]:
            assert knob not in seen, (
                f"knob {knob!r} is owned by more than one group file")
            seen.add(knob)
    assert seen == set(PRE_SPLIT_PARAMS)


def test_the_group_knob_map_partitions_params():
    """Every knob appears exactly once across all groups, and the
    union is exactly PARAMS."""
    flat = [knob for knobs in fh.PARAM_GROUP_KNOBS.values()
            for knob in knobs]
    assert sorted(flat) == sorted(PRE_SPLIT_PARAMS)
    assert len(flat) == len(set(flat))


def test_the_global_scales_are_explicitly_shared_not_region_owned():
    """The one thing this must not do is quietly hand a whole-head
    scale to whichever region file had room for it."""
    assert set(fh.SHARED_PARAMS) == set(SHARED_KNOBS)
    for knob in SHARED_KNOBS:
        assert fh.PARAM_OWNER[knob] == fh.SHARED_PARAM_GROUP
        assert fh.PARAM_OWNER[knob] not in fh.PARAM_FILES
    groups = fh.load_param_groups()
    for name, group in groups.items():
        for knob in SHARED_KNOBS:
            assert knob not in group["params"], (
                f"{knob} must not live in region file {name}")


def test_the_shared_group_is_not_a_region_file():
    assert fh.SHARED_PARAM_GROUP not in fh.PARAM_FILES


def test_an_ownership_map_answers_which_file_is_mine():
    """The question a correction lane actually asks."""
    assert fh.param_file_for("ear_gain").name == "ears.json"
    assert fh.param_file_for("eye_gain").name == "orbital.json"
    assert fh.param_file_for("brow_lift").name == "orbital.json"
    assert fh.param_file_for("muzzle_gain").name == "nose_muzzle.json"
    assert fh.param_file_for("chin_gain").name == "jaw_chin.json"
    assert fh.param_file_for("cheek_gain").name == "jaw_chin.json"
    assert fh.param_file_for("width_scale").name == "common.json"


def test_asking_about_a_knob_that_does_not_exist_is_a_refusal():
    with pytest.raises(fh.FelineHead2Error, match="unknown head"):
        fh.param_file_for("nose_wiggle")


def test_the_six_ownership_groups_are_the_six_anatomy_regions():
    """One region is one lane across BOTH directories: a worker owns
    data/feline/<region>.json and data/feline_head/<region>.json and
    nothing else."""
    assert set(fh.PARAM_FILES) == set(fa.REGION_FILES)
    assert len(fh.PARAM_FILES) == 6


def test_five_regional_lanes_have_disjoint_knob_files():
    """The only thing this lane exists to deliver. Cranium, orbital,
    nose_muzzle, jaw_chin and ears must be able to run at once without
    two of them opening the same file."""
    lanes = ("cranium", "orbital", "nose_muzzle", "jaw_chin", "ears")
    files = [fh.PARAM_DIR / f"{lane}.json" for lane in lanes]
    assert len(set(files)) == len(lanes)
    owned = [set(fh.PARAM_GROUP_KNOBS[lane]) for lane in lanes]
    for i, left in enumerate(owned):
        for right in owned[i + 1:]:
            assert not left & right


def test_the_empty_groups_are_present_and_empty_on_purpose():
    """No knob was invented to fill cranium or neck. The files exist
    as the seam a future correction writes into; inventing a knob that
    does nothing would have been a fake."""
    groups = fh.load_param_groups()
    assert groups["cranium"]["params"] == {}
    assert groups["neck"]["params"] == {}
    assert fh.PARAM_GROUP_KNOBS["cranium"] == ()
    assert fh.PARAM_GROUP_KNOBS["neck"] == ()


def test_every_group_file_is_present():
    groups = fh.load_param_groups()
    assert set(groups) == set(fh.PARAM_FILES)
    for name, group in groups.items():
        assert group["region"] == name
        assert isinstance(group["params"], dict)


def test_a_missing_group_file_is_a_loud_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(fh, "PARAM_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="missing"):
        fh.load_param_groups()


def test_params_order_comes_from_common_not_from_the_file_layout():
    """A group file must not be able to reorder PARAMS by being read
    first."""
    assert list(fh.PARAMS) == list(fh.PARAM_ORDER)
    assert list(fh.PARAM_ORDER) == list(PRE_SPLIT_PARAMS)


def test_the_canonical_directory_is_the_default():
    """Nothing about a default build may depend on the environment."""
    assert fh.PARAM_DIR.resolve() == fh.CANONICAL_PARAM_DIR.resolve()
    assert fh.USING_CANDIDATE_PARAMS is False
    assert fh.CANONICAL_PARAM_DIR.name == "feline_head"


def test_the_builder_knobs_live_beside_but_not_inside_the_anatomy():
    """data/feline/ is the anatomy contract and is owned by a
    completed task. This lane must not have written into it."""
    assert fh.CANONICAL_PARAM_DIR != fa.CANONICAL_REGION_DIR
    assert fa.CANONICAL_REGION_DIR not in \
        fh.CANONICAL_PARAM_DIR.parents
    for path in fa.CANONICAL_REGION_DIR.glob("*.json"):
        assert "shared_params" not in json.loads(
            path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------
# Existing consumers still import and build unchanged
# ---------------------------------------------------------------------


def test_the_public_names_still_exist_with_the_same_types():
    assert isinstance(fh.PARAMS, dict)
    assert isinstance(fh.PARAM_ORDER, tuple)
    assert isinstance(fh.PARAM_FILES, tuple)
    assert isinstance(fh.PARAM_OWNER, dict)
    assert isinstance(fh.SHARED_PARAMS, dict)
    assert fh.FELINE_HEAD2_VERSION == "feline-head-2.0.0"
    assert fh.MERIDIANS == 54


def test_build_head_still_reports_a_flat_params_dict():
    """`factory/rc1/targets.py` reads
    `avatar["head"]["params"]["height_scale"]` and is NOT owned by
    this lane. The split must not have nested that."""
    from builder.v2 import beeruz_assembly

    avatar = beeruz_assembly.build_beeruz_avatar(head_module=fh)
    params = avatar["head"]["params"]
    assert params == PRE_SPLIT_PARAMS
    assert isinstance(params["height_scale"], float)


def test_build_head_still_refuses_an_unknown_knob():
    """The refusal is validated against the reassembled PARAMS, so a
    knob that fell out of a group file would silently become
    'unknown'. That is exactly why PARAMS is pinned above."""
    from builder.v2 import beeruz_assembly

    with pytest.raises(fh.FelineHead2Error, match="unknown head"):
        beeruz_assembly.build_beeruz_avatar(
            head_module=fh, head_params={"not_a_knob": 1.0},
            with_weights=False)


def test_a_regional_override_still_changes_geometry():
    """A knob having moved into a file must not have disconnected it.
    If `ear_gain` no longer does anything, a future ears lane would
    'pass' by having no effect at all."""
    from builder.v2 import beeruz_assembly

    base = beeruz_assembly.build_beeruz_avatar(head_module=fh,
                                               with_weights=False)
    bigger = beeruz_assembly.build_beeruz_avatar(
        head_module=fh, head_params={"ear_gain": 1.2},
        with_weights=False)
    assert base["verts"] != bigger["verts"]


#: Knobs `build_head` accepts that move NO vertex in
#: feline-head-2.0.0. This is PRE-EXISTING -- 2.0.0 declared them and
#: never wired them -- and the split neither caused it nor hid it.
#: It is pinned because it changes what a correction lane can expect:
#: a jaw_chin lane owning only `cheek_gain` and `chin_gain` owns two
#: knobs that currently do nothing, and would otherwise "tune" them
#: for a while before noticing.
INERT_KNOBS = ("brow_lift", "cheek_gain", "muzzle_gain", "chin_gain")
LIVE_KNOBS = ("width_scale", "depth_scale", "height_scale",
              "eye_gain", "ear_gain")


def test_which_knobs_actually_move_geometry_is_pinned():
    from builder.v2 import beeruz_assembly

    assert sorted(INERT_KNOBS + LIVE_KNOBS) == sorted(fh.PARAMS)
    base = beeruz_assembly.build_beeruz_avatar(
        head_module=fh, with_weights=False)["verts"]
    for knob in LIVE_KNOBS:
        moved = beeruz_assembly.build_beeruz_avatar(
            head_module=fh, head_params={knob: 1.2},
            with_weights=False)["verts"]
        assert moved != base, f"{knob} was live and is now inert"
    for knob in INERT_KNOBS:
        same = beeruz_assembly.build_beeruz_avatar(
            head_module=fh, head_params={knob: 1.2},
            with_weights=False)["verts"]
        assert same == base, (
            f"{knob} now moves geometry. That may be correct, but it "
            f"is a GEOMETRY change and this lane is architecture-only")


def test_the_default_build_is_deterministic():
    from builder.v2 import beeruz_assembly

    first = beeruz_assembly.build_beeruz_avatar(head_module=fh,
                                                with_weights=False)
    second = beeruz_assembly.build_beeruz_avatar(head_module=fh,
                                                 with_weights=False)
    assert first["verts"] == second["verts"]
    assert first["faces"] == second["faces"]
