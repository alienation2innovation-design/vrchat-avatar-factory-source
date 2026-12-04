"""How much room the digits have at REST, and what that does NOT license.

`test_deformation_bisect_live` pins WHICH sub-operation folded the
surface. `docs/ARM-HAND-DEFORMATION-BISECT.md` then lists "open the
Little/Middle rest clearance, which Wave 0 already measured at 2.35mm
against a 5mm allowance" as one of three routes a repair lane might
cost.

These tests carry the measurement that answers it, and the answer is
NO. Two claims, and every assertion here is a piece of one of them:

    THE 2.35mm IS A WEB NUMBER, NOT A DIGIT NUMBER. It sits within
    0.05 of the digit ROOTS. Cut past the roots and the same pair
    reads 6.04mm and the left/right asymmetry that makes the right
    hand look defective collapses from 1.76mm to 0.07mm.

    WIDENING THE GAP IS MEASURABLY NOT THE VARIABLE. The rolled-back
    build has 1.4x-2.7x MORE Little/Middle rest clearance than the
    master and interpenetrates; the master and `c12_no_wrist` have
    the LEAST and interpenetrate nowhere. Across this lineage
    clearance and interpenetration are ANTI-correlated.

WHY THAT IS WORTH A TEST AND NOT ONLY A PARAGRAPH. Widening the rest
gap so a digit closing along the WRONG axis stops colliding would
move the crossing count without touching the mechanism, and would
leave a hand whose Little finger still sweeps across the palm --
silently, and now under a green gate. A future session reading only
"2.35mm against a 5mm allowance" would reach for exactly that. These
numbers are here so it cannot.

UNLIKE the bisect tests, NOTHING HERE NEEDS BLENDER. The instrument's
output is committed at `docs/rest-digit-clearance.json`, so the
assertions run in the fast suite. The arithmetic that produced it is
exercised separately against a synthetic two-digit hand, where the
expected gap is known by construction.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from blender_scripts.authoring.motion import rest_clearance as rc
from factory.motion import topology

REPO_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = REPO_ROOT / "docs" / "rest-digit-clearance.json"

#: The five blends measured, by the sha256 prefix each was hashed to
#: before its numbers were believed. Named so an assertion failure
#: says WHICH build moved.
MASTER = "b8f1ac698a6b"          # 0.9.0 lord-zyvrax-1.0.0-pc-repaired
NO_WRIST = "cdf29d03f56e"        # 4.2.0-c12-bisect/c12_no_wrist
C12_FULL = "70a7abffcdad"        # 4.1.0-pc-meshfix/c12_arm_structure
PROMOTED = "9fae9b36c7b0"        # 1.7.0-pc-wave3/c15_solved, rolled back
CORRECTED = "675ee50d2332"       # 0.9.0-pc-corrected

#: The builds that elect Z for Little and score 0 cross-digit
#: intersections in every pose, per the bisect table.
CORRECT_AXIS = (MASTER, NO_WRIST, CORRECTED)

CUTS = ("uncut", "past_root", "distal")

#: Permanent four-digit contract. Ring is never present.
DIGITS = ("Index", "Little", "Middle", "Thumb")


# --------------------------------------------------------------- #
# The arithmetic, against a hand whose answer is known by hand.
# --------------------------------------------------------------- #

def _synthetic():
    """Two parallel digits 20mm apart, with ONE close pair below the
    roots -- the shape of the real finding, at numbers set by hand.

    Digit A runs +Z from the origin, digit B runs +Z from x=+0.020.
    Both carry a vertex at fraction -0.1, one at +0.2 and one at
    +0.6. The only close pair is the one BELOW the roots, 1mm apart,
    which is what a web is.
    """
    axis = {"A": (0.0, 0.0, 1.0), "B": (0.0, 0.0, 1.0)}
    root = {"A": (0.0, 0.0, 0.0), "B": (0.020, 0.0, 0.0)}
    length = {"A": 0.050, "B": 0.050}
    positions = {
        0: (0.0, 0.0, -0.005),      # A, fraction -0.1
        1: (0.0, 0.0, 0.010),       # A, fraction  0.2
        2: (0.0, 0.0, 0.030),       # A, fraction  0.6
        3: (0.001, 0.0, -0.005),    # B, fraction -0.1, 1mm from vertex 0
        4: (0.020, 0.0, 0.010),     # B, fraction  0.2
        5: (0.020, 0.0, 0.030),     # B, fraction  0.6
    }
    vertices = {"A": [0, 1, 2], "B": [3, 4, 5]}
    return positions, vertices, axis, root, length


def test_fraction_and_radius_are_the_digits_own_frame():
    positions, _, axis, root, length = _synthetic()
    assert rc._fraction(positions[2], root["A"], axis["A"],
                        length["A"]) == pytest.approx(0.6)
    assert rc._fraction(positions[0], root["A"], axis["A"],
                        length["A"]) == pytest.approx(-0.1)
    # vertex 4 is on B's own axis, so its radius about B is zero...
    assert rc._radial(positions[4], root["B"],
                      axis["B"]) == pytest.approx(0.0, abs=1e-12)
    # ...and 20mm about A's.
    assert rc._radial(positions[4], root["A"],
                      axis["A"]) == pytest.approx(0.020)


def test_the_cut_is_what_moves_the_number_not_the_geometry():
    """The whole argument of this lane, on a hand built to show it."""
    positions, vertices, axis, root, length = _synthetic()
    gaps = rc._pair_gaps(positions, vertices, axis, root, length)
    row = gaps["A + B"]

    # Through the web, the pair reads 1mm and looks alarming.
    assert row["uncut"]["gap_mm"] == pytest.approx(1.0, abs=1e-6)
    assert row["uncut"]["at"]["A"]["fraction_along_digit"] < 0.0
    assert row["uncut"]["at"]["B"]["fraction_along_digit"] < 0.0

    # Past the roots it is 20mm, and at the gate's cut it is still
    # 20mm. Nothing about the digits changed.
    assert row["past_root"]["gap_mm"] == pytest.approx(20.0, abs=1e-6)
    assert row["distal"]["gap_mm"] == pytest.approx(20.0, abs=1e-6)
    assert row["distal"]["at"]["A"]["fraction_along_digit"] >= (
        topology.DISTAL_FRACTION)


def test_eligibility_shrinks_with_the_cut_and_is_reported():
    positions, vertices, axis, root, length = _synthetic()
    row = rc._pair_gaps(positions, vertices, axis, root,
                        length)["A + B"]
    assert row["uncut"]["eligible_vertices"] == {"A": 3, "B": 3}
    assert row["past_root"]["eligible_vertices"] == {"A": 2, "B": 2}
    assert row["distal"]["eligible_vertices"] == {"A": 1, "B": 1}


def test_opposite_hands_are_not_a_pair():
    positions, vertices, axis, root, length = _synthetic()
    vertices = {"LeftA": vertices["A"], "RightB": vertices["B"]}
    for mapping in (axis, root, length):
        mapping["LeftA"] = mapping.pop("A")
        mapping["RightB"] = mapping.pop("B")
    assert rc._pair_gaps(positions, vertices, axis, root,
                         length) == {}


def test_axis_separation_is_the_bones_not_the_skin():
    _, _, axis, root, length = _synthetic()
    found = rc._axis_separation(axis, root, length)["A + B"]
    assert found["min_axis_separation_mm"] == pytest.approx(20.0,
                                                            abs=1e-6)


def test_digit_shape_counts_only_distal_vertices():
    positions, vertices, axis, root, length = _synthetic()
    shape = rc._digit_shape(positions, vertices, axis, root, length)
    assert shape["A"]["vertices"] == 3
    assert shape["A"]["distal_vertices"] == 1
    assert shape["A"]["length_mm"] == pytest.approx(50.0)


def test_uncut_excludes_nothing():
    """`UNCUT` is a sentinel, not a threshold, and must never gate."""
    assert rc.UNCUT < -1.0e6
    assert dict(rc.CUTS)["distal"] == topology.DISTAL_FRACTION
    assert dict(rc.CUTS)["past_root"] == 0.0


# --------------------------------------------------------------- #
# The measurement, pinned.
# --------------------------------------------------------------- #

@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def builds(evidence):
    return {build["sha256"][:12]: build for build in evidence["builds"]}


def _gap(build, side, left, right, cut):
    return build["pair_gaps_mm"][f"{side}{left} + {side}{right}"][cut][
        "gap_mm"]


def test_the_five_blends_are_the_ones_named(evidence, builds):
    assert evidence["probe"] == "rest_clearance"
    assert evidence["avatar_id"] == "lord-zyvrax"
    assert evidence["distal_fraction"] == topology.DISTAL_FRACTION
    assert set(builds) == {MASTER, NO_WRIST, C12_FULL, PROMOTED,
                           CORRECTED}


def test_four_digits_per_hand_and_no_cross_hand_pair(builds):
    expected = {
        f"{side}{a} + {side}{b}"
        for side in ("Left", "Right")
        for i, a in enumerate(DIGITS) for b in DIGITS[i + 1:]}
    assert len(expected) == 12
    for sha, build in builds.items():
        assert set(build["pair_gaps_mm"]) == expected, sha
        assert set(build["digit_shape"]) == {
            f"{side}{d}" for side in ("Left", "Right") for d in DIGITS}
        assert not [k for k in build["pair_gaps_mm"] if "Ring" in k]


def test_wave_zero_reproduces_to_four_decimals(builds):
    """2.35mm and 4.11mm, from a different instrument on a later day."""
    master = builds[MASTER]
    assert _gap(master, "Right", "Little", "Middle",
                "uncut") == pytest.approx(2.3502, abs=5e-5)
    assert _gap(master, "Left", "Little", "Middle",
                "uncut") == pytest.approx(4.1096, abs=5e-5)


def test_little_middle_is_the_global_minimum_everywhere(builds):
    """Every build, every cut, both hands -- no other pair is ever it."""
    for sha, build in builds.items():
        for cut in CUTS:
            scored = [(row[cut]["gap_mm"], name)
                      for name, row in build["pair_gaps_mm"].items()
                      if row[cut]["gap_mm"] is not None]
            _, name = min(scored)
            assert name in ("LeftLittle + LeftMiddle",
                            "RightLittle + RightMiddle"), (sha, cut)


def test_the_235_sits_in_the_web_not_on_the_fingers(builds):
    """It is where the number was taken, not how close the digits are."""
    at = builds[MASTER]["pair_gaps_mm"][
        "RightLittle + RightMiddle"]["uncut"]["at"]
    for key, where in at.items():
        assert abs(where["fraction_along_digit"]) <= 0.05, key


def test_past_the_roots_the_hands_agree_and_the_asymmetry_is_web(builds):
    master = builds[MASTER]
    uncut = abs(_gap(master, "Left", "Little", "Middle", "uncut")
                - _gap(master, "Right", "Little", "Middle", "uncut"))
    past = abs(_gap(master, "Left", "Little", "Middle", "past_root")
               - _gap(master, "Right", "Little", "Middle", "past_root"))
    assert uncut == pytest.approx(1.7594, abs=5e-4)
    assert past == pytest.approx(0.0683, abs=5e-4)
    assert past < uncut / 10.0


def test_the_tight_pair_is_tight_because_the_BONES_are_closer(builds):
    """Axis separation, not fat geometry -- so it is anatomy."""
    master = builds[MASTER]
    sep = master["axis_separation"]
    little_middle = sep["RightLittle + RightMiddle"][
        "min_axis_separation_mm"]
    index_middle = sep["RightIndex + RightMiddle"][
        "min_axis_separation_mm"]
    assert little_middle == pytest.approx(29.6553, abs=5e-4)
    assert index_middle == pytest.approx(34.1538, abs=5e-4)

    shape = master["digit_shape"]
    radii_lm = (shape["RightLittle"]["distal_radius_mean_mm"]
                + shape["RightMiddle"]["distal_radius_mean_mm"])
    radii_im = (shape["RightIndex"]["distal_radius_mean_mm"]
                + shape["RightMiddle"]["distal_radius_mean_mm"])
    # The digits are the same thickness within a third of a
    # millimetre; the axes are four and a half apart.
    assert abs(radii_lm - radii_im) < 0.35
    assert index_middle - little_middle == pytest.approx(4.4985,
                                                         abs=1e-3)


def test_the_skeleton_is_mirror_symmetric_even_where_the_mesh_is_not(
        builds):
    for sha, build in builds.items():
        sep = build["axis_separation"]
        for i, a in enumerate(DIGITS):
            for b in DIGITS[i + 1:]:
                left = sep[f"Left{a} + Left{b}"][
                    "min_axis_separation_mm"]
                right = sep[f"Right{a} + Right{b}"][
                    "min_axis_separation_mm"]
                assert left == pytest.approx(right, abs=1e-3), (
                    sha, a, b)


def test_c12s_rotation_does_not_move_the_bones_closer(builds):
    """It rotates both digits of a pair together."""
    for sha in (NO_WRIST, C12_FULL):
        for name, found in builds[MASTER]["axis_separation"].items():
            assert builds[sha]["axis_separation"][name][
                "min_axis_separation_mm"] == pytest.approx(
                    found["min_axis_separation_mm"], abs=1e-3), (
                        sha, name)


def test_c12_no_wrist_has_the_masters_rest_geometry(builds):
    """The build that crosses NOWHERE has the master's clearance --
    including the 2.35mm. Clearance is not the variable."""
    for name, row in builds[MASTER]["pair_gaps_mm"].items():
        other = builds[NO_WRIST]["pair_gaps_mm"][name]
        for cut in CUTS:
            if row[cut]["gap_mm"] is None:
                assert other[cut]["gap_mm"] is None, (name, cut)
                continue
            assert other[cut]["gap_mm"] == pytest.approx(
                row[cut]["gap_mm"], abs=1e-3), (name, cut)


def test_the_build_that_collides_has_the_MOST_room(builds):
    """The refutation of 'open the clearance', stated as an assertion.

    `9fae9b36c7b0` is the promoted build that was rolled back as
    visibly deformed, with 2 cross-digit intersections at 2.79941mm.
    It has strictly MORE Little/Middle rest clearance than the master
    at every cut on both hands.
    """
    for side in ("Left", "Right"):
        for cut in CUTS:
            master = _gap(builds[MASTER], side, "Little", "Middle", cut)
            promoted = _gap(builds[PROMOTED], side, "Little", "Middle",
                            cut)
            assert promoted > master * 1.4, (side, cut, master,
                                             promoted)


def test_more_room_survives_normalising_away_the_hands_growth(builds):
    """c13 lengthens the hand; the sign does not change."""
    for side in ("Left", "Right"):
        for cut in CUTS:
            master = (_gap(builds[MASTER], side, "Little", "Middle", cut)
                      / builds[MASTER]["digit_shape"][
                          f"{side}Middle"]["length_mm"])
            promoted = (_gap(builds[PROMOTED], side, "Little", "Middle",
                             cut)
                        / builds[PROMOTED]["digit_shape"][
                            f"{side}Middle"]["length_mm"])
            assert promoted > master, (side, cut, master, promoted)


def test_a_correct_axis_closes_inside_the_masters_clearance(builds):
    """The sufficiency baseline the repair lanes can actually use.

    All three correct-axis builds score 0 cross-digit intersections in
    every pose (see `test_deformation_bisect_live`), and all three sit
    at the SAME minimum. So 2.35mm at the web and 8.39mm at the distal
    cut are enough -- a candidate that has to widen this to pass is
    telling you its axis is still wrong.
    """
    for sha in CORRECT_AXIS:
        assert _gap(builds[sha], "Right", "Little", "Middle",
                    "uncut") == pytest.approx(2.3502, abs=1e-3), sha
        assert _gap(builds[sha], "Right", "Little", "Middle",
                    "distal") == pytest.approx(8.3914, abs=1e-3), sha


def test_the_gate_cannot_see_the_thumb_at_its_own_cut(builds):
    """Recorded, not gated: 0 thumb vertices past DISTAL_FRACTION."""
    for sha, build in builds.items():
        for side in ("Left", "Right"):
            assert build["digit_shape"][f"{side}Thumb"][
                "distal_vertices"] == 0, sha
            for other in ("Index", "Little", "Middle"):
                name = " + ".join(sorted(
                    [f"{side}{other}", f"{side}Thumb"]))
                assert build["pair_gaps_mm"][name]["distal"][
                    "gap_mm"] is None, (sha, name)
