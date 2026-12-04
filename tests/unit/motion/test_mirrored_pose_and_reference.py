"""The arithmetic behind four measurements that were wrong or absent.

Each block here is a defect the recovery wave found by RUNNING the
harness against a real rig for the first time, reduced to the pure
function that decides it. None of these needs Blender, which is the
whole reason the maths lives in `factory.motion.sweep` and only the
posing lives in `blender_scripts`.
"""
from __future__ import annotations

import math

import pytest

from factory.motion import sweep as sweep_mod

#: A left arm bone whose local frame is the identity.
LEFT_IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

#: THE MEASURED CASE. On Lord Zyvrax the two arm bones carry the SAME
#: local rotation -- the sides differ in where they sit, not in how
#: their frames are turned -- and the correspondence that comes out is
#: diag(-1, +1, +1) on every arm bone, measured on the pinned Blender.
#: That diagonal is exactly why driving both sides with the same local
#: X mirrored correctly and the same local Z did not.
RIGHT_SAME_FRAME = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

#: The other clean case: a right bone whose frame is the reflection of
#: the left's. Its correspondence is the identity, and then it is the
#: X rotation that needs its sign flipped instead. Both are cleanly
#: mirrored rigs; neither convention may be assumed.
RIGHT_REFLECTED = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


# --------------------------------------------------------------------
# The mirrored pose
# --------------------------------------------------------------------

@pytest.mark.parametrize("right", [RIGHT_SAME_FRAME,
                                   RIGHT_REFLECTED])
def test_both_mirrored_conventions_read_as_cleanly_mirrored(right):
    correspondence = sweep_mod.mirror_correspondence(
        LEFT_IDENTITY, right, mirror_axis=0)
    assert sweep_mod.is_cleanly_mirrored(correspondence)


def test_the_correspondence_is_the_measured_diagonal():
    """Measured on every one of Lord Zyvrax's arm bones on the pinned
    Blender 4.5.12: diag(-1, +1, +1)."""
    correspondence = sweep_mod.mirror_correspondence(
        LEFT_IDENTITY, RIGHT_SAME_FRAME, mirror_axis=0)
    assert correspondence[0][0] == pytest.approx(-1.0)
    assert correspondence[1][1] == pytest.approx(1.0)
    assert correspondence[2][2] == pytest.approx(1.0)


def test_x_mirrors_to_the_same_pose_and_z_to_the_opposite():
    """The exact asymmetry the 862mm reading came from.

    A rotation reflects to a rotation about the reflected axis by the
    OPPOSITE angle. On this rig the correspondence is negative on X,
    so the two sign flips cancel and an X rotation is unchanged --
    while a Z rotation keeps only the angle flip and is reversed.
    Fourteen poses mirrored correctly by luck and two did not.
    """
    axis_x, degrees_x = sweep_mod.mirror_pose(
        LEFT_IDENTITY, RIGHT_SAME_FRAME, 0, 90.0)
    # (-1, 0, 0) turned -90 IS (+1, 0, 0) turned +90: the same pose,
    # which is why the elbow and forward sweeps never showed this.
    assert axis_x == pytest.approx([-1.0, 0.0, 0.0])
    assert degrees_x == pytest.approx(-90.0)

    axis_z, degrees_z = sweep_mod.mirror_pose(
        LEFT_IDENTITY, RIGHT_SAME_FRAME, 2, 90.0)
    assert axis_z == pytest.approx([0.0, 0.0, 1.0])
    assert degrees_z == pytest.approx(-90.0)


def test_the_other_convention_flips_x_instead():
    """A right bone whose frame is the left's reflection needs the X
    rotation reversed and leaves Z alone -- the opposite of this rig.
    Neither may be hard-coded, which is why it is derived."""
    axis_x, degrees_x = sweep_mod.mirror_pose(
        LEFT_IDENTITY, RIGHT_REFLECTED, 0, 90.0)
    assert axis_x == pytest.approx([1.0, 0.0, 0.0])
    assert degrees_x == pytest.approx(-90.0)


def test_a_rig_that_is_not_cleanly_mirrored_says_so():
    """A 30-degree roll difference is not a mirror, and the report
    must not imply that the two chains were built the same way."""
    angle = math.radians(30.0)
    rolled = [[-math.cos(angle), 0.0, math.sin(angle)],
              [0.0, 1.0, 0.0],
              [math.sin(angle), 0.0, math.cos(angle)]]
    correspondence = sweep_mod.mirror_correspondence(
        LEFT_IDENTITY, rolled, mirror_axis=0)
    assert not sweep_mod.is_cleanly_mirrored(correspondence)


def test_a_degenerate_rest_matrix_refuses_rather_than_guesses():
    flat = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert sweep_mod.mirror_correspondence(LEFT_IDENTITY, flat) is None
    assert sweep_mod.mirror_pose(LEFT_IDENTITY, flat, 0, 90.0) is None
    assert not sweep_mod.is_cleanly_mirrored(None)


# --------------------------------------------------------------------
# Gestures, addressed by POSITION
# --------------------------------------------------------------------

FOUR = ["Thumb", "Index", "Middle", "Little"]
THREE = ["Claw", "Index", "Spur"]


def test_a_fist_closes_every_digit_a_hand_has():
    assert sweep_mod.gesture_closed("fist", FOUR) == FOUR
    assert sweep_mod.gesture_closed("fist", THREE) == THREE


def test_point_extends_the_digit_beside_the_thumb():
    assert sweep_mod.gesture_closed("point", FOUR) == [
        "Thumb", "Middle", "Little"]
    # A three-digit hand still gets a point, and it is not the same
    # digit list -- which is the reason these are positions.
    assert sweep_mod.gesture_closed("point", THREE) == ["Claw", "Spur"]


def test_thumbs_up_extends_the_thumb_position():
    assert sweep_mod.gesture_closed("thumbs_up", FOUR) == [
        "Index", "Middle", "Little"]


def test_rock_n_roll_extends_the_first_and_the_last():
    assert sweep_mod.gesture_closed("rock_n_roll", FOUR) == [
        "Thumb", "Middle"]


def test_neutral_and_open_close_nothing():
    for gesture in ("neutral", "open"):
        assert sweep_mod.gesture_closed(gesture, FOUR) == []


def test_the_plan_covers_every_gesture_on_every_side():
    plan = sweep_mod.gesture_plan(FOUR, ["Left", "Right"])
    assert len(plan) == 2 * len(sweep_mod.VRCHAT_GESTURES)
    for row in plan:
        assert sorted(row["closed"] + row["extended"]) == sorted(FOUR)


# --------------------------------------------------------------------
# The eyes
# --------------------------------------------------------------------

def _survey(**overrides):
    survey = {
        "sides": {
            "Left": {"rest_gaze": {"outward_deg": 8.0},
                     "recession_mm": -0.6667,
                     "eyeball": {"centre_off_pivot_mm": 0.0001,
                                 "triangles": 624},
                     "lid_follow": {
                         "LookUp": {"driven_by_descriptor": True,
                                    "present": True,
                                    "fraction_of_required": 0.9894}}},
            "Right": {"rest_gaze": {"outward_deg": 8.0},
                      "recession_mm": -0.6,
                      "eyeball": {"centre_off_pivot_mm": 0.0001,
                                  "triangles": 624},
                      "lid_follow": {}},
        },
        "gaze_envelope": {
            "Left": {"outward_at_outer_limit_deg": 24.0,
                     "outward_at_inner_limit_deg": -7.0},
            "Right": {"outward_at_outer_limit_deg": 24.0,
                      "outward_at_inner_limit_deg": -7.0},
        },
        "symmetry": {"bone_head_mirror_mm": 0.0},
    }
    survey.update(overrides)
    return survey


def test_the_eye_facts_are_the_ones_the_gates_read():
    facts = sweep_mod.analyse_eye_survey(_survey())
    assert facts["max_rest_outward_deg"] == 8.0
    assert facts["worst_outward_deg"] == 24.0
    assert facts["inner_gaze_deg"] == -7.0
    assert facts["max_pivot_off_centre_mm"] == 0.0001
    assert facts["min_lid_follow_fraction"] == 0.9894
    assert facts["bone_head_mirror_mm"] == 0.0
    assert facts["rest_outward_delta_deg"] == 0.0


def test_a_recession_is_the_WORST_not_the_mean():
    facts = sweep_mod.analyse_eye_survey(_survey())
    assert facts["worst_recession_mm"] == -0.6


def test_lid_follow_nobody_measured_is_absent_not_zero():
    """UNMEASURED is never PASS, and a `min` over an empty list that
    defaulted to 0.0 would be a FAIL nobody measured either."""
    survey = _survey()
    survey["sides"]["Left"]["lid_follow"] = {}
    facts = sweep_mod.analyse_eye_survey(survey)
    assert "min_lid_follow_fraction" not in facts


def test_a_lid_shape_the_descriptor_does_not_drive_is_not_counted():
    """A shape key that exists and is not wired to Eye Look moves
    nothing at runtime, so scoring it would certify a lid that never
    follows."""
    survey = _survey()
    survey["sides"]["Left"]["lid_follow"] = {
        "LookUp": {"driven_by_descriptor": False, "present": True,
                   "fraction_of_required": 0.2}}
    facts = sweep_mod.analyse_eye_survey(survey)
    assert "min_lid_follow_fraction" not in facts


def test_an_empty_survey_produces_no_eye_facts():
    facts = sweep_mod.analyse_eye_survey({})
    for gate_fact in ("max_rest_outward_deg", "worst_outward_deg",
                      "inner_gaze_deg", "worst_recession_mm",
                      "max_pivot_off_centre_mm",
                      "min_lid_follow_fraction",
                      "bone_head_mirror_mm"):
        assert gate_fact not in facts


# --------------------------------------------------------------------
# What a pipeline preserved
# --------------------------------------------------------------------

MASTER = {
    "digit_vertex_counts": {"Left:Index": 109, "Left:Middle": 176},
    "protected_region_triangles": {"all": 3285, "digits": 2037,
                                   "eyes": 1248},
    "visemes": 15,
}


def test_a_master_scored_against_itself_reads_one():
    got = sweep_mod.compare_to_reference(MASTER, MASTER)
    assert got["min_digit_vertex_fraction"] == 1.0
    assert got["protected_triangles_kept_fraction"] == 1.0
    assert got["visemes"] == 15


def test_the_published_quest_tier_still_fails_digit_density():
    """17% of the master's vertices on a digit, which is the reading
    `digit_density` was written for. A gate that has never failed has
    never been tested."""
    derivative = dict(MASTER)
    derivative = {"digit_vertex_counts": {"Left:Index": 23,
                                          "Left:Middle": 30},
                  "protected_region_triangles": {"all": 2148},
                  "visemes": 15}
    got = sweep_mod.compare_to_reference(derivative, MASTER)
    assert got["min_digit_vertex_fraction"] == pytest.approx(0.17045,
                                                             abs=1e-5)
    assert got["min_digit_vertex_fraction"] < 0.40


def test_a_second_unprotected_decimation_pass_still_fails():
    derivative = {"digit_vertex_counts": MASTER["digit_vertex_counts"],
                  "protected_region_triangles": {"all": 2148},
                  "visemes": 15}
    got = sweep_mod.compare_to_reference(derivative, MASTER)
    assert got["protected_triangles_kept_fraction"] < 0.95


def test_a_digit_the_derivative_lost_entirely_is_named():
    derivative = {"digit_vertex_counts": {"Left:Index": 109},
                  "visemes": 15}
    got = sweep_mod.compare_to_reference(derivative, MASTER)
    assert got["digits_absent_from_artefact"] == ["Left:Middle"]


def test_a_welded_pair_of_digits_is_an_unexpected_bridge():
    """A decimator that closes the gap between two fingers creates a
    connection no measurement of one file can find: the question is
    entirely about what CHANGED."""
    got = sweep_mod.new_bridges(
        [["Left:Index", "Left:Middle"], ["Left:Middle", "Left:Little"]],
        [["Left:Index", "Left:Middle"]])
    assert got["unexpected_bridges"] == 1
    # Sorted within the pair as well as across them: a bridge is not
    # a direction, and Middle-Little must not read as a different
    # finding from Little-Middle.
    assert got["unexpected_bridge_pairs"] == [
        ["Left:Little", "Left:Middle"]]


def test_a_master_against_itself_has_no_new_bridges():
    pairs = [["Left:Index", "Left:Middle"]]
    assert sweep_mod.new_bridges(pairs, pairs)["unexpected_bridges"] == 0


def test_a_bridge_the_master_had_and_the_derivative_lost_is_not_new():
    """Losing a connection is a different finding from gaining one,
    and only one of them is what a wearer sees as a webbed hand."""
    got = sweep_mod.new_bridges(
        [], [["Left:Index", "Left:Middle"]])
    assert got["unexpected_bridges"] == 0
    assert got["reference_bridge_count"] == 1
