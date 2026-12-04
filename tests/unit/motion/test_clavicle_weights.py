"""Z4 — the clavicle envelope, proved off Blender.

Everything here runs without `bpy`. The point is that the envelope's
arithmetic — where it reaches, what it refuses, where the surrendered
weight goes and what the gates count — is established before a single
weight is written, and that every refusal is exercised by an instrument
that can also say yes.

THE ONE NUMBER THIS SUITE IS ABOUT. The Z2-A freeze violation's
offending limb weights were 0.0197 and below. `CLEAN_LIMIT` is 0.0015
and the house stray-weight limit is 0.05, so 0.0197 sits 13.1x above the
first and 2.5x below the second: a gate written to either idiom is
wrong, in opposite directions. Several tests below feed exactly 0.0197
through the envelope and require zero, because that is the case the
whole design exists for.
"""
from __future__ import annotations

import math

import pytest

from blender_scripts.authoring.motion import clavicle_weights as cw
from blender_scripts.authoring.motion import region_contract as rc


# The shipped master's own landmarks, quoted from
# `shoulder_candidates.CLAVICLE_ROOT_MM` / `JOINT_MM` so the fixtures
# are the real bone rather than a convenient one.
HEAD = (78.8123, 38.9715, 1197.665)
TAIL = (205.4502, 52.619, 1196.2385)

#: A control measurement in the shape `_bone_reach` produces. The
#: numbers are the shipped master's, from Z3's survey: the arm chain's
#: weight-0.5 floor is LeftUpperArm at z 1133.901.
CONTROL = {
    "floor_z_at_half_mm": 1133.901,
    "floor_z_at_mutable_mm": 1160.0,
    "reach_at_half_mm": 130.0,
    "reach_at_mutable_mm": 60.0,
}


def envelope():
    return cw.derive_envelope("Left", HEAD, TAIL, CONTROL)


# ---------------------------------------------------------------------
# The forbidden operations, refused by name rather than by prose.
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(cw.FORBIDDEN_OPERATIONS))
def test_every_forbidden_operation_is_refused_by_name(name):
    with pytest.raises(cw.ClavicleWeightsError) as excinfo:
        cw.refuse_forbidden_operation(name)
    assert name in str(excinfo.value)


def test_the_operation_this_lane_actually_performs_is_not_refused():
    """A gate that refuses everything has not been tested."""
    assert cw.refuse_forbidden_operation(
        "apply_clavicle_envelope") == "apply_clavicle_envelope"


def test_the_stray_weight_tolerance_refusal_names_all_three_numbers():
    message = cw.FORBIDDEN_OPERATIONS["stray_weight_tolerance"]
    for number in ("0.0015", "0.05", "0.0197", "13.1", "2.5"):
        assert number in message


def test_moving_the_root_is_refused_and_says_whose_axis_it_is():
    message = cw.FORBIDDEN_OPERATIONS["move_the_clavicle_root"]
    assert "ELEVATION" in message
    assert "Z3" in message


# ---------------------------------------------------------------------
# The numbers that bind are inherited, not chosen.
# ---------------------------------------------------------------------


def test_clean_limit_matches_the_pipeline_that_deletes_weights():
    assert cw.CLEAN_LIMIT == 0.0015
    assert cw.SUPPORT_MIN == cw.CLEAN_LIMIT


def test_the_mutable_threshold_is_the_region_contract_s_own():
    assert cw.MUTABLE_LIMB_WEIGHT is rc.MUTABLE_LIMB_WEIGHT
    assert cw.MUTABLE_LIMB_WEIGHT == 0.98


def test_the_mirror_plane_is_x_zero_and_not_a_mean():
    assert cw.MIRROR_PLANE_X == 0.0


def test_this_lane_owns_two_bones_and_the_control_is_everything_else():
    assert cw.clavicle_bones() == ("LeftShoulder", "RightShoulder")
    control = set(cw.control_bones())
    assert control == set(rc.limb_bones()) - set(cw.clavicle_bones())
    assert "LeftUpperArm" in control
    assert "LeftShoulder" not in control
    # 2 sides x (4 stems + 4 digits x 3 joints) = 32, less the
    # two clavicles. Four digits, never five: Ring is absent.
    assert len(control) == 30


# ---------------------------------------------------------------------
# The ramp reaches zero. It does not decay toward it.
# ---------------------------------------------------------------------


def test_smootherstep_is_clamped_and_symmetric():
    assert cw.smootherstep(-1.0) == 0.0
    assert cw.smootherstep(0.0) == 0.0
    assert cw.smootherstep(1.0) == 1.0
    assert cw.smootherstep(2.0) == 1.0
    assert cw.smootherstep(0.5) == pytest.approx(0.5)


def test_the_ramp_returns_exactly_zero_at_and_past_its_boundary():
    """Exactly, not approximately: this is the structural rule."""
    assert cw.ramp(10.0, 10.0, 20.0) == 0.0
    assert cw.ramp(9.0, 10.0, 20.0) == 0.0
    assert cw.ramp(-500.0, 10.0, 20.0) == 0.0
    assert cw.ramp(20.0, 10.0, 20.0) == 1.0
    assert cw.ramp(1e9, 10.0, 20.0) == 1.0


def test_the_ramp_runs_the_other_way_up_too():
    """A radial ramp falls with distance; a floor ramp rises with z."""
    assert cw.ramp(130.0, 130.0, 60.0) == 0.0
    assert cw.ramp(60.0, 130.0, 60.0) == 1.0
    assert 0.0 < cw.ramp(95.0, 130.0, 60.0) < 1.0


def test_segment_distance_clamps_to_the_segment():
    """The same computation as g2_weights.py:118-127, without numpy."""
    along, d, length = cw.segment_distance((0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                                           (10.0, 0.0, 0.0))
    assert (along, d, length) == (0.0, 0.0, 10.0)
    along, d, _ = cw.segment_distance((5.0, 3.0, 0.0), (0.0, 0.0, 0.0),
                                      (10.0, 0.0, 0.0))
    assert along == pytest.approx(5.0)
    assert d == pytest.approx(3.0)
    # Past the tail, the distance is to the TAIL, not to the infinite line.
    along, d, _ = cw.segment_distance((14.0, 3.0, 0.0), (0.0, 0.0, 0.0),
                                      (10.0, 0.0, 0.0))
    assert along == pytest.approx(10.0)
    assert d == pytest.approx(5.0)


def test_a_degenerate_segment_does_not_divide_by_zero():
    along, d, length = cw.segment_distance((3.0, 4.0, 0.0), (0.0, 0.0, 0.0),
                                           (0.0, 0.0, 0.0))
    assert (along, length) == (0.0, 0.0)
    assert d == pytest.approx(5.0)


# ---------------------------------------------------------------------
# The envelope is derived from the control, and refuses a partial one.
# ---------------------------------------------------------------------


def test_the_floor_is_the_control_s_and_the_radii_are_the_contract_s():
    """Two different anchors, because they answer two different
    questions. The floor is a bone-axis question and the control answers
    it; the radial extent at the acromion is not, and it does not."""
    env = envelope()
    assert env["floor_z_zero_mm"] == CONTROL["floor_z_at_half_mm"]
    assert env["floor_z_full_mm"] == CONTROL["floor_z_at_mutable_mm"]
    assert env["r_core_mm"] == pytest.approx(cw._cap_radius_mm())
    assert env["r_outer_mm"] == pytest.approx(cw._capture_radius_mm())
    assert env["midline_x_mm"] == 0.0
    assert env["midline_full_x_mm"] == pytest.approx(abs(HEAD[0]))


def test_the_two_radii_are_read_from_region_contract_not_copied():
    """A copied number drifts silently when the source moves."""
    import inspect

    assert cw._cap_radius_mm() == pytest.approx(1000.0 * inspect.signature(
        rc._cap_set).parameters["radius_m"].default)
    assert cw._capture_radius_mm() == pytest.approx(
        1000.0 * rc.MUTABLE_GEOMETRY["capture_radius_m"])
    assert cw._cap_radius_mm() < cw._capture_radius_mm()


def test_the_control_reach_is_still_measured_and_still_reported():
    """Rejected as the radial anchor, not discarded: it is what sets the
    floor, and it is the evidence for why it is not the radius."""
    env = envelope()
    assert env["control_reach_at_half_mm"] == CONTROL["reach_at_half_mm"]
    assert env["control_reach_at_mutable_mm"] ==         CONTROL["reach_at_mutable_mm"]


def test_the_rejected_radial_derivation_carries_its_measurement():
    """A rejected derivation with a number attached is the only thing
    that stops the next lane trying it again."""
    row = envelope()["rejected_radial_derivation"]
    assert row["measured_consequence"]["vertices_wrongly_excluded"] == 58
    assert row["measured_consequence"]["max_weight_stripped"] ==         pytest.approx(0.47193971)
    assert "130.49" in row["was"]
    assert "acromion" in row["why_it_is_wrong"].lower()


def test_the_deltoid_crest_row_is_inside_the_corrected_envelope():
    """The 58 vertices the rejected derivation would have stripped. Real
    coordinates from the master's own survey."""
    env = envelope()
    for point in ((305.375, 77.964, 1307.842),
                  (302.016, 64.785, 1305.009),
                  (300.934, 88.588, 1313.206)):
        _, d, _ = cw.segment_distance(point, env["head_mm"], env["tail_mm"])
        assert 130.0 < d < 200.0          # outside the old radius, inside now
        assert cw.envelope_factor(point, env) > 0.0


@pytest.mark.parametrize("missing", sorted(cw.CONTROL_KEYS))
def test_a_partial_control_is_refused_rather_than_defaulted(missing):
    """An envelope built from a partial control has a number nobody
    measured in it."""
    control = dict(CONTROL)
    control[missing] = None
    with pytest.raises(cw.ClavicleWeightsError) as excinfo:
        cw.derive_envelope("Left", HEAD, TAIL, control)
    assert missing in str(excinfo.value)


def test_an_unknown_side_is_refused():
    with pytest.raises(cw.ClavicleWeightsError):
        cw.derive_envelope("Middle", HEAD, TAIL, CONTROL)


def test_the_subset_ordering_is_checked_rather_than_assumed():
    """The weight >= 0.98 set is a subset of the weight >= 0.5 set, so
    it cannot reach lower or further. A control that says otherwise is
    a wrong measurement, not a wide envelope."""
    control = dict(CONTROL, floor_z_at_mutable_mm=1000.0)
    with pytest.raises(cw.ClavicleWeightsError):
        cw.derive_envelope("Left", HEAD, TAIL, control)
    control = dict(CONTROL, reach_at_mutable_mm=500.0)
    with pytest.raises(cw.ClavicleWeightsError):
        cw.derive_envelope("Left", HEAD, TAIL, control)


def test_the_two_sides_mirror_their_medial_direction():
    left = cw.derive_envelope("Left", HEAD, TAIL, CONTROL)
    right = cw.derive_envelope("Right", (-HEAD[0], HEAD[1], HEAD[2]),
                               (-TAIL[0], TAIL[1], TAIL[2]), CONTROL)
    assert left["side_sign"] == 1.0
    assert right["side_sign"] == -1.0
    point = (150.0, 45.0, 1200.0)
    mirrored = (-150.0, 45.0, 1200.0)
    assert cw.envelope_factor(point, left) == pytest.approx(
        cw.envelope_factor(mirrored, right))


# ---------------------------------------------------------------------
# THE DEFECT. The measured offenders must fall outside, exactly.
# ---------------------------------------------------------------------


#: The six deepest clavicle-driven vertices Z3 measured on the shipped
#: master, verbatim from `survey_master.json`. Each carries 0.82-0.86 of
#: its weight on the clavicle at hip height.
MEASURED_OFFENDERS = (
    (239.540, 150.273, 986.394),
    (228.009, 131.548, 986.520),
    (159.305, 159.507, 987.775),
    (143.077, 143.702, 988.928),
    (153.462, 150.813, 988.963),
    (188.950, 164.455, 989.260),
)


@pytest.mark.parametrize("point", MEASURED_OFFENDERS)
def test_every_measured_hip_offender_falls_outside_the_envelope(point):
    env = envelope()
    assert cw.envelope_factor(point, env) == 0.0
    assert not cw.inside_envelope(point, env)


@pytest.mark.parametrize("point", MEASURED_OFFENDERS)
def test_a_hip_offender_is_zeroed_and_not_merely_reduced(point):
    """0.82 of a vertex, outside the envelope, becomes exactly 0.0."""
    env = envelope()
    factor = cw.envelope_factor(point, env)
    result = cw.reauthor_vertex(
        {"LeftShoulder": 0.825, "Chest": 0.1, "Hips": 0.05, "Spine": 0.025},
        factor, "LeftShoulder", set(rc.limb_bones()))
    assert result["after"] == 0.0
    assert "LeftShoulder" not in result["weights"]
    assert result["removed"] == pytest.approx(0.825)


def test_the_weight_that_broke_the_z2a_freeze_is_zeroed_not_tolerated():
    """0.0197 is 13.1x above CLEAN_LIMIT and 2.5x below the house 0.05.

    A gate written to either idiom is wrong. The envelope does not read
    the weight at all: it reads WHERE the vertex is.
    """
    env = envelope()
    point = MEASURED_OFFENDERS[0]
    factor = cw.envelope_factor(point, env)
    result = cw.reauthor_vertex({"LeftShoulder": 0.0197, "Chest": 0.9803},
                                factor, "LeftShoulder", set(rc.limb_bones()))
    assert result["after"] == 0.0
    assert result["weights"].get("LeftShoulder") is None
    assert 0.0015 < 0.0197 < 0.05          # the trap, stated in the test


def test_the_shoulder_cap_keeps_its_full_influence():
    """The control shows what right looks like; the strap must not be
    authored so tight that it stops driving the shoulder."""
    env = envelope()
    on_the_bone = tuple((HEAD[i] + TAIL[i]) / 2.0 for i in range(3))
    assert cw.envelope_factor(on_the_bone, env) == 1.0
    just_off = (on_the_bone[0], on_the_bone[1] + 40.0, on_the_bone[2])
    assert cw.envelope_factor(just_off, env) == 1.0


def test_nothing_crosses_the_midline():
    env = envelope()
    assert cw.envelope_factor((0.0, 45.0, 1200.0), env) == 0.0
    assert cw.envelope_factor((-1.0, 45.0, 1200.0), env) == 0.0
    assert cw.envelope_factor((-200.0, 45.0, 1200.0), env) == 0.0


def test_the_floor_is_the_control_s_floor_and_is_hard():
    env = envelope()
    x, y = 150.0, 45.0
    assert cw.envelope_factor((x, y, CONTROL["floor_z_at_half_mm"]), env) == 0
    assert cw.envelope_factor((x, y, CONTROL["floor_z_at_half_mm"] - 0.001),
                              env) == 0.0
    above = cw.envelope_factor(
        (x, y, (CONTROL["floor_z_at_half_mm"]
                + CONTROL["floor_z_at_mutable_mm"]) / 2.0), env)
    assert 0.0 < above < 1.0


def test_the_envelope_is_continuous_across_its_own_boundary():
    """A weight field with a kink turns the shading normals of the row
    of faces that straddles it, and the freeze checks normals."""
    env = envelope()
    x, y = 150.0, 45.0
    zs = [CONTROL["floor_z_at_half_mm"] + i * 0.5 for i in range(60)]
    values = [cw.envelope_factor((x, y, z), env) for z in zs]
    steps = [abs(b - a) for a, b in zip(values, values[1:])]
    assert max(steps) < 0.05
    assert values[0] == 0.0
    assert values[-1] > values[0]


# ---------------------------------------------------------------------
# Where the surrendered weight goes.
# ---------------------------------------------------------------------


LIMB = set(rc.limb_bones())


def test_the_surrendered_share_is_renormalised_not_reassigned():
    """One common scalar per vertex. No bone gains at another's
    expense, and no claim is made about whose influence it "really"
    was."""
    before = {"LeftShoulder": 0.8, "Chest": 0.1, "Hips": 0.05,
              "LeftUpperArm": 0.05}
    result = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)
    assert result["mode"] == cw.RECEIVER_PROPORTIONAL
    after = result["weights"]
    assert "LeftShoulder" not in after
    scales = {n: after[n] / before[n] for n in after}
    assert max(scales.values()) - min(scales.values()) < 1e-12
    assert scales["Chest"] == pytest.approx(1.0 / 0.2)


def test_every_ratio_among_the_remaining_bones_is_preserved_exactly():
    """This is the testable form of 'the arm chain is not re-authored'
    once renormalising is unavoidable."""
    before = {"LeftShoulder": 0.47, "LeftUpperArm": 0.51, "Chest": 0.02}
    after = cw.reauthor_vertex(before, 0.4, "LeftShoulder", LIMB)["weights"]
    assert after["LeftUpperArm"] / after["Chest"] == pytest.approx(
        before["LeftUpperArm"] / before["Chest"])


def test_the_deltoid_cap_s_surrendered_share_does_not_land_on_the_chest():
    """The rejected rule handed cap influence to Chest and demoted 13
    crest vertices out of the mutable region."""
    before = {"LeftShoulder": 0.47, "LeftUpperArm": 0.51, "Chest": 0.02}
    after = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)["weights"]
    assert after["LeftUpperArm"] > 0.9
    assert after["Chest"] < 0.05


def test_the_hip_panel_is_the_case_where_both_rules_agree():
    """Its vertices carry Chest, Hips, LeftShoulder and Spine and no arm
    bone at all, so proportional and torso-first are identical there."""
    before = {"LeftShoulder": 0.825, "Chest": 0.1, "Hips": 0.05,
              "Spine": 0.025}
    after = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)["weights"]
    assert set(after) == {"Chest", "Hips", "Spine"}
    assert after["Chest"] == pytest.approx(1.0 * 0.1 / 0.175)


def test_the_rejected_redistribution_rule_carries_its_measurement():
    row = cw.REDISTRIBUTION_REJECTED
    assert row["measured_consequence"]["mutable_vertices_demoted"] == 13
    assert "Chest" in row["why_it_is_wrong"]
    assert "identical" in row["what_replaced_it"]


def test_the_vertex_total_is_preserved_exactly():
    before = {"LeftShoulder": 0.86, "Chest": 0.09, "Hips": 0.03,
              "Spine": 0.02}
    result = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)
    assert sum(result["weights"].values()) == pytest.approx(
        sum(before.values()))


def test_a_partially_attenuated_vertex_also_keeps_its_total():
    before = {"LeftShoulder": 0.6, "LeftUpperArm": 0.3, "Chest": 0.1}
    result = cw.reauthor_vertex(before, 0.5, "LeftShoulder", LIMB)
    assert result["after"] == pytest.approx(0.3)
    assert sum(result["weights"].values()) == pytest.approx(1.0)


def test_the_limb_share_is_what_changes_and_that_is_the_point():
    """A limb share of 0.86 put a piece of pelvis into the transition
    buffer with a ~30 mm allowance. Afterwards it is immutable."""
    before = {"LeftShoulder": 0.86, "Chest": 0.09, "Hips": 0.03,
              "Spine": 0.02}
    share_before, _ = rc.limb_weight(before, LIMB)
    assert rc.classify_region(share_before, False) == rc.BUFFER
    after = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)["weights"]
    share_after, _ = rc.limb_weight(after, LIMB)
    assert share_after == 0.0
    assert rc.classify_region(share_after, False) == rc.IMMUTABLE


def test_a_vertex_on_the_arm_hands_its_share_back_to_the_arm():
    before = {"LeftShoulder": 0.5, "LeftUpperArm": 0.5}
    result = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)
    assert result["mode"] == cw.RECEIVER_PROPORTIONAL
    assert result["weights"]["LeftUpperArm"] == pytest.approx(1.0)
    assert result["to_limb"] == pytest.approx(0.5)
    assert result["to_other"] == pytest.approx(0.0)


def test_the_split_is_reported_but_steers_nothing():
    before = {"LeftShoulder": 0.5, "LeftUpperArm": 0.25, "Chest": 0.25}
    result = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)
    assert result["to_limb"] == pytest.approx(0.25)
    assert result["to_other"] == pytest.approx(0.25)
    blind = cw.reauthor_vertex(before, 0.0, "LeftShoulder")
    assert blind["weights"] == result["weights"]


def test_an_authored_tail_under_the_cleanup_floor_is_driven_to_zero():
    """A tail the cleanup would delete is not the field that was
    authored. `vertex_group_clean(0.0015)` runs after authoring."""
    before = {"LeftShoulder": 0.01, "Chest": 0.99}
    result = cw.reauthor_vertex(before, 0.1, "LeftShoulder", LIMB)
    assert 0.01 * 0.1 < cw.CLEAN_LIMIT
    assert result["after"] == 0.0
    assert "LeftShoulder" not in result["weights"]


def test_a_tail_above_the_cleanup_floor_survives_as_authored():
    before = {"LeftShoulder": 0.5, "Chest": 0.5}
    result = cw.reauthor_vertex(before, 0.5, "LeftShoulder", LIMB)
    assert result["after"] == pytest.approx(0.25)
    assert result["removed"] == pytest.approx(0.25)


def test_a_factor_of_one_changes_nothing_at_all():
    before = {"LeftShoulder": 0.7, "Chest": 0.3}
    result = cw.reauthor_vertex(before, 1.0, "LeftShoulder", LIMB)
    assert result["changed"] is False
    assert result["weights"] == before


def test_a_vertex_without_the_bone_is_untouched():
    before = {"Chest": 1.0}
    result = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)
    assert result["weights"] == before
    assert result["changed"] is False


def test_the_influence_count_can_only_fall():
    """No group membership is created, so vertex_group_limit_total(4)
    cannot be violated by this edit."""
    before = {"LeftShoulder": 0.4, "Chest": 0.3, "Hips": 0.2, "Spine": 0.1}
    after = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)["weights"]
    assert len(after) < len(before)
    assert set(after) <= set(before)


# ---------------------------------------------------------------------
# THE THREE NAMES FOR ONE FACT.
# ---------------------------------------------------------------------


def test_all_three_producer_key_names_are_read():
    assert set(cw.UNWEIGHTED_KEYS) == {
        "vertices_with_zero_influence", "zero_influence_vertices",
        "unweighted_vertices"}


@pytest.mark.parametrize("key", sorted(cw.UNWEIGHTED_KEYS))
def test_one_producer_alone_is_enough_to_measure(key):
    assert cw.read_unweighted({key: 0})["verdict"] == "PASS"
    assert cw.read_unweighted({key: 3})["verdict"] == "FAIL"


def test_a_missing_fact_is_unmeasured_and_never_a_zero():
    """`Gate.evaluate` returns UNMEASURED for a missing key rather than
    FAIL, which is how a gate wired to one name looks live while never
    running."""
    row = cw.read_unweighted({"something_else": 0})
    assert row["verdict"] == "UNMEASURED"
    assert row["value"] is None
    assert sorted(row["names_missing"]) == sorted(cw.UNWEIGHTED_KEYS)


def test_producers_that_disagree_fail_rather_than_one_being_preferred():
    row = cw.read_unweighted({"unweighted_vertices": 0,
                              "zero_influence_vertices": 4})
    assert row["verdict"] == "FAIL"
    assert row["value"] is None
    assert len(row["names_seen"]) == 2


def test_producers_that_agree_report_the_agreed_value():
    row = cw.read_unweighted({k: 0 for k in cw.UNWEIGHTED_KEYS})
    assert row["verdict"] == "PASS"
    assert row["value"] == 0
    assert row["names_missing"] == []


# ---------------------------------------------------------------------
# The envelope gate: the only number in it is zero.
# ---------------------------------------------------------------------


def test_the_envelope_gate_passes_only_on_an_empty_list():
    assert cw.envelope_gate([])["verdict"] == "PASS"
    assert cw.envelope_gate([])["max_weight_outside"] == 0.0


def test_one_violation_of_any_size_fails_the_envelope_gate():
    """Not a small weight -- none."""
    gate = cw.envelope_gate([{"vertex": 1, "weight": 0.0016,
                              "region": rc.IMMUTABLE}])
    assert gate["verdict"] == "FAIL"
    assert gate["violations"] == 1
    assert gate["limit"] == 0
    assert gate["absolute"] is True


def test_immutable_offenders_are_not_crowded_out_by_buffer_ones():
    """Z2-A lost every immutable violation off the end of a list that
    196 buffer violations filled. Reported PER REGION."""
    rows = [{"vertex": i, "weight": 0.9, "region": rc.BUFFER}
            for i in range(200)]
    rows.append({"vertex": 9999, "weight": 0.0197, "region": rc.IMMUTABLE})
    gate = cw.envelope_gate(rows, max_identities=8)
    assert gate["by_region"][rc.IMMUTABLE]["violations"] == 1
    identities = [v["vertex"]
                  for v in gate["by_region"][rc.IMMUTABLE]["vertices"]]
    assert identities == [9999]
    assert len(gate["by_region"][rc.BUFFER]["vertices"]) == 8


def test_the_gate_explains_why_zero_and_not_a_tolerance():
    why = cw.envelope_gate([])["why_zero_and_not_a_tolerance"]
    for number in ("0.0015", "0.05", "0.0197", "13.1", "2.5"):
        assert number in why


# ---------------------------------------------------------------------
# The reach table and the control measurement.
# ---------------------------------------------------------------------


def test_reach_row_reports_nothing_rather_than_zero_when_empty():
    row = cw.reach_row([], [], cw.HALF_WEIGHT, [])
    assert row["vertices"] == 0
    assert row["z_min_mm"] is None
    assert row["max_perpendicular_mm"] is None


def test_reach_row_reads_only_the_vertices_at_or_above_the_threshold():
    zs = [1000.0, 1200.0, 1300.0]
    ds = [500.0, 10.0, 20.0]
    ws = [0.4, 0.99, 0.6]
    half = cw.reach_row(zs, ds, cw.HALF_WEIGHT, ws)
    assert half["vertices"] == 2
    assert half["z_min_mm"] == 1200.0
    assert half["max_perpendicular_mm"] == 20.0
    mutable = cw.reach_row(zs, ds, cw.MUTABLE_LIMB_WEIGHT, ws)
    assert mutable["vertices"] == 1
    assert mutable["z_min_mm"] == 1200.0
    assert mutable["max_perpendicular_mm"] == 10.0


def test_the_control_takes_the_lowest_floor_and_the_widest_reach():
    rows = {
        "LeftUpperArm": {"half": cw.reach_row([1133.9], [130.0], 0.5, [0.9]),
                         "mutable": cw.reach_row([1160.0], [60.0], 0.98,
                                                 [0.99])},
        "LeftHand": {"half": cw.reach_row([1167.3], [40.0], 0.5, [0.9]),
                     "mutable": cw.reach_row([1170.0], [20.0], 0.98,
                                             [0.99])},
    }
    control = cw.control_from_rows(rows)
    assert control["floor_z_at_half_mm"] == 1133.9
    assert control["floor_z_at_mutable_mm"] == 1160.0
    assert control["reach_at_half_mm"] == 130.0
    assert control["reach_at_mutable_mm"] == 60.0
    assert control["bones"] == ["LeftHand", "LeftUpperArm"]


def test_a_bone_that_reaches_nowhere_contributes_nothing_not_a_zero():
    """A bone with no vertices at a threshold has no reach to compare,
    and folding it in as a zero would drag the floor to the ground."""
    rows = {
        "LeftUpperArm": {"half": cw.reach_row([1133.9], [130.0], 0.5, [0.9]),
                         "mutable": cw.reach_row([1160.0], [60.0], 0.98,
                                                 [0.99])},
        "LeftThumbDistal": {"half": cw.reach_row([], [], 0.5, []),
                            "mutable": cw.reach_row([], [], 0.98, [])},
    }
    control = cw.control_from_rows(rows)
    assert control["floor_z_at_half_mm"] == 1133.9
    assert control["reach_at_half_mm"] == 130.0


def test_a_control_that_measured_nothing_yields_no_envelope():
    control = cw.control_from_rows({})
    with pytest.raises(cw.ClavicleWeightsError):
        cw.derive_envelope("Left", HEAD, TAIL, control)


# ---------------------------------------------------------------------
# The mirror.
# ---------------------------------------------------------------------


def test_the_renaming_is_an_involution_and_leaves_centre_bones_alone():
    assert cw.mirror_name("LeftShoulder") == "RightShoulder"
    assert cw.mirror_name("RightShoulder") == "LeftShoulder"
    assert cw.mirror_name(cw.mirror_name("LeftIndexProximal")) == \
        "LeftIndexProximal"
    assert cw.mirror_name("Chest") == "Chest"
    assert cw.mirror_name("Hips") == "Hips"


def test_a_matched_support_set_reports_no_mismatch():
    here = {"LeftShoulder": 0.4}
    there = {"RightShoulder": 0.35}
    assert cw.mirror_support_mismatches(here, there,
                                        ["LeftShoulder"]) == []


def test_support_is_presence_and_not_magnitude():
    """A support-set mismatch needs no tolerance; a magnitude does, and
    that one stays observational."""
    here = {"LeftShoulder": 0.9}
    there = {"RightShoulder": 0.0016}
    assert cw.mirror_support_mismatches(here, there, ["LeftShoulder"]) == []
    there = {"RightShoulder": 0.0014}
    rows = cw.mirror_support_mismatches(here, there, ["LeftShoulder"])
    assert len(rows) == 1
    assert rows[0]["supported_here"] is True
    assert rows[0]["supported_there"] is False


def test_the_magnitude_check_carries_no_limit():
    row = cw.mirror_worst({"LeftShoulder": 0.9}, {"RightShoulder": 0.1},
                          ["LeftShoulder"])
    assert row["worst"] == pytest.approx(0.8)
    assert row["limit"] is None
    assert row["provisional"] is True


def test_the_residual_reports_its_own_shape_and_never_a_verdict():
    row = cw.quantiles([1.0, 2.0, 3.0, 4.0, 100.0])
    assert row["samples"] == 5
    assert row["max_mm"] == 100.0
    assert "verdict" not in row
    empty = cw.quantiles([])
    assert empty["samples"] == 0
    assert empty["median_mm"] is None


# ---------------------------------------------------------------------
# The freeze, read for an edit that IS a weight edit.
# ---------------------------------------------------------------------


def _freeze(**overrides):
    checks = {name: {"pass": True} for name in cw.MUST_BE_CLEAN}
    checks["vertex_groups"] = {"pass": False, "violations": 335}
    checks["weight_explainability"] = {"signal_only": True, "unexplained": 0}
    checks.update(overrides)
    return {"verdict": "FAIL", "checks": checks}


def test_a_weight_edit_is_declared_rather_than_suppressed():
    row = cw.freeze_with_declared_edit(_freeze())
    assert row["verdict"] == "DECLARED_EDIT"
    assert row["declared_edit_check"] == "vertex_groups"
    assert row["declared_edit_present"] is True
    assert row["other_checks_clean"] is True
    assert row["raw_verdict"] == "FAIL"


@pytest.mark.parametrize("check", cw.MUST_BE_CLEAN)
def test_any_other_check_failing_is_still_a_fail(check):
    """Nothing is relaxed. The declared edit covers ONE check."""
    row = cw.freeze_with_declared_edit(
        _freeze(**{check: {"pass": False, "violations": 1}}))
    assert row["verdict"] == "FAIL"
    assert row["unclean_checks"] == [check]


def test_a_missing_check_is_a_fail_and_not_a_pass():
    freeze = _freeze()
    del freeze["checks"]["normals"]
    row = cw.freeze_with_declared_edit(freeze)
    assert row["verdict"] == "FAIL"
    assert row["missing_checks"] == ["normals"]


def test_the_positions_check_is_in_the_set_that_must_be_clean():
    """This edit moves no vertex. If a position changed, something else
    happened."""
    assert "positions" in cw.MUST_BE_CLEAN
    assert "shape_keys" in cw.MUST_BE_CLEAN
    assert "normals" in cw.MUST_BE_CLEAN
    assert cw.DECLARED_EDIT_CHECK not in cw.MUST_BE_CLEAN


def test_explainability_is_never_read_as_a_verdict():
    row = cw.freeze_with_declared_edit(_freeze())
    assert row["explainability_is_signal_only"] is True


# ---------------------------------------------------------------------
# The arm band floor is Z3's, unchanged, so the tables are comparable.
# ---------------------------------------------------------------------


def test_the_arm_band_floor_is_z3_s_own_and_not_a_second_instrument():
    from blender_scripts.authoring.motion import shoulder_candidates as sc

    assert cw.ARM_BAND_FLOOR_MM == pytest.approx(
        sc.JOINT_MM[2] - sc.ARM_BAND_HALF_MM)
    assert cw.ARM_BAND_FLOOR_MM == pytest.approx(1076.2385)


def test_every_measured_offender_sits_below_the_arm_band():
    """The 171 + 164 the brief quotes are below this line; the control
    chain has zero there."""
    for point in MEASURED_OFFENDERS:
        assert point[2] < cw.ARM_BAND_FLOOR_MM


def test_the_control_floor_clears_the_arm_band_by_a_measured_margin():
    """The envelope's floor is the control's floor, and the control's
    floor is well above the band criterion 10 is read at -- so the
    result is not a near miss."""
    assert CONTROL["floor_z_at_half_mm"] > cw.ARM_BAND_FLOOR_MM
    assert CONTROL["floor_z_at_half_mm"] - cw.ARM_BAND_FLOOR_MM > 50.0


def test_the_envelope_cannot_reach_the_hips_by_geometry_alone():
    """Independent of any weight: the deepest offender is further from
    the clavicle segment than the envelope's own outer radius."""
    env = envelope()
    for point in MEASURED_OFFENDERS:
        _, d, _ = cw.segment_distance(point, env["head_mm"], env["tail_mm"])
        assert d > env["r_outer_mm"]
        assert math.isfinite(d)


# ---------------------------------------------------------------------
# THE SUBJECT HAS TWO REST SHAPES AND THEY DISAGREE BY 13.388 mm.
# ---------------------------------------------------------------------


def test_the_frame_rule_is_conservative_and_never_strips_on_one_frame():
    """A vertex loses its clavicle weight only when it is outside in
    EVERY rest frame the file carries."""
    env = envelope()
    inside = (150.0, 45.0, 1200.0)
    outside = MEASURED_OFFENDERS[0]
    assert cw.envelope_factor(inside, env) > 0.0
    assert cw.envelope_factor(outside, env) == 0.0
    assert cw.envelope_factor_over_frames([inside, outside], env) > 0.0
    assert cw.envelope_factor_over_frames([outside, inside], env) > 0.0


def test_outside_in_every_frame_is_still_exactly_zero():
    env = envelope()
    points = list(MEASURED_OFFENDERS[:2])
    assert cw.envelope_factor_over_frames(points, env) == 0.0


def test_one_frame_alone_behaves_exactly_as_the_single_frame_form():
    env = envelope()
    for point in MEASURED_OFFENDERS + ((150.0, 45.0, 1200.0),):
        assert cw.envelope_factor_over_frames([point], env) == \
            cw.envelope_factor(point, env)


def test_the_13_mm_divergence_cannot_reach_from_the_hips_into_the_strap():
    """The measured base-vs-Basis divergence is 13.388 mm at worst. The
    deepest offender sits 145+ mm below the envelope's floor, so no
    frame difference of that size can move it inside."""
    env = envelope()
    for point in MEASURED_OFFENDERS:
        assert env["floor_z_zero_mm"] - point[2] > 13.388 * 2


def test_a_vertex_s_limb_share_can_only_fall_never_rise():
    """PROVABLE, and it is why this operation can only move a vertex
    TOWARD the immutable region and never away from it. With the total
    preserved and every survivor scaled by one factor,
    (L - c) / (1 - c) <= L for any L <= 1.
    """
    cases = [
        {"LeftShoulder": 0.1, "LeftUpperArm": 0.8, "Chest": 0.1},
        {"LeftShoulder": 0.1, "LeftUpperArm": 0.1, "Chest": 0.8},
        {"LeftShoulder": 0.86, "Chest": 0.09, "Hips": 0.03, "Spine": 0.02},
        {"LeftShoulder": 0.4, "LeftUpperArm": 0.31, "Chest": 0.29},
        {"LeftShoulder": 0.5, "LeftUpperArm": 0.5},
    ]
    for before in cases:
        for factor in (0.0, 0.25, 0.5, 0.9):
            after = cw.reauthor_vertex(before, factor, "LeftShoulder",
                                       LIMB)["weights"]
            share_before, _ = rc.limb_weight(before, LIMB)
            share_after, _ = rc.limb_weight(after, LIMB)
            assert share_after <= share_before + 1e-12


def test_an_individual_arm_weight_may_rise_while_the_limb_share_falls():
    """Measured on the master: LeftUpperArm on vertex 17716 goes 0.3099
    -> 0.5131. That is renormalisation, not the arm gaining reach: the
    vertex's TOTAL limb share falls at the same time."""
    before = {"LeftShoulder": 0.4, "LeftUpperArm": 0.31, "Chest": 0.29}
    after = cw.reauthor_vertex(before, 0.0, "LeftShoulder", LIMB)["weights"]
    assert after["LeftUpperArm"] > before["LeftUpperArm"]
    assert rc.limb_weight(after, LIMB)[0] < rc.limb_weight(before, LIMB)[0]


# ---------------------------------------------------------------------
# A .blend's sha is not an identity; the field's digest is.
# ---------------------------------------------------------------------


def test_the_digest_sees_a_changed_weight():
    a = [{"LeftShoulder": 0.8, "Chest": 0.2}]
    b = [{"LeftShoulder": 0.7, "Chest": 0.3}]
    assert cw.weight_field_digest(a) != cw.weight_field_digest(b)


def test_the_digest_is_stable_under_float32_round_trip():
    """A micron-rounded digest is not robust across float32, and this
    repository has already paid for one that was not."""
    import struct

    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    a = [{"LeftShoulder": 0.8, "Chest": 0.2, "Hips": 0.123456}]
    b = [{k: f32(v) for k, v in a[0].items()}]
    assert cw.weight_field_digest(a) == cw.weight_field_digest(b)


def test_the_digest_ignores_group_order_and_zero_entries():
    a = [{"Chest": 0.2, "LeftShoulder": 0.8}]
    b = [{"LeftShoulder": 0.8, "Chest": 0.2, "Hips": 0.0}]
    assert cw.weight_field_digest(a) == cw.weight_field_digest(b)


def test_the_digest_can_be_scoped_to_the_bones_this_lane_authored():
    a = [{"LeftShoulder": 0.8, "Chest": 0.2}]
    b = [{"LeftShoulder": 0.8, "Chest": 0.9}]
    scope = set(cw.clavicle_bones())
    assert cw.weight_field_digest(a, scope) == cw.weight_field_digest(b, scope)
    assert cw.weight_field_digest(a) != cw.weight_field_digest(b)


def test_a_full_identity_list_is_asked_for_rather_than_a_page():
    """`verify_freeze`'s normals loop BREAKS at max_identities, so a
    count equal to the limit is a ceiling, not a measurement."""
    assert cw.FULL_IDENTITIES > 64
