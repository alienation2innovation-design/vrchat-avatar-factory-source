"""Bound-mode elbow sign AND magnitude come from ONE signed hinge flexion.

The completed hinge-bound sweep (face-finish-hinge-bound-20261001T0658) recorded `arm.overhead:Right` with `elbow_signed_flexion_deg = -0.00001` and sign -1 but
`elbow_bend_deg = 0.01978`: the sign came from the hinge plane and the magnitude from the legacy 3D deviation (carrying angle plus one float32 unit, acos(1 - 2^-24) =
0.0197823 degrees), so the unchanged gate read 0.01978 degrees "the wrong way". These tests fix the composition; they do not add a tolerance, a zero policy or an interval
engine. A tiny negative stays tiny and visible, a genuine reverse stays a failure, and the inverted real hinge still fails at its true size.
"""
from __future__ import annotations

import copy
import inspect
import math

import pytest

from blender_scripts.authoring.motion import arm_sweep
from factory.motion import elbowhinge as eh
from factory.motion import sweep as sweep_mod
from tests.unit.motion.test_elbow_hinge import LEFT, RIGHT, binding, rotate

CARRYING_DEG = 15.0


def carrying_forearm(reverse_deg, carrying_deg=CARRYING_DEG):
    """Upper=(1,0,0), hinge=(0,0,1): a forearm with an out-of-plane carrying angle and a HINGE flexion of exactly -reverse_deg (the QA host counterexample)."""
    c, s, e = math.cos(math.radians(carrying_deg)), math.sin(math.radians(carrying_deg)), math.radians(reverse_deg)
    return (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (c * math.cos(e), -c * math.sin(e), s)


@pytest.mark.parametrize("reverse_deg", [0.00001, 0.001, 1.0, 30.0])
def test_a_reverse_flexion_with_a_carrying_angle_is_scored_at_its_hinge_size_not_the_3d_deviation(reverse_deg):
    upper, hinge, fore = carrying_forearm(reverse_deg)
    fields = eh.elbow_fields(upper, fore, hinge)
    assert fields["elbow_bend_sign"] == -1
    assert fields["elbow_bend_deg"] == pytest.approx(reverse_deg, abs=1e-5), "the magnitude is the HINGE flexion"
    assert fields["elbow_total_deviation_deg"] > 14.9, "the carrying angle is kept, separately"
    assert fields["elbow_signed_flexion_deg"] == pytest.approx(-reverse_deg, abs=1e-5)
    assert fields["elbow_bend_sign_inverted_control"] == 1


def test_the_old_composition_would_have_reported_the_carrying_angle_as_the_backward_bend():
    """Guards the fixture: sign from the hinge plane x magnitude from the 3D deviation reads ~15 degrees for a -0.001 degree reverse."""
    upper, hinge, fore = carrying_forearm(0.001)
    fields = eh.elbow_fields(upper, fore, hinge)
    old_magnitude = fields["elbow_total_deviation_deg"]
    assert old_magnitude == pytest.approx(15.0, abs=0.01) and fields["elbow_bend_deg"] == pytest.approx(0.001, abs=1e-5)


def test_one_float32_unit_of_acos_roundoff_is_not_carried_into_the_new_metric():
    """acos(1 - 2^-24) from perfectly collinear float32 vectors is 0.0197823 degrees; the double atan2 metric on collinear segments is exactly zero."""
    assert math.degrees(math.acos(1.0 - 2.0 ** -24)) == pytest.approx(0.019782341029446364)
    for u in ((0.3, 0.4, 0.5), (0.5744497375661685, 0.03780324060868829, -0.8176664442238301)):
        fields = eh.elbow_fields(u, [x * 0.8 for x in u], LEFT["hinge"])
        assert fields["elbow_total_deviation_deg"] == pytest.approx(0.0, abs=1e-9) and fields["elbow_bend_deg"] == pytest.approx(0.0, abs=1e-9)
        assert fields["elbow_bend_sign"] == 1, "a straight chain is not a reverse bend"


def test_a_tiny_negative_reading_is_retained_honestly_not_rounded_to_zero_or_inflated():
    upper, hinge, fore = carrying_forearm(0.00001)
    fields = eh.elbow_fields(upper, fore, hinge)
    assert fields["elbow_bend_sign"] == -1 and fields["elbow_bend_deg"] == pytest.approx(0.00001, abs=1e-6)
    assert fields["elbow_raw"]["signed_flexion_deg"] == pytest.approx(-0.00001, rel=1e-3), "the unrounded double value travels with the reading"


# ------------------------------------------------------------------ the real hinges, both sides, through the unchanged reducer and the control
@pytest.mark.parametrize("row", [LEFT, RIGHT], ids=["Left", "Right"])
def test_real_anterior_flexion_scores_positive_at_its_size_and_the_inverted_hinge_fails_at_the_same_size(row):
    upper, hinge = row["upper_direction"], row["hinge"]
    for degrees in (15.0, 45.0, 90.0, 135.0):
        fore = rotate(upper, hinge, degrees)
        real = eh.elbow_fields(upper, fore, hinge)
        assert real["elbow_bend_sign"] == 1 and real["elbow_bend_deg"] == pytest.approx(degrees, abs=1e-4)
        assert real["elbow_bend_sign_inverted_control"] == -1
        wrong = eh.elbow_fields(upper, fore, [-x for x in hinge])
        assert wrong["elbow_bend_sign"] == -1 and wrong["elbow_bend_deg"] == pytest.approx(degrees, abs=1e-4), "the inverted real hinge fails at its true size"


def _samples(row_by_side, degrees_list, reverse=False):
    out = []
    for pose, degrees in degrees_list:
        for side, row in row_by_side.items():
            hinge = [-x for x in row["hinge"]] if reverse else row["hinge"]
            fore = rotate(row["upper_direction"], row["hinge"], degrees)
            sample = {"pose": pose, "side": side, "wrist": [0.5 if side == "Left" else -0.5, 0.0, 1.4], "chain_intact": True, "twist_fraction": 0.0}
            sample.update(eh.elbow_fields(row["upper_direction"], fore, hinge))
            out.append(sample)
    return out


def test_the_unchanged_reducer_and_the_control_read_the_same_metric():
    poses = [("arm.rest", 10.0), ("arm.elbow_90", 90.0), ("arm.elbow_135", 135.0)]
    good = _samples({"Left": LEFT, "Right": RIGHT}, poses)
    facts = sweep_mod.analyse_arm_sweep(good, 0, 1.6, 1.74)
    assert facts["worst_backward_elbow_deg"] == 0.0 and facts["backward_elbow_poses"] == []
    summary = arm_sweep.hinge_facts(binding(), good)
    assert summary["real_wrong_way_deg"] == 0.0 and summary["wrong_way_rows"] == []
    assert summary["inverted_control_wrong_way_deg"] == pytest.approx(135.0, abs=1e-3), "the control reads the 135 degree flexion, not a 3D-deviation figure"
    inverted = _samples({"Left": LEFT, "Right": RIGHT}, poses, reverse=True)
    bad = sweep_mod.analyse_arm_sweep(inverted, 0, 1.6, 1.74)
    assert bad["worst_backward_elbow_deg"] == pytest.approx(135.0, abs=1e-3) and len(bad["backward_elbow_poses"]) == 6


def test_a_genuine_small_reverse_with_a_carrying_angle_still_fails_the_unchanged_gate_at_its_own_size():
    upper, hinge, fore = carrying_forearm(0.001)
    sample = {"pose": "arm.forward", "side": "Left", "wrist": [0.5, 0.0, 1.4], "chain_intact": True}
    sample.update(eh.elbow_fields(upper, fore, hinge))
    facts = sweep_mod.analyse_arm_sweep([sample], 0, 1.6, 1.74)
    assert 0.0 < facts["worst_backward_elbow_deg"] == pytest.approx(0.001, abs=1e-5) and facts["backward_elbow_poses"] == ["arm.forward:Left"]
    rows = arm_sweep.hinge_facts(binding(), [dict(sample, elbow_bend_sign_inverted_control=-1)])["wrong_way_rows"]
    assert rows and rows[0]["signed_flexion_deg"] == pytest.approx(-0.001, abs=1e-5) and rows[0]["total_deviation_deg"] > 14.9


def test_the_raw_unrounded_inputs_travel_with_the_reading():
    upper, hinge, fore = carrying_forearm(0.001)
    raw = eh.elbow_fields(upper, fore, hinge)["elbow_raw"]
    assert raw["upper_dir"] == list(upper) and raw["fore_dir"] == list(fore) and raw["hinge"] == list(hinge)
    assert raw["signed_flexion_deg"] != round(raw["signed_flexion_deg"], 5), "unrounded double, not the 5 dp record value"


def test_degenerate_geometry_is_refused_not_turned_into_zero():
    for upper, fore in (((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0)), ((1.0, 0.0, 0.0), (float("nan"), 0.0, 0.0))):
        with pytest.raises(eh.HingeBindingError):
            eh.elbow_fields(upper, fore, (0.0, 0.0, 1.0))


# ------------------------------------------------------------------ the Blender-side composition (structural: Blender is not run here)
def test_bound_sample_pose_takes_sign_and_magnitude_from_the_same_reading_in_double_arithmetic():
    sample_src = inspect.getsource(arm_sweep.sample_pose)
    assert "sample.update(bound)" in sample_src and "bound = _bound_elbow_fields(" in sample_src and 'sign = bound[1]' not in sample_src
    fields_src = inspect.getsource(arm_sweep._bound_elbow_fields)
    assert "elbowhinge.elbow_fields(upper_dir, fore_dir, hinge)" in fields_src and "math.acos(" not in fields_src
    dir_src = inspect.getsource(arm_sweep._world_dir)
    assert "float(t) - float(h)" in dir_src and "float(matrix[row][col])" in dir_src, "endpoints are converted to double BEFORE subtraction and rotation"
    helpers = inspect.getsource(eh.elbow_fields) + inspect.getsource(eh.total_deviation_deg)
    assert "math.acos(" not in helpers and "math.atan2(" in helpers


# ------------------------------------------------------------------ computational precision: no rounding between the reading and the gate
def test_a_true_two_micro_degree_reverse_survives_every_stage_to_the_unchanged_gate_and_the_control():
    """Review witness: sign used the raw signed value (-2e-6 < -1e-6 epsilon -> -1) while the magnitude, the reducer and the summary rounded to 5 dp, so the gate read
    0.0 and passed a reverse bend. Every computational value is now full precision; only the `*_display` values are rounded."""
    assert round(2e-6, 5) == 0.0, "the rounding that used to erase it"
    upper, hinge, fore = carrying_forearm(2e-6)
    fields = eh.elbow_fields(upper, fore, hinge)
    assert fields["elbow_bend_sign"] == -1 and fields["elbow_bend_deg"] == pytest.approx(2e-6, rel=1e-3) and fields["elbow_bend_deg"] != 0.0
    assert fields["elbow_signed_flexion_deg"] == pytest.approx(-2e-6, rel=1e-3)
    assert fields["elbow_bend_deg_display"] == 0.0 and fields["elbow_signed_flexion_deg_display"] == 0.0, "presentation values are separately labelled and may round"
    sample = {"pose": "arm.overhead", "side": "Right", "wrist": [-0.5, 0.0, 1.4], "chain_intact": True}
    sample.update(fields)
    facts = sweep_mod.analyse_arm_sweep([sample], 0, 1.6, 1.74)               # the ACTUAL reducer
    assert facts["worst_backward_elbow_deg"] > 0.0 and facts["worst_backward_elbow_deg"] == pytest.approx(2e-6, rel=1e-3)
    assert facts["backward_elbow_poses"] == ["arm.overhead:Right"]
    summary = arm_sweep.hinge_facts(binding(), [dict(sample, elbow_bend_sign_inverted_control=-1)])
    assert summary["real_wrong_way_deg"] == pytest.approx(2e-6, rel=1e-3) and summary["wrong_way_rows"][0]["signed_flexion_deg"] == pytest.approx(-2e-6, rel=1e-3)
    assert summary["signed_flexion_deg_range"][0] == pytest.approx(-2e-6, rel=1e-3)


def test_the_inverse_control_keeps_a_two_micro_degree_flexion_at_full_precision():
    """A forward flexion of 2e-6 degrees about the real hinge: the inverted control reads it as a reverse of the same size, not 0."""
    row = LEFT
    fore = rotate(row["upper_direction"], row["hinge"], 2e-6)
    sample = {"pose": "arm.rest", "side": "Left", "wrist": [0.5, 0.0, 1.4], "chain_intact": True}
    sample.update(eh.elbow_fields(row["upper_direction"], fore, row["hinge"]))
    assert sample["elbow_bend_sign"] == 1 and sample["elbow_bend_sign_inverted_control"] == -1
    out = arm_sweep.hinge_facts(binding(), [sample])
    assert out["inverted_control_wrong_way_deg"] == pytest.approx(2e-6, rel=1e-3) and out["control_discriminates"] is True and out["real_wrong_way_deg"] == 0.0


def test_no_computational_elbow_value_is_rounded_between_the_reading_and_the_gate():
    import re
    for fn in (eh.elbow_fields, arm_sweep.hinge_facts):
        src = inspect.getsource(fn)
        code = [line for line in src.splitlines() if "round(" in line]
        assert all("_display" in line for line in code), (fn.__name__, code)
    reducer = inspect.getsource(sweep_mod.analyse_arm_sweep)
    block = reducer[reducer.index('facts["worst_backward_elbow_deg"]'):reducer.index('facts["backward_elbow_poses"]')]
    assert "round(" not in block and not re.search(r"round\(", block)
    assert eh.SIGN_EPS_DEG == 1e-6, "the sign epsilon is unchanged"


# ------------------------------------------------------------------ through the ACTUAL gate at the tiny cases (reviewer witness: -2e-6, -4.9e-6, -1.1e-6)
@pytest.mark.parametrize("reverse_deg", [2e-6, 4.9e-6, 1.1e-6, 1e-5])
def test_the_actual_gate_fails_tiny_reverse_bends_and_keeps_the_exact_value_in_its_evidence(reverse_deg):
    from factory.motion import gates
    upper, hinge, fore = carrying_forearm(reverse_deg)
    reverse = {"pose": "arm.overhead", "side": "Right", "wrist": [-0.5, 0.0, 1.4], "chain_intact": True}
    reverse.update(eh.elbow_fields(upper, fore, hinge))
    forward = {"pose": "arm.rest", "side": "Left", "wrist": [0.5, 0.0, 1.4], "chain_intact": True}
    forward.update(eh.elbow_fields(LEFT["upper_direction"], rotate(LEFT["upper_direction"], LEFT["hinge"], 7.0), LEFT["hinge"]))
    facts = sweep_mod.analyse_arm_sweep([reverse, forward], 0, 1.6, 1.74)      # sample_pose -> elbow_fields -> reducer -> gate
    assert reverse["elbow_bend_sign"] == -1 and facts["worst_backward_elbow_deg"] == pytest.approx(reverse_deg, rel=1e-3)
    verdict = gates.GATE_LIBRARY["elbow_bend_direction"].evaluate({"arms": facts})
    assert verdict["status"] == gates.FAIL and verdict["limit"] == 0.0, "the gate fails: threshold unchanged"
    if reverse_deg < 5e-6:
        assert verdict["measured"] == 0.0, "the DISPLAY value rounds to zero; the exact value is beside it"
        assert verdict["measured_exact"] == facts["worst_backward_elbow_deg"] == pytest.approx(reverse_deg, rel=1e-3)
    else:
        assert verdict.get("measured_exact", verdict["measured"]) == pytest.approx(reverse_deg, rel=1e-3)


def test_a_gate_row_without_rounding_loss_is_unchanged_and_a_passing_zero_has_no_extra_field():
    from factory.motion import gates
    gate = gates.GATE_LIBRARY["elbow_bend_direction"]
    assert set(gate.evaluate({"arms": {"worst_backward_elbow_deg": 0.0}})) == {"gate", "status", "measured", "limit", "unit", "describe"}
    big = gate.evaluate({"arms": {"worst_backward_elbow_deg": 125.56547}})
    assert big["status"] == gates.FAIL and "measured_exact" not in big
    assert gate.limit == 0.0
