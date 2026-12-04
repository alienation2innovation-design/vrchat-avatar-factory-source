"""no_webbing: a MEASURED zero-bridge result, a FAILING CONTROL, and
the refusal to pass on absence.

The threshold (0.15) is not touched by any of this. What changed is
what the gate does when the hand has NO bridging face: it used to be
UNMEASURED (no fraction exists), and it now passes only on a counted
zero over a stated, non-empty triangle set.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from factory.motion import certificate as cert
from factory.motion import controls as C
from factory.motion import sweep, topology
from factory.motion.gates import (FAIL, GATE_LIBRARY, PASS, UNMEASURED,
                                  GateSet)

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTROL = json.loads((REPO_ROOT / "tests" / "fixtures" / "motion"
                      / "no-webbing-control.json").read_text("utf-8"))
GATE = GATE_LIBRARY["no_webbing"]
TAG = "synthetic_webbed_index_middle"


def _sample(**kw):
    row = {"digit": "Index", "digits": ["Index", "Middle"]}
    row.update(kw)
    return row


def _demonstrated(engine, gate, controls):
    result = engine(GateSet([gate]), controls)
    rows = result.get("rows") or result.get("gates") or result
    return rows["no_webbing"]["demonstrated"]


# ------------------------------------------------------------ threshold
def test_the_threshold_and_kind_are_unchanged():
    assert GATE.limit == 0.15 and GATE.kind == "le"
    assert GATE.needs == ("hands.worst_bridge_signed_fraction",)


def test_a_contract_override_still_works_and_keeps_the_counted_zero():
    moved = GATE.with_threshold({"limit": 0.30})
    assert moved.limit == 0.30
    assert moved.counted_zero == GATE.counted_zero
    assert moved.evaluate({"hands": {
        "bridge_faces": 0, "bridge_triangles_measured": 10}}
    )["status"] == PASS


# ------------------------------------------------------- the PASS case
def test_a_counted_zero_over_hand_triangles_passes_and_says_why():
    row = GATE.evaluate({"hands": {"bridge_faces": 0,
                                   "bridge_triangles_measured": 3908}})
    assert row["status"] == PASS
    assert row["basis"] == "counted_zero"
    assert row["measured"] is None            # no fraction is claimed
    assert row["counted"] == {"hands.bridge_faces": 0,
                              "hands.bridge_triangles_measured": 3908}


def test_the_sweep_aggregation_carries_the_count_and_the_scan_size():
    facts = sweep.analyse_hand_sweep([
        _sample(bridge_faces=0, bridge_triangles_measured=3908),
        _sample(bridge_faces=0, bridge_triangles_measured=3900)])
    assert facts["bridge_faces"] == 0
    assert facts["bridge_triangles_measured"] == 3900     # the smallest
    assert "worst_bridge_signed_fraction" not in facts    # nothing invented
    assert GATE.evaluate({"hands": facts})["status"] == PASS


# ------------------------------------- absence of data is NOT a pass
@pytest.mark.parametrize("hands", [
    {},                                                    # nothing
    {"bridge_faces": 0},                                   # no scan size
    {"bridge_triangles_measured": 3908},                   # no count
    {"bridge_faces": 0, "bridge_triangles_measured": 0},   # empty set
    {"bridge_faces": None, "bridge_triangles_measured": 5},
    {"bridge_faces": 0, "bridge_triangles_measured": None},
    {"bridge_faces": False, "bridge_triangles_measured": 5},
    {"bridge_faces": 0.0, "bridge_triangles_measured": 5},   # not a count
    {"bridge_faces": 2, "bridge_triangles_measured": 3908},  # bridges, no fraction
])
def test_absence_or_an_unusable_count_stays_unmeasured(hands):
    assert GATE.evaluate({"hands": hands})["status"] == UNMEASURED


def test_a_sweep_with_no_samples_of_the_count_emits_neither_fact():
    facts = sweep.analyse_hand_sweep([_sample(spike_mm=1.0)])
    assert "bridge_faces" not in facts
    assert GATE.evaluate({"hands": facts})["status"] == UNMEASURED


# ------------------------------------------------ the sign still rules
def test_a_real_fraction_is_judged_on_the_fraction_not_the_count():
    behind = {"worst_bridge_signed_fraction": -0.05, "bridge_faces": 3,
              "bridge_triangles_measured": 99}
    up = dict(behind, worst_bridge_signed_fraction=0.4)
    assert GATE.evaluate({"hands": behind})["status"] == PASS
    assert GATE.evaluate({"hands": up})["status"] == FAIL
    both = {"worst_bridge_signed_fraction": 0.4, "bridge_faces": 0,
            "bridge_triangles_measured": 99}
    assert GATE.evaluate({"hands": both})["status"] == FAIL


# ------------------------------------------------- the FAILING CONTROL
def test_the_measured_control_fails_the_gate():
    facts = CONTROL["control_facts"]
    row = GATE.evaluate(facts)
    assert row["status"] == FAIL
    assert row["measured"] == pytest.approx(0.38355)
    assert facts["hands"]["bridge_faces"] == 1


def test_the_gate_names_that_control_at_the_value_it_measured():
    assert CONTROL["control_tag"] == TAG
    assert GATE.fails_on == {TAG: CONTROL["control_facts"]["hands"][
        "worst_bridge_signed_fraction"]}


def test_the_baseline_recorded_beside_the_control_is_a_counted_zero():
    base = CONTROL["baseline_hands"]
    assert base["bridge_faces"] == 0 and base["bridge_triangles_measured"] > 0
    assert GATE.evaluate({"hands": base})["status"] == PASS
    assert (CONTROL["control_facts"]["hands"]["bridge_triangles_measured"]
            == base["bridge_triangles_measured"] + 1)


@pytest.mark.parametrize("engine", [cert.check_negative_controls,
                                    C.check_negative_controls])
def test_the_certificate_demonstrates_the_gate_on_the_control(engine):
    assert _demonstrated(engine, GATE,
                         {TAG: CONTROL["control_facts"]}) is True


def test_a_loosened_gate_stops_demonstrating():
    """If the rule changed so the webbed control passed, the control
    must go red, not stay green."""
    loose = GATE.with_threshold({"limit": 0.9})
    assert _demonstrated(cert.check_negative_controls, loose,
                         {TAG: CONTROL["control_facts"]}) is False


def test_the_control_not_supplied_is_undemonstrated_not_green():
    assert _demonstrated(cert.check_negative_controls, GATE, {}) is False


def test_run_negative_demonstrates_the_named_control():
    control = {"control_id": "no_webbing", "kind": "negative",
               "input": {}, "expect": {}, "why": "web",
               "fails_on": dict(GATE.fails_on)}
    row = C.run_negative(control, {TAG: {"measured": 0.38355,
                                         "fired": True}})
    assert row["demonstrated"] is True


# --------------- the pure-geometry twin of the Blender control
def _web_mesh(fraction_a, fraction_c, length=0.05):
    axis = [0.0, 0.0, 1.0]
    return {"faces": [[0, 1, 2]],
            "positions": {0: [0.0, 0.0, fraction_a * length],
                          1: [0.0, 0.002, fraction_a * length],
                          2: [0.02, 0.0, fraction_c * length]},
            "vertex_digit": {0: "Index", 1: "Index", 2: "Middle"},
            "digit_axis": {"Index": axis, "Middle": axis},
            "digit_root": {"Index": [0, 0, 0], "Middle": [0, 0, 0]},
            "digit_length": {"Index": length, "Middle": length}}


def test_a_mid_finger_index_middle_triangle_is_a_web_a_crotch_is_not():
    for a, c, verdict in ((0.6, 0.5, FAIL), (-0.05, -0.04, PASS)):
        m = _web_mesh(a, c)
        facts = topology.analyse_bridges(
            m["faces"], m["positions"], m["vertex_digit"],
            m["digit_axis"], m["digit_root"], m["digit_length"])
        assert facts["bridge_faces"] == 1
        assert GATE.evaluate({"hands": {
            "worst_bridge_signed_fraction":
                facts["worst_bridge_signed_fraction"]}})["status"] == verdict


# ------------- deform.HandSkin._triangle_facts, the real function
class _V:
    def __init__(self, x, y, z):
        self.v = (float(x), float(y), float(z))

    def __sub__(self, o):
        return _V(*(a - b for a, b in zip(self.v, o.v)))

    def dot(self, o):
        return sum(a * b for a, b in zip(self.v, o.v))

    def cross(self, o):
        (a, b, c), (d, e, f) = self.v, o.v
        return _V(b * f - c * e, c * d - a * f, a * e - b * d)

    @property
    def length(self):
        return self.dot(self) ** 0.5


IDX, MID = ("Left", "Index"), ("Left", "Middle")


def _skin(triangles, labels, points):
    from blender_scripts.authoring.motion import deform
    skin = deform.HandSkin.__new__(deform.HandSkin)
    skin.mesh = types.SimpleNamespace(data=types.SimpleNamespace(
        calc_loop_triangles=lambda: None,
        loop_triangles=[types.SimpleNamespace(vertices=t)
                        for t in triangles]))
    skin.labels = labels
    skin.rest = points
    skin.digit_axis = {IDX: (_V(0, 0, 0), _V(0, 0, 1), 1.0),
                       MID: (_V(0, 0, 0), _V(0, 0, 1), 1.0)}
    return skin


def test_the_harness_reports_a_counted_zero_when_nothing_bridges():
    pts = [_V(0, 0, .1), _V(.01, 0, .1), _V(0, .01, .1), _V(.05, 0, .1),
           _V(.06, 0, .1), _V(.05, .01, .1)]
    skin = _skin([(0, 1, 2), (3, 4, 5), (2, 1, 0)],
                 [IDX, IDX, IDX, MID, MID, MID], pts)
    facts = skin._triangle_facts(pts)
    assert facts["bridge_faces"] == 0
    assert facts["bridge_triangles_measured"] == 3
    assert "bridge_signed_fraction" not in facts


def test_palm_only_triangles_are_not_in_the_scanned_set():
    pts = [_V(0, 0, 0), _V(.01, 0, 0), _V(0, .01, 0)] * 2
    skin = _skin([(0, 1, 2), (3, 4, 5)], [None, None, None, IDX, IDX, IDX],
                 pts)
    assert skin._triangle_facts(pts)["bridge_triangles_measured"] == 1


def test_the_harness_counts_and_signs_a_mid_finger_web():
    pts = [_V(0, 0, .5), _V(.01, 0, .5), _V(.02, 0, .5)]
    skin = _skin([(0, 1, 2)], [IDX, IDX, MID], pts)
    facts = skin._triangle_facts(pts)
    assert facts["bridge_faces"] == 1
    assert facts["bridge_signed_fraction"] == pytest.approx(0.5)
    hands = sweep.analyse_hand_sweep([_sample(**facts)])
    assert GATE.evaluate({"hands": hands})["status"] == FAIL


def test_the_synthetic_webbing_control_reaches_the_certificate_controls(tmp_path):
    """`collect_controls` used to copy only c9_verify's builds, so the
    committed failing control never reached negative-controls.json and the
    gate stayed UNDEMONSTRATED."""
    from tools import lb_motion

    result = lb_motion.collect_controls(tmp_path)
    written = json.loads((tmp_path / "negative-controls.json").read_text(encoding="utf-8"))
    assert TAG in result["controls"] and written[TAG]["hands"]["bridge_faces"] == 1
