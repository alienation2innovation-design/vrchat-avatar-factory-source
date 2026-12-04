"""The cross-digit weight repair rule (Blender-free).

The fixture vertex is the real worst offender on arm-v4 candidate
28fc7569, vertex 26678: LeftLittleProximal 0.4033, LeftHand 0.3858,
LeftRingProximal 0.211 (gate value 0.21099 against a limit of 0.05).
"""
from __future__ import annotations

import pytest

from blender_scripts.authoring.hand import cross_digit_plan as plan
from factory.motion import topology
from factory.motion.gates import FAIL, GATE_LIBRARY, PASS

BONE_DIGIT = {
    "LeftLittleProximal": ("Left", "Little"),
    "LeftRingProximal": ("Left", "Ring"),
    "LeftMiddleProximal": ("Left", "Middle"),
    "RightRingProximal": ("Right", "Ring"),
}
BONE_SIDE = {**{b: k[0] for b, k in BONE_DIGIT.items()},
             "LeftHand": "Left", "RightHand": "Right"}
OWN = ("Left", "Little")
V26678 = {"LeftLittleProximal": 0.4033, "LeftHand": 0.3858,
          "LeftRingProximal": 0.2109}


def _plan(raw, own=OWN):
    return plan.plan_vertex(raw, own, BONE_DIGIT, BONE_SIDE)


def test_the_real_worst_vertex_is_planned_for_repair():
    p = _plan(V26678)
    assert p["drop"] == ["LeftRingProximal"]
    assert p["dominant"] == "LeftLittleProximal"


def test_after_the_plan_the_gate_reads_zero_and_before_it_fails():
    raw = dict(V26678)
    before = plan.cross_digit_after(raw, OWN, BONE_DIGIT, BONE_SIDE)
    assert before == pytest.approx(0.2109 / sum(raw.values()), abs=1e-4)
    after = plan.apply_vertex(raw, _plan(raw))
    assert plan.cross_digit_after(after, OWN, BONE_DIGIT, BONE_SIDE) == 0.0


def test_the_gate_fails_the_unrepaired_vertex_and_passes_the_repaired_one():
    def gate_row(weights):
        facts = topology.analyse_skinning(
            [0], {0: weights},
            {b: f"{k[0]}:{k[1]}" for b, k in BONE_DIGIT.items()},
            palm_bones=("LeftHand", "RightHand"))
        return GATE_LIBRARY["no_cross_digit_weights"].evaluate(
            {"hands": facts})["status"]
    raw = dict(V26678)
    assert gate_row(raw) == FAIL
    assert gate_row(plan.apply_vertex(raw, _plan(raw))) == PASS


def test_the_raw_weight_total_is_preserved():
    raw = dict(V26678)
    after = plan.apply_vertex(raw, _plan(raw))
    assert sum(after.values()) == pytest.approx(sum(raw.values()))


def test_the_removed_mass_is_not_credited_to_the_palm():
    """Crediting LeftHand would make it dominant (0.60 vs 0.40) and the
    vertex would leave the digit set: a pass by leaving scope."""
    raw = dict(V26678)
    p = _plan(raw)
    after = plan.apply_vertex(raw, p)
    assert max(after, key=after.get) == p["dominant"] == "LeftLittleProximal"
    # survivors keep their ratios
    assert (after["LeftHand"] / after["LeftLittleProximal"]
            == pytest.approx(raw["LeftHand"] / raw["LeftLittleProximal"]))
    naive = dict(raw)
    naive["LeftHand"] += naive.pop("LeftRingProximal")
    assert max(naive, key=naive.get) == "LeftHand"


def test_a_clean_vertex_is_left_alone():
    assert _plan({"LeftLittleProximal": 0.6, "LeftHand": 0.4}) is None


def test_dust_below_the_floor_is_not_removed():
    raw = {"LeftLittleProximal": 0.58, "LeftHand": 0.38,
           "LeftRingProximal": 0.04}
    assert _plan(raw) is None


def test_exactly_the_floor_is_removed():
    raw = {"LeftLittleProximal": 0.55, "LeftHand": 0.40,
           "LeftRingProximal": 0.05}
    assert _plan(raw)["drop"] == ["LeftRingProximal"]


def test_the_other_hands_weight_is_a_different_fault_and_is_not_touched():
    raw = {"LeftLittleProximal": 0.6, "LeftHand": 0.2,
           "RightRingProximal": 0.2}
    assert _plan(raw) is None


def test_two_offending_digits_are_both_dropped():
    raw = {"LeftLittleProximal": 0.5, "LeftRingProximal": 0.2,
           "LeftMiddleProximal": 0.2, "LeftHand": 0.1}
    p = _plan(raw)
    assert p["drop"] == ["LeftMiddleProximal", "LeftRingProximal"]
    after = plan.apply_vertex(raw, p)
    assert sorted(after) == ["LeftHand", "LeftLittleProximal"]
    assert sum(after.values()) == pytest.approx(1.0)


def test_a_vertex_with_no_owner_left_is_refused_not_guessed():
    with pytest.raises(ValueError):
        _plan({"LeftRingProximal": 0.6, "LeftMiddleProximal": 0.4})


def test_a_vertex_with_no_weight_is_not_planned():
    assert _plan({}) is None


# ------------------------------------------------ palm-takeover mode
def _palm(raw, fraction=-0.7, own=OWN):
    return plan.plan_vertex_palm(raw, own, BONE_DIGIT, BONE_SIDE,
                                 "LeftHand", fraction)


def test_palm_mode_makes_the_palm_just_dominant_and_moves_little():
    raw = dict(V26678)
    p = _palm(raw)
    after = plan.apply_vertex_palm(raw, p)
    assert max(after, key=after.get) == "LeftHand"
    assert sum(after.values()) == pytest.approx(sum(raw.values()))
    # the digits keep their mutual ratio: the crossover stays smooth
    assert (after["LeftRingProximal"] / after["LeftLittleProximal"]
            == pytest.approx(raw["LeftRingProximal"]
                             / raw["LeftLittleProximal"]))
    # and it is a SMALL move: the palm gains under a tenth
    assert after["LeftHand"] - raw["LeftHand"] < 0.05


def test_palm_mode_refuses_mixing_at_or_above_the_finger_root():
    with pytest.raises(ValueError):
        _palm(dict(V26678), fraction=0.1)
    with pytest.raises(ValueError):
        _palm(dict(V26678), fraction=None)


def test_palm_mode_leaves_clean_and_already_palm_vertices_alone():
    assert _palm({"LeftLittleProximal": 0.6, "LeftHand": 0.4}) is None
    assert _palm({"LeftHand": 0.5, "LeftLittleProximal": 0.3,
                  "LeftRingProximal": 0.2}) is None


def test_palm_mode_is_a_reclassification_and_the_gate_stops_counting_it():
    """After the takeover the vertex is a palm vertex, so the gate does
    not read it -- which is why this mode is reported as a
    reclassification of ownership and never as a de-mixing."""
    raw = dict(V26678)
    after = plan.apply_vertex_palm(raw, _palm(raw))
    facts = topology.analyse_skinning(
        [0], {0: after},
        {b: f"{k[0]}:{k[1]}" for b, k in BONE_DIGIT.items()},
        palm_bones=("LeftHand", "RightHand"))
    assert facts["max_cross_digit_weight"] == 0.0
    assert after["LeftRingProximal"] > 0.05          # the mixing is still there
