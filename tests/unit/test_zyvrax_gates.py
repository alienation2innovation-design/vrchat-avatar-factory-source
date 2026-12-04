"""The gates, exercised without Blender.

Every gate here is checked against the number the FAILING build
actually measured and against the number the repaired one measured, so
"this gate works" is demonstrated rather than asserted. That is the
same rule `c9_verify` applies to real meshes; this suite applies it to
the arithmetic, which is the half that can be tested in milliseconds.
"""
from __future__ import annotations

import pytest

from factory.qa import zyvrax_gates


def _facts(**overrides):
    """A build that passes everything, for one field to be broken."""
    facts = {
        "hands": {
            "stray_weight_vertices": 0,
            "stray_worst_incident_edge_mm": 0.0,
            "max_cross_digit_weight": 0.0,
            "worst_bridge_signed_fraction": -0.0258,
            "min_distal_gap_mm": 6.2826,
            "fist_worst_cross_digit_aspect": 10.389,
        },
        "eyes": {
            "max_rest_outward_deg": 8.0,
            "worst_outward_deg": 24.0,
            "inner_gaze_deg": -7.0,
            "worst_recession_mm": -0.4992,
            "max_pivot_off_centre_mm": 0.0,
            "min_lid_follow_fraction": 0.9894,
            "bone_head_mirror_mm": 0.0,
            "rest_outward_delta_deg": 0.0,
        },
        "arms": {
            "mirror_worst_mm": 0.0,
            "elbow_fraction": 0.55,
            "segment_difference_fraction": 0.10,
            "biacromial_over_height": 0.27028,
            "reach_over_eye_height": 0.31,
            "gary_reach_over_eye_height": 0.308,
            "rest_worst_from_horizontal_deg": 0.0,
        },
        "derivative": {
            "min_digit_vertex_fraction": 1.0,
            "protected_triangles_kept_fraction": 1.0,
            "triangles": 9700,
            "skinned_meshes": 1,
            "materials": 1,
            "bones": 59,
            "visemes": 15,
        },
    }
    for path, value in overrides.items():
        section, key = path.split(".")
        facts[section][key] = value
    return facts


def test_a_clean_build_passes_every_measured_gate():
    results = zyvrax_gates.evaluate(_facts())
    summary = zyvrax_gates.summarise(results)
    assert summary["failed"] == 0, summary["failed_gates"]
    assert summary["unmeasured"] == 0, summary["unmeasured_gates"]
    assert summary["all_passed"]


#: (gate, fact, the value the failing build MEASURED). Every number
#: here came off a real build, not out of the air.
MEASURED_FAILURES = [
    ("no_stray_weights", "hands.stray_weight_vertices", 2),
    ("no_spike_edge", "hands.stray_worst_incident_edge_mm", 183.488),
    ("no_cross_digit_weights", "hands.max_cross_digit_weight", 0.4816),
    ("posed_cross_digit_aspect",
     "hands.fist_worst_cross_digit_aspect", 43.944),
    ("digit_density", "derivative.min_digit_vertex_fraction", 0.171),
    ("eye_rest_divergence", "eyes.max_rest_outward_deg", 19.7797),
    ("eye_worst_gaze", "eyes.worst_outward_deg", 41.7797),
    ("eye_convergence", "eyes.inner_gaze_deg", -0.2203),
    ("eye_pivot_on_centre", "eyes.max_pivot_off_centre_mm", 0.5262),
    ("lid_follow", "eyes.min_lid_follow_fraction", 0.3699),
    ("elbow_fraction", "arms.elbow_fraction", 0.406),
    ("min_reach", "arms.segment_difference_fraction", 0.1876),
    ("shoulder_width_ratio", "arms.biacromial_over_height", 0.2947),
    ("rest_is_t_pose", "arms.rest_worst_from_horizontal_deg", 23.084),
    ("protected_triangles",
     "derivative.protected_triangles_kept_fraction", 0.654),
]


@pytest.mark.parametrize("gate,field,measured", MEASURED_FAILURES)
def test_each_gate_fails_on_the_value_the_broken_build_measured(
        gate, field, measured):
    results = zyvrax_gates.evaluate(_facts(**{field: measured}))
    assert results[gate]["status"] == "FAIL", results[gate]
    assert results[gate]["measured"] == pytest.approx(measured)


@pytest.mark.parametrize("gate,field,measured", MEASURED_FAILURES)
def test_only_the_named_gate_reacts(gate, field, measured):
    """A gate that fires on somebody else's field is not a gate."""
    results = zyvrax_gates.evaluate(_facts(**{field: measured}))
    failed = {name for name, row in results.items()
              if row["status"] == "FAIL"}
    assert failed == {gate}, failed


def test_the_web_gate_reads_the_sign():
    """The measurement this whole repair nearly got wrong.

    `q10` divided an UNSIGNED distance from the finger root by the
    digit length and reported this rig's crotch as webbing "0.428 of
    the way up both digits". Signed, every face sits behind the roots.
    A positive fraction is a web; a negative one is a hand.
    """
    crotch = zyvrax_gates.evaluate(
        _facts(**{"hands.worst_bridge_signed_fraction": -0.0258}))
    assert crotch["no_webbing"]["status"] == "PASS"

    unsigned = zyvrax_gates.evaluate(
        _facts(**{"hands.worst_bridge_signed_fraction": 0.4279}))
    assert unsigned["no_webbing"]["status"] == "FAIL"


def test_recession_is_signed_so_a_proud_eye_passes():
    """A cornea IN FRONT of the aperture is not recessed.

    The radius proxy reported 4.571mm of recession on eyes the ray
    cast finds 0.499mm proud, and a gate that treated the magnitude as
    the defect would have demanded they move further out.
    """
    proud = zyvrax_gates.evaluate(
        _facts(**{"eyes.worst_recession_mm": -0.4992}))
    assert proud["eye_recession"]["status"] == "PASS"

    sunken = zyvrax_gates.evaluate(
        _facts(**{"eyes.worst_recession_mm": 4.571}))
    assert sunken["eye_recession"]["status"] == "FAIL"


def test_reach_ratio_is_unmeasured_without_garys_measurements():
    """It must refuse to guess, not quietly pass.

    The two standard anthropometric conventions disagree about this
    rig by 76mm, so a reach target taken from a table is a guess with
    a decimal point on it.
    """
    facts = _facts()
    del facts["arms"]["gary_reach_over_eye_height"]
    results = zyvrax_gates.evaluate(facts)
    assert results["reach_ratio"]["status"] == "UNMEASURED"
    assert ("arms.gary_reach_over_eye_height"
            in results["reach_ratio"]["missing"])


def test_reach_ratio_fails_the_shipped_arm_against_garys_ratio():
    results = zyvrax_gates.evaluate(_facts(**{
        "arms.reach_over_eye_height": 0.267,
        "arms.gary_reach_over_eye_height": 0.308}))
    assert results["reach_ratio"]["status"] == "FAIL"


def test_quest_good_budget_catches_each_field_on_its_own():
    for field, value in (("derivative.triangles", 10001),
                         ("derivative.skinned_meshes", 2),
                         ("derivative.materials", 2),
                         ("derivative.bones", 91)):
        results = zyvrax_gates.evaluate(_facts(**{field: value}))
        assert results["quest_good_budget"]["status"] == "FAIL", field


def test_missing_facts_are_unmeasured_not_passed():
    """The failure mode that would make the whole suite decorative."""
    results = zyvrax_gates.evaluate({})
    assert all(row["status"] == "UNMEASURED"
               for row in results.values())
    assert zyvrax_gates.summarise(results)["passed"] == 0


def test_every_gate_names_the_build_it_is_known_to_fail():
    """A gate that has never failed has never been tested."""
    untested = [gate.name for gate in zyvrax_gates.GATES
                if not gate.fails_on]
    # `no_webbing` left this list when it gained its labelled synthetic
    # control (tests/fixtures/motion/no-webbing-control.json).
    assert untested == ["distal_digit_gap",
                        "eye_recession", "eye_symmetry",
                        "arm_symmetry", "quest_good_budget",
                        "visemes"], untested
