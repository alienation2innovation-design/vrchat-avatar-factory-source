"""The control engine, and the proof that extracting it changed
nothing.

TWO JOBS IN ONE FILE.

The first is a DIFFERENTIAL: `controls.check_negative_controls` and
`certificate.check_negative_controls` are run over the whole 43-gate
library, against the real recorded fixtures and against synthetic
faults, and the entire returned documents are compared. "The
extraction changed no verdict" is then checked rather than asserted,
and it is checked WITHOUT editing `certificate.py`, which this lane
does not own -- F2 flips the import.

The second is the widening. Every one of the six kinds gets a test
that makes it FIRE, not merely pass. A check that cannot be made to
fail is not a check, and that is the entire lesson Wave 0 taught.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import certificate as cert
from factory.motion import controls as C
from factory.motion.gates import GATE_LIBRARY, Gate, GateSet

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = json.loads(
    (REPO_ROOT / "tests" / "fixtures" / "motion"
     / "zyvrax-gate-verdicts.json").read_text(encoding="utf-8"))


def _whole_library() -> GateSet:
    """Every gate in the library, selected at its own thresholds.

    Built directly rather than through `from_contract`, because that
    classmethod refuses owner-reference, superseded and provisional
    gates as REQUIREMENTS -- and this differential wants all 43
    evaluated, not the subset a contract may require.
    """
    return GateSet(list(GATE_LIBRARY.values()))


def _every_control_corpus() -> dict:
    """Every recorded build in the golden fixture, plus the tags the
    library's `fails_on` entries actually name."""
    corpus = dict(GOLDEN["facts"])
    # `no_spike_edge` names `pc_corrected(published)` with a
    # parenthesis; the fixture stores it under an underscore name.
    corpus["pc_corrected(published)"] = GOLDEN["facts"][
        "pc_corrected_published"]
    return corpus


# --------------------------------------------------------------------
# 1. The differential -- the whole document, for all 43 gates
# --------------------------------------------------------------------

def test_the_extraction_returns_the_identical_document_for_43_gates():
    """THE PROOF THAT `certificate.py` MAY IMPORT THIS.

    Not a spot check on a field: the complete nested report, compared
    as canonical JSON.
    """
    gate_set = _whole_library()
    # Still 43 after z5-gate-register added three rig-weight gates.
    # They are resolvable by a contract but are NOT registered, because
    # registration there is a call and not an import -- see
    # gates._resolvable_library. This number is the library AT REST,
    # and it must not become order-dependent.
    assert len(gate_set.gates) == 43
    corpus = _every_control_corpus()
    mine = C.check_negative_controls(gate_set, corpus)
    theirs = cert.check_negative_controls(gate_set, corpus)
    assert json.dumps(mine, sort_keys=True, default=repr) == \
        json.dumps(theirs, sort_keys=True, default=repr)
    # And the corpus is doing work: at least one gate was actually
    # demonstrated, so an identical pair of EMPTY documents cannot be
    # what passed here.
    assert set(mine["rows"]) - set(mine["undemonstrated"])


@pytest.mark.parametrize("corpus_name,corpus", [
    ("nothing", {}),
    ("one build", {"pc_frozen": GOLDEN["facts"]["pc_frozen"]}),
    ("everything", _every_control_corpus()),
    ("a build nobody names", {"not_a_control": {"hands": {}}}),
])
def test_the_extraction_agrees_on_every_corpus(corpus_name, corpus):
    gate_set = _whole_library()
    assert C.check_negative_controls(gate_set, corpus) == \
        cert.check_negative_controls(gate_set, corpus), corpus_name


def test_the_two_faults_still_split_the_way_they_did():
    """A loosened threshold and a disagreeing control value name
    different files, and the extraction keeps them apart."""
    loosened = GateSet.from_contract({
        "contract_id": "loosened", "version": "1.0.0",
        "required_gates": ["no_cross_digit_weights"],
        "thresholds": {"no_cross_digit_weights": {"limit": 0.6}}})
    report = C.check_negative_controls(
        loosened,
        {"pc_frozen": {"hands": {"max_cross_digit_weight": 0.4816}}})
    assert report["gates_that_stopped_firing"] == [
        "no_cross_digit_weights"]
    assert report["gates_whose_control_value_disagrees"] == []
    assert report["sound"] is False

    library = {"synthetic_ratio": Gate(
        "synthetic_ratio", "a ratio measured two ways",
        ["arms.some_ratio"], kind="le", limit=0.28,
        fails_on={"a_build": 0.2947})}
    disagreeing = GateSet.from_contract(
        {"contract_id": "t", "version": "1.0.0",
         "required_gates": ["synthetic_ratio"]}, library=library)
    report = C.check_negative_controls(
        disagreeing, {"a_build": {"arms": {"some_ratio": 0.27028}}})
    assert report["gates_whose_control_value_disagrees"] == [
        "synthetic_ratio"]
    assert report["gates_that_stopped_firing"] == []
    assert report["sound"] is False


def test_same_number_is_the_loose_comparison_it_always_was():
    assert C.same_number(0.40612, 0.406) is True
    assert C.same_number(0.4, 0.5) is False
    assert C.same_number("x", "x") is True
    assert C.same_number(None, 0.406) is False
    assert C._same_number is C.same_number


# --------------------------------------------------------------------
# 2. positive -- does it read RIGHT, not merely read?
# --------------------------------------------------------------------

POSITIVE = {
    "control_id": "positive__authored_angle_reads_back",
    "kind": "positive",
    "input": {"source": "synthetic"},
    "expect": {"law": "within_tolerance", "value": 90.0,
               "tolerance": 0.01},
    "why": "an authored 90 degree rotation about the bone's own axis "
           "must read back as 90 degrees",
}


def test_positive_demonstrated_when_the_reading_is_the_known_value():
    row = C.run_positive(POSITIVE, {"measured": 90.004})
    assert row["demonstrated"] is True
    assert row["control_value_disagrees"] == []


def test_positive_fires_when_the_measure_reads_the_wrong_number():
    """THE WAVE 0 READING, against a known input: 35.538 where 90 was
    authored."""
    row = C.run_positive(POSITIVE, {"measured": 35.538})
    assert row["demonstrated"] is False
    assert row["control_value_disagrees"][0]["measured"] == 35.538
    assert row["control_value_disagrees"][0]["deviation"] == \
        pytest.approx(54.462)
    # NOT a loosened threshold: nothing about the rule changed.
    assert row["stopped_firing"] == []


def test_positive_with_no_reading_is_undemonstrated_not_passed():
    row = C.run_positive(POSITIVE, None)
    assert row["demonstrated"] is False
    assert row["stopped_firing"] == []
    assert "no reading" in row["not_observed"]


# --------------------------------------------------------------------
# 3. negative -- Gate.fails_on, generalised to a measure
# --------------------------------------------------------------------

NEGATIVE = {
    "control_id": "negative__known_bad_build",
    "kind": "negative",
    "input": {"source": "fixture"},
    "expect": {},
    "why": "on the build known to measure this value, the measure "
           "must still report it",
    "fails_on": {"pc_frozen": 0.4816},
}


def test_negative_demonstrated_when_the_bad_value_is_still_reported():
    row = C.run_negative(NEGATIVE, {"measured": {
        "pc_frozen": {"measured": 0.48161, "fired": True}}})
    assert row["demonstrated"] is True


def test_negative_fires_when_the_rule_stopped_catching_it():
    row = C.run_negative(NEGATIVE, {"measured": {
        "pc_frozen": {"measured": 0.4816, "fired": False}}})
    assert row["demonstrated"] is False
    assert row["stopped_firing"][0]["claimed"] == 0.4816
    assert row["control_value_disagrees"] == []


def test_negative_fires_differently_when_the_numbers_disagree():
    row = C.run_negative(NEGATIVE, {"measured": {
        "pc_frozen": {"measured": 0.27028, "fired": False}}})
    assert row["control_value_disagrees"][0]["measured"] == 0.27028
    assert row["stopped_firing"] == []


def test_a_negative_control_naming_no_build_is_undemonstrated():
    """`no_webbing`'s argument, generalised: no build in this lineage
    is webbed, so recording one would claim a build fails that does
    not."""
    row = C.run_negative({**NEGATIVE, "fails_on": {}}, {})
    assert row["demonstrated"] is False
    assert row["stopped_firing"] == []
    assert "names no known-bad input" in row["not_observed"]


# --------------------------------------------------------------------
# 4. sensitivity -- the Wave 0 control
# --------------------------------------------------------------------

SENSITIVITY = {
    "control_id": "sensitivity__output_tracks_input",
    "kind": "sensitivity",
    "input": {"source": "synthetic",
              "perturbation": {"fractions": [-0.1, 0.0, 0.1]}},
    "expect": {"law": "moves_at_least", "min_response": 1.0},
    "why": "a measure whose reading does not change when its input "
           "does is reporting something other than what it was asked",
}


def test_sensitivity_demonstrated_when_the_output_moves():
    row = C.run_sensitivity(SENSITIVITY, {
        "baseline": 90.0,
        "points": [{"fraction": -0.1, "value": 81.0},
                   {"fraction": 0.0, "value": 90.0},
                   {"fraction": 0.1, "value": 99.0}]})
    assert row["demonstrated"] is True
    assert row["response"]["max_abs_change"] == pytest.approx(9.0)
    assert row["response"]["max_abs_gain"] == pytest.approx(1.0)
    assert row["response"]["wireable"] is True


def test_sensitivity_fires_on_a_measure_that_reports_a_constant():
    """WAVE 0 ITSELF: the input moved and 35.538 did not."""
    row = C.run_sensitivity(SENSITIVITY, {
        "baseline": 35.538,
        "points": [{"fraction": -0.1, "value": 35.538},
                   {"fraction": 0.0, "value": 35.538},
                   {"fraction": 0.1, "value": 35.538}]})
    assert row["demonstrated"] is False
    assert row["stopped_firing"]
    assert row["stopped_firing"][0]["max_abs_change"] == 0.0
    assert "does not move when" in row["stopped_firing"][0]["why"]
    # The instrument is at fault; nobody's recorded numbers disagree.
    assert row["control_value_disagrees"] == []


def test_a_null_variant_that_moves_makes_every_response_noise():
    row = C.run_sensitivity(SENSITIVITY, {
        "baseline": 90.0,
        "points": [{"fraction": 0.0, "value": 90.5},
                   {"fraction": 0.1, "value": 99.0}]})
    assert row["demonstrated"] is False
    assert any("harness itself changes the measurement" in
               str(entry.get("why")) for entry in
               row["stopped_firing"])


def test_a_sensitivity_control_with_no_declared_floor_cannot_be_judged():
    """Not a failure and not a pass: nobody said how much movement
    counts, and picking a number here would be inventing a tolerance."""
    naked = {**SENSITIVITY, "expect": {"law": "moves_at_least"}}
    row = C.run_sensitivity(naked, {
        "baseline": 1.0, "points": [{"fraction": 0.1, "value": 2.0}]})
    assert row["demonstrated"] is False
    assert row["stopped_firing"] == []
    assert "no min_response" in row["not_observed"]


def test_a_weak_but_real_response_is_reported_not_failed():
    """`wireable` is an observation, never a verdict: responding too
    weakly to plan a correction on is a different finding from not
    responding."""
    row = C.run_sensitivity({**SENSITIVITY,
                             "expect": {"min_response": 0.001}}, {
        "baseline": 100.0,
        "points": [{"fraction": 0.2, "value": 100.5}]})
    assert row["demonstrated"] is True
    assert row["response"]["wireable"] is False
    assert row["response"]["min_wireable_sensitivity"] == \
        C.MIN_WIREABLE_SENSITIVITY == 0.10


# --------------------------------------------------------------------
# 5. discrimination -- the cheapest of the six
# --------------------------------------------------------------------

DISCRIMINATION = {
    "control_id": "discrimination__groups_are_distinct",
    "kind": "discrimination",
    "input": {"source": "replay"},
    "expect": {"law": "all_distinct", "min_margin": 1.0},
    "why": "N distinct inputs must produce N distinct outputs, which "
           "is what five muscle groups reporting one constant fails",
}


def test_discrimination_demonstrated_when_every_output_differs():
    row = C.run_discrimination(DISCRIMINATION, {"outputs": {
        "a": 10.0, "b": 20.0, "c": 30.5}})
    assert row["demonstrated"] is True
    assert row["closest_pair_distance"] == pytest.approx(10.0)


def test_discrimination_fires_on_five_groups_reporting_one_constant():
    """THE ACCEPTANCE CASE, at the level of one control: the repeated
    value is NAMED, because the constant is the finding."""
    row = C.run_discrimination(DISCRIMINATION, {"outputs": {
        "Arm Down-Up": 95.037,
        "Arm Front-Back": 70.286,
        "Arm Twist In-Out": 35.538,
        "Forearm Stretch": 35.538,
        "Forearm Twist In-Out": 35.538,
        "Hand Down-Up": 35.538,
        "Hand In-Out": 35.538}})
    assert row["demonstrated"] is False
    fault = row["stopped_firing"][0]
    assert fault["repeated_values"] == [35.538]
    assert len(fault["outputs_involved"]) == 5
    assert "35.538" in fault["why"]


def test_near_identical_outputs_are_not_quietly_accepted_as_different():
    row = C.run_discrimination(DISCRIMINATION, {"outputs": {
        "a": 45.548, "b": 45.417}})
    assert row["demonstrated"] is False
    assert row["stopped_firing"][0]["collapsed_pairs"][0][
        "distance"] == pytest.approx(0.131)


def test_a_discrimination_control_with_no_margin_cannot_be_judged():
    naked = {**DISCRIMINATION, "expect": {"law": "all_distinct"}}
    row = C.run_discrimination(naked, {"outputs": {"a": 1, "b": 2}})
    assert row["demonstrated"] is False
    assert row["stopped_firing"] == []
    assert "no min_margin" in row["not_observed"]


# --------------------------------------------------------------------
# 6. invariance -- a LAW, never an equality
# --------------------------------------------------------------------

MIRROR = {
    "control_id": "invariance__mirror_negates_the_angle",
    "kind": "invariance",
    "input": {"source": "replay"},
    "expect": {"law": "mirror_axis_negate_angle", "tolerance": 0.001,
               "quantity_is_rotational": True},
    "why": "a rotation is a pseudo-vector, so its mirror is about the "
           "mirrored axis by the opposite angle",
}


def test_invariance_demonstrated_when_the_mirror_negates():
    row = C.run_invariance(MIRROR, {"pairs": [
        {"label": "forearm roll", "value": 45.0, "transformed": -45.0},
        {"label": "hand roll", "value": 84.6, "transformed": -84.6}]})
    assert row["demonstrated"] is True


def test_a_mirror_gap_of_exactly_zero_fires_on_a_rotation():
    """WAVE 0'S SYMMETRY, which is what made the garbage look clean.

    `worst_mirror_gap_deg` was exactly 0 because both sides were
    driven identically -- which for a rotation is the defect, not the
    proof.
    """
    row = C.run_invariance(MIRROR, {"pairs": [
        {"label": "arm twist", "value": 35.538,
         "transformed": 35.538}]})
    assert row["demonstrated"] is False
    fault = row["stopped_firing"][0]
    assert fault["expected_transformed"] == pytest.approx(-35.538)
    assert "EQUALS the original" in fault["why"]


def test_a_zero_angle_mirrors_to_itself_and_that_is_not_a_finding():
    row = C.run_invariance(MIRROR, {"pairs": [
        {"label": "arm twist flexion", "value": 0.0,
         "transformed": 0.0}]})
    assert row["demonstrated"] is True


def test_scale_linear_needs_the_factor_it_scales_by():
    row = C.run_invariance(
        {**MIRROR, "expect": {"law": "scale_linear"}},
        {"pairs": [{"value": 1.0, "transformed": 2.0}]})
    assert row["demonstrated"] is False
    assert row["control_value_disagrees"][0]["why"].startswith(
        "scale_linear declares no factor")


# --------------------------------------------------------------------
# 7. independent_path -- two mathematics, one number
# --------------------------------------------------------------------

INDEPENDENT = {
    "control_id": "independent__second_implementation",
    "kind": "independent_path",
    "input": {"source": "build"},
    "expect": {"law": "within_tolerance", "tolerance": 1.5},
    "why": "a second implementation by different mathematics must "
           "agree within tolerance or one of them is wrong",
}


def test_independent_path_demonstrated_when_the_two_agree():
    row = C.run_independent_path(INDEPENDENT, {"pairs": [
        {"label": "elbow flexion deg", "primary": 159.993,
         "independent": 158.9032}]})
    assert row["demonstrated"] is True


def test_independent_path_disagreement_is_not_a_broken_instrument():
    """Two implementations produced two numbers and nothing here says
    which is right, so a human resolves it."""
    row = C.run_independent_path(INDEPENDENT, {"pairs": [
        {"label": "elbow flexion deg", "primary": 35.538,
         "independent": 158.9032}]})
    assert row["demonstrated"] is False
    assert row["control_value_disagrees"][0]["deviation"] == \
        pytest.approx(123.3652)
    assert row["stopped_firing"] == []


# --------------------------------------------------------------------
# 8. The whole set, in the original reporting shape
# --------------------------------------------------------------------

def test_check_controls_reports_every_fault_at_once():
    """ALL ERRORS AT ONCE, never the first: a report that names one
    violation costs a round trip per remaining violation."""
    report = C.check_controls(
        [POSITIVE, SENSITIVITY, DISCRIMINATION, MIRROR],
        {POSITIVE["control_id"]: {"measured": 35.538},
         SENSITIVITY["control_id"]: {
             "baseline": 35.538,
             "points": [{"fraction": 0.1, "value": 35.538}]},
         DISCRIMINATION["control_id"]: {"outputs": {
             "a": 35.538, "b": 35.538}},
         MIRROR["control_id"]: {"pairs": [
             {"value": 35.538, "transformed": 35.538}]}})
    assert report["sound"] is False
    assert report["controls_that_stopped_firing"] == [
        DISCRIMINATION["control_id"], MIRROR["control_id"],
        SENSITIVITY["control_id"]]
    assert report["controls_whose_value_disagrees"] == [
        POSITIVE["control_id"]]
    assert report["demonstrated"] == []


def test_the_six_reported_names_are_the_ones_certificate_py_reads():
    """The reporting shape is carried over, not re-invented: the same
    six names mean the same two faults, one demonstration and one
    absence for every kind."""
    report = C.check_controls([POSITIVE], {
        POSITIVE["control_id"]: {"measured": 90.0}})
    row = report["rows"][POSITIVE["control_id"]]
    assert set(row) >= {"still_fails", "stopped_firing",
                        "control_value_disagrees", "demonstrated"}
    assert set(report) >= {"rows", "undemonstrated", "sound",
                           "demonstrated"}
    assert report["sound"] is True


def test_evidence_for_a_control_nobody_declared_is_not_quietly_counted():
    report = C.check_controls([POSITIVE], {
        POSITIVE["control_id"]: {"measured": 90.0},
        "a_control_nobody_wrote": {"measured": 90.0}})
    assert report["observations_for_undeclared_controls"] == [
        "a_control_nobody_wrote"]
    assert report["sound"] is False


def test_an_unknown_kind_is_undemonstrated_rather_than_ignored():
    row = C.run_control({"control_id": "x", "kind": "vibes"}, {})
    assert row["demonstrated"] is False
    assert "unknown control kind" in row["not_observed"]


def test_every_kind_in_the_schema_has_a_runner():
    """A kind the schema allows and this module cannot run would be a
    control that silently does nothing."""
    assert set(C.RUNNERS) == set(C.KINDS)
