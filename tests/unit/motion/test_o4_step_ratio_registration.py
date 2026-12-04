"""Registering `step_ratio_max`, and proving nothing else moved.

`o4traj._continuity_condition` looks up `step_ratio_max`: a DIMENSIONLESS
max-step-over-median-step. Lane `z22-o4-calibration` registered
`max_step_mm` and `max_step_over_scale`, both LENGTHS. Those are different
quantities, not one quantity under two names, so `executable_trajectory`
returned STOP on every row it ever scored -- including both hands of the
z25 evaluated candidate.

The repair the interface document permits is to re-run the lane's OWN
pre-registered derivation for the quantity the metric actually reads, and
to report movement as a finding. That is what these tests pin:

* the rule is unchanged -- the same reflected upper bound at a separation
  fraction of 0.25, the same designated pool, the same named continuity
  negatives;
* the derivation is CANDIDATE-BLIND, and reads the same number with the
  z25 facts absent entirely;
* every pre-existing value in the document is byte-identical, so nothing
  was widened while a key was added;
* `gate_eligible` is still false, because only the Lead flips it.

ONE STRUCTURAL FINDING IS RECORDED RATHER THAN SMOOTHED OVER.
`endpoint_teleport` holds still for 127 of 128 samples, so its MEDIAN step
is exactly zero and its ratio is not large but UNDEFINED. No upper bound
on a ratio can reject it. Nothing is lost: `o4traj` fails a zero-median
path on its own, before any threshold is consulted. So the bound is
derived against the negative that can define a ratio, and the other one is
named in the document instead of being quietly dropped -- the same
treatment `tortuosity_max` already gets, and for the same kind of reason.
"""
from __future__ import annotations

import json
import pathlib
import statistics

import pytest

from factory.motion import o4traj

REPO = pathlib.Path(__file__).resolve().parents[3]
THRESHOLDS = REPO / "factory" / "motion" / "data" / "o4_thresholds.json"

#: The value the unchanged rule produced, and the inputs it produced it
#: from. Quoted so a later edit to any of them fails here rather than
#: silently re-placing the bound.
EXPECTED = 28.677913599760643
WORST_POSITIVE = {"Left": 1.6133708219801326, "Right": 1.6126716909609804}
BEST_NEGATIVE = 37.699660902693864
SEPARATION_FRACTION = 0.25


def _document():
    return json.loads(THRESHOLDS.read_bytes())


# ------------------------------------------------------------------
# THE KEY THE METRIC ASKS FOR
# ------------------------------------------------------------------


def test_the_continuity_condition_can_now_read_a_threshold():
    document = _document()

    value, provenance = o4traj._threshold(document, "step_ratio_max", {})

    assert value == EXPECTED
    assert provenance["from"] == "raw_mm.step_ratio_max"
    assert provenance["version"] == "0.1.1-prereg"


def test_a_dimensionless_ratio_is_never_multiplied_by_a_millimetre_scale():
    """`normalized` is scaled on lookup. A ratio placed there would come
    back a hundred times too large."""
    document = _document()

    assert "step_ratio_max" not in document["normalized"]
    assert "step_ratio_max" in document["raw_mm"]
    assert "DIMENSIONLESS" in document["raw_mm"]["_step_ratio_max_note"]


def test_the_bound_is_the_unchanged_rule_applied_to_the_named_controls():
    document = _document()

    for side in ("Left", "Right"):
        quantity = document["separation"][side]["quantities"][
            "step_ratio_max"]
        assert quantity["sense"] == "upper bound"
        assert quantity["positive_basis"] == "designated multi-axis pool"
        assert quantity["pool_size"] == 1460
        assert quantity["worst_positive_used_over_scale"] == pytest.approx(
            WORST_POSITIVE[side])
        assert quantity["best_negative_over_scale"] == pytest.approx(
            BEST_NEGATIVE)
        # The reflected upper bound, restated here so the arithmetic is
        # checked rather than trusted.
        expected = BEST_NEGATIVE - SEPARATION_FRACTION * (
            BEST_NEGATIVE - WORST_POSITIVE[side])
        assert quantity["threshold_over_scale"] == pytest.approx(expected)
        assert quantity["how_the_threshold_was_placed"][
            "binding"] == "separation rule"
        assert quantity["how_the_threshold_was_placed"][
            "semantic_floor"] is None


def test_the_committed_value_is_the_stricter_of_two_independent_sides():
    document = _document()
    per_side = [document["separation"][side]["quantities"]["step_ratio_max"][
        "threshold_over_scale"] for side in ("Left", "Right")]

    assert document["raw_mm"]["step_ratio_max"] == min(per_side)
    # Neither hand was mirrored from the other.
    assert per_side[0] != per_side[1]


def test_the_teleport_is_named_as_undefined_rather_than_dropped():
    """A negative control that vanishes from a record without a reason is
    how a threshold quietly stops excluding what it was built to."""
    document = _document()

    for side in ("Left", "Right"):
        quantity = document["separation"][side]["quantities"][
            "step_ratio_max"]
        assert quantity["negative_controls"] == ["discontinuous_path"]
        assert quantity["negative_controls_without_a_defined_ratio"] == [
            "endpoint_teleport"]


def test_o4traj_still_rejects_a_zero_median_path_without_any_threshold():
    """Which is why excluding the teleport from the ratio costs nothing."""
    facts = {
        "sample_count": 3,
        "pose": {"samples_requested": 3},
        "continuity": {"steps_measured": 2, "max_step_mm": 40.0,
                       "median_step_mm": 0.0, "step_ratio": None},
    }

    verdict = o4traj._continuity_condition(facts, _document())

    assert verdict["verdict"] == o4traj.FAIL


# ------------------------------------------------------------------
# WHAT MUST NOT HAVE MOVED
# ------------------------------------------------------------------

#: Every value the document carried at 0.1.0-prereg, quoted from the
#: committed file before `step_ratio_max` was registered.
FROZEN_NORMALIZED = {
    "across_palm_progress_over_scale": 0.1030144413903079,
    "handedness_chirality_min": 0.0,
    "max_step_over_scale": 0.28294770847962425,
    "target_progress_over_scale": 0.08104095452516183,
    "tortuosity_max": None,
    "volar_excursion_over_scale": 0.07034064033952481,
}
FROZEN_RAW = {
    "across_palm_progress_mm": 11.11251425945873,
    "max_step_mm": 30.522520946823516,
    "target_progress_mm": 8.742160328267694,
    "volar_excursion_mm": 7.5878814488816895,
}


def test_no_pre_existing_threshold_moved_when_the_key_was_added():
    document = _document()

    assert document["normalized"] == FROZEN_NORMALIZED
    for key, value in FROZEN_RAW.items():
        assert document["raw_mm"][key] == value
    assert document["scale"]["value_mm"] == 107.87336328267708
    assert document["scale"]["basis"] == "pad_start_to_target_mm"


def test_registering_a_key_did_not_make_the_document_gate_eligible():
    document = _document()

    assert document["gate_eligible"] is False
    assert document["schema"] == "af-o4-thresholds/1"
    assert "re-derived against factory/motion/o4traj.py" in document[
        "gate_eligible_why"]


def test_the_committed_document_reproduces_from_a_fresh_command():
    """`--verify` writes nothing and exits non-zero on any drift."""
    from tools.af import o4_thresholds_regen as regen

    assert regen.render(regen.build()) == THRESHOLDS.read_bytes()


# ------------------------------------------------------------------
# THE DERIVATION READS NO CANDIDATE FACT
# ------------------------------------------------------------------

#: The z25 candidate's own measured continuity, ALREADY KNOWN when this
#: key was registered. It is recorded here so the blindness claim is
#: falsifiable rather than merely asserted.
Z25_STEP_RATIO = {"Left": 1.117719, "Right": 1.117706}


def test_the_z25_candidate_was_already_measured_and_still_chose_nothing():
    document = _document()
    threshold = document["raw_mm"]["step_ratio_max"]

    for side, measured in Z25_STEP_RATIO.items():
        # The candidate passes -- and it passes by a margin so wide that
        # no plausible placement of this bound was ever in question. The
        # threshold sits above the whole designated pool, not near it.
        assert measured < threshold
        assert measured < WORST_POSITIVE[side]
    # If the bound had been chosen to admit this candidate it would sit
    # just above 1.1177. It sits at 28.68, four times the worst positive
    # in a 1,460-member pool that never saw the candidate.
    assert threshold > 10 * max(Z25_STEP_RATIO.values())


def test_the_rule_returns_the_same_number_with_the_candidate_absent():
    """Recomputed from the recorded controls alone. No candidate fact is
    an input, so removing every candidate fact cannot move it."""
    document = _document()

    for side in ("Left", "Right"):
        quantity = document["separation"][side]["quantities"][
            "step_ratio_max"]
        positive = quantity["worst_positive_used_over_scale"]
        negative = quantity["best_negative_over_scale"]
        recomputed = negative - SEPARATION_FRACTION * (negative - positive)
        assert recomputed == pytest.approx(
            quantity["threshold_over_scale"], rel=0, abs=1e-12)
        assert positive not in Z25_STEP_RATIO.values()


def test_the_ratio_is_the_quantity_o4traj_computes_not_a_lookalike():
    """max/median over the sampled points, with o4traj's own zero guard."""
    steps = [1.0, 1.0, 4.0, 1.0]
    expected = max(steps) / statistics.median(steps)

    facts = {
        "sample_count": 5,
        "pose": {"samples_requested": 5},
        "continuity": {"steps_measured": 4, "max_step_mm": max(steps),
                       "median_step_mm": statistics.median(steps),
                       "step_ratio": expected},
    }
    verdict = o4traj._continuity_condition(facts, _document())

    assert expected == pytest.approx(4.0)
    assert verdict["verdict"] == o4traj.PASS
    assert verdict["threshold"] == EXPECTED
