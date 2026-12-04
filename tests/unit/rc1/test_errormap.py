"""The error map decides what a measurement MEANS. The rule these
tests exist to defend: a correction may not improve one region by
destroying another.
"""

from __future__ import annotations

import pytest

from factory.rc1 import contracts as C
from factory.rc1 import errormap as E


def regional(**errors) -> dict:
    """A comparator-shaped regional report. Regions not named are
    UNKNOWN, which is what an unmeasurable region really is."""
    regions = {}
    for region in C.REGION_ORDER:
        key = region.value
        if key in errors:
            value = errors[key]
            if isinstance(value, tuple):
                error, ratio = value
            else:
                error, ratio = value, 1.0
            regions[key] = {
                "confidence": C.Confidence.MEASURED.value,
                "boundary_mean_norm": float(error),
                "area_ratio": float(ratio),
            }
        else:
            regions[key] = {
                "confidence": C.Confidence.UNKNOWN.value,
                "reason": "not measured in this fixture",
            }
    return {"regions": regions}


# ---------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------


def test_a_region_below_the_threshold_passes():
    error_map = E.build_error_map(regional(chin=0.001))
    assert error_map["regions"]["chin"]["verdict"] == \
        C.Verdict.PASS.value


def test_a_region_above_the_threshold_fails():
    error_map = E.build_error_map(regional(chin=0.20))
    assert error_map["regions"]["chin"]["verdict"] == \
        C.Verdict.FAIL.value
    assert "chin" in error_map["failing"]


def test_an_unmeasured_region_is_unknown_never_pass():
    """Absence of evidence must never read as success."""
    error_map = E.build_error_map(regional(chin=0.001))
    neck = error_map["regions"]["neck"]
    assert neck["verdict"] == C.Verdict.UNKNOWN.value
    assert neck["error"] is None
    assert neck["reason"]
    assert "neck" not in error_map["failing"]


def test_an_unknown_region_can_never_be_protected():
    parent = E.build_error_map(regional(chin=0.001))
    child = E.build_error_map(regional(chin=0.001), parent=parent)
    assert "neck" not in E.protected_regions(child)


def test_a_report_missing_the_primary_metric_is_unknown():
    broken = {"regions": {"chin": {
        "confidence": C.Confidence.MEASURED.value,
        "some_other_number": 1.0}}}
    error_map = E.build_error_map(broken)
    assert error_map["regions"]["chin"]["verdict"] == \
        C.Verdict.UNKNOWN.value


def test_metrics_without_a_regions_mapping_are_refused():
    with pytest.raises(E.ErrorMapError):
        E.build_error_map({"nope": {}})


# ---------------------------------------------------------------------
# Direction
# ---------------------------------------------------------------------


def test_a_region_that_is_too_big_must_decrease():
    error_map = E.build_error_map(regional(cranium=(0.20, 1.40)))
    assert error_map["regions"]["cranium"]["direction"] == \
        C.Direction.DECREASE.value


def test_a_region_that_is_too_small_must_increase():
    error_map = E.build_error_map(regional(chin=(0.20, 0.60)))
    assert error_map["regions"]["chin"]["direction"] == \
        C.Direction.INCREASE.value


def test_a_region_the_right_size_but_the_wrong_shape_must_reshape():
    error_map = E.build_error_map(regional(muzzle=(0.20, 1.0)))
    assert error_map["regions"]["muzzle"]["direction"] == \
        C.Direction.RESHAPE.value


def test_a_passing_region_needs_no_move():
    error_map = E.build_error_map(regional(chin=(0.001, 1.40)))
    assert error_map["regions"]["chin"]["direction"] == \
        C.Direction.NONE.value


def test_a_signed_depth_can_supply_the_direction():
    report = {"regions": {"chin": {
        "confidence": C.Confidence.MEASURED.value,
        "boundary_mean_norm": 0.2,
        "depth_signed_mean_norm": 0.05}}}
    error_map = E.build_error_map(report)
    assert error_map["regions"]["chin"]["direction"] == \
        C.Direction.DECREASE.value


# ---------------------------------------------------------------------
# Priority
# ---------------------------------------------------------------------


def test_the_worst_failing_region_is_priority_one():
    error_map = E.build_error_map(regional(chin=0.30, ears=0.10))
    assert error_map["regions"]["chin"]["priority"] == 1
    assert error_map["regions"]["ears"]["priority"] == 2


def test_a_structurally_upstream_region_is_promoted():
    """Fixing the cranium moves everything mounted on it, so it is
    corrected before a smaller dependant even at a similar error."""
    error_map = E.build_error_map(regional(cranium=0.10, ears=0.11))
    assert error_map["regions"]["cranium"]["priority"] == 1


def test_a_regression_outranks_a_first_time_failure():
    """Undoing damage beats making progress."""
    parent = E.build_error_map(regional(eyes=0.001, chin=0.40))
    child = E.build_error_map(regional(eyes=0.20, chin=0.40),
                              parent=parent)
    assert child["regions"]["eyes"]["verdict"] == \
        C.Verdict.REGRESSED.value
    assert child["regions"]["eyes"]["priority"] == 1
    assert child["regions"]["chin"]["priority"] == 2


def test_passing_regions_have_no_priority():
    error_map = E.build_error_map(regional(chin=0.001, ears=0.30))
    assert error_map["regions"]["chin"]["priority"] is None


def test_priority_records_why():
    error_map = E.build_error_map(regional(cranium=0.20))
    because = error_map["regions"]["cranium"]["priority_because"]
    assert because["structural_precedence"] == \
        E.STRUCTURAL_PRECEDENCE[C.Region.CRANIUM]


# ---------------------------------------------------------------------
# Regression detection
# ---------------------------------------------------------------------


def test_a_passing_region_that_worsens_is_a_regression():
    parent = E.build_error_map(regional(eyes=0.010))
    child = E.build_error_map(regional(eyes=0.025), parent=parent)
    found = E.detect_regressions(child, parent)
    assert [r["region"] for r in found] == ["eyes"]
    assert found[0]["kind"] == "error_growth"


def test_noise_below_the_floor_is_not_a_regression():
    parent = E.build_error_map(regional(eyes=0.010))
    child = E.build_error_map(regional(eyes=0.0105), parent=parent)
    assert E.detect_regressions(child, parent) == []


def test_a_near_zero_champion_does_not_make_everything_a_regression():
    """Without the absolute floor, 0.0000001 -> 0.000001 is a 900%
    relative regression and every challenger would be rejected."""
    parent = E.build_error_map(regional(eyes=0.0000001))
    child = E.build_error_map(regional(eyes=0.000001), parent=parent)
    assert E.detect_regressions(child, parent) == []


def test_losing_the_ability_to_measure_a_passing_region_is_a_regression():
    parent = E.build_error_map(regional(eyes=0.001))
    child = E.build_error_map(regional(), parent=parent)
    found = E.detect_regressions(child, parent)
    assert [r["region"] for r in found] == ["eyes"]
    assert found[0]["kind"] == "lost_measurement"


def test_an_improving_region_is_not_a_regression():
    parent = E.build_error_map(regional(eyes=0.020))
    child = E.build_error_map(regional(eyes=0.005), parent=parent)
    assert E.detect_regressions(child, parent) == []


# ---------------------------------------------------------------------
# Champion / challenger — the rule that matters most
# ---------------------------------------------------------------------


def test_a_challenger_that_fixes_its_region_cleanly_is_accepted():
    champion = E.build_error_map(regional(chin=0.20, eyes=0.001))
    challenger = E.build_error_map(regional(chin=0.01, eyes=0.001),
                                   parent=champion)
    decision = E.accept_challenger(champion, challenger,
                                   target_region=C.Region.CHIN)
    assert decision["accepted"] is True
    assert "chin" in decision["reason"]


def test_a_challenger_that_breaks_a_protected_region_is_rejected():
    """The mission's worked example: eyes PASS in the champion,
    regress in the challenger, REJECT — even though the chin, which
    the challenger was sent to fix, genuinely improved."""
    champion = E.build_error_map(regional(chin=0.20, eyes=0.001))
    challenger = E.build_error_map(regional(chin=0.01, eyes=0.10),
                                   parent=champion)
    decision = E.accept_challenger(champion, challenger,
                                   target_region=C.Region.CHIN)
    assert decision["accepted"] is False
    assert "eyes" in decision["broken_protected"]
    assert "eyes" in decision["reason"]


def test_the_rejection_reason_names_the_region_that_was_broken():
    champion = E.build_error_map(regional(chin=0.20, ears=0.001))
    challenger = E.build_error_map(regional(chin=0.01, ears=0.30),
                                   parent=champion)
    decision = E.accept_challenger(champion, challenger,
                                   target_region=C.Region.CHIN)
    assert "ears" in decision["reason"]
    assert decision["regressions"]


def test_a_challenger_that_barely_moves_its_region_is_rejected():
    champion = E.build_error_map(regional(chin=0.200))
    challenger = E.build_error_map(regional(chin=0.199),
                                   parent=champion)
    decision = E.accept_challenger(champion, challenger,
                                   target_region=C.Region.CHIN)
    assert decision["accepted"] is False
    assert "material improvement" in decision["reason"]


def test_a_challenger_that_loses_its_target_measurement_is_rejected():
    champion = E.build_error_map(regional(chin=0.20))
    challenger = E.build_error_map(regional(), parent=champion)
    decision = E.accept_challenger(champion, challenger,
                                   target_region=C.Region.CHIN)
    assert decision["accepted"] is False
    assert "measured" in decision["reason"]


def test_a_decision_is_structured_not_a_bare_boolean():
    champion = E.build_error_map(regional(chin=0.20, eyes=0.001))
    challenger = E.build_error_map(regional(chin=0.01, eyes=0.10),
                                   parent=champion)
    decision = E.accept_challenger(champion, challenger,
                                   target_region=C.Region.CHIN)
    for field in ("accepted", "reason", "target_region",
                  "champion_error", "challenger_error", "regressions",
                  "protected_regions"):
        assert field in decision


# ---------------------------------------------------------------------
# A whole correction wave
# ---------------------------------------------------------------------


def test_a_wave_separates_the_good_challengers_from_the_destructive():
    champion = E.build_error_map(
        regional(chin=0.20, ears=0.20, eyes=0.001, cranium=0.001))
    challengers = {
        # fixes its chin cleanly
        C.Region.CHIN: E.build_error_map(
            regional(chin=0.01, ears=0.20, eyes=0.001, cranium=0.001),
            parent=champion),
        # fixes its ears but wrecks the eyes
        C.Region.EARS: E.build_error_map(
            regional(chin=0.20, ears=0.01, eyes=0.30, cranium=0.001),
            parent=champion),
    }
    ranked = E.rank_challengers(champion, challengers)
    assert ranked["accepted"] == ["chin"]
    assert ranked["rejected"] == ["ears"]
    assert "eyes" in ranked["decisions"]["ears"]["broken_protected"]


def test_a_combination_must_be_remeasured():
    """Independent improvements are not assumed to compose."""
    champion = E.build_error_map(regional(chin=0.20, ears=0.20))
    challengers = {
        C.Region.CHIN: E.build_error_map(regional(chin=0.01, ears=0.20),
                                         parent=champion),
        C.Region.EARS: E.build_error_map(regional(chin=0.20, ears=0.01),
                                         parent=champion),
    }
    ranked = E.rank_challengers(champion, challengers)
    assert sorted(ranked["combination_candidates"]) == ["chin", "ears"]
    assert ranked["combination_must_be_remeasured"] is True


# ---------------------------------------------------------------------
# Stuck and bouncing
# ---------------------------------------------------------------------


def test_no_progress_is_detected():
    maps = [E.build_error_map(regional(chin=0.20)) for _ in range(3)]
    assert E.progress_history(maps)["stop_reason"] == \
        C.StopReason.NO_PROGRESS.value


def test_oscillation_is_detected():
    values = [0.20, 0.10, 0.20, 0.10]
    maps = [E.build_error_map(regional(chin=v)) for v in values]
    assert E.progress_history(maps)["stop_reason"] == \
        C.StopReason.OSCILLATION.value


def test_steady_improvement_is_not_a_stop_reason():
    values = [0.40, 0.30, 0.20, 0.10]
    maps = [E.build_error_map(regional(chin=v)) for v in values]
    assert E.progress_history(maps)["stop_reason"] is None


def test_a_single_iteration_has_no_history():
    maps = [E.build_error_map(regional(chin=0.20))]
    assert E.progress_history(maps)["stop_reason"] is None


# ---------------------------------------------------------------------
# Determinism, thresholds, ordering
# ---------------------------------------------------------------------


def test_the_error_map_is_deterministic():
    report = regional(chin=0.20, ears=0.10, eyes=0.001)
    assert E.error_map_digest(E.build_error_map(report)) == \
        E.error_map_digest(E.build_error_map(report))


def test_regions_are_serialised_in_the_frozen_order():
    error_map = E.build_error_map(regional(chin=0.20))
    assert list(error_map["regions"]) == [r.value
                                          for r in C.REGION_ORDER]


def test_thresholds_are_injectable():
    strict = dict(E.DEFAULT_THRESHOLDS)
    strict["fail_above"] = {"value": 0.0001,
                            "state": C.ThresholdState.EXPERIMENTAL.value,
                            "evidence_needed": "test"}
    error_map = E.build_error_map(regional(chin=0.001), strict)
    assert error_map["regions"]["chin"]["verdict"] == \
        C.Verdict.FAIL.value


def test_the_map_records_the_thresholds_it_judged_on():
    error_map = E.build_error_map(regional(chin=0.20))
    assert error_map["thresholds"]["fail_above"]["value"] == \
        E.DEFAULT_THRESHOLDS["fail_above"]["value"]


def test_no_threshold_claims_to_be_production():
    for name, entry in E.DEFAULT_THRESHOLDS.items():
        assert entry["state"] == C.ThresholdState.EXPERIMENTAL.value, name
        assert entry["evidence_needed"], name


def test_every_region_has_a_structural_precedence():
    assert set(E.STRUCTURAL_PRECEDENCE) == set(C.Region)
