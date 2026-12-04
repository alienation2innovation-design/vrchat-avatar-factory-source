"""The EXPERIMENTAL N3 thresholds are evaluated here, never moved.

The first test pins the five numbers against the design contract. If a
later change edits a limit to let a candidate through, this test is
what fails, and that is its entire job.
"""
from __future__ import annotations

import pytest

from factory.generation import defectmap as dm


def test_the_five_limits_match_the_design_contract():
    """Verbatim from docs/afgen/WAVE-N3-DESIGN.md.

    A threshold moved to let a candidate through is not a threshold.
    """
    limits = {spec["id"]: (spec["limit"], spec["direction"])
              for spec in dm.N3_THRESHOLDS}
    assert limits == {
        1: (10.0, "at_least"),      # 2V/A >= 10 mm
        2: (0.20, "at_most"),       # thin_area_fraction <= 0.20
        3: (0, "at_most"),          # no detached at either ear root
        4: (0, "at_most"),          # no detached at muzzle or jaw
        5: (0.40, "at_most"),       # ear-band thin share <= 0.40
    }
    assert len(dm.N3_THRESHOLDS) == 5


def test_the_record_says_the_thresholds_are_experimental():
    report = dm.evaluate_thresholds({})
    assert "EXPERIMENTAL" in report["record_is"]
    assert "not factory doctrine" in report["record_is"]
    assert "not a threshold" in report["record_is"]


def test_criteria_six_seven_and_eight_are_named_as_absent():
    """Absence of evidence is not success, and an unevaluated criterion
    must not be silently dropped from the record."""
    report = dm.evaluate_thresholds({})
    assert set(report["not_evaluated_here"]) == {
        "6_framing", "7_reproducibility", "8_not_a_fluke"}


def test_an_empty_record_is_unknown_everywhere_and_never_eligible():
    report = dm.evaluate_thresholds({})
    assert report["verdict"] == "UNKNOWN"
    assert report["met"] == 0
    assert report["unknown"] == [1, 2, 3, 4, 5]


def test_unknown_is_never_counted_as_met():
    record = {
        "solidity_gate": {"mean_wall_from_volume_mm": 40.0,
                          "thin_area_fraction": 0.10},
        "zone_report": {"zones": {
            "ear_root_L": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 0},
            "ear_root_R": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 0},
            "muzzle": {"located": True, "detached_component_count": 0,
                       "detached_touching_count": 0},
            "jaw": {"located": True, "detached_component_count": 0,
                    "detached_touching_count": 0}}},
        "legacy_bands": {"bands": {"ear_band": {"thin_share": None}}},
    }
    report = dm.evaluate_thresholds(record)
    assert report["unknown"] == [5]
    assert report["verdict"] == "UNKNOWN"
    assert report["met"] == 4


def test_a_partially_located_zone_pair_is_unknown_not_met():
    """One clean ear root does not clear an ear root nobody located."""
    record = {
        "solidity_gate": {"mean_wall_from_volume_mm": 40.0,
                          "thin_area_fraction": 0.10},
        "zone_report": {"zones": {
            "ear_root_L": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 0},
            "ear_root_R": {"located": False},
            "muzzle": {"located": True, "detached_component_count": 0,
                       "detached_touching_count": 0},
            "jaw": {"located": True, "detached_component_count": 0,
                    "detached_touching_count": 0}}},
        "legacy_bands": {"bands": {"ear_band": {"thin_share": 0.1}}},
    }
    report = dm.evaluate_thresholds(record)
    criterion = next(c for c in report["criteria"] if c["id"] == 3)
    assert criterion["status"] == "UNKNOWN"
    assert criterion["detail"]["unlocated"] == ["ear_root_R"]
    assert "cannot clear" in criterion["detail"]["partial"]
    assert report["verdict"] == "UNKNOWN"


def test_a_single_failure_makes_the_verdict_not_eligible():
    record = {
        "solidity_gate": {"mean_wall_from_volume_mm": 3.2,
                          "thin_area_fraction": 0.10},
        "zone_report": {"zones": {
            "ear_root_L": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 0},
            "ear_root_R": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 0},
            "muzzle": {"located": True, "detached_component_count": 0,
                       "detached_touching_count": 0},
            "jaw": {"located": True, "detached_component_count": 0,
                    "detached_touching_count": 0}}},
        "legacy_bands": {"bands": {"ear_band": {"thin_share": 0.1}}},
    }
    report = dm.evaluate_thresholds(record)
    assert report["not_met"] == [1]
    assert report["verdict"] == "NOT_ELIGIBLE"


def test_criterion_three_takes_the_WORST_of_the_two_ear_roots():
    record = {
        "solidity_gate": {"mean_wall_from_volume_mm": 40.0,
                          "thin_area_fraction": 0.10},
        "zone_report": {"zones": {
            "ear_root_L": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 0},
            "ear_root_R": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 4},
            "muzzle": {"located": True, "detached_component_count": 0,
                       "detached_touching_count": 0},
            "jaw": {"located": True, "detached_component_count": 0,
                    "detached_touching_count": 0}}},
        "legacy_bands": {"bands": {"ear_band": {"thin_share": 0.1}}},
    }
    criterion = next(c for c in dm.evaluate_thresholds(record)["criteria"]
                     if c["id"] == 3)
    assert criterion["value"] == 4
    assert criterion["status"] == "NOT_MET"


def test_criteria_three_and_four_are_judged_on_TOUCHING_not_centroid():
    """N2-E's bilateral ear-root pair misses both zones on centroid
    while crossing them with its bounding box. Judged on centroid that
    mesh reports two clean ear roots; judged on the box it does not."""
    record = {
        "solidity_gate": {"mean_wall_from_volume_mm": 40.0,
                          "thin_area_fraction": 0.10},
        "zone_report": {"zones": {
            "ear_root_L": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 1},
            "ear_root_R": {"located": True,
                           "detached_component_count": 0,
                           "detached_touching_count": 1},
            "muzzle": {"located": True, "detached_component_count": 0,
                       "detached_touching_count": 0},
            "jaw": {"located": True, "detached_component_count": 0,
                    "detached_touching_count": 0}}},
        "legacy_bands": {"bands": {"ear_band": {"thin_share": 0.1}}},
    }
    criterion = next(c for c in dm.evaluate_thresholds(record)["criteria"]
                     if c["id"] == 3)
    assert criterion["value"] == 1
    assert criterion["status"] == "NOT_MET"
    assert criterion["detail"]["per_zone_by_centroid"] == {
        "ear_root_L": 0, "ear_root_R": 0}
    assert "BOUNDING-BOX INTERSECTION" in criterion["detail"]["judged_on"]


def test_criterion_five_is_judged_on_the_ORIGINAL_ear_band():
    """The threshold was derived from N2's `ear_band` tag. Re-basing it
    on the new zones in the same step would make the change
    unauditable, so the record says which definition was used."""
    criterion = next(c for c in dm.evaluate_thresholds({})["criteria"]
                     if c["id"] == 5)
    assert "ORIGINAL N2" in criterion["detail"]["definition"]
    assert criterion["measure"] == "legacy_bands.ear_band.thin_share"


def test_the_verdict_names_the_criteria_it_covers():
    record = {
        "solidity_gate": {"mean_wall_from_volume_mm": 40.0,
                          "thin_area_fraction": 0.10},
        "zone_report": {"zones": {
            name: {"located": True, "detached_component_count": 0,
                   "detached_touching_count": 0}
            for name in ("ear_root_L", "ear_root_R", "muzzle", "jaw")}},
        "legacy_bands": {"bands": {"ear_band": {"thin_share": 0.1}}},
    }
    report = dm.evaluate_thresholds(record)
    assert report["verdict"] == \
        "ELIGIBLE_FOR_VISUAL_REVIEW_ON_CRITERIA_1_TO_5"
    assert "approves nothing" in report["verdict_means"]
    assert "Gary is the visual gate" in report["verdict_means"]


def test_there_is_no_blended_score_anywhere_in_the_report():
    report = dm.evaluate_thresholds({})
    assert "no blended solidity score" in report["no_aggregate"]
    assert "score" not in report
    assert "rank" not in report
    for criterion in report["criteria"]:
        assert "weight" not in criterion


@pytest.mark.parametrize("value,limit,direction,expected", [
    (10.0, 10.0, "at_least", True),
    (9.999, 10.0, "at_least", False),
    (0.20, 0.20, "at_most", True),
    (0.201, 0.20, "at_most", False),
    (None, 10.0, "at_least", None),
])
def test_judgement_is_inclusive_at_the_limit(value, limit, direction,
                                             expected):
    met, _why = dm._judge(value, limit, direction)
    assert met is expected
