"""The population report, and the baseline it must not have moved.

The wave's whole argument is a seven-row table. This lane re-measures
it with a new wrapper around the same primitives, so the report has to
prove the numbers did not move rather than assert it.
"""
from __future__ import annotations

import json

import pytest

from factory.generation import defectmap as dm


def test_the_published_table_is_carried_as_data():
    """Seven rows, quoted verbatim from the design document. Retyping
    them into prose is how a number stops being auditable."""
    assert set(dm.PUBLISHED_N2_TABLE) == {
        "N2-A", "N2-B", "N2-C", "N2-D", "N2-E", "N1-A", "N1-B"}
    assert dm.PUBLISHED_N2_TABLE["N2-C"]["mean_wall_mm"] == 3.197
    assert dm.PUBLISHED_N2_TABLE["N1-B"]["mean_wall_mm"] == 38.496
    assert dm.PUBLISHED_N2_TABLE["N1-B"]["thin_pct"] == 15.92
    # N2-C and N2-D are the same mesh; the table says so and so must we.
    assert dm.PUBLISHED_N2_TABLE["N2-C"] == dm.PUBLISHED_N2_TABLE["N2-D"]
    # Three rows never published an ear-band figure. `None` is the
    # honest carrier for that, not 0.0.
    for label in ("N2-A", "N1-A", "N1-B"):
        assert dm.PUBLISHED_N2_TABLE[label]["ear_band_thin_pct"] is None


def test_a_matching_re_measurement_reads_unchanged():
    published = dm.PUBLISHED_N2_TABLE["N2-C"]
    check = dm._baseline_check("N2-C", {
        "mean_wall_from_volume_mm": published["mean_wall_mm"],
        "thin_area_fraction": published["thin_pct"] / 100.0,
        "ear_band_thin_share": published["ear_band_thin_pct"] / 100.0,
        "loose_area_fraction": published["loose_pct"] / 100.0,
    })
    assert check["verdict"] == "UNCHANGED"
    assert check["moved"] == []


def test_rounding_of_the_published_figure_is_not_a_regression():
    """N1-B's `loose %` was published as `0.14` -- two decimals. The
    re-measurement is 0.1425, which IS 0.14 at that precision. A flat
    relative tolerance calls this MOVED and reports a regression that
    is nothing but the original rounding."""
    check = dm._baseline_check("N1-B", {
        "mean_wall_from_volume_mm": 38.4959,
        "thin_area_fraction": 0.15920,
        "ear_band_thin_share": 0.0778,
        "loose_area_fraction": 0.001425,
    })
    assert check["verdict"] == "UNCHANGED"
    row = check["rows"]["loose_pct"]
    assert row["published_decimals"] == 2
    assert row["measured_rounded_to_published_precision"] == 0.14
    assert row["delta"] == pytest.approx(0.0025)


@pytest.mark.parametrize("value,decimals", [
    (0.14, 2), (38.496, 3), (15.92, 2), (0.0745, 4), (0.0, 0),
])
def test_published_precision_is_read_from_how_it_was_written(
        value, decimals):
    assert dm._published_decimals(value) == decimals


def test_a_moved_number_is_reported_with_both_values():
    check = dm._baseline_check("N2-C", {
        "mean_wall_from_volume_mm": 5.0,
        "thin_area_fraction": 0.8985,
        "ear_band_thin_share": 0.8196,
        "loose_area_fraction": 0.001643,
    })
    assert check["verdict"] == "MOVED"
    assert check["moved"] == ["mean_wall_mm"]
    row = check["rows"]["mean_wall_mm"]
    assert row["published"] == 3.197
    assert row["measured"] == 5.0
    assert row["delta"] == pytest.approx(1.803)


def test_an_unpublished_column_is_not_published_not_a_failure():
    check = dm._baseline_check("N1-A", {
        "mean_wall_from_volume_mm": 2.704,
        "thin_area_fraction": 0.9905,
        "ear_band_thin_share": 0.5,
        "loose_area_fraction": 0.0,
    })
    assert check["rows"]["ear_band_thin_pct"]["verdict"] == \
        "NOT_PUBLISHED"
    assert check["verdict"] == "UNCHANGED"


def test_a_mesh_outside_the_table_has_nothing_to_compare():
    check = dm._baseline_check("FIXTURE", {})
    assert check["verdict"] == "NO_PUBLISHED_ROW"
    assert check["published"] is None


def test_a_row_for_a_frameless_mesh_still_answers_every_zone(
        fixture_path):
    """No frame means no zone can mean anything, but every zone must
    still appear in the row with the same shape."""
    outcome = dm.defect_map(fixture_path, stated_front="-Y",
                            stated_up="+Z", label="REFUSED",
                            measure_thickness=False)
    row = dm.population_row(outcome["record"])
    assert set(row["zones"]) == set(dm.ZONE_NAMES)
    for entry in row["zones"].values():
        assert entry["located"] is False
        assert entry["detached"] is None
        assert entry["detached_touching"] is None
        assert entry["unknown_reason"]


def test_population_row_puts_the_new_zones_beside_the_old_bands(
        fixture_record):
    row = dm.population_row(fixture_record)
    assert set(row["zones"]) == set(dm.ZONE_NAMES)
    assert all("detached_touching" in z for z in row["zones"].values())
    assert "ear_band" in row["legacy_bands"]
    assert set(row["criteria"]) == {"1", "2", "3", "4", "5"}
    assert row["source_sha256"] == fixture_record["source_sha256"]
    assert row["verdict"] == fixture_record["thresholds"]["verdict"]


def test_population_row_carries_both_component_definitions(
        fixture_record):
    row = dm.population_row(fixture_record)
    assert row["vertex_components"] == 4
    assert row["manifold_edge_shells"] == 4


def test_solidity_report_keeps_the_threshold_record_intact(
        fixture_record):
    report = dm.solidity_report({"FIXTURE": fixture_record})
    record = report["thresholds_record"]
    assert "EXPERIMENTAL" in record["record_is"]
    assert "NOT modified by this lane" in record["record_is"]
    assert [spec["limit"] for spec in record["criteria"]] == \
        [10.0, 0.20, 0, 0, 0.40]
    assert set(record["not_evaluated_here"]) == {
        "6_framing", "7_reproducibility", "8_not_a_fluke"}


def test_solidity_report_is_json_serialisable(fixture_record):
    report = dm.solidity_report({"FIXTURE": fixture_record})
    text = json.dumps(report, sort_keys=True, default=float)
    assert "no blended score" in text
    assert json.loads(text)["population"][0]["label"] == "FIXTURE"


def test_solidity_report_states_the_mm_assumption(fixture_record):
    report = dm.solidity_report({"FIXTURE": fixture_record})
    assert "STATED ASSUMPTION" in \
        report["columns_are"]["mm_carry_an_assumption"]
    assert "UPPER BOUND" in report["columns_are"]["thin_area_fraction"]
    assert "LOWER BOUND" in report["columns_are"]["loose_area_fraction"]


def test_the_index_lists_every_unlocated_zone_with_its_reason(
        fixture_record):
    overlays = {"FIXTURE": {"overlays": {"front": {}, "profile": {}}}}
    index = dm.overlay_index({"FIXTURE": fixture_record}, overlays)
    assert "`FIXTURE_front.png`" in index
    assert "`FIXTURE_profile.png`" in index
    assert "`neck_cut`" in index
    assert "not a flat cut" in index
    assert "Gary is the visual gate" in index
    assert "CHARACTER LEFT" in index
    assert "never merged into a" in index
