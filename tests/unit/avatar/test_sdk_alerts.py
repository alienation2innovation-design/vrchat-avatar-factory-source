"""The SDK panel as structured QA, and evidence that agrees with itself.

The panel raises its findings into a UI, where they can only be
photographed -- which is why every conversation about this avatar's
alerts began with a screenshot and a guess about what was below the
fold. `Alerts.cs` reproduces them from the SDK's own public validators
as rows.

The bug pinned here is subtler than a missing alert: the ratings are
keyed by CATEGORY (`PolyCount`) and the raw values by the stats
object's FIELD (`polyCount`). Matching them exactly returned -1 for
every row, so the inventory could say an avatar was over budget but not
by how much -- and a `-1` in evidence reads like a measurement rather
than a lookup that failed.
"""
import json
from pathlib import Path

import cshelpers
import pytest

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"
EVIDENCE = REPO / "builds" / "_avatar" / "lord-zyvrax"


def alerts_code() -> str:
    return cshelpers.code_only(BRIDGE / "Alerts.cs")


# --- the inventory is built from the SDK's own validators ------------

def test_alerts_come_from_the_sdks_public_validators():
    code = alerts_code()
    assert "GetOversizeTextureImporters" in code
    assert "GetBoxFilteredTextureImporters" in code
    assert "PerformanceRatings" in code


def test_every_alert_carries_what_a_decision_needs():
    """A row nobody can act on is a screenshot with extra steps."""
    code = alerts_code()
    for field in ('"severity"', '"metric"', '"measured"', '"cause"',
                  '"fixable"', '"cost_of_fix"', '"blocking"'):
        assert field in code, field


def test_the_measured_value_survives_the_naming_difference():
    """Ratings are keyed `PolyCount`, values `polyCount`. An exact
    match returned -1 for every row."""
    code = alerts_code()
    assert "OrdinalIgnoreCase" in code


def test_ratings_are_cleared_between_runs():
    """Stale rows would make the inventory describe a previous avatar."""
    code = cshelpers.code_only(BRIDGE / "Save.cs")
    assert "PerformanceRatings.Clear()" in code
    assert "PerformanceValues.Clear()" in code


def test_box_is_flagged_and_kaiser_is_the_remedy():
    """Stated the wrong way round once, in a plan. The SDK skips
    everything that is NOT Box, and its own fix sets KaiserFilter."""
    code = alerts_code()
    assert "box_mipmap_filter" in code
    assert "Kaiser is sharper" in code


# --- the live evidence must agree with itself ------------------------

def _report() -> dict:
    path = EVIDENCE / "assemble-android-report.json"
    if not path.is_file():
        pytest.skip("no Android assemble on this machine yet")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_inventory_and_the_performance_block_agree():
    """THE ACCEPTANCE CRITERION. Two numbers for one metric in one
    report is worse than one number, because it invites choosing."""
    report = _report()
    measured = report["validation"]["performance"]["measured"]
    for row in report["sdk_alerts"]["alerts"]:
        if not row["metric"][0].isupper():
            continue
        field = row["metric"][0].lower() + row["metric"][1:]
        if field not in measured:
            continue
        assert row["measured"] == measured[field], (
            f"{row['metric']}: alert says {row['measured']}, "
            f"performance says {measured[field]}")


def test_no_stale_or_fallback_values_in_the_inventory():
    for row in _report()["sdk_alerts"]["alerts"]:
        for key, value in row.items():
            assert value != -1, f"{row['alert']}.{key} is a failed lookup"
            assert value is not None, f"{row['alert']}.{key} is null"
            assert value != "unknown", f"{row['alert']}.{key} is unknown"


def test_nothing_blocking_remains():
    report = _report()
    assert report["sdk_alerts"]["blocking"] == 0
    assert report["validation"]["illegal_shaders"] == []
    assert report["validation"]["illegal_components"] == []
