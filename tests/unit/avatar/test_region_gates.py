import json
from pathlib import Path

import pytest

from factory.avatar import c5_compat, region_gates


ROOT = Path(__file__).resolve().parents[3]


def test_frozen_shared_limits_are_exactly_the_torso_limits():
    assert region_gates.LIMITS == c5_compat.TORSO_LIMITS
    assert region_gates.interfaces("torso-back-pelvis") == c5_compat.TORSO_INTERFACES


def test_torso_problem_order_and_bytes_are_unchanged_for_real_metrics():
    paths = sorted((ROOT / "docs/r14/evidence/base-v1/candidate5/torso").glob("i00[2-6]/metrics.json"))
    assert len(paths) == 5
    for path in paths:
        metrics = json.loads(path.read_text("utf-8"))
        old = c5_compat.torso_problems(metrics, bake_gates=False)      # bake gates are assembly gates (bake-at-assembly, 2026-10-19)
        new = region_gates.problems("torso-back-pelvis", metrics)
        assert new == old
        assert json.dumps(new, separators=(",", ":")) == json.dumps(old, separators=(",", ":"))


def test_relief_dispatch_is_exact_for_known_bad_control():
    fixture = json.loads((ROOT / "tests/fixtures/torso/i002_relief.json").read_text("utf-8"))
    assert region_gates.relief_problems("torso-back-pelvis", fixture["relief"]) == c5_compat.relief_problems(fixture["relief"])


def test_unknown_region_fails_closed():
    with pytest.raises(KeyError, match="unknown region"):
        region_gates.problems("hands", {})
    with pytest.raises(KeyError, match="unknown region"):
        region_gates.interfaces("hands")


def test_neck_shoulders_profile_is_registered_and_fails_closed_on_missing_measurements():
    assert region_gates.interfaces("neck-shoulders") == ("input", "head", "shoulder-left", "shoulder-right")
    assert region_gates.problems("neck-shoulders", {})                      # no measurement is a failure, never a pass
    with pytest.raises(KeyError):
        region_gates.problems("not-a-region", {})


def test_part_b_regions_are_registered_with_their_declared_rings_and_fail_closed():
    expect = {"upper-arms-elbows": ("shoulder-left", "elbow-left", "shoulder-right", "elbow-right"), "forearms-wrists": ("elbow-left", "wrist-left", "elbow-right", "wrist-right"),
              "thighs-knees": ("hip-left", "knee-left", "hip-right", "knee-right"), "lower-legs-ankles-feet": ("knee-left", "knee-right"), "tail": ("tail-root",), "head-face-ears": ("neck-head",)}
    for region, rings in expect.items():
        assert region_gates.interfaces(region) == rings
        assert region_gates.problems(region, {})                         # no measurement is a failure, never a pass


def test_the_coverage_minimum_is_capped_for_a_region_smaller_than_the_torso_and_nothing_else_moves():
    from factory.avatar import neck_region as N
    lim = region_gates.LIMITS
    m = {"source_points_measured": 3300, "source_points_total": 8000}
    assert not any("source points measured" in x for x in N.neck_problems(m, lim))              # 3,300 >= 40 % of 8,000
    m2 = {"source_points_measured": 3300, "source_points_total": 80000}
    assert any("source points measured" in x for x in N.neck_problems(m2, lim))                  # a large region still needs min(10,000, 40 %)
    assert lim["min_skin_targets"] == 10000                                                      # the shared limit itself is untouched
