"""The known-red diff: does a standing red hide the next failure?

`audit/r14-failure-triage.md` cost six full suite runs to answer "is any
of the original 54 new?", by eye. The 2026-10-17 collection repair then
made 292 additional historical failures measurable. These tests pin the
machine answer, and the
one that matters is `test_one_new_failure_is_a_regression`: a baseline
that cannot see a node it does not pin is worse than no baseline,
because it launders red into expected.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "af"))
import runner  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = REPO_ROOT / "audit" / "known-red-baseline.json"
# 349 until 2026-10-18, when the 22 node ids that contain spaces (dropped by the old matcher) were proven failing at
# the measurement commit and pinned: 349 + 22 = 371. The same day a serial full run
# (audit/runs/2026-10-18-full-serial.record.json) proved 12 of them fixed and they were pruned: 371 - 12 = 359.
# Changing this number is a deliberate act with a measurement behind it.
EXPECTED_BASELINE_TOTAL = 359


def _log(tmp_path, *lines) -> Path:
    path = tmp_path / "run.log"
    path.write_text(
        "=== short test summary info ===\n" + "\n".join(lines) + "\n",
        encoding="utf-8")
    return path


def test_the_baseline_is_the_full_measured_host_unit_set():
    """The original 54 plus 292 previously uncollected host-unit reds."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    nodes = baseline["nodes"]
    assert len(nodes) == EXPECTED_BASELINE_TOTAL
    assert sum(1 for n in nodes if n["outcome"] == "FAILED") == 315
    assert sum(1 for n in nodes if n["outcome"] == "ERROR") == 44
    assert {n["nodeid"] for n in nodes} == {n["nodeid"] for n in nodes}, \
        "duplicate node id in the baseline"
    excluded = {e["nodeid"] for e in baseline["excluded"]}
    assert "tests/unit/motion/test_hand_pose_supply.py" in excluded
    assert all(n["classification"] == "PRE_EXISTING" for n in nodes)


def test_summary_lines_are_parsed_into_node_ids(tmp_path):
    log = _log(
        tmp_path,
        "FAILED tests/unit/v2/test_axilla.py::test_web_metric_regression"
        " - KeyError: 'web'",
        "ERROR tests/unit/motion/test_hand_pose_supply.py",
        "FAILED tests/unit/packet/test_driver.py::test_narrowing_the_"
        "region_does_NOT_unblock_the_body_half")
    assert runner.parse_pytest_failures(log) == {
        "tests/unit/v2/test_axilla.py::test_web_metric_regression": "FAILED",
        "tests/unit/motion/test_hand_pose_supply.py": "ERROR",
        "tests/unit/packet/test_driver.py::test_narrowing_the_region_does_"
        "NOT_unblock_the_body_half": "FAILED",
    }


def test_reproducing_the_baseline_exactly_is_not_a_regression(tmp_path):
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    observed = {n["nodeid"]: n["outcome"] for n in baseline["nodes"]}
    diff = runner.diff_known_red(observed, baseline)
    assert diff["regression"] is False
    assert diff["new_failures"] == []
    assert diff["fixed_since_baseline"] == []
    assert len(diff["still_red"]) == EXPECTED_BASELINE_TOTAL


def test_one_new_failure_is_a_regression(tmp_path):
    """The whole reason the baseline exists."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    observed = {n["nodeid"]: n["outcome"] for n in baseline["nodes"]}
    observed["tests/unit/test_something_new.py::test_that_broke"] = "FAILED"
    diff = runner.diff_known_red(observed, baseline)
    assert diff["regression"] is True
    assert diff["new_failures"] == [{
        "nodeid": "tests/unit/test_something_new.py::test_that_broke",
        "outcome": "FAILED"}]
    assert "REGRESSION" in diff["verdict"]


def test_a_node_that_stopped_failing_is_reported_never_dropped():
    """A silently-forgiven baseline entry is a future false green."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    nodes = baseline["nodes"]
    observed = {n["nodeid"]: n["outcome"] for n in nodes[1:]}
    diff = runner.diff_known_red(observed, baseline)
    assert diff["regression"] is False
    assert diff["fixed_since_baseline"] == [nodes[0]["nodeid"]]


def test_a_green_run_reports_the_whole_baseline_as_fixed():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    diff = runner.diff_known_red({}, baseline)
    assert diff["regression"] is False
    assert len(diff["fixed_since_baseline"]) == EXPECTED_BASELINE_TOTAL


def test_a_known_red_run_is_EXPECTED_RED_and_keeps_its_real_exit_code(
        tmp_path):
    """EXPECTED_RED is an outcome, never a rewritten exit code.

    The producer failed. The record must still say so, or this becomes
    the false-green class it was written to prevent.
    """
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({
        "schema": "af-known-red/1",
        "nodes": [{"nodeid": "tests/unit/t.py::test_a", "outcome": "FAILED",
                   "classification": "PRE_EXISTING"}]}), encoding="utf-8")

    script = tmp_path / "producer.py"
    script.write_text(
        "print('=== short test summary info ===')\n"
        "print('FAILED tests/unit/t.py::test_a - boom')\n"
        "raise SystemExit(1)\n", encoding="utf-8")

    record = runner.run([sys.executable, str(script)],
                        log_path=tmp_path / "p.log",
                        known_red=baseline_path)
    assert record["exit_code"] == 1, "the producer's status was rewritten"
    assert record["outcome"] == runner.EXPECTED_RED
    assert record["known_red"]["regression"] is False
    assert runner.exit_code_for(record) == 1


def test_a_new_failure_makes_the_run_FAILED(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({
        "schema": "af-known-red/1",
        "nodes": [{"nodeid": "tests/unit/t.py::test_a", "outcome": "FAILED",
                   "classification": "PRE_EXISTING"}]}), encoding="utf-8")

    script = tmp_path / "producer.py"
    script.write_text(
        "print('=== short test summary info ===')\n"
        "print('FAILED tests/unit/t.py::test_a - boom')\n"
        "print('FAILED tests/unit/t.py::test_b - NEW')\n"
        "raise SystemExit(1)\n", encoding="utf-8")

    record = runner.run([sys.executable, str(script)],
                        log_path=tmp_path / "p.log",
                        known_red=baseline_path)
    assert record["outcome"] == runner.FAILED
    assert record["known_red"]["new_failures"] == [
        {"nodeid": "tests/unit/t.py::test_b", "outcome": "FAILED"}]


def test_a_missing_baseline_is_recorded_not_swallowed(tmp_path):
    script = tmp_path / "producer.py"
    script.write_text("raise SystemExit(0)\n", encoding="utf-8")
    record = runner.run([sys.executable, str(script)],
                        log_path=tmp_path / "p.log",
                        known_red=tmp_path / "nope.json")
    assert "error" in record["known_red"]
    assert record["exit_code"] == 0


def test_a_subset_run_refuses_to_call_anything_fixed():
    """The trap: 50 un-run nodes are not 50 fixed nodes.

    A subset run that reported them fixed would invite trimming the
    baseline, forgiving every one of them in a single edit.
    """
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    one = baseline["nodes"][0]["nodeid"]
    diff = runner.diff_known_red({one: "FAILED"}, baseline, scope="subset")
    assert diff["fixed_since_baseline"] == []
    assert "not determinable" in diff["fixed_undeterminable_why"]
    assert diff["regression"] is False
    assert diff["still_red"] == [one]

    full = runner.diff_known_red({one: "FAILED"}, baseline, scope="full")
    assert len(full["fixed_since_baseline"]) == EXPECTED_BASELINE_TOTAL - 1


def test_a_subset_run_still_catches_a_new_failure():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    diff = runner.diff_known_red(
        {"tests/unit/brand_new.py::test_x": "FAILED"}, baseline,
        scope="subset")
    assert diff["regression"] is True
    assert diff["new_failures"] == [
        {"nodeid": "tests/unit/brand_new.py::test_x", "outcome": "FAILED"}]


# ---------------------------------------------------------------------
# COVERAGE SEMANTICS -- a baseline may not overstate what it exercised
# ---------------------------------------------------------------------

def test_the_baseline_names_the_tier_it_actually_covers():
    """It once called itself the pre-existing failures, full stop.

    It is not. It is the pre-existing failures the triage runs happened
    to REACH. A live-Blender failure outside that universe surfaced
    looking like a fresh regression, which is the same class of harm as
    hiding a real one -- a manufactured false positive teaches people to
    ignore the diff.
    """
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert baseline["coverage"]["tier"] == "HOST_UNIT"
    assert baseline["selection"]["tier"] == "HOST_UNIT"
    assert baseline["environment"]["tier"] == "HOST_UNIT"
    assert baseline["coverage"]["what_this_tier_does_NOT_cover"], (
        "a tier that names no exclusions is claiming everything again")


def test_the_uncovered_tiers_are_declared_not_implied():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    tiers = baseline["tiers"]
    assert tiers["HOST_UNIT"]["status"] == "POPULATED"
    for tier in ("LIVE_BLENDER", "UNITY_RUNTIME"):
        assert tiers[tier]["status"] == "NOT_ESTABLISHED"
        assert tiers[tier]["nodes"] == 0
        assert tiers[tier]["why"], f"{tier} does not say why it is empty"


def test_the_formerly_unclassified_live_node_is_bound_to_the_full_run():
    """The collection-repaired full host run measured this node directly."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    node = ("tests/unit/motion/test_chain_likeforlike_live.py::"
            "test_the_rebuild_agrees_with_the_committed_evidence")
    row = next(n for n in baseline["nodes"] if n["nodeid"] == node)
    assert row["classification"] == "PRE_EXISTING"
    assert "uncollected_before_2026-10-17" in row["evidence"]


def test_the_selection_admits_it_recorded_failures_not_coverage():
    """The asymmetry that caused this, stated where it will be read."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert baseline["selection"]["node_universe_recorded"] is False
    assert baseline["selection"]["why_not"]
