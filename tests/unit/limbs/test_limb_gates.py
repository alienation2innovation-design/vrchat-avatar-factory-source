"""The limb section gates: placeholders that say so, limits that come
from the calibration controls and nowhere else, and negative controls
that still fire on the recorded figures.
"""
from __future__ import annotations

import pytest

from factory.limbs import gates as lg
from factory.limbs import limbfacts as LF
from factory.motion import certificate
from factory.motion.gates import FAIL, GateSet, PASS, UNMEASURED
from test_limbfacts import (identity_inputs, recorded_posed,
                            recorded_rest_and_source)

EXPECTED = ("limb_section_valid", "limb_forearm_rest_depth", "limb_palm_rest_area",
            "limb_forearm_posed_area", "limb_palm_posed_area",
            "limb_elbow_crease_bunching", "limb_helper_driven",
            "limb_runtime_matches_control")


def test_the_eight_gates_and_no_duplicates():
    assert lg.REGISTERED_GATE_NAMES == EXPECTED
    assert len(lg.BY_NAME) == 8
    # nine distinct facts (the runtime gate reads a figure and its
    # tolerance), and no two gates read the same fact
    reads = [key for g in lg.GATES for key in g.needs]
    assert len(reads) == len(set(reads)) == 9


def test_every_gate_declares_itself_provisional_and_says_why():
    for gate in lg.GATES:
        assert gate.provisional is True, gate.name
        assert gate.provisional_why and len(gate.provisional_why) > 40, gate.name
    rows = lg.contract_rows()
    assert [r["gate"] for r in rows] == list(EXPECTED)
    for row in rows:
        assert row["provisional"] is True and row["why"] and row["expires_when"]


def test_limits_are_the_rigid_ratio_within_the_instruments_resolution_and_nothing_else():
    """1.000 is what the rigid-transform control measures; 0.01 is the
    section suite's own resolution. No limit is a candidate's number."""
    assert lg.RIGID_RATIO == 1.0
    assert lg.RESOLUTION == 0.01
    for name in ("limb_forearm_rest_depth", "limb_palm_rest_area",
                 "limb_forearm_posed_area", "limb_palm_posed_area"):
        gate = lg.BY_NAME[name]
        assert gate.kind == "ge" and gate.limit == pytest.approx(1.0 - 0.01), name
    assert lg.BY_NAME["limb_elbow_crease_bunching"].kind == "le"
    assert lg.BY_NAME["limb_elbow_crease_bunching"].limit == pytest.approx(1.0 + 0.01)
    assert lg.BY_NAME["limb_section_valid"].kind == "ge"
    assert lg.BY_NAME["limb_section_valid"].limit == 1.0
    assert lg.BY_NAME["limb_helper_driven"].kind == "eq"
    assert lg.BY_NAME["limb_helper_driven"].equals is True
    # the recorded worst figures must not coincide with any limit: a limit
    # tuned so the current result passes would sit at or under them
    recorded = {v for g in lg.GATES for v in g.fails_on.values() if isinstance(v, float)}
    for g in lg.GATES:
        if g.kind == "ge":
            assert all(g.limit > v for v in g.fails_on.values() if isinstance(v, float)), g.name
        if g.kind == "le":
            assert all(g.limit < v for v in g.fails_on.values() if isinstance(v, float)), g.name
    assert 0.78 in recorded and 0.38 in recorded and 0.71 in recorded and 1.49 in recorded


def test_every_gate_names_a_control_it_fails():
    for gate in lg.GATES:
        assert gate.fails_on, f"{gate.name} names no build it is known to fail"


def test_absolute_gates_say_why_and_ratio_gates_are_not_absolute():
    absolute = sorted(g.name for g in lg.GATES if g.absolute)
    assert absolute == ["limb_helper_driven", "limb_runtime_matches_control"]
    for g in lg.GATES:
        if g.absolute:
            assert g.absolute_why
        else:
            assert "ratio" in g.unit or "fraction" in g.unit, g.name


# --------------------------------------------------------------------------
# negative controls, as the certificate checks them
# --------------------------------------------------------------------------

def _controls():
    rest, source = recorded_rest_and_source()
    all_poses = LF.facts_from_reports(rest, source, recorded_posed(), None)
    neutral = LF.facts_from_reports(rest, source,
                                    recorded_posed(("arm.forward", "arm.overhead")), None)
    rest_only = LF.facts_from_reports(rest, source, None, None)
    return {lg.CONTROL_REST: rest_only,
            lg.CONTROL_ALL_POSES: all_poses,
            lg.CONTROL_NEUTRAL: neutral,
            lg.CONTROL_HELPER: {"limbs": {LF.HELPER_FACT: False}},
            lg.CONTROL_RUNTIME: {"limbs": {LF.DISAGREEMENT_FACT: 5.0,
                                           LF.TOLERANCE_FACT: 1.0}}}


def test_every_gate_still_fails_the_control_it_names_at_the_value_it_names():
    """`certificate.check_negative_controls` over the recorded figures:
    no gate has stopped firing and no recorded value disagrees with
    what the reducer measures on the recorded census."""
    report = certificate.check_negative_controls(GateSet(lg.GATES), _controls())
    assert report["gates_that_stopped_firing"] == []
    assert report["gates_whose_control_value_disagrees"] == []
    assert report["undemonstrated"] == []
    assert report["sound"] is True and report["vacuous"] is False
    for name in EXPECTED:
        row = report["rows"][name]
        assert row["demonstrated"], name
        assert set(row["names"]) == set(lg.BY_NAME[name].fails_on)
        assert sorted(r["control"] for r in row["still_fails"]) == sorted(row["names"]), name


def test_the_identity_fixture_passes_every_gate_and_so_leaves_valid_cases_alone():
    rest, source, replay, dump = identity_inputs()
    facts = LF.facts_from_reports(rest, source, replay, dump)
    results = GateSet(lg.GATES).evaluate(facts)
    assert {name: row["status"] for name, row in results.items()} == {
        name: PASS for name in EXPECTED}


def test_a_gate_set_evaluation_with_no_runtime_reading_is_unmeasured_never_pass():
    rest, source, replay, _ = identity_inputs()
    facts = LF.facts_from_reports(rest, source, replay, None)
    gate_set = GateSet(lg.GATES, tolerated=lg.contract_rows())
    results = gate_set.evaluate(facts)
    assert results["limb_helper_driven"]["status"] == UNMEASURED
    assert results["limb_runtime_matches_control"]["status"] == UNMEASURED
    assert results["limb_helper_driven"]["tolerated"] is True
    assert results["limb_helper_driven"]["provisional"] is True
    verdict = gate_set.verdict(results)
    assert sorted(verdict["tolerated_unmeasured"]) == [
        "limb_helper_driven", "limb_runtime_matches_control"]
    assert verdict["required_failed"] == [] and verdict["required_unmeasured"] == []
    # and without the tolerated rows the same absence is a refusal
    bare = GateSet(lg.GATES).verdict(GateSet(lg.GATES).evaluate(facts))
    assert sorted(bare["unmeasured_not_tolerated"]) == [
        "limb_helper_driven", "limb_runtime_matches_control"]
    assert bare["satisfied"] is False


def test_a_provisional_fail_is_a_finding_and_not_a_refusal():
    rest, source = recorded_rest_and_source()
    facts = LF.facts_from_reports(rest, source, recorded_posed(), None)
    gate_set = GateSet(lg.GATES, tolerated=lg.contract_rows())
    results = gate_set.evaluate(facts)
    assert results["limb_palm_posed_area"]["status"] == FAIL
    verdict = gate_set.verdict(results)
    assert "limb_palm_posed_area" in verdict["provisional_findings"]
    assert verdict["non_required_failed"] == []
    assert verdict["required_failed"] == []
