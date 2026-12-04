"""The move must change nothing, and the contract must change the set.

Two questions, and they pull in opposite directions, which is why they
are tested together:

  * generalising the gates into a library must not have changed a
    single verdict the Zyvrax wave recorded -- so the golden here is
    the verdicts the PRE-MOVE module actually wrote against five real
    builds, not verdicts recomputed by the code under test;
  * selecting gates by contract must genuinely change which rules run,
    or the contract layer is decoration.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import gates as motion_gates
from factory.motion.gates import (
    FAIL, NOT_APPLICABLE, PASS, UNMEASURED, Gate, GateSet, ThresholdError,
)
from factory.qa import zyvrax_gates

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = (REPO_ROOT / "tests" / "fixtures" / "motion"
          / "zyvrax-gate-verdicts.json")


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


# --------------------------------------------------------------------
# The move changed nothing
# --------------------------------------------------------------------

def test_the_original_list_is_still_the_original_list():
    assert len(zyvrax_gates.GATES) == 23
    assert [g.name for g in zyvrax_gates.GATES] == list(
        motion_gates.ZYVRAX_GATE_ORDER)


def test_the_shim_and_the_library_share_one_definition_per_rule():
    """Two copies of a rule is two rules that can disagree."""
    for gate in zyvrax_gates.GATES:
        assert gate is motion_gates.GATE_LIBRARY[gate.name]


@pytest.mark.parametrize(
    "build",
    ["pc_frozen", "pc_corrected_published", "pc_repaired",
     "good_published", "good_protected"])
def test_every_recorded_verdict_survives_the_move(golden, build):
    """The regression that makes the whole wave safe.

    These rows were written by `c9_verify` against real meshes while
    the gates still lived in `factory.qa.zyvrax_gates`. Nothing in the
    generalisation is allowed to move one of them.
    """
    facts = golden["facts"][build]
    recorded = golden["results"][build]["gates"]
    got = zyvrax_gates.evaluate(facts)

    assert set(got) == set(recorded), build
    for name, want in recorded.items():
        mine = got[name]
        assert mine["status"] == want["status"], (build, name)
        if want["status"] in (PASS, FAIL):
            assert mine["measured"] == want["measured"], (build, name)
            assert mine["limit"] == want["limit"], (build, name)
        else:
            assert sorted(mine["missing"]) == sorted(want["missing"]), (
                build, name)


@pytest.mark.parametrize(
    "build",
    ["pc_frozen", "pc_corrected_published", "pc_repaired",
     "good_published", "good_protected"])
def test_every_recorded_summary_survives_the_move(golden, build):
    facts = golden["facts"][build]
    want = golden["results"][build]["summary"]
    got = zyvrax_gates.summarise(zyvrax_gates.evaluate(facts))
    for key in ("passed", "failed", "unmeasured", "failed_gates",
                "unmeasured_gates", "all_passed"):
        assert got[key] == want[key], (build, key)


def test_the_two_still_open_gates_are_still_open(golden):
    """`elbow_fraction` and `min_reach` must stay RED on the current
    master until the reach rebalance actually lands. A wave that made
    them green by moving code would be the worst possible outcome."""
    summary = golden["results"]["pc_repaired"]["summary"]
    assert summary["failed_gates"] == ["elbow_fraction", "min_reach"]
    got = zyvrax_gates.summarise(
        zyvrax_gates.evaluate(golden["facts"]["pc_repaired"]))
    assert got["failed_gates"] == ["elbow_fraction", "min_reach"]


# --------------------------------------------------------------------
# The library is a library
# --------------------------------------------------------------------

def test_the_library_is_a_superset_of_the_original_list():
    assert set(motion_gates.ZYVRAX_GATE_ORDER) < set(
        motion_gates.GATE_LIBRARY)
    assert "thumb_opposition" in motion_gates.GATE_LIBRARY


def test_the_shim_does_not_leak_new_gates_into_old_callers():
    """`c9_verify` has been reading `evaluate` since the Zyvrax wave.

    A gate added for some other archetype must not appear in its
    results as an UNMEASURED row it never asked for.
    """
    results = zyvrax_gates.evaluate({})
    assert "thumb_opposition" not in results
    assert len(results) == 23


def test_every_absolute_threshold_says_why_it_is_absolute():
    """The standing rule, enforced rather than commented.

    A threshold is a ratio of the avatar's own measurements wherever a
    ratio is meaningful; a factory that hard-codes 1.9 metres works
    for exactly one avatar.
    """
    for gate in motion_gates.GATE_LIBRARY.values():
        if gate.absolute:
            assert gate.absolute_why, gate.name
            assert len(gate.absolute_why) > 20, gate.name


def test_an_absolute_gate_cannot_be_constructed_without_a_reason():
    with pytest.raises(ValueError):
        Gate("nonsense", "d", ["a.b"], kind="le", limit=1.0,
             absolute=True)


def test_registering_over_an_existing_gate_needs_saying_so():
    fresh = Gate("no_spike_edge", "d", ["hands.x"], kind="le", limit=1)
    with pytest.raises(ValueError):
        motion_gates.register(fresh)


# --------------------------------------------------------------------
# Thresholds come from the contract
# --------------------------------------------------------------------

def test_a_contract_threshold_actually_moves_the_limit():
    facts = {"hands": {"min_distal_gap_mm": 4.0}}
    default = motion_gates.GATE_LIBRARY["distal_digit_gap"]
    assert default.evaluate(facts)["status"] == FAIL

    relaxed = default.with_threshold({"limit": 3.0, "absolute": True,
                                      "why": "a smaller archetype"})
    assert relaxed.evaluate(facts)["status"] == PASS
    # And the original is untouched: a threshold override returns a
    # COPY, or one archetype quietly reconfigures every other.
    assert default.evaluate(facts)["status"] == FAIL


def test_a_threshold_in_the_wrong_shape_is_refused_not_ignored():
    """A contract that thinks it moved a limit and did not is worse
    than a contract that could not."""
    band = motion_gates.GATE_LIBRARY["elbow_fraction"]
    with pytest.raises(ThresholdError):
        band.with_threshold({"limit": 0.4})
    ceiling = motion_gates.GATE_LIBRARY["no_spike_edge"]
    with pytest.raises(ThresholdError):
        ceiling.with_threshold({"low": 0.0, "high": 1.0})


def test_a_custom_gate_refuses_an_override():
    custom = motion_gates.GATE_LIBRARY["eye_symmetry"]
    with pytest.raises(ThresholdError):
        custom.with_threshold({"limit": 1.0})


def test_an_absolute_override_must_say_why_in_its_own_words():
    """A ratio-relative gate a contract pins to an absolute number has
    to argue that number. Inheriting the gate's reason would carry a
    justification written for a different value."""
    ratio_gate = motion_gates.GATE_LIBRARY["digit_density"]
    assert ratio_gate.absolute is False
    with pytest.raises(ThresholdError):
        ratio_gate.with_threshold({"limit": 0.2, "absolute": True})

    argued = ratio_gate.with_threshold({
        "limit": 0.2, "absolute": True,
        "why": "this archetype's digits are two vertices wide at the "
               "master, so a fraction of them is not a quantity"})
    assert argued.absolute and argued.absolute_why

    # An override that says nothing about `absolute` inherits, because
    # it has not re-declared anything.
    inherited = motion_gates.GATE_LIBRARY["distal_digit_gap"] \
        .with_threshold({"limit": 3.0})
    assert inherited.absolute is True
    assert inherited.absolute_why


# --------------------------------------------------------------------
# NOT_APPLICABLE is a verdict, not a hiding place
# --------------------------------------------------------------------

def _contract(**overrides):
    contract = {
        "contract_id": "test-archetype",
        "version": "1.0.0",
        "required_gates": ["no_spike_edge"],
        "tolerated_unmeasured": [],
        "not_applicable": [],
        "thresholds": {},
    }
    contract.update(overrides)
    return contract


def test_not_applicable_is_neither_pass_nor_unmeasured():
    gate_set = GateSet.from_contract(_contract(
        not_applicable=[{"gate": "thumb_opposition",
                         "why": "a four-digit paw, measured"}]))
    results = gate_set.evaluate({"hands": {
        "stray_worst_incident_edge_mm": 1.0}})
    row = results["thumb_opposition"]
    assert row["status"] == NOT_APPLICABLE
    assert row["status"] != PASS
    assert row["status"] != UNMEASURED
    # And the argument travels with the verdict.
    assert "paw" in row["why"]

    summary = motion_gates.summarise(results)
    assert summary["not_applicable"] == 1
    assert summary["not_applicable_gates"] == ["thumb_opposition"]
    # The count of passes must not have absorbed it.
    assert "thumb_opposition" not in summary["unmeasured_gates"]


def test_a_gate_cannot_be_both_required_and_not_applicable():
    with pytest.raises(ThresholdError):
        GateSet.from_contract(_contract(
            required_gates=["thumb_opposition"],
            not_applicable=[{"gate": "thumb_opposition",
                             "why": "contradiction"}]))


def test_a_contract_naming_an_unknown_gate_is_refused_at_load():
    with pytest.raises(ThresholdError):
        GateSet.from_contract(_contract(
            required_gates=["a_gate_nobody_wrote"]))


# --------------------------------------------------------------------
# UNMEASURED is never PASS
# --------------------------------------------------------------------

def test_a_required_gate_with_no_evidence_does_not_satisfy_a_contract():
    """The failure mode that would make certification decorative."""
    gate_set = GateSet.from_contract(_contract())
    results = gate_set.evaluate({})
    assert results["no_spike_edge"]["status"] == UNMEASURED

    verdict = gate_set.verdict(results)
    assert verdict["satisfied"] is False
    assert verdict["required_unmeasured"] == ["no_spike_edge"]


def test_a_tolerated_unmeasured_gate_still_carries_its_expiry():
    gate_set = GateSet.from_contract(_contract(
        required_gates=[],
        tolerated_unmeasured=[{
            "gate": "posed_cross_digit_aspect",
            "provisional": True,
            "why": "no build passes it and no headset has ruled",
            "expires_when": "a physical attestation records visibility"}]))
    results = gate_set.evaluate({})
    row = results["posed_cross_digit_aspect"]
    assert row["status"] == UNMEASURED
    assert row["tolerated"] is True
    assert row["provisional"] is True
    assert row["expires_when"]

    verdict = gate_set.verdict(results)
    assert verdict["satisfied"] is True
    assert verdict["tolerated_unmeasured"] == ["posed_cross_digit_aspect"]


def test_an_untolerated_unmeasured_gate_blocks_even_when_not_required():
    """Silence is not evidence. A gate the contract selected and never
    measured has to be argued for, not skipped."""
    gate_set = GateSet.from_contract(_contract(
        required_gates=[],
        thresholds={"no_spike_edge": {"limit": 20.0}}))
    verdict = gate_set.verdict(gate_set.evaluate({}))
    assert verdict["satisfied"] is False
    assert verdict["unmeasured_not_tolerated"] == ["no_spike_edge"]


def test_a_red_gate_fails_the_contract_even_when_not_required():
    gate_set = GateSet.from_contract(_contract(
        required_gates=[],
        thresholds={"no_spike_edge": {"limit": 20.0}}))
    results = gate_set.evaluate(
        {"hands": {"stray_worst_incident_edge_mm": 183.488}})
    verdict = gate_set.verdict(results)
    assert verdict["satisfied"] is False
    assert verdict["non_required_failed"] == ["no_spike_edge"]
