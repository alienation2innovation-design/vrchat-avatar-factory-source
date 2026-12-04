"""The invariants, and the proof that they can fail.

Order matters here. Before any test asserts that an invariant HOLDS,
:func:`run_invariant_selftest` must show that every one of them can be
made to break. A checker that has never been observed to go red is not
evidence that anything is green — the same rule as the sweep's planted
canary and the traceback probe's negative controls.
"""

from __future__ import annotations

import pytest

from factory.generation.remote_contract import RemoteState
from tools.af import chaos

SEEDS = (1, 2, 3, 5, 8, 13)


# ---------------------------------------------------------------------
# can the checker fail?
# ---------------------------------------------------------------------


def test_every_declared_invariant_has_a_mutation_that_breaks_it():
    assert set(chaos.INVARIANT_MUTATIONS) == set(chaos.INVARIANT_NAMES)


@pytest.mark.parametrize("name", chaos.INVARIANT_NAMES)
def test_each_invariant_fires_on_a_record_mutated_to_break_it(name):
    result = chaos.run_invariant_selftest()
    case = [c for c in result["cases"] if c["invariant"] == name][0]
    assert case["fired"] is True


def test_a_healthy_record_trips_nothing():
    """A checker that fires on everything is as useless as one that
    fires on nothing."""
    result = chaos.run_invariant_selftest()
    assert result["healthy_record_trips_nothing"] is True
    assert result["healthy_record_violations"] == []


# ---------------------------------------------------------------------
# the walk
# ---------------------------------------------------------------------


def test_a_seeded_case_is_reproducible():
    first = chaos.run_property_case(31337, slots=3, steps=40)
    second = chaos.run_property_case(31337, slots=3, steps=40)
    assert [t["op"] for t in first["trace"]] == \
        [t["op"] for t in second["trace"]]
    assert [t["state"] for t in first["trace"]] == \
        [t["state"] for t in second["trace"]]


def test_different_seeds_take_different_walks():
    a = chaos.run_property_case(1, slots=3, steps=40)
    b = chaos.run_property_case(2, slots=3, steps=40)
    assert [t["op"] for t in a["trace"]] != [t["op"] for t in b["trace"]]


@pytest.mark.parametrize("seed", SEEDS)
def test_the_invariants_hold_over_a_random_walk(seed):
    result = chaos.run_property_case(seed, slots=3, steps=60)
    assert result["violations"] == []
    assert result["checks_performed"] > 0
    assert result["verdict"] == "HOLDS"


def test_the_walk_reaches_the_states_where_the_money_is():
    """Coverage, reported as a count. A property run that never left
    PREPARED would pass every invariant and prove nothing."""
    seen: set[str] = set()
    for seed in SEEDS:
        seen |= {t["state"] for t in
                 chaos.run_property_case(seed, slots=3, steps=80)["trace"]}
    for required in (RemoteState.SUBMITTED.value,
                     RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value,
                     RemoteState.SUCCEEDED_REMOTE.value,
                     RemoteState.VAULTED.value,
                     RemoteState.TECHNICAL_PASS.value,
                     RemoteState.ASSETS_EXPIRED.value):
        assert required in seen, f"the walk never reached {required}"


def test_illegal_moves_are_attempted_and_refused_rather_than_avoided():
    """The walk deliberately tries moves the machine forbids; a run in
    which nothing was ever refused is a run that never pushed."""
    refusals = 0
    for seed in SEEDS:
        refusals += sum(1 for t in
                        chaos.run_property_case(seed, slots=3,
                                                steps=80)["trace"]
                        if "REFUSED" in t["outcome"])
    assert refusals > 0


def test_no_slot_ever_records_more_than_one_submission(tmp_path):
    for seed in SEEDS:
        result = chaos.run_property_case(seed, slots=4, steps=100)
        assert not [v for v in result["violations"]
                    if v["invariant"] ==
                    "submit_attempts_never_exceeds_one"]


def test_a_campaign_run_carries_its_selftest():
    campaign = chaos.run_property_campaign([1, 2], slots=2, steps=30)
    assert campaign["invariant_selftest"]["all_invariants_can_fail"] is True
    assert campaign["verdict"] == "HOLDS"
    assert campaign["counterexamples"] == []
    assert campaign["total_invariant_checks"] > 0


def test_the_shrinker_returns_the_parameters_it_was_given_when_nothing_fails():
    """There is no counterexample to shrink, so it reports the input
    rather than inventing a smaller one."""
    shrunk = chaos.shrink_counterexample(1, slots=2, steps=10)
    assert shrunk == {"seed": 1, "slots": 2, "steps": 10}
