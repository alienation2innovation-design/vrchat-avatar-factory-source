"""A gate may READ a fact it can reason without, and must say when it cannot.

`Gate.needs` is the hard requirement: a missing one is UNMEASURED before
the check ever runs. `Gate.optional` is the other kind -- a fact the check
reads WHEN PRESENT and can conclude without. It reaches the check as
`None` and never makes the gate UNMEASURED by its absence alone.

The half that matters is the return: a check that read what it had and
still could not conclude returns `None` for `passed`, and that IS
UNMEASURED -- with the partial measurement beside it, so the reader can
see how far it got. The alternative is the failure this repository keeps
meeting: a check with nothing to stand on returning False, which reads as
a measured FAIL, or returning True, which is worse.

This is the minimum committed prerequisite for
`factory/qa/replacementgates.py`, which constructs ten gates with
`optional=OPTIONAL` and cannot import without it.
"""
from __future__ import annotations

import pytest

from factory.motion.gates import FAIL, Gate, PASS, UNMEASURED


def _gate(check, *, needs=("a",), optional=("b",), name="g"):
    return Gate(name, "a test gate", needs, kind="custom", optional=optional,
                check=check)


# --- what `optional` changes about UNMEASURED ---------------------------

def test_a_missing_REQUIRED_fact_is_unmeasured_before_the_check_runs():
    ran = []

    def check(values):
        ran.append(values)
        return True, 1, None

    row = _gate(check).evaluate({})
    assert row["status"] == UNMEASURED and row["missing"] == ["a"]
    assert ran == [], "the check must not run without its needs"


def test_a_missing_OPTIONAL_fact_does_not_make_the_gate_unmeasured():
    """THE POINT. Absence alone is not a verdict; the check decides."""
    def check(values):
        assert values["b"] is None
        return True, 1, None

    assert _gate(check).evaluate({"a": 1})["status"] == PASS


def test_the_optional_fact_reaches_the_check_as_none_not_absent():
    seen = {}

    def check(values):
        seen.update(values)
        return True, 1, None

    _gate(check).evaluate({"a": 1})
    assert "b" in seen and seen["b"] is None


def test_the_optional_fact_reaches_the_check_when_it_is_present():
    def check(values):
        return values["b"] > 0, values["b"], 0

    assert _gate(check).evaluate({"a": 1, "b": 5})["status"] == PASS
    assert _gate(check).evaluate({"a": 1, "b": -5})["status"] == FAIL


# --- a check that cannot conclude says so -------------------------------

def test_a_check_returning_none_is_unmeasured_not_a_fail():
    """A check with nothing to stand on returning False reads as a
    measured FAIL. Returning True is worse. `None` is the third answer."""
    row = _gate(lambda v: (None, None, None)).evaluate({"a": 1})
    assert row["status"] == UNMEASURED


def test_an_inconclusive_row_names_the_optional_facts_it_lacked():
    row = _gate(lambda v: (None, None, None),
                optional=("b", "c")).evaluate({"a": 1, "b": 2})
    assert row["missing"] == ["c"]


def test_an_inconclusive_row_still_carries_what_it_did_measure():
    """How far it got is evidence; dropping it hides the partial work."""
    row = _gate(lambda v: (None, 3.5, 9.0)).evaluate({"a": 1})
    assert row["measured"] == 3.5 and row["limit"] == 9.0


def test_false_is_still_a_fail_and_zero_is_still_a_fail():
    """`passed is None`, not `not passed`: 0 and False are verdicts."""
    assert _gate(lambda v: (False, 0, 1)).evaluate({"a": 1})["status"] == FAIL
    assert _gate(lambda v: (0, 0, 1)).evaluate({"a": 1})["status"] == FAIL


# --- only a custom gate may read them -----------------------------------

def test_only_a_custom_gate_may_declare_optional_facts():
    """A derived le/ge/between gate computes its own answer from `needs`;
    an optional fact there would be read by nothing."""
    with pytest.raises(ValueError, match="optional"):
        Gate("g", "d", ("a",), kind="le", limit=1, optional=("b",))


def test_a_gate_with_no_optional_facts_behaves_exactly_as_before():
    row = Gate("g", "d", ("a",), kind="le", limit=10).evaluate({"a": 3})
    assert row["status"] == PASS and row["measured"] == 3


# --- a threshold override cannot reach them at all ----------------------

def test_a_custom_gate_cannot_take_a_threshold_override():
    """So `optional` cannot be dropped by one. That is the guarantee.

    I first "fixed" with_threshold to carry `optional` through. It
    refuses a custom gate outright, and only a custom gate may declare
    optional facts, so that line was unreachable -- a line that looks
    load-bearing and is not. The real invariant is this refusal, so this
    is what gets asserted.
    """
    from factory.motion.gates import ThresholdError

    with pytest.raises(ThresholdError, match="its own comparison"):
        _gate(lambda v: (True, 1, None)).with_threshold({"limit": 2})


def test_a_derived_gate_still_takes_one_and_has_no_optional_facts():
    derived = Gate("g", "d", ("a",), kind="le", limit=10).with_threshold(
        {"limit": 2})
    assert derived.optional == ()
    assert derived.evaluate({"a": 5})["status"] == FAIL


# --- the module that needs it actually imports --------------------------

def test_replacementgates_imports_and_builds_its_gates():
    """The committed tree could not import without this change: two test
    modules failed at COLLECTION with
    `Gate.__init__() got an unexpected keyword argument 'optional'`."""
    from factory.qa import replacementgates

    assert replacementgates.GATES
    optional_users = [g for g in replacementgates.GATES if g.optional]
    assert optional_users, "the module exists to use this parameter"
    for gate in optional_users:
        assert gate.kind == "custom"
