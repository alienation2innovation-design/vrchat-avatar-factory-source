"""Lesson seq 40 (event 3e153a48-fb79-5f4e-b55a-f5393f750e07), negative.

Failure mode: the lesson was admitted with an EVIDENCE JSON as its check
(`docs/r14/evidence/phase-2/wrist-cuff-rebuild-iteration-2026-09-25.json::
runs[].status`) because admission accepted any reference whose part before
`::` was an existing file -- so a record of one run was filed as the thing
that enforces the rule, and the rule had no code at all.

Admission now takes structured `{check, negative_regression}` entries
(factory/chronicle/enforcement.validate_entry). These tests speak that
shape so each refusal is the one the lesson is about -- an earlier version
of this file "passed" because admission refused the proposal for a missing
`applies_to`, which says nothing about the evidence file. Each negative
asserts the REASON, not merely that some LessonError was raised, and the
positive control proves the fixture admits a real check.
"""
from __future__ import annotations

import pytest

from factory.chronicle import lessons as L
from tests.unit.chronicle.conftest import make_authority_repo

SEQ40_EVIDENCE = ("docs/r14/evidence/phase-2/"
                  "wrist-cuff-rebuild-iteration-2026-09-25.json")
REGRESSION = "tests/unit/test_real_check.py::test_the_rule_is_refused"


def _proposal(root, enforcement):
    evidence = root / SEQ40_EVIDENCE
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text('{"runs": [{"status": "REJECTED_BY_LEAD"}]}\n',
                        encoding="utf-8")
    check = root / "factory" / "loopguard.py"
    check.parent.mkdir(parents=True, exist_ok=True)
    check.write_text("def refuse_third_attempt(history):\n"
                     "    return len(history) >= 2\n", encoding="utf-8")
    test = root / "tests" / "unit" / "test_real_check.py"
    test.parent.mkdir(parents=True, exist_ok=True)
    test.write_text("def test_the_rule_is_refused():\n    assert True\n",
                    encoding="utf-8")
    return {"lesson_kind": "GARY_CORRECTION",
            "logical_key": "lesson:test:seq40-shape",
            "headline": "the Lead rejects intermediates it does not stop at",
            "scope": "every unattended authoring loop",
            "the_general_rule": "reject a visibly defective intermediate and "
                                "change method after two attempts",
            "evidence_path": SEQ40_EVIDENCE,
            "applies_to": {"kind": "general", "regions": ["any"],
                           "stages": ["any"]},
            "enforcement": enforcement}


@pytest.fixture
def root(tmp_path):
    return make_authority_repo(tmp_path / "repo")


def test_positive_control_a_real_check_is_admitted(root):
    event, created = L.admit_lesson(root, "lord-z", _proposal(root, [
        {"check": "factory/loopguard.py::refuse_third_attempt",
         "negative_regression": REGRESSION}]))
    assert created is True
    [entry] = event["enforcement"]
    assert entry["check"] == "factory/loopguard.py::refuse_third_attempt"
    assert entry["negative_regression"] == REGRESSION
    assert len(entry["check_revision"]) == 40      # computed, never declared


def test_an_evidence_record_is_not_accepted_as_the_check(root):
    with pytest.raises(L.LessonError, match="is evidence or output, not a check"):
        L.admit_lesson(root, "lord-z", _proposal(root, [
            {"check": SEQ40_EVIDENCE + "::runs", "negative_regression": REGRESSION}]))


def test_a_named_symbol_that_does_not_exist_is_not_accepted(root):
    with pytest.raises(L.LessonError, match="symbol refused"):
        L.admit_lesson(root, "lord-z", _proposal(root, [
            {"check": "factory/loopguard.py::the_rule_holds",
             "negative_regression": REGRESSION}]))


def test_a_bare_string_enforcement_is_refused_on_a_new_row(root):
    # the legacy shape that let seq 40 in stays valid on HISTORICAL rows only
    with pytest.raises(L.LessonError, match="bare string"):
        L.admit_lesson(root, "lord-z", _proposal(root, [
            SEQ40_EVIDENCE + "::runs[].status"]))
