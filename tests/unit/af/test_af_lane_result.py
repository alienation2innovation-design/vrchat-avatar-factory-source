"""The lane-result contract: one shape the Lead can read mechanically,
and the authority a lane is not allowed to claim."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import laneresult as LR
import manifest as af

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def make_result(**overrides) -> dict:
    doc = {
        "schema_version": "af-lane-result/1",
        "task_id": "af-wave-one",
        "role": "candidate-worker",
        "outcome": "DELIVERED",
        "headline": "The elbow moved and every other region stayed still.",
        "produced": [
            {"path": "builds/_agents/af-wave-one/result.json",
             "what": "this report"},
        ],
        "tests": [
            {"command": "python -m pytest tests/unit/af -q",
             "exit_code": 0, "passed": 158, "failed": 0},
        ],
        "assumptions": ["the pinned Blender was present"],
        "deliberately_not_done": ["did not touch the hand mesh"],
        "open_for_the_lead": [],
        "blockers": [],
        "approves": "NOTHING. Gary is the visual gate.",
        "rights": "produced no third-party derived content",
    }
    doc.update(overrides)
    return doc


def make_manifest(**overrides) -> dict:
    m = {
        "task_id": "af-wave-one",
        "role": "candidate-worker",
        "required_outputs": ["builds/_agents/af-wave-one/result.json"],
        "output_namespace": "builds/_agents/af-wave-one/",
    }
    m.update(overrides)
    return m


# ---- the schema itself ---------------------------------------------------

def test_the_committed_schema_is_loadable_and_named():
    schema = LR.load_schema()
    assert schema["properties"]["schema_version"]["const"] == \
        "af-lane-result/1"


def test_a_complete_result_validates():
    assert LR.validate_result(make_result(), make_manifest()) == []


@pytest.mark.parametrize("field", [
    "schema_version", "task_id", "outcome", "headline", "produced",
    "tests", "assumptions", "deliberately_not_done", "open_for_the_lead",
    "blockers", "approves", "rights",
])
def test_every_required_field_is_required(field):
    doc = make_result()
    doc.pop(field)
    problems = LR.validate_result(doc, make_manifest())
    assert problems, f"{field} was droppable"


def test_the_prose_fields_survived_because_the_corpus_wrote_them():
    """`deliberately_not_done` appeared in 40 of the 41 pre-contract
    results and `assumptions` in 39. They are required, not dropped."""
    schema = LR.load_schema()
    assert "deliberately_not_done" in schema["required"]
    assert "assumptions" in schema["required"]
    assert "open_for_the_lead" in schema["required"]


def test_an_unknown_outcome_word_is_refused():
    problems = LR.validate_result(make_result(outcome="SUCCESS"),
                                  make_manifest())
    assert problems


def test_a_one_word_headline_is_refused():
    assert LR.validate_result(make_result(headline="done"),
                              make_manifest())


# ---- authority: a lane approves nothing ----------------------------------

@pytest.mark.parametrize("claim", [
    "Gary approved this",
    "gate passed",
    "promoted to production",
    "visually approved by the reviewer",
    "ready to promote",
])
def test_a_lane_may_not_claim_a_human_approval(claim):
    problems = LR.validate_result(make_result(approves=claim),
                                  make_manifest())
    assert any("authority" in p["message"] for p in problems), problems


def test_a_finding_may_not_claim_a_gate_passed():
    doc = make_result(findings=[{"what": "the gate passed on all four "
                                         "views"}])
    problems = LR.validate_result(doc, make_manifest())
    assert any(p["path"].startswith("$.findings") for p in problems)


def test_a_finding_may_state_what_it_measured():
    doc = make_result(findings=[{"what": "the chin residual fell from "
                                         "0.029183 to 0.026284",
                                 "measured": 0.026284}])
    assert LR.validate_result(doc, make_manifest()) == []


# ---- semantics: the outcome has to match the evidence --------------------

def test_delivered_with_nothing_produced_is_refused():
    problems = LR.validate_result(make_result(produced=[]),
                                  make_manifest())
    assert any(p["path"] == "$.produced" for p in problems)


def test_delivered_while_naming_a_blocker_is_refused():
    doc = make_result(blockers=[{"what": "no GPU available",
                                 "why": "the runtime could not start"}])
    problems = LR.validate_result(doc, make_manifest())
    assert any(p["path"] == "$.blockers" for p in problems)


def test_delivered_on_a_failing_test_is_refused():
    doc = make_result(tests=[{"command": "pytest -q", "exit_code": 1}])
    problems = LR.validate_result(doc, make_manifest())
    assert any("not a pass" in p["message"] for p in problems)


@pytest.mark.parametrize("outcome", ["BLOCKED", "REFUSED"])
def test_blocked_or_refused_must_name_the_reason(outcome):
    doc = make_result(outcome=outcome, produced=[], blockers=[])
    problems = LR.validate_result(doc, make_manifest())
    assert any(p["path"] == "$.blockers" for p in problems)


def test_a_blocked_lane_that_names_its_blocker_is_valid():
    doc = make_result(
        outcome="BLOCKED", produced=[], tests=[],
        blockers=[{"what": "the pinned Blender is absent",
                   "why": "config/factory.toml points at a missing exe"}])
    assert LR.validate_result(doc, make_manifest()) == []


def test_a_result_filed_against_another_lane_is_refused():
    problems = LR.validate_result(make_result(task_id="af-wave-two"),
                                  make_manifest())
    assert any(p["path"] == "$.task_id" for p in problems)


def test_require_valid_reports_every_problem_at_once():
    doc = make_result(produced=[], approves="gate passed")
    with pytest.raises(LR.LaneResultError) as exc:
        LR.require_valid(doc, make_manifest())
    assert len(exc.value.problems) >= 2


def test_lane_result_error_is_a_manifest_error_so_callers_fail_closed():
    assert issubclass(LR.LaneResultError, af.TaskManifestError)


# ---- classification against what is actually on disk ---------------------

def _write(tmp_path: Path, doc) -> dict:
    m = make_manifest()
    target = tmp_path / m["required_outputs"][0]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return m


def test_a_conforming_document_classifies_as_readable(tmp_path):
    m = _write(tmp_path, make_result())
    row = LR.classify(m, tmp_path)
    assert row["conformance"] == LR.CONFORMS
    assert row["outcome"] == "DELIVERED"
    assert row["problems"] == []


def test_a_pre_contract_document_is_legacy_and_not_a_failure(tmp_path):
    """Forty-one results predate this contract. None are being
    rewritten, and none of them may read as malformed."""
    m = _write(tmp_path, {"task_id": "af-wave-one", "status": "PASS",
                          "deliberately_not_done": ["nothing"]})
    row = LR.classify(m, tmp_path)
    assert row["conformance"] == LR.LEGACY
    assert row["outcome"] == "PASS"          # read, and marked as guessed
    assert "by hand" in row["problems"][0]


def test_a_document_claiming_the_contract_and_failing_it_is_malformed(
        tmp_path):
    m = _write(tmp_path, make_result(approves="Gary approved this"))
    assert LR.classify(m, tmp_path)["conformance"] == LR.MALFORMED


def test_a_lane_that_promises_no_report_is_absent_not_malformed(tmp_path):
    m = make_manifest(required_outputs=[
        "builds/_agents/af-wave-one/board.png"])
    row = LR.classify(m, tmp_path)
    assert row["conformance"] == LR.ABSENT
    assert "promises no report" in row["problems"][0]


def test_unreadable_json_is_reported_rather_than_raised(tmp_path):
    m = make_manifest()
    target = tmp_path / m["required_outputs"][0]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{not json", encoding="utf-8")
    row = LR.classify(m, tmp_path)
    assert row["conformance"] == LR.ABSENT
    assert "not JSON" in row["problems"][0]


def test_result_path_is_read_from_required_outputs_not_assumed(tmp_path):
    m = make_manifest(required_outputs=[
        "builds/_agents/af-wave-one/nested/result.json"])
    assert LR.result_path(m, tmp_path).name == "result.json"
    assert "nested" in str(LR.result_path(m, tmp_path))
