"""A lane could report a blocker only Gary can clear, and nothing read it.

`z20-o4-repair` delivered carrying a blocker that says the corrected O4
metric falsifies its own 45-degree floor -- a planar paw scores the
maximum 90.000000 and the reading FALLS as opposition rises -- and that
only Gary can rule on it. The lane wrote that into `result.json`
correctly. `af-lead` then reported READY_FOR_GARY, with
`human_decisions_outstanding: []` and the words "the board is finished;
nothing is left to do", while `z21-hinge-writer-multiaxis`,
`z13-limb-weights` and `z14-review-packet` all sat blocked behind it.

Nothing read `blockers`. Not the frontier, not the board, not the
verdict. The whole limb pipeline was waiting on a decision the
orchestration could not see.
"""
from __future__ import annotations

import json

import pytest

from tools.af import frontier
from factory.supervisor import board as B

#: Part of the RECORD != LIVE STATE regression category -- records
#: read as present-tense truth. `pytest -m record_not_live` runs it
#: whole; tests/unit/supervisor/test_record_is_not_live_state.py is
#: its home and states the rule.
pytestmark = pytest.mark.record_not_live


def _lane(root, task_id, blockers):
    d = root / "builds" / "_agents" / task_id
    d.mkdir(parents=True)
    (d / "result.json").write_text(
        json.dumps({"task_id": task_id, "outcome": "DELIVERED",
                    "blockers": blockers}),
        encoding="utf-8")


# ---------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------

def test_a_lane_that_declares_human_ruling_is_escalated(tmp_path):
    _lane(tmp_path, "z-example", [
        {"what": "the metric falsifies its own bound",
         "why": "re-pointing a gate is a requirements change",
         "needs": "human_ruling", "decision_id": "HUMAN:example"}])
    rows = frontier.lane_blockers(tmp_path)["human_ruling"]
    assert [r["id"] for r in rows] == ["HUMAN:example"]
    assert rows[0]["blocking"] is True
    assert rows[0]["task_id"] == "z-example"
    assert rows[0]["source"] == "builds/_agents/z-example/result.json"


def test_a_blocker_without_a_decision_id_still_gets_a_stable_one(tmp_path):
    _lane(tmp_path, "z-example", [
        {"what": "something", "why": "a reason long enough",
         "needs": "human_ruling"}])
    rows = frontier.lane_blockers(tmp_path)["human_ruling"]
    assert rows[0]["id"] == "LANE:z-example#0"


@pytest.mark.parametrize("needs", ["another_lane", "external"])
def test_a_blocker_another_lane_can_clear_is_not_a_human_decision(
        tmp_path, needs):
    _lane(tmp_path, "z-example", [
        {"what": "waiting on the thumb", "why": "it is not authored yet",
         "needs": needs}])
    out = frontier.lane_blockers(tmp_path)
    assert out["human_ruling"] == []
    assert out["unclassified"] == []


# ---------------------------------------------------------------------
# the two silences, counted rather than skipped
# ---------------------------------------------------------------------

def test_a_blocker_that_declares_nothing_is_unclassified_not_resolved(
        tmp_path):
    """Neither escalated nor assumed harmless. 303 rows predate the
    field and guessing either way would be inventing a verdict."""
    _lane(tmp_path, "z-old", [
        {"what": "an old blocker", "why": "written before the field"}])
    out = frontier.lane_blockers(tmp_path)
    assert out["human_ruling"] == []
    assert out["unclassified"] == ["z-old#0"]
    assert out["unclassified_count"] == 1


def test_a_blocker_that_is_not_an_object_is_counted_as_malformed(tmp_path):
    """`af-lane-result/1` requires {what, why} and is enforced nowhere.

    Measured in this tree: 272 of 303 blocker rows are bare strings.
    Skipping them silently is the exact behaviour this module exists to
    end, so they are counted.
    """
    _lane(tmp_path, "z-strings", ["SHARED_DEFECT", "ANOTHER"])
    out = frontier.lane_blockers(tmp_path)
    assert out["malformed"] == ["z-strings#0", "z-strings#1"]
    assert out["malformed_count"] == 2
    assert out["human_ruling"] == []
    assert out["unclassified"] == []


def test_an_absent_namespace_reports_zero_rather_than_failing(tmp_path):
    out = frontier.lane_blockers(tmp_path)
    assert out == {"human_ruling": [], "unclassified": [], "malformed": [],
                   "unclassified_count": 0, "malformed_count": 0}


# ---------------------------------------------------------------------
# the defect this closes, and the one it must not reintroduce
# ---------------------------------------------------------------------

def test_prose_naming_gary_does_not_escalate_on_its_own(tmp_path):
    """THE REGRESSION THAT MATTERS.

    The real o4 blocker's `why` contains the words "a ruling from Gary".
    Matching on that would be the same prose-as-evidence defect
    `census.passes_token` just shed, where a comment satisfied an
    ownership regex -- a lane could lose its escalation by rewording a
    sentence, or gain one by mentioning him in passing.
    """
    _lane(tmp_path, "z-prose", [
        {"what": "O4 cannot be repointed onto the 45 degree bound",
         "why": "this needs a ruling from Gary and nothing else clears it"}])
    out = frontier.lane_blockers(tmp_path)
    assert out["human_ruling"] == [], (
        "a blocker was escalated on the strength of its prose")
    assert out["unclassified"] == ["z-prose#0"]


def test_the_gaps_are_reported_beside_the_board_never_on_it():
    """`BOARD_KEYS` is what `verdict.decide()` reads, and a key it does
    not read has no business there -- the tuple exists so that drift
    between the two modules fails a test rather than producing a board
    whose missing key reads as 'no work'."""
    evaluation = {"milestone": "m", "startable_now": [], "running": [],
                  "withheld": [], "orchestrator_defect": False,
                  "human_decisions_outstanding": [],
                  "lane_blockers_unclassified": 31,
                  "lane_blockers_malformed": 272}
    board = B.from_frontier(evaluation)
    assert set(board) == set(B.BOARD_KEYS)
    assert "lane_blockers_unclassified" not in board
    assert "lane_blocker_gaps" not in board

    assessment = B.assess(".", "af-r14", "lord-zyvrax",
                          evaluation=evaluation)
    assert assessment["lane_blocker_gaps"]["unclassified"] == 31
    assert assessment["lane_blocker_gaps"]["malformed"] == 272


def test_a_declared_human_ruling_reaches_the_board_as_a_decision(tmp_path):
    """End to end: lane -> frontier -> board -> a blocking decision."""
    _lane(tmp_path, "z-example", [
        {"what": "the metric falsifies its own bound",
         "why": "re-pointing a gate is a requirements change",
         "needs": "human_ruling", "decision_id": "HUMAN:example"}])
    rows = frontier.lane_blockers(tmp_path)["human_ruling"]
    evaluation = {"milestone": "m", "startable_now": [], "running": [],
                  "withheld": [], "orchestrator_defect": False,
                  "human_decisions_outstanding": rows}
    board = B.from_frontier(evaluation)
    assert board["human_decisions_outstanding"] == ["HUMAN:example"]


# ---------------------------------------------------------------------
# the live tree
# ---------------------------------------------------------------------

def test_the_live_o4_decision_completed_its_lifecycle():
    """The decision this whole module was written because nobody saw.

    It went the whole way: raised by a lane that nothing read, surfaced
    once `needs: human_ruling` existed to declare it, escalated to the
    board, RULED by Gary on 2026-09-06, and closed. This asserts the END
    of that lifecycle; the edit from `blocking is True` to `is False` is
    the record of the ruling landing.
    """
    with open("agents/dag/af-r14.json", encoding="utf-8") as handle:
        dag = json.load(handle)
    rows = [e for e in dag["human_decisions_outstanding"]
            if isinstance(e, dict) and e.get("id") == "HUMAN:o4-lower-bound"]
    assert rows, "the o4 lower-bound decision is not recorded"
    row = rows[0]

    # it was a real blocker, and the record still says what it blocked
    assert "z21-hinge-writer-multiaxis" in row["why_blocking"]

    # and it is answered
    assert row["ruled"] == "2026-09-06"
    assert "CONTRACT V2 GOVERNS" in row["ruling"]
    assert row["blocking"] is False
    assert row["recorded_through"], (
        "a ruling that exists only as a note is the thing Gary said not "
        "to do")
    assert row["consequences_measured"]
    assert "HUMAN:o4-lower-bound" not in B._blocking_decisions(
        dag["human_decisions_outstanding"])


def test_the_superseded_earlier_ruling_is_preserved_not_erased():
    """Gary superseded his own earlier ruling. Both stand on the record.

    The earlier one -- complement the repaired axis-angle and keep the
    45-degree floor -- was a CORRECT DIAGNOSIS reaching a remedy the
    repository had already improved on. Deleting it would lose the
    reasoning that found the defect at all.
    """
    with open("agents/dag/af-r14.json", encoding="utf-8") as handle:
        dag = json.load(handle)
    row = [e for e in dag["human_decisions_outstanding"]
           if isinstance(e, dict)
           and e.get("id") == "HUMAN:o4-lower-bound"][0]
    text = row["superseded_earlier_ruling"]
    assert "SUPERSEDED_AFTER_LIVE_CONTRACT_RECONCILIATION" in text
    assert "45" in text, (
        "the superseded ruling's content is not stated, so the record "
        "says only that something was superseded")


def test_the_axis_angle_45_bound_is_not_a_release_gate_anywhere():
    """The ruling's prohibition, checked against the live gate table.

    Neither `raw <= 45` nor `complemented >= 45` may be the canonical O4
    requirement, and the axis-angle reading stays a diagnostic. This is
    the test that fails if the rejected 300-line patch is ever applied.
    """
    from factory.motion import hand

    table = json.dumps(hand.DEFAULT_OPPOSITION_THRESHOLDS)
    assert "o4_opposition_score_deg" not in table, (
        "a complemented axis-angle score has been made a release gate")


def test_the_live_tree_still_has_unread_blocker_rows():
    """Not a pass -- a measurement of what remains unread.

    If this ever reaches zero, every lane blocker in the tree has been
    classified and the schema is being honoured, and this test should be
    replaced with one that says so.
    """
    out = frontier.lane_blockers()
    assert out["unclassified_count"] + out["malformed_count"] > 0
    assert out["malformed_count"] > out["unclassified_count"], (
        "most blocker rows used to be bare strings; if that has changed, "
        "the lane-result schema is finally being enforced somewhere")
