"""The census must notice what nobody told it about.

A hand-maintained list is a list of what somebody remembered, and the
remembering is the part that fails. These tests derive the population
from source on every run and fail on anything undeclared -- an added
call site, an added rights read, an added lane-result reader.

They also fail on a DECLARED row that has vanished, because a census
carrying rows for code that no longer exists is how a list starts
describing a repository nobody has.
"""
from __future__ import annotations

import json
from pathlib import Path

from tests.unit.fidelity import authority_census as census

REPO = Path(__file__).resolve().parents[3]
TABLE = json.loads(
    (Path(__file__).resolve().parent / "authority_census.json")
    .read_text(encoding="utf-8"))
ROWS = TABLE["rows"]

BY_RULE: dict[str, list[dict]] = {}
for _row in ROWS:
    BY_RULE.setdefault(_row["rule"], []).append(_row)


# ---- rule 1: classification is not optional --------------------------

def test_every_production_validate_call_supplies_the_repository() -> None:
    """Without repo_root the class is UNCLASSIFIED, every right is
    withheld, and the durable record loses the reason the lane was held.
    A new call site that forgets it is the next bypass."""
    declared = {row["path"]: row for row in BY_RULE["validate_call"]}
    offenders = []
    for call in census.validate_calls(REPO):
        if call.has_repo_root:
            continue
        row = declared.get(call.path)
        if row is None or row["class"] != "NOT_A_DECISION":
            offenders.append("%s:%d" % (call.path, call.line))
    assert not offenders, (
        "these calls decide rights without deriving the evidence class:\n  "
        + "\n  ".join(offenders))


def test_the_only_exempt_call_is_the_fixture_generator() -> None:
    """The exemption is narrow and named, so it cannot quietly widen."""
    exempt = [row["path"] for row in BY_RULE["validate_call"]
              if row["class"] == "NOT_A_DECISION"]
    assert exempt == ["tools/af/freeze_e0_fixtures.py"], exempt


def test_no_validate_call_is_undeclared() -> None:
    declared = {row["path"] for row in BY_RULE["validate_call"]}
    found = {call.path for call in census.validate_calls(REPO)}
    assert not (found - declared), (
        "undeclared validate_evidence_binding call sites: %s"
        % sorted(found - declared))


# ---- rule 2: reading the field is not calling the gate ---------------

def test_no_rights_attribute_read_is_undeclared() -> None:
    """Reading `.adoptable` instead of calling `assert_adoptable` skips
    the class check and the message that names the quarantine. The field
    is fail-closed, so this is not a hole today -- it is declared so it
    cannot become one silently."""
    declared = {(row["path"], row["line"])
                for row in BY_RULE.get("rights_read", [])}
    found = {(read.path, read.line) for read in census.rights_reads(REPO)}
    assert not (found - declared), (
        "undeclared direct reads of a rights attribute: %s"
        % sorted(found - declared))


# ---- rule 3: who reads a lane's own report ---------------------------

def test_no_lane_result_reader_is_undeclared() -> None:
    declared = {row["path"] for row in BY_RULE["result_reader"]}
    found = set(census.result_readers(REPO))
    assert not (found - declared), (
        "these modules read a lane result and are not in the census:\n  "
        + "\n  ".join(sorted(found - declared)))


def test_no_declared_row_describes_code_that_is_gone() -> None:
    """A census carrying rows for vanished code describes a repository
    nobody has."""
    live = (set(census.result_readers(REPO))
            | {call.path for call in census.validate_calls(REPO)})
    vanished = sorted({row["path"] for row in ROWS} - live)
    assert not vanished, "declared rows no longer present: %s" % vanished


# ---- the table's own shape -------------------------------------------

def test_every_row_carries_a_known_class() -> None:
    for row in ROWS:
        assert row["class"] in census.CLASSES, row


def test_every_enforced_row_names_an_act_and_a_validator() -> None:
    from factory.fidelity import e0quarantine
    for row in ROWS:
        if row["class"] != "ENFORCED":
            continue
        assert row["decision_act"] in e0quarantine.QUARANTINED_ACTS, row
        assert row["validator"], row


def test_every_row_says_what_it_derives() -> None:
    for row in ROWS:
        assert row.get("why"), row
