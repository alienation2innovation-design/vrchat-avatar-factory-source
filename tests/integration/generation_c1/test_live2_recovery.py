"""The LIVE-2 recovery identity, and live1-a's permanent protection.

The recovery decision was a human one made on evidence. What a machine
CAN enforce is that the decision was implemented as described: a new
identity that asks for the same thing, and an old record nothing may
touch. Both are asserted here so a later edit trips a test instead of
quietly reusing a burned slot.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

CAMPAIGNS = REPO_ROOT / "agents" / "campaigns"
LIVE1 = json.loads((CAMPAIGNS / "beeruz-meshy-7-live1.json")
                   .read_text(encoding="utf-8"))
LIVE2 = json.loads((CAMPAIGNS / "beeruz-meshy-7-live2.json")
                   .read_text(encoding="utf-8"))
SCHEMA = json.loads((REPO_ROOT / "schema" / "af-campaign-0.1.0.schema.json")
                    .read_text(encoding="utf-8"))

#: The burned record. Read-only, always.
LIVE1_RECORD = (REPO_ROOT / "builds" / "_ledger" / "generation"
                / "beeruz-meshy-7-live1" / "slots" / "live1-a.json")


def test_the_recovery_campaign_validates():
    errors = sorted(jsonschema.Draft202012Validator(SCHEMA).iter_errors(LIVE2),
                    key=lambda e: list(e.path))
    assert errors == [], [e.message for e in errors]


def test_live2_is_a_new_identity_not_a_reused_one():
    assert LIVE2["campaign_id"] == "beeruz-meshy-7-live2"
    assert LIVE2["campaign_id"] != LIVE1["campaign_id"]
    assert [c["slot_id"] for c in LIVE2["candidates"]] == ["live2-a"]
    # The SLOT IDS, not the prose. The candidate's note legitimately
    # explains its relationship to live1-a, and a substring scan over a
    # document that discusses what it is not is the trap this project
    # has now walked into three times.
    assert "live1-a" not in {c["slot_id"] for c in LIVE2["candidates"]}


def test_live2_asks_for_exactly_what_live1_asked_for():
    """Everything that defines the REQUEST is identical.

    If this drifts, LIVE-2 stops being a second attempt at the same
    generation and becomes a different one -- which would make the
    comparison to LIVE-1 meaningless and the recovery record wrong.
    """
    for key in ("provider", "policy_id", "subject", "mode"):
        assert LIVE2[key] == LIVE1[key], key
    assert LIVE2["reference"]["ordered_view_ids"] == \
        LIVE1["reference"]["ordered_view_ids"]
    assert LIVE2["reference"]["expected_view_digests"] == \
        LIVE1["reference"]["expected_view_digests"]
    assert LIVE2["candidates"][0]["seed"] == LIVE1["candidates"][0]["seed"]
    assert LIVE2["rights"]["excluded_view_digests"] == \
        LIVE1["rights"]["excluded_view_digests"]


def test_live2_keeps_the_same_single_shot_limits():
    assert LIVE2["limits"]["batch_limit"] == 1
    assert LIVE2["limits"]["credit_ceiling"] == 30
    assert LIVE2["limits"]["max_concurrent"] == 1
    assert len(LIVE2["candidates"]) == 1


def test_live2_requires_its_own_token():
    """A distinct token, so LIVE-1's cannot authorise LIVE-2 by muscle
    memory or by a pasted command from the previous attempt."""
    assert LIVE2["spend"]["require_confirm_token"] == "MESHY-LIVE-2"
    assert LIVE2["spend"]["require_confirm_token"] != \
        LIVE1["spend"]["require_confirm_token"]


def test_live2_still_clears_nothing_commercially():
    assert LIVE2["rights"]["commercial_use_cleared"] is False
    assert LIVE2["rights"]["exact_reproduction"] is False


def test_live2_configures_no_downstream_optimisation():
    prose = {"description", "title", "notes", "note"}

    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k not in prose}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    blob = json.dumps(strip(LIVE2)).lower()
    for forbidden in ("remesh", "smart_topology", "smart-topology",
                      "rigging", "target_polycount", "decimation"):
        assert forbidden not in blob, forbidden


# ---------------------------------------------------------------------
# live1-a is evidence, and evidence is not edited
# ---------------------------------------------------------------------


@pytest.mark.skipif(not LIVE1_RECORD.is_file(),
                    reason="the LIVE-1 record is a build artifact and "
                           "builds/ is gitignored; on a fresh clone there "
                           "is nothing to protect yet")
def test_live1_a_is_still_permanently_fail_closed():
    record = json.loads(LIVE1_RECORD.read_text(encoding="utf-8"))
    assert record["state"] == "SUBMISSION_OUTCOME_UNKNOWN"
    assert record["submit_attempts"] == 1
    assert record["remote_task_id"] is None
    assert [e["state"] for e in record["state_history"]] == [
        "PREPARED", "AUTHORIZED", "SUBMITTING", "SUBMISSION_OUTCOME_UNKNOWN"]


@pytest.mark.skipif(not LIVE1_RECORD.is_file(), reason="see above")
def test_nothing_reset_the_burned_slot():
    """The four edits the recovery was forbidden to make."""
    record = json.loads(LIVE1_RECORD.read_text(encoding="utf-8"))
    assert record["state"] != "AUTHORIZED", "must not be reset"
    assert record["submit_attempts"] != 0, "must not be decremented"
    assert record["state"] != "PREPARED", "must not be rewound"
    assert record["remote_task_id"] is None, "must not gain a task id"


def test_the_recovery_record_exists_and_states_its_evidence():
    """The decision is durable, and it does NOT overclaim."""
    doc = (REPO_ROOT / "docs" / "afgen" / "LIVE-1-RECOVERY-RECORD.md"
           ).read_text(encoding="utf-8")
    for fact in ("beeruz-meshy-7-live1", "live1-a",
                 "SUBMISSION_OUTCOME_UNKNOWN", "3100",
                 "NEW_CANDIDATE_AUTHORIZED", "beeruz-meshy-7-live2",
                 "live2-a"):
        assert fact in doc, fact
    # It must NOT claim certainty.
    assert "No claim of mathematical certainty" in doc
    assert "refusing before any network call" in doc
