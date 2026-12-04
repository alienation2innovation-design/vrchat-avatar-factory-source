"""The frozen schemas and the frozen code must not drift apart.

Five lanes build against `remote_contract.py` AND against the three
schemas. If a state is added to one and not the other, nothing fails
until integration — at which point it fails in the ledger, which is the
one component whose bugs cost money. So the agreement is asserted here,
in the briefing commit, where it is cheap.

These tests are also the reason the schemas can be trusted as a
specification rather than as documentation: a schema nothing checks is
a comment in a different file format.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from factory.generation.remote_contract import (
    Disposition,
    LEDGER_RECORD_VERSION,
    PROVENANCE_VERSION,
    REMOTE_CONTRACT_VERSION,
    RemoteState,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_DIR = REPO_ROOT / "schema"

LEDGER = json.loads((SCHEMA_DIR / "ledger-record-0.1.0.schema.json")
                    .read_text(encoding="utf-8"))
PROVENANCE = json.loads(
    (SCHEMA_DIR / "generation-provenance-0.1.0.schema.json")
    .read_text(encoding="utf-8"))
CAMPAIGN = json.loads((SCHEMA_DIR / "af-campaign-0.1.0.schema.json")
                      .read_text(encoding="utf-8"))


@pytest.mark.parametrize("schema", [LEDGER, PROVENANCE, CAMPAIGN])
def test_the_schemas_are_themselves_valid(schema):
    jsonschema.Draft202012Validator.check_schema(schema)


def test_the_ledger_state_enum_matches_the_state_machine_exactly():
    schema_states = set(LEDGER["properties"]["state"]["enum"])
    code_states = {member.value for member in RemoteState}
    assert schema_states == code_states, (
        f"only in schema: {sorted(schema_states - code_states)}; "
        f"only in code: {sorted(code_states - schema_states)}")


def test_the_ledger_disposition_enum_matches_the_code():
    node = LEDGER["properties"]["last_disposition"]["anyOf"][1]
    assert set(node["enum"]) == {m.value for m in Disposition}


def test_the_version_constants_match_the_schema_consts():
    assert LEDGER["properties"]["record_version"]["const"] == \
        LEDGER_RECORD_VERSION
    assert LEDGER["properties"]["contract_version"]["const"] == \
        REMOTE_CONTRACT_VERSION
    assert PROVENANCE["properties"]["provenance_version"]["const"] == \
        PROVENANCE_VERSION
    assert PROVENANCE["properties"]["contract_version"]["const"] == \
        REMOTE_CONTRACT_VERSION


def test_the_schema_caps_submissions_at_one():
    """The schema is the last line of defence: a record claiming two
    submissions for one slot must not even be representable."""
    assert LEDGER["properties"]["submit_attempts"]["maximum"] == 1


def test_a_record_claiming_a_task_without_a_task_id_is_invalid():
    record = _minimal_record(state="SUBMITTED", submit_attempts=1)
    record.pop("remote_task_id", None)
    errors = list(jsonschema.Draft202012Validator(LEDGER)
                  .iter_errors(record))
    assert errors, "SUBMITTED without a remote_task_id must be invalid"


def test_a_post_submit_state_claiming_zero_submissions_is_invalid():
    record = _minimal_record(state="SUBMITTED", submit_attempts=0,
                             remote_task_id="t-1")
    errors = list(jsonschema.Draft202012Validator(LEDGER)
                  .iter_errors(record))
    assert errors, (
        "a record past SUBMITTING that claims zero submissions is "
        "internally inconsistent, and it points the dangerous way")


def test_a_vaulted_record_must_name_its_vault():
    record = _minimal_record(state="VAULTED", submit_attempts=1,
                             remote_task_id="t-1")
    errors = list(jsonschema.Draft202012Validator(LEDGER)
                  .iter_errors(record))
    assert errors, "VAULTED means we hold the artifacts; say where"


def test_the_honest_prepared_record_validates():
    record = _minimal_record(state="PREPARED", submit_attempts=0)
    errors = sorted(jsonschema.Draft202012Validator(LEDGER)
                    .iter_errors(record), key=lambda e: list(e.path))
    assert errors == [], [e.message for e in errors]


def test_provenance_forbids_a_machine_written_visual_pass():
    node = PROVENANCE["properties"]["review"]["properties"]["visual_pass"]
    assert set(node["enum"]) == {"PENDING", "APPROVED", "REJECTED"}
    approves = PROVENANCE["properties"]["approves"]["const"]
    assert "Gary is the visual gate" in approves


def test_provenance_requires_the_rights_facts_that_cannot_be_backfilled():
    required = set(PROVENANCE["properties"]["rights"]["required"])
    assert {"licence_key", "reconstruction_authorized",
            "commercial_use_cleared", "usable_as_training_data",
            "plan_context"} <= required


def test_the_campaign_schema_forbids_exact_reproduction():
    node = CAMPAIGN["properties"]["rights"]["properties"]["exact_reproduction"]
    assert node == {"const": False}


def test_the_campaign_schema_caps_the_reference_views_at_four():
    node = CAMPAIGN["properties"]["reference"]["properties"]["ordered_view_ids"]
    assert node["minItems"] == 1 and node["maxItems"] == 4


def test_the_live1_campaign_validates_and_is_pinned_to_one_task():
    path = REPO_ROOT / "agents" / "campaigns" / "beeruz-meshy-7-live1.json"
    campaign = json.loads(path.read_text(encoding="utf-8"))
    errors = sorted(jsonschema.Draft202012Validator(CAMPAIGN)
                    .iter_errors(campaign), key=lambda e: list(e.path))
    assert errors == [], [e.message for e in errors]
    assert campaign["limits"]["batch_limit"] == 1, (
        "LIVE-1 is ONE paid generation; a batch limit above 1 would let it "
        "grow by accident")
    assert len(campaign["candidates"]) == 1
    assert campaign["spend"]["require_confirm_token"], (
        "the first live run must require an explicit spend token")
    assert campaign["rights"]["commercial_use_cleared"] is False
    assert campaign["reference"]["ordered_view_ids"][0].endswith("front"), (
        "index 0 must be the authoritative FRONT view")
    assert campaign["reference"]["require_alpha_cut"] is True


def _minimal_record(**overrides) -> dict:
    record = {
        "record_version": LEDGER_RECORD_VERSION,
        "contract_version": REMOTE_CONTRACT_VERSION,
        "revision": 0,
        "campaign_id": "beeruz-live1",
        "slot_id": "live1-a",
        "provider": "fixture",
        "state": "PREPARED",
        "state_history": [{"state": "PREPARED", "at_utc": "2026-08-30T00:00:00Z"}],
        "request_fingerprint": "a" * 64,
        "submit_attempts": 0,
        "policy_id": "p",
        "policy_version": "1.0.0",
        "policy_digest": "b" * 64,
        "reference_pack_digest": "c" * 64,
        "ordered_view_ids": ["figure_front"],
        "ordered_view_digests": ["d" * 64],
        "subject": "full_figure",
        "mode": "multi_view",
        "seed": 1,
        "created_utc": "2026-08-30T00:00:00Z",
        "updated_utc": "2026-08-30T00:00:00Z",
        "factory_commit": "628d7d3",
        "docs_version": "meshy-docs-2026-08-28",
    }
    record.update(overrides)
    return record
