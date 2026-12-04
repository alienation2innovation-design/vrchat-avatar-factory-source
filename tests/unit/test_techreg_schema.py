"""The registry schema is GENERATED, and the committed copy must match.

WHY THIS TEST EXISTS, in the words of the lane that asked for it.
AF-F1 Lane C delivered `factory/techreg.py` with its whole vocabulary as
module constants and then wrote, in `open_for_the_lead`:

    "The brief says the schema is Lead-authored in schema/, but no such
     file exists at base ae5665f and schema/ is forbidden to this lane.
     The vocabulary currently lives in factory/techreg.py and two
     sources of truth will drift the moment the registry is authored."

Hand-writing the schema would have walked into exactly that. An enum
written down twice disagrees with itself eventually, and the failure is
silent: the schema accepts a value the code refuses, or the code accepts
a value the schema refuses, and which one a caller hits depends on which
validator ran first.

So the derivation is one-way and CHECKED. `factory/techreg.py` is
authoritative; `tools/af/techregschema.py` reads its constants and emits
the schema; the committed file must equal what the generator produces
right now. Change a constant without regenerating and this test names
the drift.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory import techreg

import techregschema

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schema" / "af-technology-registry-1.schema.json"
REGISTRY_PATH = REPO_ROOT / "assets" / "TECHNOLOGY.json"


def test_the_committed_schema_is_what_the_generator_emits():
    """THE DRIFT GUARD. Byte for byte, not field by field."""
    assert SCHEMA_PATH.is_file(), SCHEMA_PATH
    assert SCHEMA_PATH.read_text(encoding="utf-8") == techregschema.render(), (
        "schema/af-technology-registry-1.schema.json has drifted from "
        "factory/techreg.py. Regenerate it: "
        "python tools/af/techregschema.py")


def test_the_generator_check_mode_agrees():
    assert techregschema.main(["--check"]) == 0


def test_the_schema_is_written_with_lf():
    """It is tracked, so CRLF is a diff on every other machine."""
    assert b"\r\n" not in SCHEMA_PATH.read_bytes()


@pytest.mark.parametrize("pointer,constant", [
    ("classification", techreg.CLASSIFICATIONS),
    ("adoption_status", techreg.ADOPTION_STATUSES),
    ("contamination_risk", techreg.CONTAMINATION_RISKS),
    ("commercial_use", techreg.COMMERCIAL_USE_VALUES),
])
def test_every_enum_comes_from_the_code(pointer, constant):
    """Not a restatement -- a derivation.

    Each assertion compares the committed schema against the LIVE
    constant, so there is no third place where the vocabulary could be
    written down.
    """
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    record = schema["properties"]["technologies"]["oneOf"][1]["items"]
    assert record["properties"][pointer]["enum"] == list(constant)


def test_the_required_record_fields_come_from_the_code():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    record = schema["properties"]["technologies"]["oneOf"][1]["items"]
    assert record["required"] == list(techreg.REQUIRED_RECORD_FIELDS)


def test_both_registry_container_shapes_are_described():
    """The registry file is Lead-authored and the schema must not
    dictate which of the two accepted shapes the Lead picked."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    shapes = schema["properties"]["technologies"]["oneOf"]
    assert {s["type"] for s in shapes} == {"object", "array"}


def test_the_schema_declares_no_licence_review_horizon():
    """A maximum review age is a policy value nobody has measured.

    F1 Decision 8 says not to invent one, so the schema must not sneak a
    `maximum` onto the review date. Re-review is triggered by change and
    is required again at commercial release certification.
    """
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    record = schema["properties"]["technologies"]["oneOf"][1]["items"]
    field = record["properties"]["last_license_review"]
    assert "maximum" not in field and "maxLength" not in field
    assert "no maximum age" in field["description"].lower() or \
        "NO maximum" in field["description"]


# ---------------------------------------------------------------------
# The canonical registry itself
# ---------------------------------------------------------------------

def test_the_canonical_registry_loads_and_is_the_declared_schema():
    registry = techreg.load_registry(REGISTRY_PATH)
    assert registry["schema_version"] == techreg.SCHEMA_VERSION
    records = techreg.normalise(registry)
    assert len(records) >= 10


def test_every_record_id_matches_the_key_it_is_filed_under():
    records = techreg.normalise(techreg.load_registry(REGISTRY_PATH))
    for tech_id, record in records.items():
        assert record.get("technology_id") == tech_id, tech_id
        assert techreg.TECHNOLOGY_ID_RE.match(tech_id), tech_id


def test_the_registry_is_clean_and_here_is_what_we_decided():
    """THIS TEST PREVIOUSLY PINNED A REFUSAL, AND IT FIRED. Good.

    It used to assert exactly one violation -- `vrchat-sdk`
    SHIPPED_COMPONENT_MUST_BE_CANONICAL -- and it said, in as many
    words: "if a future change makes the registry clean, this test fails
    and forces the question 'what did we just decide?'". On 2026-09-02
    the registry went clean and this test went red, which is the
    mechanism working rather than an inconvenience.

    THE ANSWER TO THE QUESTION. The SDK licence was READ, from
    hello.vrchat.com/legal/sdk. Reading it did not clear the SDK -- the
    grant is expressly "non-commercial", "non-sublicensable", and
    forbids transferring "any portion" to a third party. What it did was
    expose a MODEL defect: SHIPPED_COMPONENT_MUST_BE_CANONICAL demanded
    canonical_output_dependency true, CANONICAL_REQUIRES_COMMERCIAL_
    CLEARANCE demanded an unqualified commercial_use "yes", and the two
    could not both be satisfied by any truthful record. The gate was
    refusing a record that was correct.

    Two meanings were sharing one word -- "inside the avatar we UPLOAD"
    and "inside the ZIP the buyer DOWNLOADS" -- and for the SDK those
    are opposite answers. PLATFORM_REQUIRED_COMPONENT is the third
    answer, and it costs something rather than exempting for free.

    So the registry is clean because the MODEL was corrected, and the
    tests below pin the three things that must remain true so it can
    never go clean the other way -- by writing something false.
    """
    problems = techreg.check_registry_file(REGISTRY_PATH)
    assert problems == [], problems


def test_the_sdk_is_never_recorded_as_commercially_clear():
    """The word in the grant is "non-commercial".

    This is the assertion that must survive every future edit. The SDK
    may not be marked commercial_use "yes", may not claim canonical
    clearance, and may not be adopted beyond RESEARCH while its licence
    status is unclear -- and its status is UNVERIFIED on purpose,
    because the page came through a summarising extractor and evidence
    nobody can re-open byte-for-byte is not verified here.
    """
    records = techreg.normalise(techreg.load_registry(REGISTRY_PATH))
    sdk = records["vrchat-sdk"]
    assert sdk["commercial_use"] == "no"
    assert sdk["canonical_output_dependency"] is False
    assert sdk["adoption_status"] == techreg.ADOPTION_CAP_WHEN_UNCLEAR
    assert sdk["code_license"]["status"] in techreg.UNCLEAR_STATUSES


def test_a_platform_component_must_disclaim_redistribution():
    """The exemption is a positive claim, not a gap.

    PLATFORM_REQUIRED_COMPONENT escapes the canonical-clearance and
    vendor-pin rules only on the ground that we never hand the thing to
    a buyer. A record that takes the exemption without asserting
    `redistributed_by_us: false` is refused, because an exemption nobody
    asserted is exactly the hole the old single classification was.
    """
    records = techreg.normalise(techreg.load_registry(REGISTRY_PATH))
    sdk = records["vrchat-sdk"]
    assert sdk["classification"] == "PLATFORM_REQUIRED_COMPONENT"
    assert sdk["redistributed_by_us"] is False

    rogue = json.loads(json.dumps(sdk))
    rogue.pop("redistributed_by_us")
    problems = techreg.check({"schema_version": techreg.SCHEMA_VERSION,
                              "technologies": {"vrchat-sdk": rogue}})
    assert "PLATFORM_COMPONENT_MUST_DISCLAIM_REDISTRIBUTION" in {
        p["rule"] for p in problems}


def test_no_technology_is_cleared_for_canonical_output_yet():
    """Not one record claims canonical clearance.

    In this file `canonical_output_dependency` is a CLEARANCE, not a
    description of what the pipeline uses. Blender and the Unity editor
    are both false and the factory plainly depends on both -- their
    commercial clearance for SOLD output is not established and neither
    is vendored in-tree at a hash. Recording either as true would be a
    clearance nobody can support.
    """
    records = techreg.normalise(techreg.load_registry(REGISTRY_PATH))
    cleared = [t for t, r in records.items()
               if r.get("canonical_output_dependency") is True]
    assert cleared == [], (
        f"{cleared} claim canonical clearance; nothing in this registry "
        f"has been cleared for sold output yet")


def test_the_excluded_model_family_is_rejected_and_stays_rejected():
    records = techreg.normalise(techreg.load_registry(REGISTRY_PATH))
    record = records["parametric-body-model-family"]
    assert record["adoption_status"] == "REJECTED"
    assert record["canonical_output_dependency"] is False
    assert record["commercial_use"] == "no"


def test_unread_licences_are_capped_at_research():
    """The enforcement rule, observed on the real records."""
    records = techreg.normalise(techreg.load_registry(REGISTRY_PATH))
    for tech_id, record in records.items():
        unclear = [f for f, block in techreg._licence_blocks(record)
                   if isinstance(block, dict)
                   and block.get("status") in techreg.UNCLEAR_STATUSES]
        if not unclear:
            continue
        assert record["adoption_status"] in (
            techreg.ADOPTION_CAP_WHEN_UNCLEAR, "REJECTED"), (
            f"{tech_id} has unclear licence blocks {unclear} but "
            f"adoption_status {record['adoption_status']}")
        assert record["canonical_output_dependency"] is False, tech_id
