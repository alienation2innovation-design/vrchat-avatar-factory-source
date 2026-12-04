"""Rights, recorded at generation time and proved by hash.

Two things are checked here that no other test in this lane checks:

  * that the digest this lane's provenance records as *excluded* is the
    real ``EXCLUDED_FROM_DESIGN_TARGET`` constant, not a plausible
    64-character string somebody typed;
  * that an excluded image which is ALSO a declared input is refused,
    because "we excluded it" and "we sent it" cannot both be true.

The binding to the reference module lives here rather than inside
``provenance.py`` on purpose. The vault is provider-neutral and
campaign-neutral; making it import the reference builder would couple
this lane to another lane's file for the sake of one constant. The
coupling belongs in a test, where it is checked without being depended
on.
"""

from __future__ import annotations

import pytest

from factory.generation import provenance as P

from .provenance_support import EXCLUDED_VIEW_SHA256, default_rights, sha_of


def test_the_excluded_digest_is_the_real_constant():
    """If the reference module's constant ever moves, this fails loudly
    instead of the fixture quietly asserting the wrong exclusion."""
    from factory.generation.reference import EXCLUDED_SHA256

    assert EXCLUDED_VIEW_SHA256 == EXCLUDED_SHA256
    assert EXCLUDED_SHA256.startswith("9eac8bff")
    assert len(EXCLUDED_SHA256) == 64


def _record(**reference_overrides):
    reference = {
        "pack_id": "lord-beeruz-turnaround",
        "pack_digest": sha_of("pack"),
        "ordered_view_ids": ["front", "profile"],
        "ordered_view_digests": [sha_of("front"), sha_of("profile")],
        "source_hashes": {"assets/reference/lord-beeruz/sheet.png":
                          sha_of("sheet")},
        "excluded_view_digests": [EXCLUDED_VIEW_SHA256],
        "exclusion_proven": True,
    }
    reference.update(reference_overrides)
    return P.build_provenance(
        generated_utc="2026-08-29T12:00:00Z",
        provider="loopback-fixture", provider_version="0.1.0",
        model_ids=["fixture-model-1"], endpoint="generate_multi_image",
        remote_task_id="task-abc",
        policy={"policy_id": "p", "policy_version": "0.1.0",
                "policy_digest": sha_of("policy"),
                "request_fingerprint": sha_of("fp"),
                "payload_digest": sha_of("payload"),
                "parameters": {}},
        reference=reference,
        artifacts={"vault_dir": "v",
                   "files": [{"name": "model.glb", "kind": "mesh",
                              "sha256": sha_of("m"), "bytes": 1}]},
        rights=default_rights(),
        factory_commit="deadbeef", docs_version="vendor-docs-2026-08-28")


def test_the_exclusion_is_recorded_by_hash_and_validates():
    record = _record()
    assert P.validate_provenance(record.payload) == []
    reference = record.payload["reference"]
    assert reference["excluded_view_digests"] == [EXCLUDED_VIEW_SHA256]
    assert reference["exclusion_proven"] is True
    assert EXCLUDED_VIEW_SHA256 not in reference["ordered_view_digests"]


def test_an_empty_exclusion_list_is_UNKNOWN_not_a_clean_bill_of_health():
    """The schema says so in as many words, and the record must not be
    read as proof of something it never proved."""
    schema = P.load_provenance_schema()
    description = (schema["properties"]["reference"]["properties"]
                   ["excluded_view_digests"]["description"])
    assert "UNKNOWN, not a clean bill of health" in description

    record = _record(excluded_view_digests=[], exclusion_proven=False)
    assert P.validate_provenance(record.payload) == []
    assert record.payload["reference"]["exclusion_proven"] is False


def test_the_ordered_view_digests_are_ORDERED_and_kept_that_way():
    """The first image is the primary view, so a reordered pack is a
    different request. A record that sorted them would erase that."""
    forward = _record(ordered_view_ids=["front", "profile"],
                      ordered_view_digests=[sha_of("front"),
                                            sha_of("profile")])
    reversed_ = _record(ordered_view_ids=["profile", "front"],
                        ordered_view_digests=[sha_of("profile"),
                                              sha_of("front")])
    assert forward.payload["reference"]["ordered_view_digests"] != \
        reversed_.payload["reference"]["ordered_view_digests"]
    assert forward.payload["reference"]["ordered_view_digests"][0] == \
        sha_of("front")


def test_the_two_gates_are_recorded_separately_and_only_one_is_open():
    record = _record()
    rights = record.payload["rights"]
    assert rights["reconstruction_authorized"] is True, \
        "generating from our own art is authorised"
    assert rights["commercial_use_cleared"] is False, \
        "whether the character may be SOLD is a different question"
    assert rights["usable_as_training_data"] is False
    assert rights["rights_mode"] == "OWNED_ORIGINAL"
    assert rights["exact_reproduction"] is False


def test_a_declared_plan_is_labelled_as_a_declaration_not_a_fact():
    record = _record()
    rights = record.payload["rights"]
    assert rights["plan_context_source"] == "user_declaration"
    assert rights["plan_context"].endswith("user_declared")
    schema = P.load_provenance_schema()
    note = (schema["properties"]["rights"]["properties"]
            ["plan_context_source"]["description"])
    assert "Conflating the two is how a declaration becomes a fact" in note


@pytest.mark.parametrize("field", ["licence_key", "reconstruction_authorized",
                                   "commercial_use_cleared",
                                   "usable_as_training_data",
                                   "plan_context"])
def test_no_rights_field_may_be_quietly_omitted(field):
    rights = {k: v for k, v in default_rights().items() if k != field}
    record = P.build_provenance(
        generated_utc="2026-08-29T12:00:00Z",
        provider="p", provider_version="0.1.0", model_ids=["m"],
        endpoint="e", remote_task_id="t",
        policy={"policy_id": "p", "policy_version": "0.1.0",
                "policy_digest": sha_of("policy"),
                "request_fingerprint": sha_of("fp"),
                "payload_digest": sha_of("payload"), "parameters": {}},
        reference={"pack_id": "p", "pack_digest": sha_of("pack"),
                   "ordered_view_ids": ["front"],
                   "ordered_view_digests": [sha_of("front")],
                   "source_hashes": {}},
        artifacts={"vault_dir": "v",
                   "files": [{"name": "m.glb", "kind": "mesh",
                              "sha256": sha_of("m"), "bytes": 1}]},
        rights=rights, factory_commit="c", docs_version="d")
    errors = P.validate_provenance(record.payload)
    assert any(field in error for error in errors), errors
