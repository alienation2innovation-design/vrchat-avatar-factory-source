"""Provenance: allow-listed by construction, schema-valid, PENDING only.

The tests that matter here are the ones about what a machine may NOT
write. A record that validates is table stakes; a record that cannot be
made to carry a credential, a cleared commercial gate or a visual
approval is the deliverable.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from factory.generation import provenance as P
from factory.generation.remote_contract import (
    PROVENANCE_VERSION,
    REMOTE_CONTRACT_VERSION,
    RedactedUrl,
    Secret,
)

from .provenance_support import default_rights, sha_of

REPO_ROOT = Path(__file__).resolve().parents[3]


def _minimal(**overrides):
    payload = dict(
        generated_utc="2026-08-29T12:00:00Z",
        provider="loopback-fixture",
        provider_version="0.1.0",
        model_ids=["fixture-model-1"],
        endpoint="generate_multi_image",
        remote_task_id="task-abc",
        policy={
            "policy_id": "p", "policy_version": "0.1.0",
            "policy_digest": sha_of("policy"),
            "request_fingerprint": sha_of("fp"),
            "payload_digest": sha_of("payload"),
            "parameters": {"should_remesh": False},
        },
        reference={
            "pack_id": "pack", "pack_digest": sha_of("pack"),
            "ordered_view_ids": ["front"],
            "ordered_view_digests": [sha_of("front")],
            "source_hashes": {"assets/x.png": sha_of("x")},
        },
        artifacts={
            "vault_dir": "builds/_vault/generation/p/task-abc",
            "files": [{"name": "model.glb", "kind": "mesh",
                       "sha256": sha_of("mesh"), "bytes": 1024}],
        },
        rights=default_rights(),
        factory_commit="deadbeef",
        docs_version="vendor-docs-2026-08-28",
    )
    payload.update(overrides)
    return P.build_provenance(**payload)


# ---------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------


def test_a_minimal_record_validates_against_the_schema():
    record = _minimal()
    assert P.validate_provenance(record.payload) == []
    assert record.payload["provenance_version"] == PROVENANCE_VERSION
    assert record.payload["contract_version"] == REMOTE_CONTRACT_VERSION
    assert record.payload["approves"] == P.APPROVES


def test_every_required_field_of_the_schema_is_present():
    schema = P.load_provenance_schema()
    record = _minimal()
    missing = [key for key in schema["required"]
               if key not in record.payload]
    assert missing == []


def test_the_schema_is_the_second_lock_and_it_is_real():
    """If the allow-list ever widened, the schema would still refuse."""
    record = _minimal()
    broken = dict(record.payload)
    broken["surprise_field"] = "hello"
    errors = P.validate_provenance(broken)
    assert errors and "surprise_field" in errors[0]


# ---------------------------------------------------------------------
# Redaction BY CONSTRUCTION
# ---------------------------------------------------------------------


def test_an_unknown_field_is_dropped_and_the_drop_is_reported():
    record = _minimal(policy={
        "policy_id": "p", "policy_version": "0.1.0",
        "policy_digest": sha_of("policy"),
        "request_fingerprint": sha_of("fp"),
        "payload_digest": sha_of("payload"),
        "parameters": {},
        "authorization_header": "Bearer msy_TOTALLY_REAL_KEY_0123456789",
    })
    assert "authorization_header" not in record.payload["policy"]
    assert record.dropped["policy"] == ("authorization_header",)
    assert "TOTALLY_REAL_KEY" not in json.dumps(record.payload)


def test_a_dropped_field_refuses_to_be_written_silently(tmp_path):
    record = _minimal(rights={**default_rights(), "invented": "x"})
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        P.write_provenance(record, tmp_path / "provenance.json")
    assert "dropped fields" in str(excinfo.value)
    assert not (tmp_path / "provenance.json").exists()

    sha = P.write_provenance(record, tmp_path / "provenance.json",
                             allow_dropped=True)
    assert len(sha) == 64


def test_the_builder_has_no_kwargs_catch_all():
    """A ``**kwargs`` would be the hole the allow-lists exist to close."""
    signature = inspect.signature(P.build_provenance)
    kinds = {p.kind for p in signature.parameters.values()}
    assert inspect.Parameter.VAR_KEYWORD not in kinds
    assert inspect.Parameter.VAR_POSITIONAL not in kinds


def test_a_signed_url_in_any_field_refuses_the_whole_record():
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        _minimal(policy={
            "policy_id": "p", "policy_version": "0.1.0",
            "policy_digest": sha_of("policy"),
            "request_fingerprint": sha_of("fp"),
            "payload_digest": sha_of("payload"),
            "parameters": {"note": "fetched from "
                                   "https://cdn.example.com/a.glb?sig=abc"},
        })
    assert "signed, expiring asset URL" in str(excinfo.value)


def test_a_Secret_instance_refuses_the_whole_record():
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        _minimal(policy={
            "policy_id": "p", "policy_version": "0.1.0",
            "policy_digest": sha_of("policy"),
            "request_fingerprint": sha_of("fp"),
            "payload_digest": sha_of("payload"),
            "parameters": {"key": Secret("msy_abc123")},
        })
    assert "Secret instance reached the record" in str(excinfo.value)


def test_a_RedactedUrl_must_be_converted_before_it_is_recorded():
    with pytest.raises(P.ProvenanceRefused):
        _minimal(policy={
            "policy_id": "p", "policy_version": "0.1.0",
            "policy_digest": sha_of("policy"),
            "request_fingerprint": sha_of("fp"),
            "payload_digest": sha_of("payload"),
            "parameters": {"src": RedactedUrl("https://h/a?b=c")},
        })


def test_a_files_source_url_accepts_a_RedactedUrl_and_records_its_shape():
    url = RedactedUrl("https://cdn.example.com/assets/model.glb?sig=SECRET")
    record = _minimal(artifacts={
        "vault_dir": "builds/_vault/generation/p/task-abc",
        "files": [{"name": "model.glb", "kind": "mesh",
                   "sha256": sha_of("mesh"), "bytes": 1,
                   "source_url": url}],
    })
    recorded = record.payload["artifacts"]["files"][0]["source_url"]
    assert set(recorded) == {"host", "path_sha256", "query_present"}
    assert recorded["host"] == "cdn.example.com"
    assert "SECRET" not in json.dumps(record.payload)
    assert P.validate_provenance(record.payload) == []


def test_a_key_named_like_a_credential_is_refused_wherever_it_appears():
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        _minimal(run_environment={"api_key": "x"})
    assert "may not appear in provenance" in str(excinfo.value)


def test_the_one_credential_shaped_key_that_is_legal_is_a_fingerprint():
    record = _minimal(rights={**default_rights(),
                              "api_key_fingerprint": "a1b2c3d4e5f6"})
    assert record.payload["rights"]["api_key_fingerprint"] == "a1b2c3d4e5f6"


def test_a_Secret_in_the_fingerprint_slot_is_fingerprinted_not_revealed():
    secret = Secret("msy_super_secret_value")
    record = _minimal(rights={**default_rights(),
                              "api_key_fingerprint": secret})
    written = record.payload["rights"]["api_key_fingerprint"]
    assert written == secret.fingerprint()
    assert "super_secret_value" not in json.dumps(record.payload)


def test_a_base64_data_uri_is_refused():
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        _minimal(policy={
            "policy_id": "p", "policy_version": "0.1.0",
            "policy_digest": sha_of("policy"),
            "request_fingerprint": sha_of("fp"),
            "payload_digest": sha_of("payload"),
            "parameters": {"image": "data:image/png;base64,iVBORw0KGgo="},
        })
    assert "base64 data URI" in str(excinfo.value)


def test_vendor_prose_saying_bearer_token_is_NOT_a_false_positive():
    """``verbatim_clauses`` quotes the vendor. A rule that fired on the
    word alone would make the honest thing impossible."""
    record = _minimal(rights={
        **default_rights(),
        "verbatim_clauses": {
            "auth": "Requests are authenticated with a bearer token "
                    "supplied in the Authorization header.",
        }})
    assert "bearer token" in json.dumps(record.payload)


def test_a_non_json_type_is_refused_rather_than_str_coerced():
    """``str(obj)`` is exactly how a repr carrying a credential lands in
    a file, so an unrecognised type refuses instead of being coerced."""
    class Opaque:
        def __repr__(self):
            return "<Opaque token=msy_leaked>"

    with pytest.raises(P.ProvenanceRefused) as excinfo:
        _minimal(run_environment={"driver": Opaque()})
    assert "will not be coerced" in str(excinfo.value)


# ---------------------------------------------------------------------
# The two verdicts a machine may not write
# ---------------------------------------------------------------------


def test_visual_pass_is_authored_PENDING_and_has_no_parameter():
    signature = inspect.signature(P.build_provenance)
    assert "visual_pass" not in signature.parameters
    record = _minimal()
    assert record.payload["review"]["visual_pass"] == "PENDING"


def test_passing_visual_pass_APPROVED_is_dropped_and_reported():
    record = _minimal(review={"visual_pass": "APPROVED",
                              "technical_pass": True})
    assert record.payload["review"]["visual_pass"] == "PENDING"
    assert record.dropped["review"] == ("visual_pass",)


def test_a_record_whose_visual_pass_was_tampered_with_refuses_to_write(
        tmp_path):
    record = _minimal()
    record.payload["review"]["visual_pass"] = "APPROVED"
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        P.write_provenance(record, tmp_path / "p.json")
    assert "Only Gary writes a visual verdict" in str(excinfo.value)
    assert not (tmp_path / "p.json").exists()


def test_technical_pass_is_writable_because_it_is_the_machines_verdict():
    record = _minimal(review={"technical_pass": True})
    assert record.payload["review"]["technical_pass"] is True
    assert record.payload["review"]["visual_pass"] == "PENDING"


def test_a_machine_may_not_clear_commercial_use():
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        _minimal(rights={**default_rights(), "commercial_use_cleared": True})
    message = str(excinfo.value)
    assert "may not clear commercial use" in message
    assert "separate decision" in message


def test_the_wave_default_keeps_the_two_rights_gates_separate():
    record = _minimal()
    rights = record.payload["rights"]
    assert rights["reconstruction_authorized"] is True
    assert rights["commercial_use_cleared"] is False
    assert rights["plan_context_source"] == "user_declaration"


# ---------------------------------------------------------------------
# Honesty about UNKNOWN
# ---------------------------------------------------------------------


def test_unknown_credits_stay_None_and_never_become_zero():
    record = _minimal(cost={"consumed_credits": None,
                            "projected_credits": 30})
    assert record.payload["cost"]["consumed_credits"] is None
    assert P.validate_provenance(record.payload) == []


# ---------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------


def test_the_written_file_is_LF_and_its_digest_is_platform_independent(
        tmp_path):
    record = _minimal()
    path = tmp_path / "provenance.json"
    sha = P.write_provenance(record, path)
    raw = path.read_bytes()
    assert b"\r\n" not in raw, \
        "CRLF would make the recorded digest depend on the platform"
    assert raw.endswith(b"\n")
    import hashlib
    assert hashlib.sha256(raw).hexdigest() == sha
    assert json.loads(raw.decode("utf-8")) == record.payload


def test_writing_an_invalid_record_refuses_and_leaves_no_file(tmp_path):
    record = _minimal()
    record.payload["model_ids"] = []          # schema demands minItems 1
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        P.write_provenance(record, tmp_path / "p.json")
    assert "does not validate" in str(excinfo.value)
    assert not (tmp_path / "p.json").exists()


def test_write_provenance_will_not_take_a_bare_dict(tmp_path):
    with pytest.raises(P.ProvenanceRefused) as excinfo:
        P.write_provenance({"anything": 1}, tmp_path / "p.json")
    assert "build_provenance" in str(excinfo.value)
