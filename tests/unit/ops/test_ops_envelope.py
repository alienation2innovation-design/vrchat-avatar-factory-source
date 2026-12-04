"""The result envelope (factory/ops/envelope.py): twelve required keys, closed; one optional `data`; a closed list of failure categories; nothing transport- or time-dependent in it."""
import pytest

from factory.ops import envelope as E

BRIEF_KEYS = ["schema", "operation", "operation_id", "avatar", "candidate", "stage", "state", "evidence", "preservation", "failure", "next_permitted", "summary"]
BRIEF_CATEGORIES = ["POLICY_REFUSED", "WRONG_CANDIDATE", "STALE_EVIDENCE", "MISSING_ARTIFACT", "LEASE_HELD", "TRANSPORT_UNKNOWN_OUTCOME", "CAPABILITY_UNAVAILABLE", "WORKER_LOST", "REGRESSION_REJECTED",
                    "RESOURCE_SHORTAGE", "MISSING_SOURCE", "AMBIGUOUS_ANATOMY", "UNSUPPORTED", "VISUAL_UNAVAILABLE", "INTERNAL"]


def test_the_shape_is_exactly_the_agreed_one():
    assert list(E.KEYS) == BRIEF_KEYS and E.SCHEMA == "af-operation-result/1" and list(E.STATES) == ["OK", "REFUSED", "FAILED", "PENDING", "UNKNOWN"]
    assert list(E.FAILURE_CATEGORIES) == BRIEF_CATEGORIES and E.OPTIONAL_KEYS == ("data",)
    doc = E.make("context", "op-1", state="OK", summary="s")
    assert list(doc) == BRIEF_KEYS and E.validate(doc) == []
    assert doc["avatar"] == {"product": None, "avatar_id": None, "tag": None} and doc["candidate"] == {"sha256": None, "tag": None, "how": None}
    assert doc["preservation"] == {"ok": None, "record": None, "problems": []} and doc["failure"] is None and doc["evidence"] == [] and doc["next_permitted"] == []


def test_data_is_the_only_tolerated_extra_key_and_is_absent_without_a_payload():
    doc = E.make("context", "op-1", state="OK", summary="s", data={"checklist": []})
    assert list(doc) == BRIEF_KEYS + ["data"] and E.validate(doc) == []
    assert E.validate({**doc, "transport": "mcp"}) == ["unknown key transport"]
    short = dict(doc)
    del short["stage"]
    assert E.validate(short) == ["missing key stage"]


def test_a_failure_is_one_of_the_closed_categories_and_a_non_ok_state_names_it():
    with pytest.raises(ValueError):
        E.failure("SOMETHING_ELSE", "x")
    bad = E.make("inspect", "op-1", state="REFUSED", summary="s")
    assert E.validate(bad) == ["state REFUSED names its failure"]
    assert E.validate(E.make("inspect", "op-1", state="REFUSED", summary="s", failure=E.failure("VISUAL_UNAVAILABLE", "no path"))) == []
    assert E.validate(E.make("inspect", "op-1", state="PENDING", summary="s", failure=E.failure("LEASE_HELD", "waiting for: x"))) == []
    assert E.validate(E.make("inspect", "op-1", state="OK", summary="s", failure=E.failure("INTERNAL", "x"))) == ["state OK carries no failure"]
    assert "state 'DONE' is not one of OK, REFUSED, FAILED, PENDING, UNKNOWN" in E.validate({**E.make("x", "op-1", state="OK", summary="s"), "state": "DONE"})


def test_evidence_is_hashed_from_the_file_and_an_absent_file_is_named_without_a_hash(tmp_path):
    f = tmp_path / "a.json"
    f.write_bytes(b"a")
    assert E.evidence(f, "receipt")["sha256"] == "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"
    assert E.evidence(tmp_path / "gone.json", "receipt") == {"path": str(tmp_path / "gone.json").replace("\\", "/"), "sha256": None, "kind": "receipt"}
    doc = E.make("x", "op-1", state="OK", summary="s", evidence=[E.evidence(f, "receipt")], next_permitted=[{"operation": "inspect", "why": "look"}])
    assert E.validate(doc) == [] and E.validate({**doc, "evidence": [{"path": "p"}]}) == ["evidence is a list of {path, sha256, kind}"]
