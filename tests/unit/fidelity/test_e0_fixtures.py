"""The frozen E0 chains, and the loader that may never mint a new one.

WHY THESE ARE FROZEN RATHER THAN BUILT PER TEST. Task 3 makes
`mission_authority_context` and `pre_run_context` refuse, so after it
lands nothing in this repository can construct a valid E0 chain. A test
helper that could would be a bypass around the guard it exists to test --
the same shape of defect as a gate with a flag that turns it off.

So the chains were generated once, before the guard, by
`tools/af/freeze_e0_fixtures.py`, VERIFIED THROUGH THE REAL VALIDATOR at
generation time, and hashed. The loader here only reads and checks.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest

from factory.fidelity.identity import FidelityRefused
from tests.unit.fidelity import e0fixtures


def test_every_frozen_record_matches_its_recorded_hash() -> None:
    assert e0fixtures.MANIFEST, "the fixture manifest is empty"
    for relpath, expected in e0fixtures.MANIFEST.items():
        blob = (e0fixtures.FIXTURE_DIR / relpath).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == expected, relpath


def test_load_refuses_a_tampered_record(tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    staging = tmp_path / "e0"
    staging.mkdir()
    for relpath in e0fixtures.MANIFEST:
        (staging / relpath).write_bytes(
            (e0fixtures.FIXTURE_DIR / relpath).read_bytes())
    victim = sorted(e0fixtures.MANIFEST)[0]
    (staging / victim).write_text('{"tampered": true}', encoding="utf-8",
                                  newline="\n")
    monkeypatch.setattr(e0fixtures, "FIXTURE_DIR", staging)
    with pytest.raises(FidelityRefused, match="does not match its recorded"):
        e0fixtures.load(victim)


def test_load_refuses_a_record_that_is_not_frozen() -> None:
    with pytest.raises(FidelityRefused, match="is not a frozen fixture"):
        e0fixtures.load("invented.json")


def test_the_loader_cannot_mint_authority() -> None:
    """Source scan: the loader must never call a minting constructor.

    After Task 3 those functions refuse, so a loader that called them
    would be reaching around the guard -- and it would do so invisibly,
    because the chain it returned would look exactly like a frozen one.
    """
    tree = ast.parse(Path(e0fixtures.__file__).read_text(encoding="utf-8"))
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Attribute):
                called.add(target.attr)
            elif isinstance(target, ast.Name):
                called.add(target.id)
    for forbidden in ("mission_authority_context", "pre_run_context",
                      "post_run_receipt", "migrate_manifest",
                      "seal_receipt_anchor"):
        assert forbidden not in called, (
            "%s is being called in the fixture loader; the loader reads "
            "frozen records and mints nothing" % forbidden)


def test_the_two_manifests_are_distinct_and_matched() -> None:
    v1, v2 = e0fixtures.manifest_v1(), e0fixtures.manifest_v2()
    assert v1["schema_version"] == "af-task-0.1.0"
    assert v2["schema_version"] == "af-task-0.2.0"
    assert v1["task_id"] != v2["task_id"]
    assert e0fixtures.v1_chain()[2]["task_id"] == v1["task_id"]
    assert e0fixtures.v2_chain()[2]["task_id"] == v2["task_id"]


def test_the_v2_chain_is_internally_bound() -> None:
    certificate, receipt, result, anchor = e0fixtures.v2_chain()
    assert result["schema_version"] == "af-lane-result/2"
    assert result["receipt_digest"] == receipt["digest"]
    assert receipt["certificate_digest"] == certificate["digest"]
    assert anchor == receipt["digest"]


def test_the_v1_chain_carries_a_receipt_but_declares_v1() -> None:
    """A v1 result WITH a receipt is the only v1 shape the validator can
    see at all: `validate_evidence_binding` refuses at its first branch
    when there is no receipt, so a receiptless legacy lane never reaches
    it and is decided at the consumer seam instead."""
    certificate, receipt, result, anchor = e0fixtures.v1_chain()
    assert result["schema_version"] == "af-lane-result/1"
    assert "receipt_digest" not in result
    assert receipt["certificate_digest"] == certificate["digest"]
    assert anchor == receipt["digest"]


def test_both_frozen_chains_still_validate() -> None:
    """The guarantee the generator asserted, re-asserted here.

    If a later change to the validator rejects these, that is a finding
    about the change and not a licence to regenerate the fixtures --
    which, after Task 3, is impossible anyway.
    """
    from factory.fidelity import collectability as K
    for chain, manifest in ((e0fixtures.v2_chain(), e0fixtures.manifest_v2()),
                            (e0fixtures.v1_chain(), e0fixtures.manifest_v1())):
        disposition = K.validate_evidence_binding(*chain, manifest=manifest)
        assert disposition.outcome == "DELIVERED"
