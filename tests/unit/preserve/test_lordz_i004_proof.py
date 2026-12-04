# tests/unit/preserve/test_lordz_i004_proof.py
"""i004 on the real bytes: refused for provenance and for evidence-less rows,
WITHOUT calibration (spec 8.4 items 1-2).

`lordz_fixtures`: where the local store is absent, these tests assert the typed
refusal CERTIFICATION_FIXTURES_ABSENT and stop -- they never skip and never
fake a measurement. A skip is how an absent measurement becomes a green run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.lordz_fixtures

MANIFEST = REPO_ROOT / "tests" / "fixtures" / "preserve" / "lordz" / "lordz-i004-torso" / "MANIFEST.json"
RECEIPT = (REPO_ROOT / "builds" / "_avatar" / "lord-z" / "runs" / "20260912T0857294316" /
           "torso-back-pelvis" / "iteration-receipt.json")
RECEIPT_SHA = "cbfa073500b6563ef87ebbc492484aa4e4f4fc8720b56395399d858b144f9181"
#: the candidate the fixture is a measurement of, bound by the same receipt
CANDIDATE_SHA = "675767fde63cba25be6eaa9b987a5972dac2f87c1aea49cf7d6e979feb22e4d1"


def _package():
    """The local i004 fixture, or the typed refusal that says it is not here."""
    from factory.preserve import certfixtures, formats, refusals
    if not MANIFEST.is_file():
        refusals.refuse("CERTIFICATION_FIXTURES_ABSENT",
                        "the i004 fixture manifest is not committed",
                        fixtures=["lordz-i004-torso"])
    m = certfixtures.load(MANIFEST)
    certfixtures.require_all([m], REPO_ROOT)      # CERTIFICATION_FIXTURES_ABSENT when absent
    return formats.read_package(REPO_ROOT / Path(*m["package"]["path"].split("/")))


def test_absent_store_is_a_typed_refusal_not_a_skip(tmp_path: Path):
    """The negative control for this module's own discipline: pointed at an
    empty root, the fixture binding refuses instead of skipping."""
    from factory.preserve import certfixtures, refusals
    if not MANIFEST.is_file():
        with pytest.raises(refusals.Refused) as info:
            _package()
        assert info.value.code == "CERTIFICATION_FIXTURES_ABSENT"
        return
    m = certfixtures.load(MANIFEST)
    with pytest.raises(refusals.Refused) as info:
        certfixtures.require_all([m], tmp_path)
    assert info.value.code == "CERTIFICATION_FIXTURES_ABSENT"
    assert info.value.evidence["fixtures"] == ["lordz-i004-torso"]


def test_i004_has_no_provenance_for_any_visible_face():
    """Spec 6.1: the provenance gate runs BEFORE any distance is measured, so
    i004 -- a reconstruction with no correspondence history at all -- is
    refused without a single millimetre being quoted."""
    from factory.preserve import correspondence as C, refusals
    arrays, meta = _package()
    n_faces = len(arrays["F"])
    assert n_faces > 0
    with pytest.raises(refusals.Refused) as info:
        C.correspond_protected(meta["source_sha256"], CANDIDATE_SHA,
                               np.full(n_faces, C.PROJECTED), np.full(n_faces, -1),
                               np.arange(len(arrays["V"])), C.History())
    assert info.value.code == "CORRESPONDENCE_MISSING"


def test_i004_receipt_rows_are_refused_by_eligibility():
    """The immutable receipt, untouched, read through the eligibility rule:
    every technical stage row is RECEIPT_ROW_WITHOUT_EVIDENCE."""
    from factory.components import contracts
    from factory.preserve import refusals
    if not RECEIPT.is_file():
        refusals.refuse("CERTIFICATION_FIXTURES_ABSENT",
                        "the immutable i004 receipt is absent on this machine",
                        fixtures=["i004 iteration receipt"])
    assert hashlib.sha256(RECEIPT.read_bytes()).hexdigest() == RECEIPT_SHA      # untouched
    doc = json.loads(RECEIPT.read_text("utf-8"))
    plan = contracts.load_component_plan("torso-back-pelvis", REPO_ROOT,
                                         contracts.load_foundation(REPO_ROOT))
    e = contracts.assembly_eligibility(plan, doc["technical"],
                                       {"resolution": "VERIFIED_APPROVAL", "event_id": "x"})
    assert not e.eligible
    assert (sum(r.startswith("RECEIPT_ROW_WITHOUT_EVIDENCE") for r in e.reasons)
            == len(contracts.catalog.TECHNICAL_STAGES))
