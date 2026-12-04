# tests/unit/preserve/test_receipts.py
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from factory.fidelity import sealed


def _plan():
    from factory.components.contracts import load_component_plan, load_foundation
    root = Path(__file__).resolve().parents[3]
    return load_component_plan("torso-back-pelvis", root, load_foundation(root))


def test_pass_string_rows_are_not_eligible():
    from factory.components import contracts
    plan = _plan()
    rows = contracts.complete_technical_receipts(plan)
    e = contracts.assembly_eligibility(plan, rows, {"resolution": "VERIFIED_APPROVAL", "event_id": "x"})
    assert not e.eligible
    assert all(r.startswith("RECEIPT_ROW_WITHOUT_EVIDENCE:") for r in e.reasons)


def test_evidenced_rows_are_eligible(tmp_path: Path):
    from factory.components import contracts
    plan = _plan()
    rows = contracts.evidenced_receipts_for_tests(plan, tmp_path)
    e = contracts.assembly_eligibility(plan, rows, {"resolution": "VERIFIED_APPROVAL", "event_id": "x"})
    assert e.eligible, e.reasons


def test_validate_rows_rehashes_the_evidence(tmp_path: Path):
    from factory.preserve import receipts, refusals
    from factory.components import contracts
    plan = _plan()
    rows = dict(contracts.evidenced_receipts_for_tests(plan, tmp_path))
    receipts.validate_rows(rows, tmp_path)                       # passes
    path = tmp_path / rows["rest_form"]["evidence_path"]
    doc = json.loads(path.read_text("utf-8")); doc["verdict"] = "EDITED"
    path.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
    with pytest.raises(refusals.Refused) as info:
        receipts.validate_rows(rows, tmp_path)
    assert info.value.code == "RECEIPT_ROW_WITHOUT_EVIDENCE" and info.value.evidence["stage"] == "rest_form"


def test_row_status_is_derived_from_the_evidence(tmp_path: Path):
    from factory.preserve import receipts, refusals
    refused = sealed.seal({"schema": "af-preserve-fidelity-report/1", "failing": [{"measure": "distance"}]})
    (tmp_path / "fid.json").write_text(json.dumps(refused), encoding="utf-8", newline="\n")
    with pytest.raises(refusals.Refused) as info:
        receipts.row("rest_form", "preserve.fidelity", "fid.json", tmp_path)
    assert info.value.code == "RECEIPT_ROW_WITHOUT_EVIDENCE"
    clear = sealed.seal({"schema": "af-preserve-fidelity-report/1", "failing": []})
    (tmp_path / "ok.json").write_text(json.dumps(clear), encoding="utf-8", newline="\n")
    row = receipts.row("rest_form", "preserve.fidelity", "ok.json", tmp_path)
    assert row["status"] == "PASS" and row["evidence_sha256"] == clear["digest"]
