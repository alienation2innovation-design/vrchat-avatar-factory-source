# factory/preserve/receipts.py
"""Evidence-bound technical receipt rows (spec 9). A status is DERIVED.

A row is `{"stage", "status", "instrument", "evidence_path",
"evidence_sha256"}`. `row()` reads the evidence file, verifies its seal,
and writes `status = "PASS"` only when the evidence's own verdict says
so; `validate_rows()` re-reads every row's evidence and rehashes it. A
row whose word is PASS and whose evidence is absent, unsealed, edited or
refusing is `RECEIPT_ROW_WITHOUT_EVIDENCE` -- the false green this
module exists to close.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused, sha256_file
from factory.preserve.refusals import refuse

HEX64 = re.compile(r"^[0-9a-f]{64}$")

#: schemas whose presence, digest-valid, IS the claim (a frozen source, a
#: classification, a correspondence record): they carry no verdict field
#: because they record a state, not a judgement.
RECORD_SCHEMA_PREFIX = "af-preserve-"


def _verdict_ok(doc: dict) -> bool:
    schema = str(doc.get("schema", ""))
    if schema == "af-preserve-fidelity-report/1":
        return doc.get("failing") == []
    if schema == "af-preserve-visual-regression-report/1":
        return doc.get("verdict") == "VISUAL_REGRESSION_CLEAR"
    if schema == "af-test-evidence/1":
        return doc.get("verdict") == "PASS"
    if "refused" in doc and doc["refused"]:
        return False
    if schema.startswith(RECORD_SCHEMA_PREFIX):
        return True                     # a present, digest-valid record
    return False


def row(stage: str, instrument: str, evidence_path: str, staging: Path) -> dict:
    """Build one row from its evidence. The status is read off the
    evidence, never supplied by the caller."""
    if not instrument:
        refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: no instrument named", stage=stage)
    if not evidence_path:
        refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: no evidence path", stage=stage)
    path = Path(staging) / evidence_path
    if not path.is_file():
        refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: evidence {evidence_path} is absent",
               stage=stage, evidence_path=str(evidence_path))
    if path.suffix == ".json":
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: evidence unreadable: {exc}", stage=stage)
        try:
            digest = sealed.verify_digest(doc)
        except FidelityRefused as exc:
            refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: evidence is not sealed: {exc}", stage=stage)
        if not _verdict_ok(doc):
            refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: the evidence does not support PASS",
                   stage=stage, schema=doc.get("schema"))
    else:
        digest = sha256_file(path)
    return {"stage": stage, "status": "PASS", "instrument": str(instrument),
            "evidence_path": str(evidence_path), "evidence_sha256": digest}


def validate_rows(technical, staging: Path) -> None:
    """Every row present must carry a 64-hex digest and an instrument, and
    its evidence must exist under `staging` and rehash to that digest."""
    for stage, r in dict(technical or {}).items():
        r = dict(r or {})
        digest = r.get("evidence_sha256")
        if not (isinstance(digest, str) and HEX64.match(digest)) or not r.get("instrument"):
            refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: no evidence digest or instrument",
                   stage=stage)
        rebuilt = row(stage, r["instrument"], r.get("evidence_path", ""), staging)
        if rebuilt["evidence_sha256"] != digest:
            refuse("RECEIPT_ROW_WITHOUT_EVIDENCE",
                   f"{stage}: evidence rehashes to {rebuilt['evidence_sha256']}, row says {digest}",
                   stage=stage, claimed=digest, actual=rebuilt["evidence_sha256"])
