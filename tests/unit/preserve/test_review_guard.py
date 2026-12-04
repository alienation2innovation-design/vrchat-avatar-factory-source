# tests/unit/preserve/test_review_guard.py
"""review.inspect refuses to write a request for a receipt whose
matched_review row carries no clear visual-regression report."""
import json
from pathlib import Path
from types import MappingProxyType

import pytest


def _receipt(tmp_path: Path, technical: dict):
    from factory.components import runner
    staging = tmp_path / "staging"; staging.mkdir()
    return runner.IterationReceipt(
        path=tmp_path / "r.json", sha256="0" * 64, component_id="torso-back-pelvis", sequence=0,
        iteration_id="i000", candidate_id="x", candidate_sha256="1" * 64, input_sha256="2" * 64,
        plan_sha256="3" * 64, foundation_sha256="4" * 64, staging_root=str(staging),
        members=MappingProxyType({}), technical=MappingProxyType(technical),
        parent_receipt_path=None, defect_path=None, producer_git_sha="abc", document=MappingProxyType({}))


def test_pass_string_without_evidence_is_refused(tmp_path: Path):
    from factory.components import review
    receipt = _receipt(tmp_path, {"matched_review": {"stage": "matched_review", "status": "PASS"}})
    with pytest.raises(review.ReviewError, match="visual-regression"):
        review._require_visual_clear(receipt)


def test_clear_report_with_matching_digest_passes(tmp_path: Path):
    from factory.components import review
    from factory.fidelity import sealed
    report = sealed.seal({"schema": "af-preserve-visual-regression-report/1",
                          "verdict": "VISUAL_REGRESSION_CLEAR", "candidate_sha256": "1" * 64})
    receipt = _receipt(tmp_path, {"matched_review": {"stage": "matched_review", "status": "PASS",
                                                     "instrument": "preserve.visualgate",
                                                     "evidence_sha256": report["digest"],
                                                     "evidence_path": "visual-regression.json"}})
    (Path(receipt.staging_root) / "visual-regression.json").write_text(
        json.dumps(report), encoding="utf-8", newline="\n")
    review._require_visual_clear(receipt)


def test_refused_report_is_refused_even_with_a_digest(tmp_path: Path):
    from factory.components import review
    from factory.fidelity import sealed
    report = sealed.seal({"schema": "af-preserve-visual-regression-report/1",
                          "verdict": "VISUAL_REGRESSION_REFUSED", "candidate_sha256": "1" * 64})
    receipt = _receipt(tmp_path, {"matched_review": {"stage": "matched_review", "status": "PASS",
                                                     "instrument": "preserve.visualgate",
                                                     "evidence_sha256": report["digest"],
                                                     "evidence_path": "visual-regression.json"}})
    (Path(receipt.staging_root) / "visual-regression.json").write_text(
        json.dumps(report), encoding="utf-8", newline="\n")
    with pytest.raises(review.ReviewError, match="VISUAL_REGRESSION_REFUSED"):
        review._require_visual_clear(receipt)
