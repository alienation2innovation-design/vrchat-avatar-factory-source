# factory/preserve/templatereview.py
"""File a visual review request for a template candidate through the
component review transaction. The answer comes back only through Gary's
local-console ceremony (`factory.components.visual.record_visual_decision`)."""
from __future__ import annotations

import json
from pathlib import Path

from factory.components import review, visual
from factory.preserve import template as T

#: a SEPARATE selector directory: `visual.review_status` reopens every
#: selector under runtime/lord-z/reviews/ through `runner.load_receipt`
#: (component iteration receipts only) and refuses two open reviews at
#: once; a template review must neither break nor block the component board
SELECTORS_DIR = "runtime/lord-z/template-reviews"


def _selector(repo_root: Path) -> Path:
    return Path(repo_root) / Path(*SELECTORS_DIR.split("/")) / f"{T.TEMPLATE_COMPONENT}.json"


def open_template_request(receipt_path, out, result, *, repo_root) -> review.ReviewOutcome:
    repo_root = Path(repo_root)
    receipt = T.load_template_receipt(receipt_path, repo_root)
    manifest = T._resolve(repo_root, receipt.document["manifest_path"])
    selector = _selector(repo_root)
    selector.parent.mkdir(parents=True, exist_ok=True)
    return review.file_visual_request(
        receipt, gate=T.TEMPLATE_GATE, component_id=T.TEMPLATE_COMPONENT, plan_path=manifest,
        plan_sha=receipt.plan_sha256,
        request_id=f"vr-template-anatomy-{receipt.iteration_id}-{receipt.candidate_sha256[:8]}",
        expected_published=manifest.resolve().relative_to(repo_root.resolve()).as_posix(),
        selector_path=selector, out=out, result=result, repo_root=repo_root)


def template_review_status(*, repo_root) -> dict:
    """The template's own reader: the component board never sees this selector."""
    from factory import visualapproval
    repo_root = Path(repo_root)
    selector = _selector(repo_root)
    if not selector.is_file():
        return {"phase": "NONE", "component_id": None, "request_path": None}
    sel = json.loads(selector.read_text(encoding="utf-8"))
    pair = review.verify_request_pair(sel["request_path"], sel["request_receipt_path"], repo_root=repo_root)
    if pair["request_sha256"] != sel["request_sha256"]:
        raise review.ReviewError(f"{selector}: the archived request changed under the selector")
    T.load_template_receipt(review._abs(repo_root, sel["iteration_receipt_path"]), repo_root)
    answer = visualapproval.resolve_visual_approval(repo_root, "lord-z", sel["gate"], sel["candidate_id"],
                                                    sel["candidate_sha256"])
    responded = any((repo_root / Path(*sel["request_path"].split("/"))).parent.joinpath(f"response-{r}.json").exists()
                    for r in visual.RESPONSES)
    from factory.qa import approval_readiness
    readiness = approval_readiness.status(repo_root, "lord-z", sel["candidate_sha256"], sel["component_id"], purpose="shape_target")
    return {"phase": "DECIDED" if responded else ("AWAITING_VISUAL_DECISION" if readiness["approval_request_allowed"] else readiness["state"]),
            "approval_readiness": readiness,
            "component_id": sel["component_id"], "candidate_id": sel["candidate_id"],
            "candidate_sha256": sel["candidate_sha256"], "resolution": answer["resolution"],
            "resolution_why": answer.get("why"), "request_path": sel["request_path"]}
