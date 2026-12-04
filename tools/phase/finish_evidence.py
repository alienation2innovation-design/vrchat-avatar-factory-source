"""Write the typed evidence a finish closure needs (docs/FINISH-REPAIR-EXECUTION.md): an `af-evidence/1` MEASUREMENT document bound to the product, lineage, component, defect, the live candidate file and the defect's reference sources, carrying ONLY numbers a measuring
tool produced, and the matching `af-defect-record/2` closure event.  Nothing here judges anything: the caller passes what its measurement returned, `defect_inventory.closure_measurements` re-reads the document and decides whether the criterion is met.

    from tools.phase import finish_evidence as FE
    ev = FE.write_evidence(repo, out_path, defect=<derived view row>, candidate={"path":..., "sha256":...}, tool="...", measured={...})
    FE.append_closure(repo, defect=<row>, candidate_sha256=..., evidence=[ev], note="...", measured={...the same numbers})
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from factory.avatar import defect_inventory as DI
from tools.phase import repair_cycle as RC


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_evidence(repo, out_path, *, defect, candidate, tool, measured, verdict="PASS", extra=None):
    """`defect` is a row of the derived inventory (product, lineage, component, defect_id, closure_criterion, reference_views).  `candidate` = {path, sha256} of the LIVE candidate file.  Returns {path, sha256} (path relative to the repo when under it)."""
    repo = Path(repo)
    crit = defect["closure_criterion"]
    sources = {r["path"]: r["sha256"] for r in (defect.get("reference_views") or [])}
    if _sha(candidate["path"]) != candidate["sha256"]:
        raise ValueError("the candidate file does not hash to the sha256 it is claimed under")
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": tool, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "subject": {"product": defect["product"], "lineage": defect["lineage"], "component": defect["component"], "defect_id": defect["defect_id"], "candidate_sha256": candidate["sha256"],
                       "candidate": {"path": str(candidate["path"]), "sha256": candidate["sha256"]}, "sources": sources},
           "covers": {defect["defect_id"]: {"verdict": verdict, "measured": measured, "criterion_sha256": DI.criterion_sha256(crit), **(extra or {})}}}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    try:
        rel = str(out.resolve().relative_to(repo.resolve())).replace("\\", "/")
    except ValueError:
        rel = str(out)
    return {"path": rel, "sha256": _sha(out)}


def append_closure(repo, *, defect, candidate_sha256, evidence, note, measured):
    """Append the typed closure event.  The reader still decides: a document that does not satisfy the criterion leaves the defect open and the event is reported as ignored."""
    ev = {"event": "closure", "defect_id": defect["defect_id"], "product": defect["product"], "lineage": defect["lineage"], "component": defect["component"], "candidate_sha256": candidate_sha256,
          "closure": {"product": defect["product"], "evidence": evidence, "measured": measured, "note": note}}
    return RC.append_event(ev, repo=repo)
