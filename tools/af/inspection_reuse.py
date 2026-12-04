"""Reuse an earlier inspection's OBSERVATIONS without trusting its binding.

An old inspection document (af-inspection/1) was bound to the wrong candidate hash and its findings were never classified.  Its observations can still be worth keeping, but only after:

  1. its source captures are validated against the candidate through the real chain (candidate -> export -> import -> capture; factory/avatar/capture_chain.py) -- the old record's own candidate field is ignored;
  2. every image the old worker examined is present, unchanged (sha256) and in the validated capture run;
  3. each finding is CLASSIFIED (CONFIRMED_DEFECT / HYPOTHESIS / INTENDED_DESIGN / CAPTURE_FAILURE, region_id, issue_class) by a named classifier, finding by finding.  Findings that are not classified are not carried.

The result is a NEW inspection document bound to the proven candidate (worker.kind says it is a reuse, which old run it came from and who classified it); the old document and its records stay as history.
The new document opens/joins defects with stable identities exactly like a fresh inspection, and certifies an obligation only if every required view is CLEAN.  No model call is made here.
    reuse(repo, product, lineage, candidate_sha256, old_doc_path, capture_run_path, classification, classifier)
classification = {view: [{"category", "region_id", "issue_class"} for each finding of that view, in the old order]} ; a CLEAN old view needs no entry."""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from factory.avatar import capture_chain as CC, coverage as CV
from factory.supervisor.lease import builds_root

CATEGORIES = ("CONFIRMED_DEFECT", "HYPOTHESIS", "INTENDED_DESIGN", "CAPTURE_FAILURE")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reuse(repo, product, lineage, candidate_sha256, old_doc_path, capture_run_path, classification, classifier, out_dir=None):
    repo = Path(repo)
    old = json.loads(Path(old_doc_path).read_text(encoding="utf-8"))
    run = json.loads(Path(capture_run_path).read_text(encoding="utf-8"))
    ok, problems = CC.verify(repo, run, candidate_sha256)
    if not ok:
        return {"valid": False, "problems": ["capture chain: " + x for x in problems]}
    shown = {i["sha256"] for i in run.get("images") or []}
    views, problems = [], []
    for v in old.get("views") or []:
        img = v.get("image") or {}
        p = Path(img.get("path", ""))
        if not p.is_file() or _sha(p) != img.get("sha256"):
            problems.append("view %s: the examined image is missing or changed" % v.get("view"))
            continue
        if img["sha256"] not in shown:
            problems.append("view %s: the image is not part of the validated capture run" % v.get("view"))
            continue
        old_f = v.get("findings") or []
        cls = (classification or {}).get(v["view"])
        if old_f and (not isinstance(cls, list) or len(cls) != len(old_f)):
            problems.append("view %s: %d findings but %s classifications" % (v["view"], len(old_f), None if cls is None else len(cls)))
            continue
        fnds = []
        for f, c in zip(old_f, cls or []):
            if c.get("category") not in CATEGORIES:
                problems.append("view %s: unknown category %r" % (v["view"], c.get("category")))
                continue
            fnds.append({**{k: f[k] for k in ("symptom", "region") if k in f}, "category": c["category"], "region_id": c.get("region_id"), "issue_class": c.get("issue_class") or "other"})
        cats = {f["category"] for f in fnds}
        verdict = "DEFECT" if "CONFIRMED_DEFECT" in cats else ("INCONCLUSIVE" if cats & {"HYPOTHESIS", "CAPTURE_FAILURE"} else "CLEAN")
        views.append({"view": v["view"], "image": {"path": str(p), "sha256": img["sha256"]}, "verdict": verdict, "notes": v.get("notes", ""), "findings": fnds})
    if problems:
        return {"valid": False, "problems": problems}
    doc = {"schema": "af-inspection/1", "product": product, "lineage": lineage, "candidate_sha256": candidate_sha256, "obligation": old.get("obligation"), "run_id": uuid.uuid4().hex[:12],
           "worker": {"kind": "reuse of inspection %s (original worker: %s); findings classified by %s; captures re-validated through the chain" % (old.get("run_id"), (old.get("worker") or {}).get("kind"), classifier)},
           "reused_from": {"path": str(old_doc_path), "sha256": _sha(old_doc_path), "recorded_candidate_sha256": old.get("candidate_sha256")},
           "capture_run": {"path": str(capture_run_path), "sha256": _sha(capture_run_path)}, "views": views, "references": [], "references_applicable": False,
           "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    od = Path(out_dir or builds_root(repo) / "_missions" / product / "inspections")
    od.mkdir(parents=True, exist_ok=True)
    docp = od / ("inspection-%s.json" % doc["run_id"])
    docp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    rec = {"opened": [], "joined": [], "existing": []}
    if any(v["verdict"] == "DEFECT" for v in views):
        rec = CV.open_defects_from_inspection(repo, doc)
    covered = False
    ob = next((o for o in CV.obligations(repo, product)[0] if o["id"] == doc["obligation"]), None)
    required = set(((ob or {}).get("needs") or {}).get("views") or [])
    if views and all(v["verdict"] == "CLEAN" for v in views) and required <= {v["view"] for v in views}:
        CV.record(repo, {"product": product, "candidate_sha256": candidate_sha256, "obligation": doc["obligation"], "evidence": {"path": str(docp), "sha256": _sha(docp)}, "tool": "tools/af/inspection_reuse.py"})
        covered = True
    return {"valid": True, "document_path": str(docp), "covered": covered, "opened": rec["opened"], "joined": rec["joined"], "existing": rec["existing"],
            "inconclusive": [v["view"] for v in views if v["verdict"] == "INCONCLUSIVE"], "problems": []}
