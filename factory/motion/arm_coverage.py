"""Whole-arm review coverage: which required arm / shoulder / hand motions a vr-motion review actually covered, per side, against contracts/motion/arm-review-contract.json (whole-arm plan 2026-11-08).

The required list comes from the CONTRACT, not from the rows a report contains: a review with one passing elbow row and no shoulder rows is UNVERIFIED for the arms, never PASS.
  FAIL        some required (motion, side) has a FAIL row
  UNVERIFIED  nothing failed, and some required (motion, side) has no counting row, only UNVERIFIED rows, or a PASS in a pose that was not shown valid
  PASS        every required (motion, side) has a counting PASS and none fails
A row counts only with a contract `motion_id` and a `side` of Left / Right / both.  Where the contract sets pose_check, a PASS also needs `pose_check: VALID`.

`verify_review` is the coverage-obligation reader (validator `arm_review/1`): the review must be bound to the candidate's blend hash, every evidence file it read must still hash the same, and its arm coverage must be PASS.
Nothing here is a VRChat result."""
import json
from pathlib import Path

SCHEMA = "af-arm-review-contract/1"
CONTRACT = "contracts/motion/arm-review-contract.json"


def load(repo, ref=None):
    p = Path(repo) / (ref or CONTRACT)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if doc.get("schema") == SCHEMA else None


def assess(rows, contract):
    if not contract:
        return {"state": "UNVERIFIED", "why": "no arm review contract", "required": 0, "missing": [], "failed": [], "not_valid_pose": [], "passed": []}
    sides = contract.get("sides") or ["Left", "Right"]
    req = {r["id"]: r for r in contract["required"]}
    got = {}
    for r in rows or []:
        mid, side = r.get("motion_id"), r.get("side")
        if mid not in req:
            continue
        for s in (sides if side == "both" else [side] if side in sides else []):
            got.setdefault((mid, s), []).append(r)
    missing, failed, invalid, passed = [], [], [], []
    for mid, spec in req.items():
        for s in sides:
            rs = got.get((mid, s), [])
            key = {"motion_id": mid, "side": s, "region": spec.get("region")}
            if any(r.get("verdict") == "FAIL" for r in rs):
                failed.append({**key, "rows": [r.get("id") for r in rs if r.get("verdict") == "FAIL"]})
                continue
            ok = [r for r in rs if r.get("verdict") == "PASS" and (not spec.get("pose_check") or r.get("pose_check") == "VALID")]
            if ok:
                passed.append(key)
            elif any(r.get("verdict") == "PASS" for r in rs):
                invalid.append({**key, "why": "PASS recorded without pose_check VALID: NOT_THE_REQUESTED_POSE"})
            else:
                missing.append(key)
    state = "FAIL" if failed else ("UNVERIFIED" if (missing or invalid) else "PASS")
    return {"state": state, "required": len(req) * len(sides), "missing": missing, "failed": failed, "not_valid_pose": invalid, "passed": passed,
            "regions_missing": sorted({m["region"] for m in missing + invalid}), "contract": contract.get("schema")}


def verify_review(repo, builds, ref, candidate_sha256, contract_ref=None):
    """[] when the review at ref ({path, sha256} of its motions.json) is a current, candidate-bound review whose whole-arm coverage is PASS; otherwise the problems."""
    from factory.motion import review_status as RS
    p = RS._resolve(ref.get("path"), repo, builds) if isinstance(ref, dict) else None
    if not p or not p.is_file():
        return ["the review file is missing"]
    if RS._sha(p) != ref.get("sha256"):
        return ["the review file changed after it was recorded"]
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != RS.SCHEMA:
        return ["not an %s review" % RS.SCHEMA]
    ident = doc.get("identity") or {}
    one = RS._read_one(p.parent, repo, builds, ident.get("candidate"), candidate_sha256, None)
    probs = []
    if not one or not one.get("applies"):
        probs.append("the review is not bound to this candidate's blend hash")
    elif not one.get("currently_applicable"):
        probs.append(one.get("why_not_current") or "the review's evidence no longer holds")
    cov = assess(doc.get("rows") or [], load(repo, contract_ref))
    if cov["state"] != "PASS":
        probs.append("whole-arm coverage %s: %d failed, %d missing, %d not shown in a valid pose (regions %s)" % (cov["state"], len(cov["failed"]), len(cov["missing"]), len(cov["not_valid_pose"]),
                                                                                                                 ", ".join(cov.get("regions_missing") or []) or "-"))
    return probs
