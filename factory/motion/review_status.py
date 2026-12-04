"""What the independent motion reviews say about one exact candidate, derived from their own records each time it is asked.

Finishing a review is work; its verdict is a finding.  They are reported apart, because "review complete" is not "motion good", and a FAIL is not a review that still has to be done.  Nothing is stored here.
A review binds to a candidate through its blend hash: a review of other bytes under the same tag is listed as not applying, and its findings are not carried onto this candidate.
Every file the review read (its rows' evidence and its identity's files) is re-hashed on each read.  A review whose evidence is missing, changed or unhashed is NOT currently applicable: `latest` and `current`
are None, and `latest_historical` keeps its completed work and recorded verdict as history.
Nothing here is a VRChat result: reviewers read Editor evidence, and a row names its own environment.
`arm_coverage` is the review's whole-arm coverage against contracts/motion/arm-review-contract.json (factory.motion.arm_coverage); the review's own verdict says nothing about motions it did not cover.

    python -m factory.motion.review_status --product lord-z --tag z4m --sha256 <blend sha256> [--builds <root>] [--repo <checkout>]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = "af-vr-motion-review/1"
VERDICTS = ("PASS", "FAIL", "UNVERIFIED")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _declared_profile(repo, product):
    try:
        cov = json.loads((Path(repo) / "avatar-projects" / product / "coverage.json").read_text(encoding="utf-8"))
        for part in (cov.get("components") or {}).get("parts") or []:
            prof = (part.get("leg_motion") or {}).get("profile")
            if prof:
                return prof.get("sha256")
    except (OSError, ValueError):
        pass
    return None


def _resolve(ref, repo, builds):
    p = str(ref or "")
    if not p:
        return None
    if p.startswith("builds/"):
        return Path(builds) / p[len("builds/"):]
    q = Path(p)
    return q if q.is_absolute() else Path(repo) / q


def _arm_coverage(repo, rows):
    from factory.motion import arm_coverage as AC
    cov = AC.assess(rows, AC.load(repo))
    return {k: cov.get(k) for k in ("state", "required", "regions_missing")} | {"missing": len(cov["missing"]), "failed": cov["failed"], "not_valid_pose": len(cov["not_valid_pose"]), "passed": len(cov["passed"])}


def _read_one(folder, repo, builds, tag, sha256, declared):
    src = folder / "motions.json"
    try:
        doc = json.loads(src.read_text(encoding="utf-8"))
    except ValueError as exc:
        return {"task_id": folder.name, "work_state": "UNREADABLE", "verdict": None, "applies": False, "problems": ["motions.json is unreadable: %s" % str(exc)[:160]]}
    if doc.get("schema") != SCHEMA:
        return None
    ident = doc.get("identity") or {}
    rows = doc.get("rows") or []
    counts = {v: sum(1 for r in rows if r.get("verdict") == v) for v in VERDICTS}
    problems = []
    if sum(counts.values()) != len(rows):
        problems.append("a row has a verdict other than %s" % "/".join(VERDICTS))
    if doc.get("counts") and {k: doc["counts"].get(k, 0) for k in VERDICTS} != counts:
        problems.append("the stated counts %s differ from the rows %s" % (doc["counts"], counts))
    # the verdict is derived from the rows; a stated aggregate that disagrees is reported, and is never what is shown
    verdict = "FAIL" if counts["FAIL"] else ("UNVERIFIED" if counts["UNVERIFIED"] or not rows else "PASS")
    if doc.get("aggregate") and doc["aggregate"] != verdict:
        problems.append("the stated aggregate %s differs from the rows' %s" % (doc["aggregate"], verdict))
    # every file the review rests on, in its rows and in its identity, must still be the bytes it read; otherwise the review is history, not a current reading of this candidate
    refs = [e for r in rows for e in (r.get("evidence") or [])]
    for k, v in ident.items():
        if k == "blend":
            continue                                   # the blend binds the review to the candidate (`applies`); the candidate's own file is not the review's evidence
        for e in (v if isinstance(v, list) else [v]):
            if isinstance(e, dict) and e.get("path"):
                refs.append(e)
    missing, stale, unbound = set(), set(), set()
    for e in refs:
        name = str(e.get("path"))
        p = _resolve(e.get("path"), repo, builds)
        if not p or not p.is_file():
            missing.add(name)
        elif not e.get("sha256"):
            unbound.add(name)
        elif _sha(p) != e["sha256"]:
            stale.add(name)
    if missing:
        problems.append("%d evidence file(s) are missing: %s" % (len(missing), ", ".join(sorted(missing)[:4])))
    if stale:
        problems.append("%d evidence file(s) changed after the review read them: %s" % (len(stale), ", ".join(sorted(stale)[:4])))
    if unbound:
        problems.append("%d evidence file(s) carry no hash, so what the review read cannot be shown: %s" % (len(unbound), ", ".join(sorted(unbound)[:4])))
    report = folder / "report.md"
    blend = (ident.get("blend") or {}).get("sha256")
    applies = ident.get("candidate") == tag and blend == sha256 if sha256 else ident.get("candidate") == tag
    current = bool(applies) and not (missing or stale or unbound)
    profiles = [p.get("sha256") for p in ident.get("profile") or []]
    return {
        "task_id": ident.get("task_id") or folder.name,
        "candidate": ident.get("candidate"),
        "blend_sha256": blend,
        "applies": bool(applies),
        "why_not": None if applies else "reviewed %s (%s), not %s (%s)" % (ident.get("candidate"), str(blend)[:12], tag, str(sha256)[:12]),
        "currently_applicable": current,
        "why_not_current": None if current else ("it reviewed other bytes" if not applies else "its evidence no longer matches what it read (missing %d, changed %d, unhashed %d)" % (len(missing), len(stale), len(unbound))),
        "missing_evidence": sorted(missing),
        "stale_evidence": sorted(stale),
        "unbound_evidence": sorted(unbound),
        "work_state": "COMPLETED" if rows and report.is_file() else "INCOMPLETE",
        "verdict": verdict,
        "counts": counts,
        "profile_current": (declared in profiles) if declared and profiles else None,
        "operated": doc.get("operated"),
        "environment_note": "Editor evidence only; not a VRChat result",
        "failures": [{k: r.get(k) for k in ("region", "motion", "side", "direct_observation", "hypothesis")} for r in rows if r.get("verdict") == "FAIL"],
        # whole-arm coverage against the contract's required list (a leg review, or one passing elbow row, is UNVERIFIED for the arms, never PASS)
        "arm_coverage": _arm_coverage(repo, rows),
        "missing_coverage": [{k: r.get(k) for k in ("region", "motion", "side", "smallest_evidence_request")} for r in rows if r.get("verdict") == "UNVERIFIED"],
        "report": str(report) if report.is_file() else None,
        "motions_sha256": _sha(src),
        "written_at": src.stat().st_mtime,
        "problems": problems,
    }


def derive(repo, builds, product, tag, sha256=None):
    """Every recorded review of this product's candidate, newest first.  An unknown blend hash (sha256=None) matches by tag and says so."""
    root = Path(builds) / "_agents"
    declared = _declared_profile(repo, product)
    out = []
    for src in sorted(root.glob("*/motions.json")) if root.is_dir() else []:
        try:
            ident = (json.loads(src.read_text(encoding="utf-8")).get("identity") or {})
            if ident.get("product") not in (None, product):
                continue
        except ValueError:
            pass
        one = _read_one(src.parent, repo, builds, tag, sha256, declared)
        if one and (one.get("applies") or one.get("candidate") == tag):
            out.append(one)
    out.sort(key=lambda r: r.get("written_at") or 0, reverse=True)
    applying = [r for r in out if r["applies"]]
    current = [r for r in applying if r["currently_applicable"]]
    # `latest` / `current` is only ever a review whose evidence still holds.  A review of these bytes whose evidence changed is `latest_historical`: its verdict and completed work are kept and shown as history.
    return {"product": product, "tag": tag, "sha256": sha256, "bound_by": "blend sha256" if sha256 else "tag only: no blend hash was given", "reviews": out,
            "current": current[0] if current else None, "latest": current[0] if current else None, "latest_historical": applying[0] if applying else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sha256")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--builds", default="builds")
    a = ap.parse_args(argv)
    print(json.dumps(derive(a.repo, a.builds, a.product, a.tag, a.sha256)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
