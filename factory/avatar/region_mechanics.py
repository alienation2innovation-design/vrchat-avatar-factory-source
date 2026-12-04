"""Region mechanics: every avatar, every body region is qualified against ITS OWN anatomy (Gary, 2026-11-12).

A region's mechanical status is COMPUTED from a hash-bound record, never stored:

    avatar-projects/<product>/region-mechanics/<region>.json     schema af-region-mechanics/1
    contracts/workflow/region-mechanics.json                      the rules (statuses, motion sources, coverage measures, evidence classes)
    contracts/anatomy/<product>.json                              the avatar's declared anatomy: which regions it must record

THE EVIDENCE BOUNDARY (one rule, applied to every class of evidence):
    a record verifies exactly ONE candidate, `candidate.sha256`.  Other files it lists (an earlier build, another character, a source model, an export) are references or comparison assets:
    nothing measured on them, exported from them or moved on them is evidence for the candidate.  Every landmark, deformation result, export relationship and motion pose names the candidate
    it belongs to, and that is checked against the bytes and the contents of the files it cites, not against a label.

What the record must separate, and what this module enforces:

  1. anatomy      landmarks, joints / attachment points and axes, each with a location STATUS (MEASURED, INDEPENDENTLY_CHECKED, INFERRED, ASSUMED, UNRESOLVED), found on the candidate.
                  An existing bone, a correct bone name, a surface midpoint or a generic proportion is ASSUMED: it establishes nothing.
  2. motion       each test cites a motion-evidence file (af-region-motion-evidence/1) and a pose inside it.  The file must exist, match its hash, parse, name this candidate (or an export
                  of it proven by a document that carries both hashes), name the driver, and contain the pose with rest, requested and achieved values.  Coverage is computed from the achieved
                  movement in the file; a `covers` label is ignored.  An invalid test cannot establish a defect or justify a repair.
  3. preservation retained components are bound to the candidate and, where the product declares parts, to the rows of the existing preservation gate (tools/phase/preservation_gate).
                  A writer declares its region, scope and dependencies; its mutable_scope may not touch retained rows outside that scope; an unreadable or invalid record REFUSES the writer.
  4. completion   MECHANICALLY_VERIFIED needs anatomical, motion, deformation and export evidence for the candidate.  Missing evidence is a verification GAP (action VERIFY) that prevents
                  a completion claim; it never authorises rebuilding a part.  Visual approval and runtime verification are separate.  Diagnostic inspection is always available.

Nothing here recognises anatomy by itself: it checks that a region's record carries this avatar's own evidence and says honestly what that evidence supports.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

SCHEMA = "af-region-mechanics/1"
MOTION_SCHEMA = "af-region-motion-evidence/1"
CONTRACT = "contracts/workflow/region-mechanics.json"
VERIFIED, NOT_VERIFIED = "MECHANICALLY_VERIFIED", "NOT_VERIFIED"
OK, GAP, FAILED = "OK", "GAP", "FAILED"
CLASSES = ("anatomical", "motion", "deformation", "export")


class RegionMechanicsRefused(Exception):
    pass


def load_contract(repo_root) -> dict:
    return json.loads((Path(repo_root) / CONTRACT).read_text(encoding="utf-8"))


def record_path(repo_root, product_id, region) -> Path:
    return Path(repo_root) / "avatar-projects" / product_id / "region-mechanics" / (region + ".json")


def _sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _resolve(repo_root, path):
    """a bound file may be repository-relative, absolute, or relative to the canonical builds checkout; None when it cannot be found (an absent file is a gap, not a pass)"""
    if not path:
        return None
    p = Path(path)
    cands = [p] if p.is_absolute() else [Path(repo_root) / p, Path(os.environ.get("AF_CANONICAL_ROOT", "C:/Projects/vrchat-avatar-factory")) / p]
    for c in cands:
        if c.is_file():
            return c
    return None


def _is_hex64(s) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _dist(a, b) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def candidate_sha(rec) -> str | None:
    """the ONE candidate this record verifies"""
    s = (rec.get("candidate") or {}).get("sha256") if isinstance(rec.get("candidate"), dict) else None
    return s if _is_hex64(s) else None


def _bound_file(repo_root, path, sha) -> str | None:
    """why a cited file is not usable (None = it exists and its bytes match the recorded sha256)"""
    if not path:
        return "names no file"
    if not _is_hex64(sha):
        return "carries no sha256"
    p = _resolve(repo_root, str(path).split("#")[0])
    if p is None:
        return "%s does not exist" % path
    if _sha_file(p) != sha:
        return "%s no longer matches its sha256" % path
    return None


def joint_inside(joint) -> bool | None:
    """is the EXISTING joint inside the evidenced region?  None when either is absent.  Region = a point (centre_m, radius_mm) or a capsule (end_a_m, end_b_m, radius_mm)."""
    ex = (joint.get("existing") or {}).get("location_m")
    reg = joint.get("evidenced_region") or {}
    if not ex or "radius_mm" not in reg:
        return None
    r = float(reg["radius_mm"]) / 1000.0
    if reg.get("end_a_m") and reg.get("end_b_m"):
        a, b = [float(x) for x in reg["end_a_m"]], [float(x) for x in reg["end_b_m"]]
        ab = [y - x for x, y in zip(a, b)]
        L2 = sum(x * x for x in ab) or 1e-18
        t = max(0.0, min(1.0, sum((float(e) - x) * d for e, x, d in zip(ex, a, ab)) / L2))
        return _dist(ex, [x + t * d for x, d in zip(a, ab)]) <= r
    if reg.get("centre_m"):
        return _dist(ex, reg["centre_m"]) <= r
    return None


# ------------------------------------------------------------------------------------------------------------------------------------------------ export relationship
def export_relationships(repo_root, rec, require_pass=True) -> tuple[dict, list]:
    """{export sha256: entry} for exports PROVEN to be exports of the candidate, and the reasons others are not.
    Proven = result PASS, source is the candidate, the exported file exists and matches, and a relationship document (hash-bound, existing) carries BOTH hashes in its contents."""
    cand = candidate_sha(rec)
    good, why = {}, []
    for e in (rec.get("evidence") or {}).get("export") or []:
        eid = e.get("id")
        if e.get("source_sha256") != cand:
            why.append("export %r is an export of %s, not of the candidate" % (eid, str(e.get("source_sha256"))[:12]))
            continue
        if require_pass and e.get("result") != "PASS":
            why.append("export %r has no passing export check (result %s)" % (eid, e.get("result")))
            continue
        bad = _bound_file(repo_root, e.get("path"), e.get("export_sha256"))
        if bad:
            why.append("export %r: exported file %s" % (eid, bad))
            continue
        rel = e.get("relationship") or {}
        bad = _bound_file(repo_root, rel.get("path"), rel.get("sha256"))
        if bad:
            why.append("export %r: relationship document %s" % (eid, bad))
            continue
        text = _resolve(repo_root, rel["path"]).read_text(encoding="utf-8", errors="ignore")
        if cand not in text or e["export_sha256"] not in text:
            why.append("export %r: the relationship document does not carry both the candidate's and the export's sha256" % eid)
            continue
        good[e["export_sha256"]] = e
    return good, why


# ------------------------------------------------------------------------------------------------------------------------------------------------ motion
def _motion_pose(test, contract, repo_root, rec):
    """(pose dict, reasons).  The cited file is opened and its CONTENTS are checked: schema, candidate, driver, the named pose."""
    why = []
    src = test.get("source") or {}
    kind = src.get("kind", "unknown")
    spec = contract["motion_sources"].get(kind)
    if spec is None or not spec.get("qualifies"):
        why.append("motion source %r does not qualify (%s)" % (kind, (spec or {}).get("note", "not a declared source")))
    ref = str(src.get("ref") or "")
    bad = _bound_file(repo_root, ref, src.get("sha256"))
    if bad:
        why.append("motion source reference %s" % bad)
        return None, why
    if "#" not in ref or not ref.split("#", 1)[1]:
        why.append("motion source reference names no pose (path#pose_id)")
        return None, why
    path, pose_id = ref.split("#", 1)
    try:
        doc = json.loads(_resolve(repo_root, path).read_text(encoding="utf-8"))
    except (ValueError, OSError):
        why.append("motion source reference %s is not readable JSON" % path)
        return None, why
    if not isinstance(doc, dict) or doc.get("schema") != MOTION_SCHEMA:
        why.append("motion source reference is not %s: a file with a matching hash is not motion evidence until its contents say what moved" % MOTION_SCHEMA)
        return None, why
    cand = candidate_sha(rec)
    driven = doc.get("driven_asset_sha256") or doc.get("candidate_sha256")
    if doc.get("candidate_sha256") != cand:
        why.append("the motion evidence is of candidate %s, not of this record's candidate %s" % (str(doc.get("candidate_sha256"))[:12], str(cand)[:12]))
    elif driven != cand and driven not in export_relationships(repo_root, rec, require_pass=False)[0]:      # the identity of the export is what matters here, not whether its mechanics check passed
        why.append("the motion was driven on %s, which is not proven to be an export of the candidate" % str(driven)[:12])
    if doc.get("driver_kind") != kind:
        why.append("the motion evidence was produced by driver %r but the record presents it as %r" % (doc.get("driver_kind"), kind))
    for d in doc.get("derived_from") or []:
        bad = _bound_file(repo_root, d.get("path"), d.get("sha256"))
        if bad:
            why.append("the motion evidence's own source %s" % bad)
    pose = (doc.get("poses") or {}).get(pose_id)
    if not isinstance(pose, dict):
        why.append("pose %r does not exist in %s" % (pose_id, path))
        return None, why
    if pose.get("region") not in (None, rec.get("region")):
        why.append("pose %r is a movement of %s, not of %s" % (pose_id, pose.get("region"), rec.get("region")))
    req, ach, rest = pose.get("requested"), pose.get("achieved"), pose.get("rest")
    if not isinstance(req, dict) or not req:
        why.append("the pose records no requested movement")
    elif not isinstance(ach, dict):
        why.append("the pose records no achieved movement")
    else:
        tol = float(pose.get("tolerance", test.get("tolerance", 0.0)))
        for k, v in req.items():
            if k not in ach:
                why.append("achieved movement does not report %r" % k)
            elif isinstance(v, (int, float)) and abs(float(ach[k]) - float(v)) > tol:
                why.append("%s requested %s but achieved %s (tolerance %s)" % (k, v, ach[k], tol))
    if not isinstance(rest, dict):
        why.append("the pose records no rest values, so the movement actually made cannot be measured")
    co = pose.get("coordination") or {}
    if co.get("status") not in ("DOCUMENTED", "SINGLE_CONTROL", "RECORDED"):
        why.append("joint coordination is %s: an undocumented or guessed coordination is not a valid test" % (co.get("status") or "not recorded"))
    return pose, why


def motion_test_validity(test, contract, repo_root=None, rec=None) -> list:
    """reasons this motion test is INVALID as evidence (empty = valid)"""
    return _motion_pose(test, contract, repo_root if repo_root is not None else ".", rec or {})[1]


def motion_coverage_of(test, contract, repo_root, rec) -> list:
    """the movement families this test ACTUALLY covers, measured from the pose's achieved-minus-rest values by the contract's coverage_measures; a label is not coverage"""
    pose, why = _motion_pose(test, contract, repo_root, rec)
    if why or pose is None:
        return []
    out = []
    for family, m in (contract.get("coverage_measures") or {}).items():
        q = m.get("quantity")
        a, r = (pose.get("achieved") or {}).get(q), (pose.get("rest") or {}).get(q)
        if isinstance(a, (int, float)) and isinstance(r, (int, float)) and abs(float(a) - float(r)) >= float(m.get("min_delta", 0)):
            out.append(family)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------ record integrity
def problems(repo_root, rec: dict, contract=None) -> list:
    """integrity problems of a record: things that make it DISHONEST or unusable (not mere gaps).  Empty = the record says only what its evidence supports."""
    contract = contract or load_contract(repo_root)
    out = []
    if rec.get("schema") != SCHEMA:
        return ["record does not declare schema %s" % SCHEMA]
    for k in ("product_id", "region"):
        if not rec.get(k):
            out.append("record names no %s" % k)
    cand = candidate_sha(rec)
    if cand is None:
        out.append("record names no candidate {id, sha256}: it must say which exact bytes it verifies")
    st = rec.get("structure") or {}
    if st.get("kind") not in contract["structure_kinds"]:
        out.append("structure.kind %r is not declared in the contract; declare this avatar's own structure for the region" % st.get("kind"))
    if st.get("human_mechanics") not in (True, False):
        out.append("structure.human_mechanics must say whether human joint mechanics apply to this region of this avatar")
    assets = (rec.get("subject") or {}).get("assets") or []
    if not assets or not all(_is_hex64(a.get("sha256")) and a.get("path") and a.get("role") for a in assets):
        out.append("subject.assets must bind every asset by role, path and sha256")
    cand_assets = [a for a in assets if a.get("role") == "candidate"]
    if cand and (len(cand_assets) != 1 or cand_assets[0].get("sha256") != cand):
        out.append("exactly one subject asset must have role 'candidate' and carry the candidate's sha256; every other asset is a reference or comparison asset")
    statuses = set(contract["location_statuses"])
    evidenced = set(contract["evidenced_statuses"])
    weak = set(contract["insufficient_bases"])
    lms = {}
    for lm in rec.get("landmarks") or []:
        n = lm.get("name")
        lms[n] = lm
        if lm.get("status") not in statuses:
            out.append("landmark %r has no declared location status" % n)
        src = lm.get("source") or {}
        if src.get("product_id") != rec.get("product_id") or src.get("asset_sha256") != cand:
            out.append("landmark %r was not found on the candidate (source %s / %s): a landmark of another avatar, another build or a comparison asset is not evidence here"
                       % (n, src.get("product_id"), str(src.get("asset_sha256"))[:12]))
        if lm.get("status") in evidenced:
            if not lm.get("method") or lm.get("location_m") is None:
                out.append("landmark %r claims %s without a method and a location" % (n, lm.get("status")))
            if lm.get("uses_existing_rig"):
                out.append("landmark %r claims %s but was located from the existing rig: that is ASSUMED, not anatomical evidence" % (n, lm.get("status")))
    for j in rec.get("joints") or []:
        n = j.get("name")
        if j.get("status") not in statuses:
            out.append("joint %r has no declared location status" % n)
            continue
        basis = j.get("basis") or []
        good = [b for b in basis if b in lms and lms[b].get("status") in evidenced and not lms[b].get("uses_existing_rig") and (lms[b].get("source") or {}).get("asset_sha256") == cand]
        unknown = [b for b in basis if b not in lms and b not in weak]
        if unknown:
            out.append("joint %r cites a basis that is neither a landmark of this record nor a declared basis kind: %s" % (n, ", ".join(unknown)))
        if j.get("status") in evidenced:
            if len(good) < 2:
                out.append("joint %r claims %s but rests on %d evidenced landmark(s) of the candidate; existing bones, names, midpoints and proportions (%s) do not establish anatomy"
                           % (n, j.get("status"), len(good), ", ".join(b for b in basis if b in weak) or "none cited"))
            if j.get("status") == "INDEPENDENTLY_CHECKED" and len({lms[b].get("method") for b in good}) < 2:
                out.append("joint %r claims INDEPENDENTLY_CHECKED with a single method" % n)
            if not j.get("evidenced_region"):
                out.append("joint %r claims %s but states no evidenced region with its uncertainty" % (n, j.get("status")))
        ax = j.get("axes") or {}
        if ax and ax.get("status") not in statuses:
            out.append("joint %r axes have no declared status" % n)
    ids = set()
    for t in rec.get("motion_tests") or []:
        ids.add(t.get("id"))
        why = motion_test_validity(t, contract, repo_root, rec)
        used = [u for u in (t.get("used_for") or []) if str(u).split(":")[0] in ("defect", "repair", "anatomy")]
        if why and used:
            out.append("motion test %r is INVALID (%s) and cannot establish %s" % (t.get("id"), "; ".join(why), ", ".join(used)))
    for e in (rec.get("evidence") or {}).get("deformation") or []:
        if e.get("motion_test") not in ids:
            out.append("deformation evidence %r names no motion test of this record" % e.get("id"))
    for c in (rec.get("retained") or {}).get("components") or []:
        if c.get("asset_sha256") not in (None, cand):
            out.append("retained component %r is bound to %s, not to the candidate" % (c.get("name"), str(c.get("asset_sha256"))[:12]))
    claims = rec.get("claims") or {}
    for k in ("visual_approval", "runtime_verified"):
        if k in claims:
            out.append("claims.%s does not belong in a mechanics record: visual approval and runtime verification are separate gates" % k)
    if claims.get("mechanically_verified") and status(repo_root, rec, contract, _skip_problems=True)["overall"] != VERIFIED:
        out.append("the record claims mechanically_verified but its evidence does not support it")
    return out


def stale_assets(repo_root, rec: dict) -> list:
    """bound assets whose live bytes no longer match (evidence of the bytes it names, not of a later file)"""
    out = []
    for a in (rec.get("subject") or {}).get("assets") or []:
        p = _resolve(repo_root, a.get("path"))
        if p is not None and _sha_file(p) != a.get("sha256"):
            out.append("%s (%s): live bytes differ from the bound sha256" % (a.get("role"), a.get("path")))
    return out


DEFORMATION_SCHEMA = "af-region-deformation-evidence/1"


def _finite_vec3(v) -> bool:
    import math
    return (isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)
            and sum(float(x) * float(x) for x in v) > 1e-12)


def axis_problems(repo_root, axes: dict) -> list:
    """why axes that CLAIM an evidenced status carry no axis data: they need named finite non-zero direction vectors and a bound evidence file.  A status word measures nothing."""
    out, vec = [], axes.get("vectors")
    if not isinstance(vec, dict) or not vec:
        out.append("no axes.vectors {name: [x, y, z]}")
    else:
        out += ["axis %r is not a finite non-zero direction" % k for k, v in vec.items() if not _finite_vec3(v)]
    ev = axes.get("evidence") if isinstance(axes.get("evidence"), dict) else {}
    bad = _bound_file(repo_root, ev.get("path"), ev.get("sha256")) if ev.get("path") else "no axes.evidence {path, sha256}"
    if bad:
        out.append(bad)
    return out


def deformation_evidence_problems(repo_root, rec: dict, row: dict) -> list:
    """why a deformation row is not evidence: it must bind an existing file (schema af-region-deformation-evidence/1) whose contents name this candidate, this motion test and the
    row's result, and carry at least one finite measurement or one hash-bound capture.  The row's own PASS is a label."""
    import math
    ev = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
    if not ev.get("path"):
        return ["no evidence {path, sha256}"]
    bad = _bound_file(repo_root, ev.get("path"), ev.get("sha256"))
    if bad:
        return [bad]
    try:
        doc = json.loads(_resolve(repo_root, str(ev["path"]).split("#")[0]).read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        return ["evidence %s is not readable JSON" % ev.get("path")]
    if not isinstance(doc, dict) or doc.get("schema") != DEFORMATION_SCHEMA:
        return ["evidence %s does not declare schema %s" % (ev.get("path"), DEFORMATION_SCHEMA)]
    out = []
    if doc.get("candidate_sha256") != candidate_sha(rec):
        out.append("evidence was measured on %s, not on the candidate" % str(doc.get("candidate_sha256"))[:12])
    if doc.get("motion_test") != row.get("motion_test"):
        out.append("evidence is of motion test %r, not %r" % (doc.get("motion_test"), row.get("motion_test")))
    if doc.get("result") not in ("PASS", "FAIL") or doc.get("result") != row.get("result"):
        out.append("evidence records result %r, the row claims %r" % (doc.get("result"), row.get("result")))
    meas = doc.get("measurements") if isinstance(doc.get("measurements"), dict) else {}
    nums = [v for v in meas.values() if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    caps = [c for c in doc.get("captures") or [] if isinstance(c, dict) and c.get("path") and not _bound_file(repo_root, c.get("path"), c.get("sha256"))] if isinstance(doc.get("captures"), list) else []
    if not nums and not caps:
        out.append("evidence carries no finite measurement and no existing hash-bound capture")
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------ computed status
def status(repo_root, rec: dict, contract=None, _skip_problems=False, candidate_sha256=None) -> dict:
    """the COMPUTED mechanical status of one region record for ITS candidate.  With candidate_sha256, the record's candidate must be those exact bytes."""
    contract = contract or load_contract(repo_root)
    evidenced = set(contract["evidenced_statuses"])
    cand = candidate_sha(rec)
    out = {"product_id": rec.get("product_id"), "region": rec.get("region"), "candidate_sha256": cand, "classes": {}, "gaps": [], "failed": [], "diagnostic_inspection": "AVAILABLE", "action": None,
           "visual_approval": "SEPARATE_GATE_NOT_COMPUTED", "runtime_verification": "SEPARATE_GATE_NOT_COMPUTED"}
    integrity = [] if _skip_problems else problems(repo_root, rec, contract)
    out["integrity_problems"] = integrity
    assets = (rec.get("subject") or {}).get("assets") or []
    stale = stale_assets(repo_root, rec)
    out["stale"] = stale
    unresolved_assets = [a.get("path") for a in assets if a.get("role") == "candidate" and _resolve(repo_root, a.get("path")) is None]
    out["assets_not_found"] = unresolved_assets
    # ---- anatomical
    an, joints = OK, rec.get("joints") or []
    if not joints:
        an = GAP
        out["gaps"].append("anatomical: no joint, attachment point or axis is recorded for this region")
    for j in joints:
        inside = joint_inside(j)
        if j.get("status") in evidenced:
            if inside is False:
                an = FAILED
                out["failed"].append("anatomical: existing %s lies OUTSIDE its evidenced region (%s); correct bone names do not place a joint" % (j.get("name"), j.get("status")))
            elif inside is None:
                an = GAP if an == OK else an
                out["gaps"].append("anatomical: %s has no comparable evidenced region" % j.get("name") if (j.get("existing") or {}).get("location_m") else
                                   "anatomical: no existing joint transform is recorded for %s (existing.location_m), so its placement cannot be compared with the evidenced region" % j.get("name"))
        else:
            an = GAP if an == OK else an
            extra = "; the existing joint lies outside the %s region, which that region's status cannot yet confirm or refute" % j.get("status") if inside is False else ""
            out["gaps"].append("anatomical: %s is %s (%s)%s" % (j.get("name"), j.get("status"), j.get("needs") or "evidence needed", extra))
        ax = j.get("axes") or {}
        if ax.get("status") not in evidenced:
            an = GAP if an == OK else an
            out["gaps"].append("anatomical: movement axes of %s are %s" % (j.get("name"), ax.get("status") or "not recorded"))
        else:
            why_ax = axis_problems(repo_root, ax)
            if why_ax:
                an = GAP if an == OK else an
                out["gaps"].append("anatomical: movement axes of %s claim %s without axis data (%s)" % (j.get("name"), ax.get("status"), "; ".join(why_ax)))
    out["classes"]["anatomical"] = an
    # ---- motion: validity and coverage come from the CONTENTS of the cited evidence
    tests = {t.get("id"): t for t in rec.get("motion_tests") or []}
    why_m = {k: motion_test_validity(t, contract, repo_root, rec) for k, t in tests.items()}
    valid = {k: not w for k, w in why_m.items()}
    out["motion_tests"] = {k: ("VALID" if v else "INVALID: " + "; ".join(why_m[k])) for k, v in valid.items()}
    need = list((contract.get("motion_coverage") or {}).get((rec.get("structure") or {}).get("kind"), []))
    covered = {c for k, t in tests.items() if valid[k] for c in motion_coverage_of(t, contract, repo_root, rec)}
    missing = [c for c in need if c not in covered]
    out["motion_coverage"] = {"required": need, "covered": sorted(covered & set(need)), "missing": missing, "measured_from": "achieved minus rest in the cited motion evidence"}
    mo = OK if any(valid.values()) and not missing else GAP
    if not any(valid.values()):
        out["gaps"].append("motion: no valid motion test (qualified driver; an existing, hash-bound evidence file whose contents name this candidate and the pose; requested = achieved; documented coordination) is recorded")
    elif missing:
        out["gaps"].append("motion: this structure (%s) needs valid tests that actually move %s; not covered: %s" % ((rec.get("structure") or {}).get("kind"), ", ".join(need), ", ".join(missing)))
    out["classes"]["motion"] = mo
    # ---- deformation: only on a valid motion test, only on the candidate's bytes, only from a bound evidence file whose CONTENTS say what was measured, and for EVERY required movement
    de, seen, de_cov, unsupported = GAP, False, set(), []
    for e in (rec.get("evidence") or {}).get("deformation") or []:
        if e.get("subject_sha256") != cand or not valid.get(e.get("motion_test")):
            continue
        why_d = deformation_evidence_problems(repo_root, rec, e)
        if why_d:
            unsupported.append("%s (%s)" % (e.get("id"), "; ".join(why_d)))
            continue
        seen = True
        if e.get("result") == "FAIL":
            de = FAILED
            out["failed"].append("deformation: %s FAILS on valid motion test %s" % (e.get("id"), e.get("motion_test")))
        elif e.get("result") == "PASS":
            de_cov |= set(motion_coverage_of(tests[e.get("motion_test")], contract, repo_root, rec))
    de_missing = [c for c in need if c not in de_cov]
    out["deformation_coverage"] = {"required": need, "covered": sorted(de_cov & set(need)), "missing": de_missing, "unsupported_rows": unsupported}
    if unsupported:
        out["gaps"].append("deformation: result(s) without usable deformation evidence are not counted: " + "; ".join(unsupported))
    if not seen:
        out["gaps"].append("deformation: no result on the candidate's bytes under a valid motion test with bound deformation evidence")
    elif de != FAILED and de_missing:
        out["gaps"].append("deformation: passing deformation evidence does not cover %s (one movement's result does not stand for another's)" % ", ".join(de_missing))
    elif de != FAILED:
        de = OK
    out["classes"]["deformation"] = de
    # ---- export: a proven export OF THE CANDIDATE
    good_exports, why_e = export_relationships(repo_root, rec)
    ex = OK if good_exports else GAP
    if ex == GAP:
        out["gaps"].append("export: no passing export proven to be an export of the candidate (exported file exists and matches; a relationship document carries both hashes)" + ("; " + "; ".join(why_e) if why_e else ""))
    out["classes"]["export"] = ex
    # ---- staleness, missing candidate, other candidate
    if stale:
        for c in out["classes"]:
            out["classes"][c] = GAP if out["classes"][c] == OK else out["classes"][c]
        out["gaps"].append("STALE: a bound asset changed after this evidence was recorded; the evidence does not describe the current bytes: " + "; ".join(stale))
    if unresolved_assets:
        out["gaps"].append("the candidate file is not found on this machine (cannot confirm it is current): " + ", ".join(str(x) for x in unresolved_assets))
    other_candidate = bool(candidate_sha256) and candidate_sha256 != cand
    if other_candidate:
        for c in out["classes"]:
            out["classes"][c] = GAP if out["classes"][c] == OK else out["classes"][c]
        out["gaps"].append("NOT THIS CANDIDATE: the record verifies %s; listing %s as a comparison asset does not make its evidence describe that build" % (str(cand)[:12], candidate_sha256[:12]))
    out["bound_to_candidate"] = (not other_candidate) if candidate_sha256 else None
    all_ok = all(v == OK for v in out["classes"].values()) and not integrity and not stale and not unresolved_assets and not other_candidate
    out["overall"] = VERIFIED if all_ok else NOT_VERIFIED
    if not all_ok:
        out["action"] = "VERIFY"                                       # a gap is closed by verification; nothing here authorises rebuilding a retained part
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------ preservation
def change_problems(rec: dict, change: dict) -> list:
    """a proposed or performed change against the record's retained components.  change = {region, scope:[component names], depends_on:[...], fingerprints_after:{component: fingerprint}}"""
    out = []
    if not change.get("region"):
        out.append("the change names no region")
    if not isinstance(change.get("scope"), list) or not change.get("scope"):
        out.append("the change declares no scope (the components it is allowed to alter)")
    if not isinstance(change.get("depends_on"), list):
        out.append("the change does not list its dependencies (an empty list must be explicit)")
    allowed = set(change.get("scope") or [])
    after = change.get("fingerprints_after") or {}
    for c in (rec.get("retained") or {}).get("components") or []:
        n = c.get("name")
        if n in allowed:
            continue
        if n not in after:
            out.append("retained %r was not re-fingerprinted after the change: preservation outside the scope is unverified" % n)
        elif after[n] != c.get("fingerprint"):
            out.append("OUT-OF-SCOPE alteration: retained %r changed (%s -> %s) but the change's scope is %s" % (n, str(c.get("fingerprint"))[:12], str(after[n])[:12], sorted(allowed)))
    return out


def retained_status(rec: dict, fingerprints_now: dict) -> dict:
    """per retained component: RETAINED when its fingerprint is unchanged, CHANGED when it differs, UNVERIFIED when it was not measured (never 'rebuild')"""
    out = {}
    for c in (rec.get("retained") or {}).get("components") or []:
        n = c.get("name")
        out[n] = "UNVERIFIED" if n not in fingerprints_now else ("RETAINED" if fingerprints_now[n] == c.get("fingerprint") else "CHANGED")
    return out


def records_for_writer(repo_root, product_id, candidate_sha256) -> tuple[list, list]:
    """(records protecting this exact candidate, problems).  A record that cannot be read or validated is a PROBLEM: unreadable is not absent, and a writer does not run past it."""
    base = Path(repo_root) / "avatar-projects" / str(product_id) / "region-mechanics"
    recs, probs = [], []
    for p in sorted(base.glob("*.json")) if base.is_dir() else []:
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            probs.append("region record %s cannot be read (%s): its retained parts cannot be protected, so no writer runs until it is repaired" % (p.name, type(exc).__name__))
            continue
        if not isinstance(rec, dict) or rec.get("schema") != SCHEMA or rec.get("product_id") != product_id or rec.get("region") != p.stem or candidate_sha(rec) is None:
            probs.append("region record %s cannot be validated (schema, product, region or candidate): no writer runs until it is repaired" % p.name)
            continue
        comps = (rec.get("retained") or {}).get("components")
        if comps is not None and not isinstance(comps, list):
            probs.append("region record %s has an unreadable retained section: no writer runs until it is repaired" % p.name)
            continue
        if candidate_sha(rec) == candidate_sha256 and comps:
            recs.append(rec)
    return recs, probs


def _rows(component) -> dict:
    r = component.get("rows")
    return {o: {int(x) for x in v} for o, v in r.items()} if isinstance(r, dict) else {}


def mutable_scope_problems(repo_root, product_id, candidate_sha256, mutable_scope, region_change) -> list:
    """BEFORE any writer starts on a candidate protected by region records (called by tools.phase.preservation_gate.preflight for every registered Blender writer, and by finish.run_repair):
    the job declares region_change {region, scope, depends_on}; its mutable_scope (the existing preservation gate's [{component, data_types, rows}]) may not reach a retained row of any
    region outside that declared scope.  The existing gate then proves, from snapshots, that nothing outside mutable_scope changed; together the two prove the region was preserved."""
    recs, probs = records_for_writer(repo_root, product_id, candidate_sha256)
    if probs:
        return probs
    if not recs:
        return []
    ch = region_change
    if not isinstance(ch, dict):
        return ["this candidate has %d region record(s) with retained components (%s): the job must declare region_change {region, scope, depends_on} before any writer runs"
                % (len(recs), ", ".join(r["region"] for r in recs))]
    out = list(change_problems({"retained": {"components": []}}, ch))
    if out:
        return out
    if not isinstance(mutable_scope, (list, tuple)):
        return ["the job declares region_change but no mutable_scope [{component, data_types, rows}]: without it the preservation gate cannot bound what the writer may alter"]
    for rec in recs:
        allowed = set(ch.get("scope") or []) if rec.get("region") == ch.get("region") else set()
        for c in (rec.get("retained") or {}).get("components") or []:
            if c.get("name") in allowed:
                continue
            if not c.get("component") or not c.get("data_type"):
                out.append("%s: retained %r is not bound to a preservation-gate part and data type, so it cannot be protected: bind it before a writer runs" % (rec["region"], c.get("name")))
                continue
            for e in mutable_scope:
                if not isinstance(e, dict) or c["component"] not in ("*", e.get("component")) or c["data_type"] not in (e.get("data_types") or []):
                    continue
                if e.get("rows") == "all":
                    out.append("%s: mutable_scope lets the writer alter ALL %s of part %s, which includes retained %r outside the declared scope" % (rec["region"], c["data_type"], c["component"], c.get("name")))
                    continue
                want = _rows(c)
                hit = {o: sorted(want.get(o, set()) & {int(x) for x in v}) for o, v in (e.get("rows") or {}).items()}
                n = sum(len(v) for v in hit.values())
                if n or not want:
                    out.append("%s: mutable_scope reaches %s retained row(s) of %r (%s of part %s) outside the declared scope" % (rec["region"], n if want else "unlisted", c.get("name"), c["data_type"], c["component"]))
    return out


def writer_gate_problems(repo_root, job: dict) -> list:
    """finish.run_repair's pre-launch check: the same rule, read from the repair job (its region_change and its spec's mutable_scope)"""
    spec = job.get("spec") if isinstance(job.get("spec"), dict) else {}
    return mutable_scope_problems(repo_root, job.get("product"), job.get("candidate_sha256"), spec.get("mutable_scope"), job.get("region_change"))


def preservation_record_problems(repo_root, job: dict, out_blend) -> list:
    """AFTER a writer ran on a protected candidate: the EXISTING preservation gate's own record (<out_blend>.preservation.json, written from snapshots, never from the writer's report)
    must exist, be about this candidate and this output, and say ok.  Anything else is preservation NOT PROVEN."""
    recs, probs = records_for_writer(repo_root, job.get("product"), job.get("candidate_sha256"))
    if probs:
        return probs
    if not recs:
        return []
    p = Path(str(out_blend) + ".preservation.json")
    if not p.is_file():
        return ["no preservation record %s: the part-by-part comparison did not run (the product declares no parts, or the writer bypassed the registered runner), so preservation of %s is not proven"
                % (p.name, ", ".join(r["region"] for r in recs))]
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return ["preservation record %s cannot be read: preservation is not proven" % p.name]
    out = []
    if d.get("schema") != "af-component-preservation/1":
        out.append("preservation record %s is not af-component-preservation/1" % p.name)
    if (d.get("input") or {}).get("sha256") != job.get("candidate_sha256"):
        out.append("preservation record %s compares another input (%s), not this candidate" % (p.name, str((d.get("input") or {}).get("sha256"))[:12]))
    ob = Path(str(out_blend))
    if ob.is_file() and (d.get("output") or {}).get("sha256") != _sha_file(ob):
        out.append("preservation record %s is not of this output" % p.name)
    if d.get("ok") is not True:
        out.append("preservation record %s reports problems: %s" % (p.name, "; ".join(d.get("problems") or ["not ok"])))
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------ coverage and completion
def load(repo_root, product_id, region) -> dict:
    p = record_path(repo_root, product_id, region)
    if not p.is_file():
        raise RegionMechanicsRefused("no region-mechanics record for %s / %s" % (product_id, region))
    return json.loads(p.read_text(encoding="utf-8"))


def anatomy_contract(repo_root, product_id):
    p = Path(repo_root) / "contracts" / "anatomy" / (product_id + ".json")
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except ValueError:
        return None


def required_regions(repo_root, product_id, contract=None):
    """the regions THIS avatar's declared anatomy requires a record for, derived from contracts/anatomy/<product>.json by the rules in the region-mechanics contract.
    Returns None when the avatar declares no anatomy (coverage UNDECLARED: nothing can be derived, and nothing is borrowed from another avatar)."""
    an = anatomy_contract(repo_root, product_id)
    if an is None:
        return None
    contract = contract or load_contract(repo_root)
    rules = contract.get("required_from_anatomy") or {}
    out = {}
    for chain in an.get("arm_chains") or []:
        side = str(chain.get("side", "")).lower()
        for name, kind in (rules.get("arm_chain") or {}).items():
            out["%s-%s" % (name, side)] = {"structure_kind": kind, "human_mechanics": True, "declared_by": "arm_chains[%s]" % chain.get("side")}
    for side in (an.get("hands") or {}).get("sides") or []:
        for name, kind in (rules.get("hand") or {}).items():
            out["%s-%s" % (name, side.lower())] = {"structure_kind": kind, "human_mechanics": True, "declared_by": "hands.sides"}
    if str(an.get("kind", "")).startswith("humanoid"):
        for name, kind in (rules.get("humanoid_body") or {}).items():
            out[name] = {"structure_kind": kind, "human_mechanics": True, "declared_by": "kind=%s" % an.get("kind")}
    for extra in an.get("additional_regions") or []:                                    # tails, ears, fins: the avatar's own contract declares them with their own structure
        if isinstance(extra, dict) and extra.get("region") and extra.get("structure_kind"):
            out[extra["region"]] = {"structure_kind": extra["structure_kind"], "human_mechanics": bool(extra.get("human_mechanics", False)), "declared_by": "additional_regions"}
    return out


def product_status(repo_root, product_id, candidate_sha256=None) -> dict:
    """every region this avatar's declared anatomy requires, plus every region it has recorded.  A required region with no record is listed as MISSING (action VERIFY); it never disappears."""
    base = Path(repo_root) / "avatar-projects" / product_id / "region-mechanics"
    out = {"product_id": product_id, "candidate_sha256": candidate_sha256, "regions": {}, "coverage": None}
    recs = sorted(base.glob("*.json")) if base.is_dir() else []
    has_project = (Path(repo_root) / "avatar-projects" / product_id / "PROJECT.json").is_file()
    need, contract = None, None
    if recs or has_project or anatomy_contract(repo_root, product_id) is not None:
        contract = load_contract(repo_root)
        need = required_regions(repo_root, product_id, contract)
        out["writer_entry_points"] = contract.get("writer_entry_points")
    out["coverage"] = "UNDECLARED" if need is None else "DERIVED_FROM_ANATOMY_CONTRACT"
    out["required_regions"] = sorted(need) if need is not None else None
    if need is None and (recs or has_project):
        out["coverage_gap"] = "this avatar declares no anatomy (contracts/anatomy/%s.json): its required regions cannot be derived, so its mechanical coverage is unknown" % product_id
    for p in recs:
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            out["regions"][p.stem] = {"overall": NOT_VERIFIED, "integrity_problems": ["record unreadable"], "gaps": [], "failed": [], "action": "VERIFY"}
            continue
        if not isinstance(rec, dict) or rec.get("product_id") != product_id or rec.get("region") != p.stem:
            out["regions"][p.stem] = {"overall": NOT_VERIFIED, "integrity_problems": ["record does not name this product and region (a record copied from elsewhere is not this avatar's evidence)"], "gaps": [], "failed": [], "action": "VERIFY"}
            continue
        st = status(repo_root, rec, contract, candidate_sha256=candidate_sha256)
        want = (need or {}).get(p.stem)
        if want and (rec.get("structure") or {}).get("kind") != want["structure_kind"]:
            st["gaps"].append("the record declares structure %s but this avatar's anatomy contract implies %s for %s" % ((rec.get("structure") or {}).get("kind"), want["structure_kind"], p.stem))
            st["overall"] = NOT_VERIFIED
            st["action"] = "VERIFY"
        out["regions"][p.stem] = st
    for region, want in sorted((need or {}).items()):
        if region not in out["regions"]:
            out["regions"][region] = {"overall": NOT_VERIFIED, "record": "MISSING", "classes": {c: GAP for c in CLASSES}, "integrity_problems": [], "failed": [], "action": "VERIFY",
                                      "gaps": ["no region-mechanics record: %s (%s, required by %s) has never been verified for this avatar; verify it, do not rebuild it" % (region, want["structure_kind"], want["declared_by"])]}
    return out


def completion_reasons(repo_root, product_id, candidate_sha256=None, *, snapshot=None) -> list:
    """every reason this avatar cannot claim mechanical completion: a dishonest record, a FAILED class, a verification GAP, a required region with no record, or undeclared anatomy.
    A gap's action is VERIFY; nothing here authorises rebuilding a part.  A caller
    deriving several views of one result may reuse its product_status snapshot."""
    st = snapshot if snapshot is not None else product_status(repo_root, product_id, candidate_sha256)
    out = []
    if st.get("coverage_gap"):
        out.append("REGION_MECHANICS_VERIFY:anatomy: %s" % st["coverage_gap"])
    for region, s in st["regions"].items():
        for p in s.get("integrity_problems") or []:
            out.append("REGION_MECHANICS:%s: %s" % (region, p))
        for f in s.get("failed") or []:
            out.append("REGION_MECHANICS:%s: %s" % (region, f))
        if s.get("overall") != VERIFIED and s.get("gaps"):
            out.append("REGION_MECHANICS_VERIFY:%s: not mechanically verified, %d gap(s); first: %s" % (region, len(s["gaps"]), s["gaps"][0]))
    return out


def _main(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m factory.avatar.region_mechanics", description="computed mechanical status of an avatar's required and recorded regions")
    ap.add_argument("command", choices=["status"])
    ap.add_argument("product")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--candidate", default=None, help="candidate sha256: the records must verify these exact bytes")
    a = ap.parse_args(argv)
    st = product_status(a.repo, a.product, a.candidate)
    print(json.dumps(st, indent=1))
    return 0 if st["regions"] and all(s.get("overall") == VERIFIED for s in st["regions"].values()) else 1


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv[1:]))
