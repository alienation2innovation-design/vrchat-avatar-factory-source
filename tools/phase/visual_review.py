"""Visual failure control as a production gate (order 2026-10-24: "a known serious defect must block advancement even when numerical checks pass").

Candidate-bound observations are made by the Lead or a scoped reviewer on the ACTUAL rendered images against the matched approved references and recorded append-only in `contracts/pipeline/visual-observations.jsonl`
(schema af-visual-observation/1).  Two record kinds:

  view_review   one per (candidate, view): who looked, at which image (path + sha256, the file must exist and match), the matched reference image, and the verdict CLEAN or DEFECTS.
  observation   one visible defect: candidate, view, region, kind, cause class (GEOMETRY / SHADING / TEXTURE are diagnosed separately), severity (SERIOUS / MINOR), the stage responsible, the next correction, the
                measurement that backs it when there is one (gate key + values).  Status is derived, never typed: an observation blocks its candidate for as long as those bytes exist (a successor candidate carries
                none of it and must pass its own views); only an explicit `retraction` record (a reviewer saying the observation was wrong, with the reason) removes it.

New records also require render_evidence {path, sha256}: an af-render-identity/2
with render_view, or a contact sheet's af-review-sheet/1 sidecar. Consumption
rechecks candidate, image, renderer and approved reference bytes. Diagnostic clay
can establish shape review only; status(..., purpose="appearance") requires full
material renders. Historical serious observations remain blocking even when their
old provenance cannot establish a new acceptance.

`status(candidate_sha256)` is REVIEWED only when every required view has a view_review for exactly these bytes and no SERIOUS observation is open; BLOCKED when a serious one is open; UNVERIFIED when a required view has
no review.  Measurements, test counts and another agent's summary never produce a REVIEWED: only a view_review with an image does.  `stalled(lineage)` is True when the latest reviewed attempt repeats a serious defect (same cause class, same `region_class`) of the attempt before it: the loop is not working and finishing work (bake, texture, trim) must not continue; the method is escalated with evidence (R6).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STORE = "contracts/pipeline/visual-observations.jsonl"
SCHEMA = "af-visual-observation/1"
REQUIRED_VIEWS = ("front", "side", "back", "threeq")
KINDS = ("SHELF", "PINCH", "BULGE", "CRUMPLE", "TRIM_DISTORTION", "VOLUME", "PLACEMENT", "OPENING", "PROTRUSION", "FEATURE_LOSS", "SHADING", "TEXTURE", "OTHER")
CAUSE = ("GEOMETRY", "SHADING", "TEXTURE")
SEVERITY = ("SERIOUS", "MINOR")
REVIEWERS = ("lead", "scoped-reviewer", "gary", "sculpt-master")
_HEX = set("0123456789abcdef")


class VisualReviewError(ValueError):
    pass


def _sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _is_sha(s):
    return isinstance(s, str) and len(s) == 64 and set(s) <= _HEX


def _image(ref, repo, what):
    if not isinstance(ref, dict) or not ref.get("path") or not _is_sha(ref.get("sha256")):
        raise VisualReviewError("%s: needs {path, sha256}" % what)
    p = Path(ref["path"])
    p = p if p.is_absolute() else Path(repo or REPO) / p
    if not p.is_file():
        raise VisualReviewError("%s: image %s does not exist" % (what, ref["path"]))
    if _sha256_file(p) != ref["sha256"]:
        raise VisualReviewError("%s: image %s does not match its sha256" % (what, ref["path"]))
    return ref


def store_path(repo=None):
    return Path(repo or REPO) / STORE


def read(repo=None) -> list:
    p = store_path(repo)
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _append(row, repo=None):
    p = store_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def _common(rec, repo):
    if rec.get("product") != "lord-z" or not rec.get("component"):
        raise VisualReviewError("product lord-z and a component are required")
    if not _is_sha(rec.get("candidate_sha256")):
        raise VisualReviewError("candidate_sha256 (64 hex) is required: an observation is bound to exact bytes")
    if rec.get("reviewer") not in REVIEWERS:
        raise VisualReviewError("reviewer must be one of %s" % (REVIEWERS,))
    if rec.get("view") not in REQUIRED_VIEWS + ("waist", "tail", "cuff", "detail"):
        raise VisualReviewError("unknown view %r" % rec.get("view"))
    _image(rec.get("evidence_image"), repo, "evidence_image")
    _image(rec.get("reference_image"), repo, "reference_image")
    if not isinstance(rec.get("attempt"), int) or not rec.get("lineage"):
        raise VisualReviewError("lineage and an integer attempt number are required (the loop guard compares successive attempts)")
    from tools.phase import review_binding
    try:
        return review_binding.validate(rec, Path(repo or REPO))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise VisualReviewError("invalid visual evidence binding: %s" % exc) from exc


def _view_review(rec, repo):
    mode = _common(rec, repo)
    if rec.get("verdict") not in ("CLEAN", "DEFECTS"):
        raise VisualReviewError("verdict must be CLEAN or DEFECTS")
    if rec["verdict"] == "CLEAN" and not str(rec.get("notes", "")).strip():
        raise VisualReviewError("a CLEAN verdict says what was compared: notes are required")
    return mode


def record_view_review(rec, repo=None):
    """A view looked at and judged on the image: verdict CLEAN or DEFECTS (DEFECTS needs at least one observation recorded for the view)."""
    _view_review(rec, repo)
    n = len([r for r in read(repo)])
    row = {**rec, "schema": SCHEMA, "kind": "view_review", "id": "vr-%04d" % (n + 1)}
    return _append(row, repo)


def record_observation(rec, repo=None):
    _common(rec, repo)
    for k in ("region", "region_class", "defect", "responsible_stage", "next_correction"):
        if not str(rec.get(k, "")).strip():
            raise VisualReviewError("%s is required: a defect names its region, what is wrong, the stage that made it and the next correction" % k)
    if rec.get("kind_of_defect") not in KINDS or rec.get("cause") not in CAUSE or rec.get("severity") not in SEVERITY:
        raise VisualReviewError("kind_of_defect %s, cause %s, severity %s" % (KINDS, CAUSE, SEVERITY))
    n = len(read(repo))
    row = {**rec, "schema": SCHEMA, "kind": "observation", "id": "vo-%04d" % (n + 1)}
    return _append(row, repo)


def retract(observation_id, reviewer, reason, repo=None):
    """A reviewer withdraws an observation that was wrong.  The record stays; it is not a way to clear a real defect (the reason is kept and the Lead audits retractions)."""
    if reviewer not in REVIEWERS or not str(reason).strip():
        raise VisualReviewError("a retraction names its reviewer and gives the reason")
    if observation_id not in {r.get("id") for r in read(repo) if r["kind"] == "observation"}:
        raise VisualReviewError("no observation %s" % observation_id)
    return _append({"schema": SCHEMA, "kind": "retraction", "id": "rt-%04d" % (len(read(repo)) + 1), "retracts": observation_id, "reviewer": reviewer, "reason": reason}, repo)


def _region_key(r):
    return str(r).strip().lower()


def status(candidate_sha256, repo=None, required_views=REQUIRED_VIEWS, purpose="shape", lineage=None, component="trousers") -> dict:
    """REVIEWED / BLOCKED / UNVERIFIED for exact candidate bytes, with the reasons.  Derived from the records only."""
    if purpose not in ("shape", "appearance"):
        raise ValueError("review purpose must be shape or appearance")
    rows = read(repo)
    mine = [r for r in rows if r.get("candidate_sha256") == candidate_sha256]
    reviews = []
    invalid = []
    latest = {r.get("view"): r for r in mine if r["kind"] == "view_review" and r.get("component") == component and (lineage is None or r.get("lineage") == lineage)}
    for r in latest.values():
        if r["kind"] == "view_review":
            try:
                mode = _view_review(r, repo)
                if purpose == "appearance" and mode != "PRODUCTION_FULL_MATERIAL":
                    raise VisualReviewError("diagnostic shape evidence cannot certify final appearance")
            except VisualReviewError as exc:
                invalid.append("%s: %s" % (r.get("id"), exc))
            else:
                reviews.append(r)
    obs = [r for r in mine if r["kind"] == "observation"]
    retracted = {r.get("retracts") for r in rows if r["kind"] == "retraction"}
    open_serious = [o for o in obs if o["severity"] == "SERIOUS" and o["id"] not in retracted]
    got = {r["view"]: r["verdict"] for r in reviews}
    missing = [v for v in required_views if v not in got]
    problems = list(invalid)
    if open_serious:
        problems.append("%d SERIOUS defect(s) open on this candidate: %s" % (len(open_serious), "; ".join("%s %s %s (%s)" % (o["id"], o["view"], o["region"], o["kind_of_defect"]) for o in open_serious)))
    if missing:
        problems.append("no view_review for %s: UNVERIFIED, never a pass" % ", ".join(missing))
    defects_without_obs = [v for v, x in got.items() if x == "DEFECTS" and not any(o["view"] == v for o in obs)]
    if defects_without_obs:
        problems.append("view_review says DEFECTS for %s but no observation names them" % ", ".join(defects_without_obs))
    state = "BLOCKED" if open_serious else ("UNVERIFIED" if missing or defects_without_obs or invalid else "REVIEWED")
    return {"status": state, "candidate_sha256": candidate_sha256, "views_reviewed": got, "open_serious": [o["id"] for o in open_serious], "missing_views": missing, "problems": problems,
            "observations": len(obs)}


def stalled(lineage, repo=None, component="trousers") -> dict:
    """The loop guard.  Take the LATEST reviewed attempt of the lineage; it is stalled when a SERIOUS defect of the same cause class in the same region was also observed on the attempt before it: the loop did not
    resolve that region.  A latest attempt whose reviewed views carry no such repeat is not stalled (history stays in the records)."""
    rows = [r for r in read(repo) if r.get("lineage") == lineage and r.get("component") == component]
    valid_reviews = []
    for r in rows:
        if r["kind"] == "view_review":
            try:
                _view_review(r, repo)
            except VisualReviewError:
                continue
            valid_reviews.append(r)
    reviewed = sorted({r["attempt"] for r in valid_reviews} | {r["attempt"] for r in rows if r["kind"] == "observation"})
    retracted = {r.get("retracts") for r in read(repo) if r["kind"] == "retraction"}
    serious = {}
    for o in rows:
        if o["kind"] == "observation" and o["severity"] == "SERIOUS" and o["id"] not in retracted:
            serious.setdefault(o["attempt"], set()).add((o["cause"], _region_key(o["region_class"])))
    if len(reviewed) < 2:
        return {"stalled": False, "repeats": [], "attempts_observed": reviewed, "action": None}
    last, prev = reviewed[-1], reviewed[-2]
    both = sorted(serious.get(last, set()) & serious.get(prev, set()))
    repeats = [{"attempts": [prev, last], "cause": c, "region": r} for c, r in both]
    return {"stalled": bool(repeats), "repeats": repeats, "attempts_observed": reviewed,
            "action": "STOP finishing work (bake, texture, trim); escalate the method with the stage evidence and a bounded proposal (R6)" if repeats else None}


def advancement_problems(candidate_sha256, lineage, repo=None, component="trousers", purpose="shape") -> list:
    """Reasons a candidate may NOT advance to finishing work, empty when REVIEWED and the lineage is not stalled."""
    s = status(candidate_sha256, repo, purpose=purpose, lineage=lineage, component=component)
    out = list(s["problems"])
    st = stalled(lineage, repo, component)
    if st["stalled"]:
        out.append("the lineage repeats a serious defect on successive attempts (%s): %s" % ("; ".join("%s defect in %s" % (r["cause"], r["region"]) for r in st["repeats"]), st["action"]))
    return out
