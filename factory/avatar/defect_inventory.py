"""The defect inventory: a DERIVED, read-only view over the one append-only store (contracts/pipeline/defect-records.jsonl), never a second editable file.

    inventory(repo, product, lineage=None, candidate_sha256=None, mission_scope=None) -> {defects, history, ...}
    reconcile_release_prose(repo, product, prose_path, candidate_sha256=None)         -> problems ([] = every open defect id is named)
    carried_forward(repo, product, from_sha256, to_sha256)                            -> {defect_id: symptom} of the open technical defects a successor inherits

Records are evidence; live state is derived (CLAUDE.md, "Records are evidence").  An `af-defect-record/2` row says what an event OBSERVED; whether it COUNTS is decided here by joining it against the candidate being asked about:

    * a closure needs af-evidence/1 MEASUREMENT documents bound to product, lineage, component, defect, criterion, live candidate and reference bytes. Only their covered measurements count; numbers in the closure wrapper do not.
      Textual/appearance criteria also need actual technical view reviews with matched renderer provenance. This is not Gary's appearance approval. Unsupported receipt formats remain UNMEASURED.
    * a disposition counts only with an authority citation, and it never closes a technical defect (blocked / needs_gary / accepted-limitation stay unfinished);
    * an agent-written status alone changes nothing: there is no status field to write, only events;
    * rows are filtered by product (and lineage), so a closure written for another product is not even read;
    * a defect observed on an earlier candidate that the asked candidate's pointer chain supersedes is `superseded` (history) only when it was CLOSED on its own candidate; otherwise it stays unfinished and is flagged
      `carried_forward_required` (it must be re-measured or closed on this candidate, never silently dropped);
    * v1 rows (the trouser repair cycle's `af-defect-record/1`) appear under `history` in the same shape and never as open defects of a v2 lineage.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

from factory.avatar import requirements as RQ
from tools.phase import repair_cycle as RC
from tools.phase import evidence_binding as EB

REPO = Path(__file__).resolve().parents[2]
HISTORY = "contracts/pipeline/repair-history.jsonl"
OBSERVATIONS = "contracts/pipeline/visual-observations.jsonl"
OPEN_STATES = ("open", "unattempted", "attempted")


def _jsonl(path):
    p = Path(path)
    out = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def _is_sha(s):
    return RC._sha(s)


# ---- the candidate chain ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _pointers(repo, product):
    out = {}
    for f in sorted(glob.glob(str(Path(repo) / "avatar-projects" / product / "ship" / "SHIP-CANDIDATE-*.json"))):
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except ValueError:
            continue
        out[Path(f).stem[len("SHIP-CANDIDATE-"):]] = d
    return out


def predecessors(repo, product, candidate_sha256):
    """Every candidate hash that the pointer chain of `candidate_sha256` supersedes: the pointer's own `chain` entries, its `supersedes` / `succeeds` links (a sha or a tag), followed transitively.  The candidate itself is excluded."""
    ptrs = _pointers(repo, product)
    by_sha = {}
    for tag, d in ptrs.items():
        by_sha.setdefault(d.get("current_sha256"), []).append(tag)
    seen, todo = set(), [candidate_sha256]
    while todo:
        sha = todo.pop()
        for tag in by_sha.get(sha, []):
            d = ptrs[tag]
            links = [e.get("sha256") for e in d.get("chain") or [] if isinstance(e, dict)]
            for k in ("supersedes", "succeeds"):
                v = d.get(k)
                v = v.get("current_sha256") or v.get("tag") if isinstance(v, dict) else v
                if isinstance(v, str):
                    links.append(v if _is_sha(v) else (ptrs.get(v) or {}).get("current_sha256"))
            for l in links:
                if _is_sha(l) and l not in seen and l != candidate_sha256:
                    seen.add(l)
                    todo.append(l)
    seen.discard(candidate_sha256)
    return seen


# ---- fold ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _files_ok(refs, repo):
    if not isinstance(refs, list) or not refs:
        return False
    try:
        for r in refs:
            if not isinstance(r, dict) or not isinstance(r.get("path"), str) or not r["path"] or not _is_sha(r.get("sha256")):
                return False
            p = Path(r["path"])
            p = p if p.is_absolute() else Path(repo) / p
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
                return False
    except (OSError, ValueError, TypeError):
        return False
    return True


def _finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and (isinstance(value, int) or math.isfinite(value))


def _finite_measurements(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_measurements(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite_measurements(v) for v in value)
    return True


def criterion_sha256(criterion):
    """Stable identity of the entire criterion, including its appearance/view requirements."""
    return hashlib.sha256(json.dumps(criterion, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _criterion_state(crit, measured):
    """Numeric measurement only (every clause: the criterion's own and its `all_of`). Text is never automatically satisfied."""
    cl = RQ.clauses(crit)
    if not cl:
        return None, "UNMEASURED: textual appearance criterion requires a bound comparison"
    for metric, op, value in cl:
        if op not in RC.OPS or not _finite_number(value):
            return None, "UNMEASURED: closure criterion has an invalid operator or non-finite threshold"
        v = measured.get(metric) if isinstance(measured, dict) else None
        if not _finite_number(v):
            return None, "UNMEASURED: %s has no measured value" % metric
        if not RC.OPS[op](v, value):
            return False, "%s = %s does not satisfy %s %s" % (metric, v, op, value)
    return True, ""


def _read_bound_json(ref, repo):
    if not _files_ok([ref], repo):
        raise ValueError("evidence files are missing or do not match their sha256")
    p = Path(ref["path"])
    p = p if p.is_absolute() else Path(repo) / p
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("evidence must be a typed document")
    return doc


def _appearance_comparison(base, candidate, coverage, repo, criterion_hash):
    """Validate technical reviewer attestations against actual renderer receipts.

    Reference authority comes from the open defect, not a Lord-Z-only lookup.
    This establishes who compared which bytes; it does not perform image judgment
    or grant Gary's approval. Only existing af-render-identity/2 provenance is
    supported here; a Unity capture needs an adapter rather than a wrapper PASS.
    """
    from tools.phase import review_binding as RB

    views = base["closure_criterion"].get("views")
    refs = coverage.get("appearance_reviews")
    if not isinstance(views, list) or not views or not all(isinstance(v, str) and v.strip() for v in views) or len(set(views)) != len(views):
        raise ValueError("UNMEASURED: appearance criterion needs explicit required views")
    if not isinstance(refs, list) or not refs:
        raise ValueError("UNMEASURED: appearance comparison attestations are missing")
    allowed = {(str(RB.checked(r, repo, "approved reference")), r["sha256"]) for r in base["reference_views"]}
    seen, used = set(), set()
    for ref in refs:
        review = _read_bound_json(ref, repo)
        if review.get("schema") != "af-visual-observation/1" or review.get("kind") != "view_review":
            raise ValueError("appearance comparison requires a technical view_review")
        for key in ("product", "lineage", "component", "defect_id"):
            if review.get(key) != base.get(key):
                raise ValueError("appearance comparison %s does not match the defect" % key)
        if review.get("candidate_sha256") != candidate or review.get("criterion_sha256") != criterion_hash:
            raise ValueError("appearance comparison candidate or criterion is stale")
        if review.get("reviewer") not in ("lead", "scoped-reviewer", "sculpt-master") or not isinstance(review.get("notes"), str) or not review["notes"].strip():
            raise ValueError("appearance comparison must name its technical reviewer and actual observation")
        if review.get("verdict") != "CLEAN":
            raise ValueError("appearance comparison still reports a defect")
        view = review.get("view")
        if view not in views or view in seen:
            raise ValueError("appearance comparison has an unexpected or duplicate view")
        actual_ref = review.get("reference_image")
        key = (str(RB.checked(actual_ref, repo, "comparison reference")), actual_ref["sha256"])
        if key not in allowed:
            raise ValueError("appearance comparison does not use the defect's approved references")
        if actual_ref["sha256"] == (review.get("evidence_image") or {}).get("sha256"):
            raise ValueError("appearance evidence cannot be its own reference")
        image, mode = RB._render(review.get("render_evidence"), review.get("render_view"), review, repo)
        if mode != "PRODUCTION_FULL_MATERIAL":
            raise ValueError("diagnostic clay cannot close an appearance criterion")
        RB._same(image, review.get("evidence_image"), repo, "comparison image")
        seen.add(view)
        used.add(key)
    if seen != set(views) or used != allowed:
        raise ValueError("UNMEASURED: appearance comparison does not cover every required view and reference")


def closure_measurements(base, event, candidate, repo):
    """Return validated numbers or reasons; legacy/untyped closures remain open.

    Document: af-evidence/1 MEASUREMENT, subject identity plus candidate {path,
    sha256} and sources {reference path: sha256}; covers[defect_id] carries PASS,
    measured, criterion_sha256 and (for appearance) appearance_reviews file refs.
    Multiple documents must each establish this criterion and agree on metrics.
    """
    closure = event.get("closure")
    if not isinstance(closure, dict):
        return {}, ["closure evidence is malformed"]
    if event.get("candidate_sha256") != candidate:
        return {}, ["closure evidence is bound to a different candidate than the one being asked about"]
    if any(event.get(k) != base.get(k) for k in ("product", "lineage", "component", "defect_id")) or closure.get("product", base["product"]) != base["product"]:
        return {}, ["closure evidence belongs to another product, lineage, component or defect"]
    refs = closure.get("evidence")
    if not _files_ok(refs, repo):
        return {}, ["closure evidence files are missing or do not match their sha256"]
    references = base.get("reference_views")
    crit = base.get("closure_criterion")
    inspection_only = isinstance(crit, dict) and bool(crit.get("inspection")) and not crit.get("reference_match")
    if references or not inspection_only:
        # declared references must be present and unchanged; a reference MATCH always needs them.  An inspection-only technical criterion (judge visible artefacts on the candidate's own captures) may carry none:
        # its evidence is the hash-bound inspection documents, not a comparison image
        if not _files_ok(references, repo):
            return {}, ["UNMEASURED: defect references are absent, missing or changed"]
    sources = {r["path"]: r["sha256"] for r in (references or [])}
    try:
        crit_hash = criterion_sha256(crit)
        if not isinstance(crit, dict) or not isinstance(crit.get("text"), str) or not crit["text"].strip():
            raise ValueError("closure criterion is malformed")
        inspected = 0
        if crit.get("reference_match") and not any(_read_bound_json(r, repo).get("schema") == "af-fidelity/1" for r in refs):
            # a requirement that the part MATCHES an approved reference is a fidelity judgment: the technical-defect inspection (which is told not to judge design) cannot certify it
            raise ValueError("UNMEASURED: the requirement is a match to approved references; it needs an af-fidelity/1 comparison, not a technical-defect inspection")
        if crit.get("inspection"):
            # an INSPECTION requirement is met only by a later inspection of the exact candidate: the required views re-examined (hash-bound), CLEAN, by an identified worker, bound to a capture run of this candidate.
            # It is ADDITIVE: numeric clauses of the same criterion still need their own measurement document below.
            from factory.avatar import coverage as CV
            examined = set()
            for ref in refs:
                doc = _read_bound_json(ref, repo)
                if doc.get("schema") != "af-inspection/1":
                    continue
                own = [v.get("view") for v in doc.get("views") or []]
                ok, probs = CV.verify_inspection(repo, doc, candidate, own, defect_id=base["defect_id"], verdict_views=set(crit.get("views") or []))               # each document must itself be a valid, clean, chain-verified inspection of the views it examined
                if not ok:
                    raise ValueError("; ".join(probs))
                if doc.get("product") != base["product"]:
                    raise ValueError("inspection belongs to another product")
                examined |= set(own)
                inspected += 1
            if not inspected:
                raise ValueError("UNMEASURED: the inspection requirement has no inspection evidence on this candidate")
            lacking = sorted(set(crit.get("views") or []) - examined)                      # the documents together (one per capture run) must examine every required view
            if lacking:
                raise ValueError("UNMEASURED: required view(s) %s were not inspected clean" % ", ".join(lacking))
            if not RQ.clauses(crit):
                return {"inspection_clean": 1}, []
        appearance = RQ.is_visual(crit) and not crit.get("inspection")
        measurements = {"inspection_clean": 1} if inspected else {}
        for ref in refs:
            doc = _read_bound_json(ref, repo)
            if doc.get("schema") == "af-inspection/1":
                continue
            subject, covers = doc.get("subject"), doc.get("covers")
            if not isinstance(subject, dict) or not isinstance(covers, dict):
                raise ValueError("typed measurement subject/covers are malformed")
            problems = EB.bind(repo, ref["path"], ref["sha256"], base["defect_id"], candidate, sources=sources)
            if problems:
                raise ValueError("; ".join(problems))
            for key in ("product", "lineage", "component", "defect_id"):
                if subject.get(key) != base.get(key):
                    raise ValueError("measurement subject %s does not match the defect" % key)
            live = subject.get("candidate")
            if not _files_ok([live], repo) or live.get("sha256") != candidate:
                raise ValueError("measurement candidate file is missing, changed or foreign")
            if not isinstance(doc.get("tool"), str) or not doc["tool"].strip():
                raise ValueError("measurement tool provenance is missing")
            stamp = datetime.fromisoformat(doc.get("run_utc", "").replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                raise ValueError("measurement run_utc must carry a timezone")
            cov = covers[base["defect_id"]]
            if cov.get("criterion_sha256") != crit_hash:
                raise ValueError("measurement covers another closure criterion")
            measured = cov["measured"]
            if not _finite_measurements(measured):
                raise ValueError("UNMEASURED: measurement contains non-finite values")
            if RQ.clauses(crit):
                ok, why = _criterion_state(crit, measured)
                if ok is not True:
                    raise ValueError(why)
            if appearance:
                _appearance_comparison(base, candidate, cov, repo, crit_hash)
            for key, value in measured.items():
                if key in measurements and measurements[key] != value:
                    raise ValueError("conflicting measurements for %s" % key)
                measurements[key] = value
        if RQ.clauses(crit):
            ok, why = _criterion_state(crit, measurements)               # every numeric clause must have been MEASURED by a measurement document (an inspection document carries none)
            if ok is not True:
                raise ValueError(why)
        return measurements, []
    except (ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        return {}, [str(exc)]


def runtime_amendment_problems(prev, new):
    """Why a later open event LOOSENS a runtime defect ([] = same or tighter).  Like any other loosening it needs amendment authority (the caller's existing path).
      * the runtime evidence requirement dropped (review R4 at 1b9f0bc3: closures would take the ordinary measurement path);
      * the judging scope changed other than by narrowing (R4 at 882b5261: closing_features hands / motion / release replaced by floor let a floor PASS close a wrist
        defect): the new list must be a non-empty SUBSET of the previous one; omission, widening and replacement are loosening;
      * the observation it must be answered after moved EARLIER or was removed (an older PASS would then count)."""
    if not (prev.get("closure_criterion") or {}).get("requires_runtime_evidence"):
        return []
    out = []
    if not (new.get("closure_criterion") or {}).get("requires_runtime_evidence"):
        out.append("the runtime evidence requirement was dropped (a measurement or an Editor pose does not replace a worn result)")
    prt, nrt = prev.get("runtime") or {}, new.get("runtime") or {}
    had = [f for f in prt.get("closing_features") or [] if isinstance(f, str)]
    now = nrt.get("closing_features")
    if not isinstance(now, list) or not now or any(not isinstance(f, str) for f in now):
        out.append("the worn judgements that close this defect were removed")
    elif had and not set(now) <= set(had):
        out.append("the worn judgements that close this defect were widened or replaced (%s -> %s): only narrowing needs no authority" % (sorted(had), sorted(now)))
    was, isnow = str((prt.get("observed_on") or {}).get("observed_utc") or ""), str((nrt.get("observed_on") or {}).get("observed_utc") or "")
    if was and (not isnow or isnow < was):
        out.append("the observation a worn result must follow was removed or moved earlier (%s -> %s)" % (was, isnow or "none"))
    return out


def runtime_closure_problems(base, event, runtime_subject, repo, cand=None):
    """Why a closure of a RUNTIME defect does not count ([] = it counts).  A defect whose criterion says `requires_runtime_evidence` was seen by a person wearing the
    avatar in the client; no declaration, measurement or Editor pose can show it gone.  The closure only POINTS at a worn result (`closure.runtime_result
    {candidate_id}`); whether it counts is joined HERE against the live records, through their own readers (review R1 of the first draft: a hash-matching JSON with a
    PASS row was accepted, which admitted an older floor-only PASS, another bundle under the same tag, or a snapshot taken before a later FAIL):

      * the human-test ledger of the avatar being asked about (`runtime_subject`), read by factory.avatar.ledger.Ledger.load (the Chronicle when it is the source);
      * the gate receipt of that candidate id, read by factory.avatar.humantest.load_receipt: it must exist, belong to that avatar, carry a worn bundle, and be the
        receipt the result row names (receipt_sha256);
      * the result must be of a feature that JUDGES this defect (`runtime.closing_features` on the open row, e.g. hands / motion / release for wrists), not diagnostic,
        on the platform the failure was observed on, with the local bundle proven current for a local test, and built from the bytes being asked about (generation);
      * the receipt's bundle must be the bundle the avatar is BUILT as now (factory.avatar.humantest.candidate_facts): a rebuild under the same tag has no result yet;
      * ORDER: among this avatar's non-diagnostic results of those features, the LATEST must be that PASS (a later FAIL keeps the defect open), and it must be later
        than the observation the defect was opened from.
    Anything that cannot be read or ordered is a problem (unverified), never a pass.  A predecessor's, a sibling build's or another feature's PASS is not inherited."""
    crit = base.get("closure_criterion") or {}
    if not crit.get("requires_runtime_evidence"):
        return []
    if not runtime_subject:
        return ["a runtime defect cannot be judged closed without naming the built avatar being asked about"]
    rt = base.get("runtime") or {}
    feats = [f for f in rt.get("closing_features") or [] if isinstance(f, str)]
    observed = (rt.get("observed_on") or {})
    if not feats or not observed.get("observed_utc"):
        return ["the open row does not say which worn judgements close this defect, or when it was observed: it cannot be closed from this record"]
    rr = (event.get("closure") or {}).get("runtime_result")
    cid = rr.get("candidate_id") if isinstance(rr, dict) else None
    if not isinstance(cid, str) or not cid.startswith(runtime_subject + ":"):
        return ["a runtime defect is closed only by a recorded worn PASS of %s (closure.runtime_result {candidate_id}); measurements, Editor poses and other avatars' results do not close it" % runtime_subject]
    try:
        from factory.avatar import humantest as _ht
        from factory.avatar import ledger as _lg
        led = _lg.Ledger.load(repo, runtime_subject)
        receipt = _ht.load_receipt(repo, runtime_subject, cid)
    except Exception as exc:  # noqa: BLE001 - an unreadable ledger or receipt is unverified
        return ["the human-test ledger or receipt of %s could not be read (%s: %s)" % (runtime_subject, type(exc).__name__, str(exc)[:160])]
    if not isinstance(receipt, dict):
        return ["no gate receipt exists for that candidate id: a result without its receipt is an opinion about an unknown build"]
    if receipt.get("avatar_id") != runtime_subject or not RC._sha(((receipt.get("candidate") or {}).get("bundle_sha256"))):
        return ["the gate receipt does not bind %s to a worn bundle" % runtime_subject]
    parts = cid.split(":")
    if cand and (len(parts) < 5 or not str(cand).startswith(parts[3])):
        return ["the worn result is of a build from other source bytes (%s) than the candidate being asked about" % (parts[3] if len(parts) > 3 else "?")]
    rows = [r for r in led.rows if isinstance(r, dict) and r.get("event") == "human_test_result" and r.get("human_test_feature") in feats and r.get("human_test_diagnostic") is False]
    if not rows:
        return ["%s has no worn result of a feature that judges this defect (%s); a diagnostic recording or another feature's result does not close it" % (runtime_subject, ", ".join(feats))]
    rows.sort(key=lambda r: (r.get("sequence") if isinstance(r.get("sequence"), int) else -1, str(r.get("utc") or "")))
    last = rows[-1]
    if last.get("human_test_result") != "PASS":
        return ["the latest worn result that judges this defect is %s (%s, %s), not PASS" % (last.get("human_test_result"), last.get("human_test_feature"), last.get("utc"))]
    if last.get("candidate_id") != cid:
        return ["the latest worn PASS that judges this defect is of another candidate id (%s) than the closure names" % last.get("candidate_id")]
    if last.get("receipt_sha256") != receipt.get("candidate_sha256"):
        return ["the worn PASS does not name the gate receipt of that candidate id"]
    want_platform = (str(observed.get("gate_candidate_id") or "").split(":") + ["", ""])[1]
    if want_platform and last.get("platform") != want_platform:
        return ["the worn PASS is on %s; the failure was observed on %s" % (last.get("platform"), want_platform)]
    if last.get("environment") == "LOCAL_BUILD_TEST" and last.get("local_test_verdict") != "LOCAL_TEST_CURRENT":
        return ["the worn PASS does not prove the local bundle was the current one (%s)" % last.get("local_test_verdict")]
    # the avatar as it is BUILT NOW (review R1 follow-up: the same tag and source rebuilt with other Unity bytes kept the old PASS as its latest result).  The gate's own
    # resolver of the wearable artefact (humantest.candidate_facts: the passing Build & Test report) must name the bundle the receipt of that PASS binds.
    try:
        built = _ht.candidate_facts(repo, runtime_subject, (receipt.get("platform") or {}).get("build_platform") or "pc", last.get("environment") or "LOCAL_BUILD_TEST")
    except Exception as exc:  # noqa: BLE001
        return ["the current built bundle of %s could not be established (%s: %s)" % (runtime_subject, type(exc).__name__, str(exc)[:160])]
    now_bundle = (built or {}).get("bundle_sha256")
    if not RC._sha(now_bundle):
        return ["%s has no current built bundle on record: a worn PASS cannot be tied to what would be worn now" % runtime_subject]
    if now_bundle != receipt["candidate"]["bundle_sha256"]:
        return ["%s has been rebuilt since that result: the worn PASS is of bundle %s..., the current built bundle is %s...; no result exists for the current one" %
                (runtime_subject, receipt["candidate"]["bundle_sha256"][:12], now_bundle[:12])]
    if not str(last.get("utc") or "") or str(last["utc"]) <= str(observed["observed_utc"]):
        return ["the worn PASS (%s) is not later than the observation it would answer (%s)" % (last.get("utc"), observed["observed_utc"])]
    return []


def _fold(events, cand, repo, runtime_subject=None):
    base, attempts, ignored, orphans = None, [], [], []
    state, measured, disposition = "unattempted", {}, None
    for e in events:
        ev = e["event"]
        if ev == "open":
            if base is not None:
                prob = RQ.amendment_problems(RQ.requirement(base), RQ.requirement(e))
                prob = prob + runtime_amendment_problems(base, e)
                if prob:
                    ok, why = RQ.authority_resolves(repo, e.get("product"), (e.get("amendment") or {}).get("authority_ref"), e.get("defect_id"), base.get("component"))
                    if not ok:
                        # kept in the store (auditable) and reported, but NOT folded: the requirements in force stay
                        ignored.append("%s: amendment rejected (%s); authority: %s" % (e.get("id"), "; ".join(prob), why))
                        continue
            base = e
            measured = {**measured, **(e.get("measured") or {})}
            state, disposition = ("attempted" if attempts else "unattempted"), None
            continue
        if base is None:
            orphans.append(e.get("id"))
            continue
        if ev == "attempt":
            attempts.append({**e["attempt"], "candidate_sha256": e["candidate_sha256"], "id": e.get("id")})
            state, disposition = "attempted", None
        elif ev == "measure":
            if (base.get("closure_criterion") or {}).get("requires_runtime_evidence"):
                ignored.append("%s: a measurement does not close or satisfy a runtime defect" % e.get("id"))
            elif e["candidate_sha256"] == cand:
                measured = {**measured, **e["measured"]}
                ok, why = _criterion_state(base.get("closure_criterion"), e["measured"])
                if state == "closed" and ok is False:
                    state = "open"
                    ignored.append("%s: a later measurement no longer satisfies the closure criterion (%s)" % (e.get("id"), why))
        elif ev == "closure":
            if (base.get("closure_criterion") or {}).get("requires_runtime_evidence"):
                numbers, problems = {}, runtime_closure_problems(base, e, runtime_subject, repo, cand)
            else:
                numbers, problems = closure_measurements(base, e, cand, repo)
            if problems:
                ignored.extend("%s: %s" % (e.get("id"), why) for why in problems)
                if state in ("closed", "unattempted"):
                    state = "open"
            else:
                state, disposition = "closed", None
                measured = {**measured, **numbers}
        elif ev == "disposition":
            d = e["disposition"]
            a = d.get("authority")
            if not isinstance(a, dict) or not str(a.get("citation", "")).strip():
                ignored.append("%s: a disposition without an authority citation is not read" % e.get("id"))
            else:
                disposition = {"status": d["status"], "authority": a, "id": e.get("id"), **({"superseded_by": d.get("superseded_by")} if d.get("superseded_by") else {})}
                state = {"blocked": "blocked", "needs_gary": "needs_gary", "accepted-limitation": "accepted-limitation", "deferred": "blocked", "superseded_record": "superseded_record"}[d["status"]]
    return base, attempts, ignored, orphans, state, measured, disposition


def _group(rows, product, lineage):
    g = {}
    for r in rows:
        if r.get("schema") != RC.SCHEMA_V2 or r.get("product") != product:
            continue
        if lineage is not None and r.get("lineage") != lineage:
            continue
        g.setdefault((r["lineage"], r["defect_id"]), []).append(r)
    return g


def _view(repo, product, key, evs, asked, hist, obs, runtime_subject=None):
    own = evs[-1]["candidate_sha256"]
    cand = asked or own
    flags = {"superseded": False, "carried_forward_required": False}
    if asked and own != asked and own in predecessors(repo, product, asked):
        b, at, ig, orph, st, me, di = _fold(evs, own, repo, runtime_subject)
        if st == "closed":
            flags["superseded"] = True
            st = "superseded"
        else:
            flags["carried_forward_required"] = True
            ig = ig + ["observed on superseded candidate %s...; re-measure or close it on %s..." % (own[:12], asked[:12])]
    else:
        b, at, ig, orph, st, me, di = _fold(evs, cand, repo, runtime_subject)
    if b is None:
        return None
    shas = {e["candidate_sha256"] for e in evs}
    steps = [h["id"] for h in hist if h.get("product") == product and h.get("lineage") == key[0] and (h.get("defect_id") == key[1] or (h.get("component") == b["component"] and h.get("candidate_sha256") in shas))]
    views = [o["id"] for o in obs if o.get("product") == product and (o.get("defect_id") == key[1] or (o.get("component") == b["component"] and o.get("candidate_sha256") in shas and o.get("lineage") in (None, key[0])))]
    failed = sum(1 for a in at if a.get("outcome") in ("unchanged", "worse", "failed"))
    return {"defect_id": key[1], "product": product, "lineage": key[0], "component": b["component"], "region": b.get("region"), "symptom": b.get("symptom"), "kind": b.get("kind"), "owner": b.get("owner"),
            "dependencies": b.get("dependencies") or [], "authority": b.get("authority"), "closure_criterion": b.get("closure_criterion"), "candidate_sha256": cand if st != "superseded" else own, "status": st,
            "measured": me, "hypotheses": b.get("hypotheses") or [], "reference_views": b.get("reference_views") or [], "candidate_views": b.get("candidate_views") or [], "attempts": at, "failed_attempts": failed,
            "disposition": di, "ignored": ig, "orphan_events": orph, "repair_steps": steps, "visual_observations": views, "runtime": b.get("runtime"), **flags}


def _history(rows, product):
    out = []
    for r in rows:
        if r.get("schema") == RC.SCHEMA and r.get("product") == product:
            out.append({"defect_id": r.get("id"), "product": product, "lineage": r.get("lineage"), "component": r.get("component"), "region": r.get("region"), "symptom": r.get("symptom"), "kind": "technical",
                        "candidate_sha256": r.get("candidate_sha256"), "status": "history", "measured": r.get("measured") or {}, "hypotheses": r.get("hypotheses") or [], "closure_criterion": {"text": r.get("acceptance_criterion")},
                        "schema": "af-defect-record/1"})
    return out


def inventory(repo, product, lineage=None, candidate_sha256=None, mission_scope=None, runtime_subject=None):
    """The derived defect inventory of one product (and lineage).  `defects`: v2 defects folded per defect_id against `candidate_sha256` (when None, each against its own latest candidate); `history`: v1 rows in the same shape, never open;
    `present`: True when at least one v2 defect exists for the product (otherwise there is NO inventory and callers must treat that as unknown, never as clean).  `mission_scope` keeps only the defects whose authority scope equals it."""
    repo = Path(repo)
    rows = _jsonl(repo / RC.STORE)
    hist, obs = _jsonl(repo / HISTORY), _jsonl(repo / OBSERVATIONS)
    defects = []
    for key, evs in _group(rows, product, lineage).items():
        d = _view(repo, product, key, evs, candidate_sha256, hist, obs, runtime_subject)
        if d and (mission_scope is None or (d.get("authority") or {}).get("scope") == mission_scope):
            defects.append(d)
    _withdraw(defects, repo, product, candidate_sha256)
    return {"product": product, "lineage": lineage, "candidate_sha256": candidate_sha256, "present": bool(defects), "defects": defects, "history": _history(rows, product)}


def _withdraw(defects, repo=None, product=None, candidate_sha256=None):
    """A `superseded_record` disposition retires an AGENT-FOUND inspection defect whose record is wrong (identity or candidate binding).  It is honoured only when the requirement stays attached:
      * superseded_by = <defect id>   that defect exists in the same lineage, is itself an inspection requirement of the same kind, and covers every view of this one; or
      * superseded_by = obligation:<id>   that coverage obligation is COVERED on the asked candidate by a clean, chain-verified inspection that examined every view of this defect (a clean look at the same views is stronger
        than the record it replaces).  Without a candidate (asked=None) an obligation cannot be shown covered, so it is not honoured.
    History is kept; nothing is deleted."""
    by = {(d["lineage"], d["defect_id"]): d for d in defects}
    cov = None
    for d in defects:
        if d["status"] != "superseded_record":
            continue
        crit = d.get("closure_criterion") or {}
        target = str((d.get("disposition") or {}).get("superseded_by") or "")
        ok, why = False, "the replacement is missing, is not an inspection requirement, or does not cover every view of this one"
        if target.startswith("obligation:") and repo is not None and candidate_sha256 and crit.get("inspection") and d.get("kind") == "technical":
            from factory.avatar import coverage as CV
            if cov is None:
                cov = CV.status(repo, product, candidate_sha256)
            oid = target.split(":", 1)[1]
            ob = next((o for o in CV.obligations(repo, product)[0] if o["id"] == oid), None)
            ok = oid in cov["covered"] and ob is not None and set(crit.get("views") or []) <= set(ob["needs"].get("views") or [])
            why = "the obligation %s is not covered on this candidate by an inspection of every view of this defect" % oid
        elif not target.startswith("obligation:"):
            new = by.get((d["lineage"], target))
            ncrit = (new or {}).get("closure_criterion") or {}
            ok = (bool(crit.get("inspection")) and new is not None and new["defect_id"] != d["defect_id"] and bool(ncrit.get("inspection")) and new["status"] != "withdrawn"
                  and set(crit.get("views") or []) <= set(ncrit.get("views") or []) and new.get("kind") == d.get("kind"))
        if ok:
            d["status"] = "withdrawn"
            d["withdrawn_by"] = target
        else:
            d["status"] = "open"
            d["ignored"] = d["ignored"] + ["superseded_record not honoured: " + why]


def carried_forward(repo, product, from_sha256, to_sha256=None, lineage=None):
    """{defect_id: symptom} of the technical defects of `from_sha256` that are not closed on it (open, unattempted, attempted, blocked, needs_gary, accepted-limitation): what a successor inherits as `still_open`."""
    inv = inventory(repo, product, lineage, candidate_sha256=from_sha256)
    return {d["defect_id"]: d["symptom"] for d in inv["defects"] if d["kind"] == "technical" and d["status"] not in ("closed", "superseded", "withdrawn")}


def reconcile_release_prose(repo, product, prose_path=None, candidate_sha256=None, lineage=None, tag=None):
    """Problems ([] = reconciled): every defect that is not closed on the candidate must be named by its id in the release record at `prose_path` (a path relative to the repo, e.g. docs/release/LORD-Z-WINDOWS-CANDIDATE-<tag>.md).
    A release record that says nothing about an open defect, or that cannot be read, is a problem."""
    if prose_path is None:
        if not tag:
            return ["a release record path or a tag is required"]
        prose_path = "docs/release/%s-WINDOWS-CANDIDATE-%s.md" % (product.upper(), tag)
    p = Path(prose_path)
    p = p if p.is_absolute() else Path(repo) / p
    if not p.is_file():
        return ["release record %s does not exist" % prose_path]
    text = p.read_text(encoding="utf-8")
    inv = inventory(repo, product, lineage, candidate_sha256=candidate_sha256)
    if not inv["present"]:
        return ["no defect inventory exists for %s: the release record cannot be reconciled" % product]
    return ["open defect %s (%s) is not named in %s" % (d["defect_id"], d["status"], prose_path)
            for d in inv["defects"] if d["status"] not in ("closed", "superseded", "withdrawn") and not re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(d["defect_id"]), text)]
