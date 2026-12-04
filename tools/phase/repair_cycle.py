"""The defect-detection and repair loop's decision layer (shared, garment-agnostic).  The loop is

    exact candidate -> render and inspect -> localized defect record -> causal stage attribution -> scoped correction -> matched rerender -> regression checks -> accept improvement or roll back

and this module adds only what the existing pieces lacked: a defect record that keeps measured facts apart from hypotheses and binds product / untouched source / candidate hashes, region, view and image; a repair-method choice by item class and demonstrated
cause (rigid items never receive a cloth-smoothing operation, an already-tried method is never repeated); a region measure that is invariant to pose and mesh resolution; repeated-ineffective-repair detection; an accept-or-roll-back decision that a
numeric pass cannot override; and an overall status that keeps numeric readiness, visual review (tools/phase/visual_review, which binds images to exact candidate bytes and returns UNVERIFIED when a required view has no review) and Gary's approval apart,
with every later-stage check listed as pending.  Regions, anchors, tolerances, item classes and method policy are inputs (the product's own files), never constants here."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STORE = "contracts/pipeline/defect-records.jsonl"
SCHEMA = "af-defect-record/1"
_HEX = set("0123456789abcdef")


class RepairCycleError(ValueError):
    pass


class MethodsExhausted(RepairCycleError):
    pass


class MethodProposed(RepairCycleError):
    """The next method in the ladder is named by the policy but has no executable implementation (the policy's `implemented` map holds null, a planned stub, or an entry that does not import).  It is reported, never silently chosen or skipped."""

    def __init__(self, method, reason=""):
        self.method = method
        super().__init__("PROPOSED_NOT_EXECUTABLE: method %r has no verified executor%s" % (method, (" (" + reason + ")") if reason else ""))


def _sha(s):
    return isinstance(s, str) and len(s) == 64 and set(s) <= _HEX


def _image(ref, repo):
    if not isinstance(ref, dict) or not ref.get("path") or not _sha(ref.get("sha256")):
        raise RepairCycleError("image needs {path, sha256}")
    p = Path(ref["path"])
    p = p if p.is_absolute() else Path(repo or REPO) / p
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != ref["sha256"]:
        raise RepairCycleError("image %s is missing or does not match its sha256" % ref["path"])


# ---- defect record -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def defect_record(rec, repo=None, append=True):
    """Validate (and append) one defect record.  Required: product, untouched source sha256, candidate sha256, region, view, supporting image, symptom, severity, MEASURED facts (a dict of numbers) and HYPOTHESES (a list of strings; they are never
    mixed into `measured`), the intended appearance and the acceptance criterion; `correction` and `outcome` are filled when a repair is tried (outcome.result improved / unchanged / worse with the metric values)."""
    for k in ("product", "region", "view", "symptom", "intended_appearance", "acceptance_criterion"):
        if not str(rec.get(k, "")).strip():
            raise RepairCycleError("%s is required" % k)
    for k in ("source_sha256", "candidate_sha256"):
        if not _sha(rec.get(k)):
            raise RepairCycleError("%s (64 hex) is required: a defect is bound to the untouched source and the exact candidate" % k)
    if rec.get("severity") not in ("SERIOUS", "MINOR"):
        raise RepairCycleError("severity is SERIOUS or MINOR")
    if not isinstance(rec.get("measured"), dict) or not all(isinstance(v, (int, float, dict, list)) for v in rec["measured"].values()):
        raise RepairCycleError("measured must be a dict of recorded numbers")
    if not isinstance(rec.get("hypotheses"), list):
        raise RepairCycleError("hypotheses must be a list (separate from measured facts)")
    _image(rec.get("evidence_image"), repo)
    out = rec.get("outcome")
    if out is not None and out.get("result") not in ("improved", "unchanged", "worse"):
        raise RepairCycleError("outcome.result is improved / unchanged / worse")
    row = {**rec, "schema": SCHEMA}
    if append:
        p = Path(repo or REPO) / STORE
        p.parent.mkdir(parents=True, exist_ok=True)
        n = len(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else 0
        row["id"] = "dr-%04d" % (n + 1)
        with open(p, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


# ---- defect record v2 (event rows in the SAME append-only store) ------------------------------------------------------------------------------------------------------------------------------------
SCHEMA_V2 = "af-defect-record/2"
EVENTS = ("open", "attempt", "measure", "closure", "disposition")
KINDS = ("technical", "aesthetic_choice")
OUTCOMES = ("improved", "unchanged", "worse", "unverified", "failed")
DISPOSITIONS = ("accepted-limitation", "needs_gary", "blocked", "deferred", "superseded_record")
OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b}


def _need(rec, *keys):
    for k in keys:
        v = rec.get(k)
        if v is None or (isinstance(v, str) and not v.strip()):
            raise RepairCycleError("%s is required" % k)


def _views(rec, key, repo):
    v = rec.get(key)
    if not isinstance(v, list):
        raise RepairCycleError("%s must be a list of {path, sha256}" % key)
    for ref in v:
        if not isinstance(ref, dict) or not ref.get("path") or not _sha(ref.get("sha256")):
            raise RepairCycleError("%s entries need {path, sha256}" % key)
        if repo is not None:
            _image(ref, repo)                                                                                          # with a repo root the file must exist and match its hash


def validate_event(rec, repo=None):
    """Validate one af-defect-record/2 event row (see append_event); raises RepairCycleError."""
    if rec.get("event") not in EVENTS:
        raise RepairCycleError("event is one of %s" % ", ".join(EVENTS))
    _need(rec, "defect_id", "product", "lineage", "component")
    if not _sha(rec.get("candidate_sha256")):
        raise RepairCycleError("candidate_sha256 (64 hex) is required: the exact bytes observed")
    ev = rec["event"]
    if ev == "open":
        _need(rec, "region", "symptom", "owner")
        if rec.get("kind") not in KINDS:
            raise RepairCycleError("kind is one of %s" % ", ".join(KINDS))
        if not isinstance(rec.get("measured"), dict) or not isinstance(rec.get("hypotheses"), list) or not isinstance(rec.get("dependencies"), list):
            raise RepairCycleError("measured (dict), hypotheses (list) and dependencies (list) are required and kept separate")
        _views(rec, "reference_views", repo)
        _views(rec, "candidate_views", repo)
        if not (rec["reference_views"] or rec["candidate_views"]):
            raise RepairCycleError("an open defect needs at least one reference or candidate view")
        a = rec.get("authority")
        if not isinstance(a, dict) or not str(a.get("scope", "")).strip() or not str(a.get("citation", "")).strip():
            raise RepairCycleError("authority {scope, citation} is required")
        c = rec.get("closure_criterion")
        if not isinstance(c, dict) or not str(c.get("text", "")).strip():
            raise RepairCycleError("closure_criterion {text, optional metric/op/value} is required")
        if any(k in c for k in ("metric", "op", "value")) and not (isinstance(c.get("metric"), str) and c.get("op") in OPS and isinstance(c.get("value"), (int, float))):
            raise RepairCycleError("a numeric closure_criterion needs metric, op (%s) and a numeric value" % " ".join(OPS))
    elif ev == "attempt":
        a = rec.get("attempt")
        if not isinstance(a, dict) or not str(a.get("method", "")).strip() or not str(a.get("writer", "")).strip() or a.get("outcome") not in OUTCOMES or not a.get("evidence"):
            raise RepairCycleError("attempt needs {method, writer, outcome (%s), evidence}" % "/".join(OUTCOMES))
    elif ev == "measure":
        if not isinstance(rec.get("measured"), dict) or not rec["measured"]:
            raise RepairCycleError("measure needs a non-empty measured dict")
    elif ev == "closure":
        c = rec.get("closure")
        if not isinstance(c, dict) or not isinstance(c.get("measured"), dict):
            raise RepairCycleError("closure needs {evidence, measured}")
        _views(c, "evidence", repo)
        if not c["evidence"]:
            raise RepairCycleError("closure needs evidence files bound to candidate_sha256")
    else:
        d = rec.get("disposition")
        if not isinstance(d, dict) or d.get("status") not in DISPOSITIONS:
            raise RepairCycleError("disposition needs {status (%s), authority {scope, citation}}" % "/".join(DISPOSITIONS))
        a = d.get("authority")
        if not isinstance(a, dict) or not str(a.get("citation", "")).strip():
            raise RepairCycleError("a disposition needs an authority citation: an agent-written status alone is not authority")
        if d.get("status") == "superseded_record" and not str(d.get("superseded_by", "")).strip():
            raise RepairCycleError("a superseded_record disposition names the defect that replaces it (superseded_by)")


def append_event(rec, repo=None, append=True):
    """Validate (and append) one af-defect-record/2 event to the SAME append-only store (v1 rows are untouched).  Events: open (a defect with its kind technical / aesthetic_choice, symptom, measured facts apart from hypotheses, owner, dependencies,
    authority, closure criterion and views), attempt, measure, closure (evidence bound to candidate_sha256) and disposition (status + authority citation).  A row records what was observed; whether it counts is DERIVED by factory.avatar.defect_inventory."""
    validate_event(rec, repo)
    row = {**rec, "schema": SCHEMA_V2}
    if append:
        p = Path(repo or REPO) / STORE
        p.parent.mkdir(parents=True, exist_ok=True)
        n = len(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else 0
        row["id"] = "dr-%04d" % (n + 1)
        with open(p, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


# ---- method choice -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def executable(policy, method):
    """(True, "") when the policy's `implemented` map names `method` as a "module:function" that imports and resolves to a callable; otherwise (False, why).  A policy with no `implemented` map predates it and is not checked (legacy callers)."""
    impl = policy.get("implemented")
    if impl is None:
        return True, ""
    entry = impl.get(method)
    if not isinstance(entry, str) or entry.count(":") != 1:
        return False, "implemented entry is %s" % ("missing" if method not in impl else ("null" if entry is None else "planned/not a module:function string"))
    mod, fn = entry.split(":")
    try:
        import importlib
        return (True, "") if callable(getattr(importlib.import_module(mod), fn, None)) else (False, "%s has no callable %s" % (mod, fn))
    except Exception as exc:                                                                                            # noqa: BLE001  any import failure means not executable
        return False, "%s does not import: %s" % (mod, exc)


def next_method(policy, item_class, defect_kind, tried):
    """The next untried repair method for this item class and defect kind, from the product's policy: {item_class: {"allowed": {kind or "*": [methods in order]}, "forbidden": [methods]}} (+ optional top-level `implemented`: {method: "module:function" | null | planned stub}).
    A forbidden method (a cloth-smoothing operation for a rigid item) is never returned and an already-tried method is never repeated; when none is left the loop reports it instead of retrying.  When the policy carries an `implemented` map the chosen method
    must resolve to an importable executor; otherwise MethodProposed (PROPOSED_NOT_EXECUTABLE) is raised carrying the name."""
    cls = policy.get(item_class)
    if cls is None:
        raise RepairCycleError("no repair policy for item class %r" % item_class)
    forbidden = set(cls.get("forbidden", ()))
    allowed = cls.get("allowed", {})
    ladder = list(allowed.get(defect_kind, [])) + [m for m in allowed.get("*", []) if m not in allowed.get(defect_kind, [])]
    for m in ladder:
        if m in forbidden or m in set(tried):
            continue
        ok, why = executable(policy, m)
        if not ok:
            raise MethodProposed(m, why)
        return m
    raise MethodsExhausted("no untried allowed method for %s / %s (tried %s)" % (item_class, defect_kind, sorted(set(tried))))


# ---- measure, compare ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def evaluate_regions(V, F, regions):
    """The shared roughness measure (tools/phase/surface_metrics) for each region {name: {"centre": [x,y,z], "radius_m": r}} of the product's own declaration."""
    from tools.phase import surface_metrics as SM
    return {n: SM.stat(SM.samples(V, F, r["centre"], r["radius_m"])) for n, r in regions.items()}


def improvement(before, after, key="fine3mm_p95"):
    """Fractional improvement of one metric (positive = smoother); None when either side is unmeasured."""
    if not before or not after or before.get(key) in (None, 0):
        return None
    return (before[key] - after[key]) / before[key]


def ineffective(history, region, key="fine3mm_p95", min_gain=0.05, window=2):
    """True when the last `window` attempts on `region` each improved the metric by less than `min_gain` over the attempt before: the loop is retrying without effect and must change method.
    history: [{"attempt", "method", "metrics": {region: stat}}]."""
    h = [x for x in history if x.get("metrics", {}).get(region)]
    if len(h) < window + 1:
        return False
    gains = [improvement(h[i - 1]["metrics"][region], h[i]["metrics"][region], key) for i in range(len(h) - window, len(h))]
    return all(g is None or g < min_gain for g in gains)


def decide(best, cand, tol=0.10, min_gain=0.05, key="fine3mm_p95"):
    """Accept the candidate as the new best or roll back to the last good one.  `best` / `cand`: {"gates": {name: bool}, "regions": {name: stat}, "visual": "REVIEWED" | "BLOCKED" | "UNVERIFIED", "target": [region names]}.
    Roll back when a gate that passed on the best fails (or is missing) on the candidate, when any tracked region is rougher than on the best by more than `tol` (damage elsewhere), when the candidate carries a serious visible defect the best did not,
    or when no target region improved by `min_gain`.  A numeric improvement alone is only ever ACCEPT_AS_BEST (progress); qualification is stage_status()'s."""
    reasons = []
    for g, ok in best.get("gates", {}).items():
        if ok and not cand.get("gates", {}).get(g, False):
            reasons.append("gate %s passed on the best candidate and fails (or is missing) on this one" % g)
    for r, s in cand.get("regions", {}).items():
        b = best.get("regions", {}).get(r)
        if b and s and s[key] > b[key] * (1 + tol):
            reasons.append("region %s is rougher (%s %.3f -> %.3f)" % (r, key, b[key], s[key]))
    if cand.get("visual") == "BLOCKED" and best.get("visual") != "BLOCKED":
        reasons.append("the candidate carries a serious visible defect the best did not")
    gains = [improvement(best.get("regions", {}).get(r), cand.get("regions", {}).get(r), key) for r in cand.get("target", [])]
    if not any(g is not None and g >= min_gain for g in gains):
        reasons.append("no target region improved by %.0f %%" % (min_gain * 100))
    return {"decision": "ROLLBACK" if reasons else "ACCEPT_AS_BEST", "reasons": reasons, "gains": gains}


# ---- status --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
GARY_APPROVAL = ("NOT_GRANTED", "GRANTED")


def _strict_gates(stage, gates, inventory, later_stage):
    """The stage's evidence must be the COMPLETE stage-defined inventory with strict values: every required gate present, each exactly True, False or None (unmeasured); no gate outside the inventory and the declared later stages.
    Anything else (an empty dict, a missing gate, 1 / 'PASS' / 'FAIL', an unclassified gate) is malformed evidence and is refused, never read as a pass."""
    if not isinstance(inventory, (tuple, list)) or not inventory or not all(isinstance(g, str) and g for g in inventory) or len(set(inventory)) != len(inventory):
        raise RepairCycleError("stage %r: the stage-defined gate inventory is required (a non-empty list of unique gate names)" % stage)
    if not isinstance(gates, dict) or not gates:
        raise RepairCycleError("stage %r: gate evidence is missing or empty" % stage)
    missing = sorted(set(inventory) - set(gates))
    if missing:
        raise RepairCycleError("stage %r: required gates have no evidence: %s" % (stage, ", ".join(missing)))
    unknown = sorted(set(gates) - set(inventory) - set(later_stage))
    if unknown:
        raise RepairCycleError("stage %r: unclassified gates: %s" % (stage, ", ".join(unknown)))
    bad = sorted(g for g in inventory if not (gates[g] is True or gates[g] is False or gates[g] is None))
    if bad:
        raise RepairCycleError("stage %r: gate values must be True / False / None (unmeasured): %s" % (stage, ", ".join("%s=%r" % (g, gates[g]) for g in bad)))


def stage_status(stage, gates, candidate_sha256, *, inventory, later_stage=(), repo=None, lineage=None, component="trousers", purpose="shape", gary_approval="NOT_GRANTED"):
    """Overall status of ONE exact candidate at a stage.  `gates`: {gate: True / False / None (unmeasured)} for the COMPLETE stage-defined `inventory` (malformed or incomplete evidence raises RepairCycleError); `later_stage`: the gates of later
    stages, listed as PENDING and never read as passes here.  The visual review is read from the registry (tools/phase/visual_review.status) for exactly `candidate_sha256`: a caller cannot hand in a verdict, and reviews of another candidate,
    a missing view or a stale image are UNVERIFIED.  numeric_readiness, automated_visual and gary_approval stay separate; OVERALL is QUALIFIED_FOR_ATTEMPT only when every inventory gate is measured and True AND the registry says REVIEWED;
    a serious open observation is BLOCKED_VISIBLE_DEFECT whatever the numbers say.  Gary's approval is never derived."""
    if not _sha(candidate_sha256):
        raise RepairCycleError("candidate_sha256 (64 hex) is required: the visual review is bound to the exact candidate")
    if gary_approval not in GARY_APPROVAL:
        raise RepairCycleError("gary_approval is one of %s" % ", ".join(GARY_APPROVAL))
    _strict_gates(stage, gates, tuple(inventory) if isinstance(inventory, (tuple, list)) else inventory, tuple(later_stage))
    from tools.phase import visual_review as VR
    visual = VR.status(candidate_sha256, repo=repo, purpose=purpose, lineage=lineage, component=component)
    v = visual["status"]
    failed = sorted(g for g in inventory if gates[g] is False)
    unmeasured = sorted(g for g in inventory if gates[g] is None)
    numeric = "FAIL" if failed else ("UNMEASURED" if unmeasured else "PASS")
    if numeric == "PASS" and v == "REVIEWED":
        overall = "QUALIFIED_FOR_ATTEMPT"
    elif v == "BLOCKED":
        overall = "BLOCKED_VISIBLE_DEFECT"
    else:
        overall = "NOT_QUALIFIED_" + ("NUMERIC" if numeric != "PASS" else "VISUAL_" + v)
    pending = sorted(set(later_stage))
    return {"stage": stage, "candidate_sha256": candidate_sha256, "numeric_readiness": numeric, "failed_gates": failed, "unmeasured_gates": unmeasured, "automated_visual": v, "visual_problems": visual.get("problems", []),
            "gary_approval": gary_approval, "later_stage_pending": pending, "later_stage_values": {g: gates.get(g) for g in pending if g in gates}, "overall": overall}
