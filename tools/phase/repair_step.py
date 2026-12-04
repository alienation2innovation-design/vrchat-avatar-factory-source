"""One step of the repair loop, on the production path: the retained history of every geometry-changing local revision, method selection from it, the accept-or-roll-back decision, the allowance ledger's record of the revision, and the readiness
check a full replay must pass before it may be spent.

    choose_method(...)       next untried allowed method for the item class and the demonstrated defect kind (repair_cycle.next_method) from the history of what was already tried
    record_step(...)         measure-complete candidate -> decision (repair_cycle.decide against the best accepted step) -> history row -> ledger `local_revision` row; nothing here approves anything
    replay_readiness(...)    problems that forbid a full replay: no accepted local step for exactly this invocation and code, an incomplete or failing gate inventory (T12 included), a rolled-back or visibly blocked latest step

The history (contracts/pipeline/repair-history.jsonl, af-repair-step/1) is append-only and committed.  A row binds the product, component, the untouched source, the exact local candidate bytes, the method and plan change, the strict gate inventory,
the region measures, the registry's visual status for those bytes, the decision and its reasons, the evidence files (path + sha256) and the invocation and code digests the replay re-derives.  A local candidate is never a replay: its visual status
stays UNVERIFIED until a review of those exact bytes is recorded in the registry.  Methods, regions, item class and tolerances come from the policy and the product's own files, never from this module."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.phase import repair_cycle as RC

REPO = Path(__file__).resolve().parents[2]
HISTORY = "contracts/pipeline/repair-history.jsonl"
POLICY = "contracts/pipeline/repair-methods.json"
SCHEMA = "af-repair-step/1"
KINDS = ("local_candidate", "measurement", "diagnostic_replay")


class RepairStepError(RC.RepairCycleError):
    pass


def _sha_file(p, repo):
    q = Path(p)
    q = q if q.is_absolute() else Path(repo or REPO) / q
    if not q.is_file():
        raise RepairStepError("evidence file %s does not exist" % p)
    return {"path": str(p).replace("\\", "/"), "sha256": hashlib.sha256(q.read_bytes()).hexdigest()}


def read(repo=None):
    p = Path(repo or REPO) / HISTORY
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def scoped(rows, component, product=None, lineage=None):
    """The history rows of one component, narrowed to a product and a lineage when they are given (a given product / lineage MUST filter: two products may share a component name and two lineages of one product never inherit each other's history)."""
    out = [r for r in rows if r.get("component") == component]
    if product is not None:
        out = [r for r in out if r.get("product") == product]
    if lineage is not None:
        out = [r for r in out if r.get("lineage") == lineage]
    return out


def best_step(rows, component, product=None, lineage=None):
    """The last step of the (product, lineage, component) that was accepted as the best (or recorded as the baseline of the loop), or None."""
    good = [r for r in scoped(rows, component, product, lineage) if r.get("decision") in ("ACCEPT_AS_BEST", "BASELINE")]
    return good[-1] if good else None


def tried_methods(rows, component, defect_kind, product=None, lineage=None):
    """The methods already applied for this defect kind on this (product, lineage, component) (geometry-changing steps only; a measurement changes nothing)."""
    return [r["method"] for r in scoped(rows, component, product, lineage) if r.get("defect_kind") == defect_kind and r.get("geometry_changing") and r.get("method")]


def choose_method(component, item_class, defect_kind, repo=None, policy=None, product=None, lineage=None):
    """The next untried allowed method (repair_cycle.next_method) given the retained history of this (product, lineage, component); MethodsExhausted when none is left, a forbidden method is never returned, and a method without a verified
    executor raises MethodProposed (PROPOSED_NOT_EXECUTABLE) instead of being chosen."""
    pol = policy if policy is not None else json.loads((Path(repo or REPO) / POLICY).read_text(encoding="utf-8"))
    return RC.next_method(pol, item_class, defect_kind, tried_methods(read(repo), component, defect_kind, product, lineage))


class TrouserContract:
    """The default contract of component 'trousers': the trouser measurement suite (tools/phase/local_checks).  Another component supplies its own contract (an object with the same four methods, or a dict of precomputed values)."""

    @staticmethod
    def candidate_sha(rec):
        from tools.phase import local_checks as LC
        return LC.candidate_sha(rec)

    @staticmethod
    def gates(rec):
        from tools.phase import local_checks as LC
        return LC.gates(rec)

    @staticmethod
    def status(rec, repo=None):
        from tools.phase import local_checks as LC
        return LC.local_status(rec, repo=repo)

    @staticmethod
    def numbers(rec):
        from tools.phase import local_checks as LC
        return LC.numbers(rec)


class _PrecomputedContract:
    """A dict contract: {"candidate_sha256", "gates": {gate: True / False / None}, "status": {numeric_readiness, failed_gates, unmeasured_gates, later_stage_pending, automated_visual, overall, gary_approval}, "numbers"} for a component whose
    own measurement code ran elsewhere.  The gate values are validated strictly; the status must be the one repair_cycle.stage_status returned for these exact bytes."""

    def __init__(self, d):
        for k in ("candidate_sha256", "gates", "status"):
            if k not in d:
                raise RepairStepError("contract is missing %r" % k)
        if not RC._sha(d["candidate_sha256"]) or not isinstance(d["gates"], dict) or not d["gates"] or not all(v is True or v is False or v is None for v in d["gates"].values()):
            raise RepairStepError("contract: candidate_sha256 (64 hex) and strict gates (True / False / None) are required")
        self.d = d

    def candidate_sha(self, rec):
        return self.d["candidate_sha256"]

    def gates(self, rec):
        return dict(self.d["gates"]), sorted(g for g, v in self.d["gates"].items() if v is not True)

    def status(self, rec, repo=None):
        return self.d["status"]

    def numbers(self, rec):
        return self.d.get("numbers") or {}


def resolve_contract(component, contract=None):
    if contract is None:
        if component == "trousers":
            return TrouserContract
        raise RepairStepError("component %r has no measurement contract: record_step never applies the trouser checks to another component (pass contract=)" % component)
    if isinstance(contract, dict):
        return _PrecomputedContract(contract)
    for m in ("candidate_sha", "gates", "status", "numbers"):
        if not callable(getattr(contract, m, None)):
            raise RepairStepError("contract must provide %s(...)" % m)
    return contract


def _view(row):
    return {"gates": {g: v is True for g, v in (row.get("gates") or {}).items()}, "regions": row.get("regions") or {}, "visual": row.get("visual", "UNVERIFIED")}


def record_step(*, product, component, lineage, label, kind, rec, regions=None, targets=(), method=None, defect_kind=None, plan_change=None, geometry_changing=True, parent=None, source_sha256=None, evidence=(), fingerprint=None, code_digest=None,
                note="", repo=None, append=True, ledger=True, authority=None, contract=None):
    """Judge one measured candidate and retain the step.  `rec`: the measurement record of tools/phase/local_checks.measure (or a replay's measurements) for the candidate's exact bytes; `regions`: {name: stat} from repair_cycle.evaluate_regions;
    `targets`: the regions the step meant to improve.  The strict gate inventory is validated by repair_cycle.stage_status (an incomplete or malformed record raises); the decision is repair_cycle.decide against the best accepted step (BASELINE
    when there is none).  Returns the history row; with `ledger` the revision is also recorded in the allowance ledger (repair_launch_gate.record_local_revision).
    `contract`: what measures THIS component (an object with candidate_sha / gates / status / numbers, or a dict of precomputed values); the trouser suite is the default only for component 'trousers' and is never applied to another component.
    `ledger=False` disables ONLY the allowance-ledger recording: the step is still appended to the repair history when `append` is true."""
    if kind not in KINDS:
        raise RepairStepError("kind is one of %s" % ", ".join(KINDS))
    LC = resolve_contract(component, contract)
    status = LC.status(rec, repo=repo)                                         # raises on an incomplete / malformed inventory; reads the registry for these exact bytes
    gates, _bad = LC.gates(rec)
    rows = read(repo)
    best = best_step(rows, component, product, lineage)
    cand = {"gates": {g: v is True for g, v in gates.items()}, "regions": regions or {}, "visual": status["automated_visual"], "target": list(targets)}
    if best is None:
        decision = {"decision": "BASELINE", "reasons": [], "gains": []}
    else:
        decision = RC.decide(_view(best), cand)
        if status["overall"] == "BLOCKED_VISIBLE_DEFECT" and decision["decision"] == "ACCEPT_AS_BEST" and (best.get("visual") != "BLOCKED"):
            decision = {**decision, "decision": "ROLLBACK", "reasons": decision["reasons"] + ["the candidate carries a serious visible defect the best did not"]}
    row = {"schema": SCHEMA, "product": product, "component": component, "lineage": lineage, "label": label, "kind": kind, "parent": parent, "method": method, "defect_kind": defect_kind, "plan_change": plan_change or {},
           "geometry_changing": bool(geometry_changing), "candidate_sha256": LC.candidate_sha(rec), "source_sha256": source_sha256, "gates": gates, "numeric_readiness": status["numeric_readiness"], "failed_gates": status["failed_gates"],
           "unmeasured_gates": status["unmeasured_gates"], "later_stage_pending": status["later_stage_pending"], "numbers": LC.numbers(rec), "regions": regions or {}, "targets": list(targets), "visual": status["automated_visual"],
           "overall": status["overall"], "decision": decision["decision"], "reasons": decision["reasons"], "gains": decision["gains"], "evidence": [_sha_file(p, repo) for p in evidence], "fingerprint": fingerprint, "code_digest": code_digest,
           "authority": authority, "note": note, "gary_approval": status["gary_approval"]}
    if append:
        p = Path(repo or REPO) / HISTORY
        p.parent.mkdir(parents=True, exist_ok=True)
        row["id"] = "rs-%04d" % (len(rows) + 1)
        with open(p, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, sort_keys=True, default=float) + "\n")
        if ledger:
            from tools.phase import repair_launch_gate as RLG
            RLG.record_local_revision(revision_id=row["id"], label=label, what="%s %s: %s (%s)" % (kind, method or "no method", row["decision"], note or "-"), geometry_changing=bool(geometry_changing), evidence=row["evidence"],
                                      authority=authority or "bounded repair cycle", repo_root=repo, component=component)
    return row


def replay_readiness(component, fingerprint, code_digest, repo=None, product=None, lineage=None):
    """Why a full replay may NOT be spent yet ([] = it may).  A full replay only verifies; it must never be the first measurement of a gate.  Required: the latest local step of the component was measured on the COMPLETE gate inventory with every
    gate True (T12 included), was not rolled back, carries no open serious visual defect, and was recorded for exactly this invocation (fingerprint) and this code (digest)."""
    rows = [r for r in scoped(read(repo), component, product, lineage) if r.get("kind") == "local_candidate"]
    if not rows:
        return ["no local candidate has been measured: run the complete local checks before a full replay"]
    r = rows[-1]
    out = []
    if r.get("decision") == "ROLLBACK":
        out.append("the latest local step %s (%s) was rolled back: %s" % (r["id"], r["label"], "; ".join(r.get("reasons", []))))
    if r.get("numeric_readiness") != "PASS":
        out.append("the latest local step %s is not numerically ready: failed %s, unmeasured %s" % (r["id"], r.get("failed_gates"), r.get("unmeasured_gates")))
    if r.get("visual") == "BLOCKED":
        out.append("the latest local step %s carries a serious visible defect" % r["id"])
    if not fingerprint or r.get("fingerprint") != fingerprint:
        out.append("the latest local step %s was measured for a different invocation than this replay" % r["id"])
    if not code_digest or r.get("code_digest") != code_digest:
        out.append("the latest local step %s was measured on different code than this replay" % r["id"])
    return out
