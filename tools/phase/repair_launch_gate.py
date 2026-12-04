"""Launch gate for the repair allowance (R6) and the declared preconditions of a bounded cycle (2026-10-24).

A geometry writer that is bound here (`contracts/pipeline/repair-ledger-binding.json`) cannot START while

  * the allowance of its (product, component, lineage) is used up, counted from the SAME durable records the RepairLedger uses (the Chronicle's `run_started` rows after the cycle's baseline seq, plus the attempt store),
    so a process restart, a changed intent hash or a re-launched script never resets it; or
  * a precondition the cycle's disposition declared has no qualifying Chronicle record: "no geometry until X" is a mechanical refusal, not a sentence in a document. The complete post-fit replay additionally requires a
    current-cycle note whose subject pins the JSON evidence; its measured candidate, required geometry gates, disposition, inputs and code must still qualify (postfit_replay_acceptance).
    A full upstream replay requires replay_schema='af-trousers-full-replay/1' in the disposition and precondition (or the full-upstream-replay-passed precondition ID). Its effective run_t invocation must match before a launch;
    read-only status checks the evidence without authorizing an invocation. Existing prefit dispositions do not implicitly authorize upstream reconstruction.

The disposition is opened explicitly:  python -m tools.phase.repair_launch_gate apply-disposition   (validated by `repair_bound.validate_disposition`; refused while the previous cycle is not exhausted).
Status without side effects:           python -m tools.phase.repair_launch_gate status

There is deliberately no environment switch that turns the gate off.  It is called from `writer_gate.begin` BEFORE the `run_started` row is appended, so a refused launch consumes nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BINDING = "contracts/pipeline/repair-ledger-binding.json"
SCHEMA = "af-repair-ledger-binding/1"
RECORDERS = ("lead", "sculpt-master", "gary")


class LaunchRefused(RuntimeError):
    pass


def canonical_root(repo_root=None) -> Path:
    """The checkout that owns the single runtime builds tree (CLAUDE.md: worktrees resolve beneath the canonical builds root)."""
    p = Path(repo_root or REPO).resolve()
    return Path(*p.parts[:p.parts.index("worktrees")]) if "worktrees" in p.parts else p


def load_binding(repo_root=None):
    p = Path(repo_root or REPO) / BINDING
    if not p.is_file():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA or not isinstance(doc.get("bindings"), list):
        raise LaunchRefused("%s is not a %s document" % (BINDING, SCHEMA))
    return doc


def binding_for(script: str, repo_root=None):
    """The binding that covers `script` (a repo-relative path such as tools/phase/s6t_run.py), or None when the script is not a ledgered writer."""
    doc = load_binding(repo_root)
    if doc is None:
        return None
    s = str(script).replace("\\", "/")
    for b in doc["bindings"]:
        if s in b["writer_scripts"]:
            return b
    return None


def _store(b, repo_root):
    from tools.phase import repair_bound as RB
    return RB.AttemptStore(canonical_root(repo_root) / b["store"])


def _events(repo_root, avatar_id):
    from tools.phase import repair_bound as RB
    return RB.chronicle_events_provider(repo_root, avatar_id)


def _replay_problems(event, binding, precondition, repo_root, *, invocation_sha256=None, require_invocation=False):
    """Dispatch only the replay type the Lead's precondition explicitly requests."""
    from tools.phase import postfit_replay_acceptance as PRA
    from tools.phase import trousers_full_replay as FULL
    subject = PRA._dict(event.get("subject"))
    problems = PRA._file_problems(repo_root, subject, "replay evidence")
    if problems:
        return problems
    path = Path(subject["path"])
    try:
        report = json.loads((path if path.is_absolute() else Path(repo_root) / path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["replay evidence is not a JSON report"]
    if not isinstance(report, dict):
        return ["replay evidence is not a JSON object"]
    requested = precondition.get("replay_schema")
    if precondition["id"] == "full-upstream-replay-passed" and requested is None:
        requested = FULL.SCHEMA
    if requested == FULL.SCHEMA:
        if report.get("schema") != FULL.SCHEMA:
            return ["precondition requires the full upstream replay schema"]
        return FULL.recorded_problems(event, binding, repo_root, invocation_sha256=invocation_sha256, require_invocation=require_invocation)
    if requested is not None or report.get("schema") == FULL.SCHEMA:
        return ["replay schema is not declared by this precondition"]
    return PRA.recorded_problems(event, binding, repo_root)


def status(b, repo_root=None, events=None, store=None, *, invocation_sha256=None, require_invocation=False) -> dict:
    """Derived allowance and evidence state. Read-only status does not authorize an invocation;
    enforce additionally requires the full replay's effective production arguments.
    `events` is a callable (default: the Chronicle), `store` an AttemptStore."""
    from tools.phase import repair_bound as RB
    repo_root = repo_root or REPO
    ev = events if events is not None else _events(repo_root, b.get("avatar_id", b["product"]))
    st = store if store is not None else _store(b, repo_root)
    key = (b["product"], b["component"], b["lineage"])
    rows = [r for r in st.read() if (r.get("product"), r.get("component"), r.get("lineage")) == key]
    state = RB.derive_state(rows, ev, baseline_seq=b.get("baseline_seq"), local_cap=int(b["local_repairs_max"]), route_cap=int(b["route_reconsiderations_max"]), ledger_id0=b["ledger_id"],
                            writer_scripts=tuple(b["writer_scripts"]))
    recorded = [e for e in ev() if e.get("actor_type") in RECORDERS]
    have = {str(e.get("logical_key")) for e in recorded}
    pre = []
    for p in b.get("preconditions", []):
        item = {"id": p["id"], "logical_key": p["logical_key"], "satisfied": p["logical_key"] in have, "requirement": p.get("requirement", "")}
        if p["id"] in ("postfit-replay-passed", "full-upstream-replay-passed"):
            notes = [e for e in recorded if e.get("logical_key") == p["logical_key"] and e.get("event_type") == "note"
                     and e.get("seq", 0) > (state["cycle"].get("start_seq") or 0)]
            latest = max(notes, key=lambda e: e.get("seq", 0)) if notes else None
            item["problems"] = _replay_problems(latest, b, p, repo_root, invocation_sha256=invocation_sha256,
                                                require_invocation=require_invocation) if latest else ["no replay note in the current cycle"]
            item["satisfied"] = not item["problems"]
        pre.append(item)
    revs = revision_summary(b, st, repo_root)
    return {"binding": {k: b[k] for k in ("product", "component", "lineage", "ledger_id")}, "local_revisions": revs, "unreconciled_revision_evidence": revs["unreconciled_evidence"], "ledger_id": state["ledger_id"], "cycle_index": state["cycle"]["index"], "local_used": state["local_used"], "local_cap": state["local_cap"],
            "route_used": state["route_used"], "route_cap": state["route_cap"], "start_seq": state["cycle"]["start_seq"], "local_remaining": max(0, state["local_cap"] - state["local_used"]),
            "preconditions": pre, "preconditions_open": [p["id"] for p in pre if not p["satisfied"]], "durable_store": getattr(st, "path", None) is not None}


def enforce(script: str, repo_root=None, events=None, store=None, *, invocation_sha256=None):
    """Refuse (LaunchRefused) a launch of a ledgered writer that has no allowance left in the current cycle or whose cycle has an unmet precondition.  Returns the status for a bound writer, None for any other script.
    A launch is one local attempt: it needs local_used < local_cap BEFORE the run_started row exists."""
    b = binding_for(script, repo_root)
    if b is None:
        return None
    s = status(b, repo_root, events, store, invocation_sha256=invocation_sha256, require_invocation=True)
    problems = []
    if s["local_remaining"] <= 0:
        problems.append("the allowance of ledger %s (cycle %d) is used up: %d of %d local attempts counted after Chronicle seq %s; open the next cycle with a valid disposition "
                        "(python -m tools.phase.repair_launch_gate apply-disposition); an intent-hash change or a restart does not reset it" % (s["ledger_id"], s["cycle_index"], s["local_used"], s["local_cap"], s["start_seq"]))
    if s["unreconciled_revision_evidence"]:
        problems.append("geometry-changing revisions with no allowance-ledger record (record them with record_local_revision / repair_step.record_step): %s" % ", ".join(s["unreconciled_revision_evidence"]))
    if s["preconditions_open"]:
        problems.append("preconditions with no qualifying Chronicle record: %s" % ", ".join(s["preconditions_open"]))
        problems.extend(problem for p in s["preconditions"] for problem in p.get("problems", []))
    if problems:
        raise LaunchRefused("LAUNCH REFUSED (%s %s %s): %s" % (b["product"], b["component"], script, "; ".join(problems)))
    return s


def revision_summary(b, store, repo_root=None):
    """Every geometry-changing revision made under this binding that is recorded in the ledger (`local_revision` rows), and the evidence files the binding says must each have such a row (`revision_evidence_globs`, e.g. the diagnostic replay reports)
    that do not.  Revisions are DISCLOSED here and counted nowhere: the allowance (local_used / local_cap) is derived from writer launches and attempt rows only, so recording a revision can neither reset nor consume it, and a hold stays a hold."""
    key = (b["product"], b["component"], b["lineage"])
    rows = [r for r in store.read() if r.get("kind") == "local_revision" and (r.get("product"), r.get("component"), r.get("lineage")) == key]
    have = {e.get("sha256") for r in rows for e in r.get("evidence", [])}
    root = Path(repo_root or REPO)
    missing = []
    for pat in b.get("revision_evidence_globs", []):
        for f in sorted(root.glob(pat)):
            if hashlib.sha256(f.read_bytes()).hexdigest() not in have:
                missing.append(str(f.relative_to(root)).replace("\\", "/"))
    return {"total": len(rows), "geometry_changing": sum(1 for r in rows if r.get("geometry_changing")), "ids": [r["revision_id"] for r in rows], "counted_against_cap": 0, "unreconciled_evidence": missing}


def record_local_revision(*, revision_id, label, what, geometry_changing, evidence, authority, repo_root=None, store=None, component="trousers"):
    """Record, in the binding's durable store, a geometry-changing local revision (a local candidate, a refinement under the same label, a diagnostic replay).  Idempotent by revision_id.  `evidence`: [{path, sha256}] (the files must exist and
    match).  Bookkeeping of a recorded fact: it authorizes nothing, opens no cycle, resets nothing and is not counted against the cap (see revision_summary)."""
    repo_root = Path(repo_root or REPO)
    doc = load_binding(repo_root)
    b = next((x for x in (doc or {"bindings": []})["bindings"] if x["component"] == component), None)
    if b is None:
        raise LaunchRefused("no allowance-ledger binding for component %s" % component)
    for e in evidence:
        q = Path(e["path"])
        q = q if q.is_absolute() else repo_root / q
        if not q.is_file() or hashlib.sha256(q.read_bytes()).hexdigest() != e.get("sha256"):
            raise LaunchRefused("revision %s: evidence %s is missing or does not match its sha256" % (revision_id, e.get("path")))
    st = store if store is not None else _store(b, repo_root)
    if any(r.get("kind") == "local_revision" and r.get("revision_id") == revision_id for r in st.read()):
        return None
    s = status(b, repo_root, None, st)
    return st.append({"kind": "local_revision", "product": b["product"], "component": b["component"], "lineage": b["lineage"], "ledger_id": s["ledger_id"], "revision_id": revision_id, "label": label, "what": what,
                      "geometry_changing": bool(geometry_changing), "authority": authority, "counted_against_cap": False, "evidence": list(evidence)})


def apply_disposition(repo_root=None, events=None, store=None):
    """Validate and record the binding's disposition (RepairLedger.apply_disposition with the binding's own store).  Returns the RepairResult.  Refused while the current cycle is not exhausted or the disposition is invalid."""
    from tools.phase import repair_bound as RB
    repo_root = repo_root or REPO
    doc = load_binding(repo_root)
    if doc is None or not doc["bindings"]:
        raise LaunchRefused("no %s" % BINDING)
    b = doc["bindings"][0]
    d = b["disposition"]
    ev = events if events is not None else _events(repo_root, b.get("avatar_id", b["product"]))
    st = store if store is not None else _store(b, repo_root)
    led = RB.RepairLedger.__new__(RB.RepairLedger)               # state-only ledger: the disposition validation needs no candidate and no revalidator
    led.product, led.component, led.lineage, led.intent_sha256 = b["product"], b["component"], b["lineage"], "launch-gate"
    led.store, led._events, led.baseline_seq, led.writer_scripts = st, ev, b.get("baseline_seq"), tuple(b["writer_scripts"])
    led._lmax0, led._rmax0, led._ledger_id0, led.refusals = int(b["local_repairs_max"]), int(b["route_reconsiderations_max"]), b["ledger_id"], []
    return led.apply_disposition(Path(repo_root) / d["path"], logical_key=d.get("logical_key"))


def record_route_event(cause: str, note: str, repo_root=None, store=None) -> dict:
    """Record, in the binding's durable store, a route reconsideration that already happened (RepairLedger.record_route_event): it consumes the cycle's single reconsideration.  Bookkeeping of a recorded fact (cite the
    Chronicle row in `note`); it authorizes nothing and opens no cycle."""
    repo_root = repo_root or REPO
    b = load_binding(repo_root)["bindings"][0]
    st = store if store is not None else _store(b, repo_root)
    s = status(b, repo_root, None, st)
    return st.append({"kind": "route_event", "product": b["product"], "component": b["component"], "lineage": b["lineage"], "ledger_id": s["ledger_id"], "cause": cause, "note": note})


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    cmd = a[0] if a else "status"
    doc = load_binding()
    if doc is None:
        print("no binding contract")
        return 2
    if cmd == "status":
        for b in doc["bindings"]:
            print(json.dumps(status(b), indent=1, default=str))
        return 0
    if cmd == "apply-disposition":
        r = apply_disposition()
        print(r.status, r.reason)
        return 0 if r.status == "APPLIED" else 1
    if cmd == "record-route-event" and len(a) >= 3:
        print(json.dumps(record_route_event(a[1], a[2]), indent=1))
        return 0
    print("usage: status | apply-disposition | record-route-event CAUSE NOTE")
    return 2


if __name__ == "__main__":
    sys.exit(main())
