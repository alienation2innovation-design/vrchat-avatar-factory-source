"""Finish status: is a candidate TECHNICALLY COMPLETE for Gary's review?  Derived from the defect inventory (factory/avatar/defect_inventory.py), never from prose, a pointer's hand-written list or a green build.

    TECHNICAL_COMPLETE_FOR_REVIEW  every authorized `kind: technical` defect is `closed` with closure evidence bound to THIS candidate's bytes; only aesthetic choices and runtime-unverified items remain, and they are listed
    NOT_COMPLETE                   at least one technical defect is open / unattempted / attempted / blocked / needs_gary / accepted-limitation / superseded-only / carried-forward; the list names each with its evidence
    UNKNOWN                        no defect inventory exists for the product: nothing is claimed (absence of a list is not an empty list)

`diagnostic` is a separate, always-available state: a Build & Test of the exact candidate for diagnosis is not completion and is not changed by anything here; the HUMAN_TEST_READY gate (factory/avatar/humantest.py) is untouched.
Three failed attempts on one defect add 'causal reassessment or a different supported method required'; they are never completion.  A blocked defect is reported as blocked, with its authority citation, not as done."""
from __future__ import annotations

import json
import hashlib
import importlib
from pathlib import Path

from factory.avatar import coverage as CV
from factory.avatar import defect_inventory as DI

COMPLETE = "TECHNICAL_COMPLETE_FOR_REVIEW"
NOT_COMPLETE = "NOT_COMPLETE"
UNKNOWN = "UNKNOWN"
DIAGNOSTIC_ONLY = "DIAGNOSTIC_ONLY"
MAX_FAILED = 3
REASSESS = "causal reassessment or a different supported method required"


def _pointer(repo, product, tag):
    p = Path(repo) / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except ValueError:
        return {}


def finish_status(repo, product, candidate_sha256, tag=None):
    """The finish state of one exact candidate (see the module docstring).  Returns {state, diagnostic, candidate_sha256, technical_open[], aesthetic_choices[], runtime_unverified[], reasons[]}."""
    out = {"state": UNKNOWN, "diagnostic": DIAGNOSTIC_ONLY, "product": product, "candidate_sha256": candidate_sha256, "technical_open": [], "aesthetic_choices": [], "runtime_unverified": [], "reasons": [], "next_actions": []}
    if not DI.RC._sha(candidate_sha256):
        out["reasons"].append("candidate_sha256 (64 hex) is required: completion is bound to the exact bytes")
        return out
    if tag:
        out["runtime_unverified"] = list(_pointer(repo, product, tag).get("runtime_unverified") or [])
    inv = DI.inventory(repo, product, candidate_sha256=candidate_sha256, runtime_subject=("%s-ship-%s" % (product, tag)) if tag else None)
    if not inv["present"]:
        out["reasons"].append("no defect inventory exists for %s (contracts/pipeline/defect-records.jsonl holds no af-defect-record/2 rows): completion is UNKNOWN, not clean" % product)
        return out
    for d in inv["defects"]:
        row = {"defect_id": d["defect_id"], "status": d["status"], "kind": d["kind"], "component": d["component"], "region": d["region"], "symptom": d["symptom"], "owner": d["owner"], "dependencies": d["dependencies"],
               "closure_criterion": d["closure_criterion"], "failed_attempts": d["failed_attempts"], "disposition": d["disposition"], "ignored": d["ignored"]}
        if d["kind"] == "aesthetic_choice":
            out["aesthetic_choices"].append(row)
            continue
        if d["status"] == "closed" and d["candidate_sha256"] == candidate_sha256:
            continue
        if d["status"] == "withdrawn":
            out.setdefault("withdrawn", []).append({"defect_id": d["defect_id"], "replaced_by": d.get("withdrawn_by")})
            continue
        out["technical_open"].append(row)
        out["next_actions"].append(_next_action(d, inv["defects"]))
        why = d["status"]
        if d["status"] == "superseded":
            why = "closed on a predecessor only; closure evidence bound to this candidate is required"
        elif d["status"] in ("blocked", "needs_gary", "accepted-limitation"):
            why = "%s (%s)" % (d["status"], (d["disposition"] or {}).get("authority", {}).get("citation", "no citation"))
        out["reasons"].append("%s: %s" % (d["defect_id"], why))
        if d["carried_forward_required"]:
            out["reasons"].append("%s: observed on a superseded candidate; re-measure or close it on this candidate" % d["defect_id"])
        if d["failed_attempts"] >= MAX_FAILED:
            out["reasons"].append("%s: %d failed attempts: %s" % (d["defect_id"], d["failed_attempts"], REASSESS))
    # obligation-specific coverage: closing a defect never covers a component; a missing inspection/measurement/build is UNVERIFIED and blocks technical readiness.  Gary's approval and client/headset checks are NOT obligations here.
    conf_sha = None
    if tag:                                                                           # the candidate's OWN Unity configuration (its project's tpose-skeleton.json): same blend, different Avatar reference is a different thing to inspect
        from factory.avatar import capture_chain as CC
        import os
        canonical = Path(os.environ.get("AF_CANONICAL_ROOT", "C:/Projects/vrchat-avatar-factory"))
        conf_sha = CC.configuration_sha256(canonical / "builds" / "_unity" / ("%s-ship-%s" % (product, tag)))
    comp = CV.components(repo, product)
    configuration = None
    if tag and comp:                                                                  # audit 2026-11-05: every kind of Unity-derived evidence is bound to the Unity assets it depends on (a product that declares parts opts in)
        configuration = CC.assembly_binding(CC.assembly_identity(canonical / "builds" / "_unity" / ("%s-ship-%s" % (product, tag)), (comp.get("unity") or {}).get("asset_root", "Assets/LordZ")))
        out["unity_assembly"] = configuration
    cov = CV.status(repo, product, candidate_sha256, conf_sha, configuration)
    out["coverage"] = cov
    out["waiting_human"] = cov["waiting_human"]
    for u in cov["unverified"]:
        out["reasons"].append("UNVERIFIED:%s: %s" % (u["id"], u["why"]))
        out["next_actions"].append({"action": COVERAGE_ACTION.get(u["kind"], "MEASURE"), "defect_id": None, "obligation": u["id"], "item": u["item"], "kind": u["kind"], "lineage": None, "owner": "Lead",
                                    "unresolved_dependencies": [], "tried_methods": [], "evidence_problems": [u["why"]], "criterion": {"text": "evidence of kind %s for %s on this candidate" % (u["kind"], u["item"])}})
    # region mechanics (Gary, 2026-11-12): each recorded region's mechanical status is computed from its own avatar's evidence.  A FAILED evidence class or a dishonest record blocks technical
    # completion; a plain verification gap is listed (action VERIFY) and never asks for a rebuild.  Visual approval and runtime verification stay separate.
    from factory.avatar import region_mechanics as RM
    rm = RM.product_status(repo, product, candidate_sha256)
    out["region_mechanics"] = {r: {"overall": s["overall"], "classes": s.get("classes", {}), "gaps": s.get("gaps", []), "failed": s.get("failed", []), "integrity_problems": s.get("integrity_problems", []), "action": s.get("action")}
                               for r, s in rm["regions"].items()}
    out["region_mechanics_coverage"] = {"coverage": rm.get("coverage"), "required_regions": rm.get("required_regions"), "coverage_gap": rm.get("coverage_gap")}
    rm_block = RM.completion_reasons(repo, product, candidate_sha256, snapshot=rm)
    out["reasons"].extend(rm_block)
    # These are exact-candidate evidence obligations for the coordinating Lead.
    # No registered worker verifies them, so exposing the work must not dispatch
    # an unsupported action or turn missing evidence into an engineering loop.
    if rm.get("coverage_gap"):
        out["next_actions"].append({"action": "DECLARE_ANATOMY_COVERAGE", "defect_id": None, "obligation": "region-mechanics|anatomy",
                                    "product": product, "candidate_sha256": candidate_sha256, "owner": "Lead", "dispatchable": False,
                                    "unresolved_dependencies": [], "tried_methods": [], "evidence_problems": [rm["coverage_gap"]],
                                    "criterion": {"text": "Declare this avatar's own required anatomy in contracts/anatomy/%s.json, then derive region coverage for this candidate" % product}})
    for region, s in rm["regions"].items():
        if s["overall"] == RM.VERIFIED:
            continue
        out["next_actions"].append({"action": "VERIFY_REGION_MECHANICS", "defect_id": None, "obligation": "region-mechanics|%s" % region,
                                    "product": product, "candidate_sha256": candidate_sha256, "region": region, "owner": "Lead", "dispatchable": False,
                                    "unresolved_dependencies": [], "tried_methods": [],
                                    "evidence_problems": list(s.get("integrity_problems") or []) + list(s.get("failed") or []) + list(s.get("gaps") or []),
                                    "criterion": {"text": "Verify %s mechanics on this exact candidate using its anatomy, motion, deformation and export evidence; retain successful repairs and record unresolved defects" % region}})
    out["state"] = NOT_COMPLETE if (out["technical_open"] or cov["unverified"] or rm_block) else COMPLETE
    if comp:                                                                          # the derived per-part checklist: what each part has, lacks and waits on (never a stored state)
        out["components"] = CV.component_status(repo, product, candidate_sha256, cov=cov, finish=out, configuration=configuration)
    return out


COVERAGE_ACTION = {"appearance": "INSPECT", "build": "BUILD"}


def _next_action(defect, defects):
    """Technical incompleteness is work for the Lead, not an implicit new approval request."""
    by_id = {d["defect_id"]: d for d in defects if d["lineage"] == defect["lineage"]}
    unresolved = [dep for dep in defect["dependencies"] if dep not in by_id or by_id[dep]["status"] != "closed"]
    attempts = defect["attempts"]
    if (defect.get("closure_criterion") or {}).get("requires_runtime_evidence"):
        # Seen by a person wearing the avatar.  No registered worker can produce that evidence, the cause may be unknown, and a repair prepared from a guess is not
        # authorized by the defect existing: this is the Lead's obligation, never a dispatched task and never an engineering retry.
        rt = defect.get("runtime") or {}
        return {"action": "OBTAIN_RUNTIME_EVIDENCE", "defect_id": defect["defect_id"], "lineage": defect["lineage"], "owner": defect["owner"], "dispatchable": False,
                "unresolved_dependencies": unresolved, "tried_methods": list(dict.fromkeys(a["method"] for a in attempts)), "evidence_problems": defect["ignored"],
                "criterion": defect["closure_criterion"], "authority": defect["authority"], "observed_on": rt.get("observed_on"), "unknown_causes": rt.get("unknown_causes") or [],
                "rejected_methods": rt.get("rejected_methods") or [], "carry_forward": rt.get("carry_forward") or [], "evidence_needed": rt.get("evidence_needed") or [],
                "closes_only_with": "a recorded non-diagnostic worn PASS of the avatar being asked about; never a declaration, a measurement or an Editor pose"}
    action = "PREPARE_REPAIR"
    if defect["status"] in ("blocked", "needs_gary", "accepted-limitation"):
        action = "RESOLVE_RECORDED_DISPOSITION"
    elif unresolved:
        action = "RESOLVE_DEPENDENCIES"
    elif defect["ignored"]:
        action = "VERIFY_EXISTING_EVIDENCE"
    elif attempts and attempts[-1].get("outcome") == "unverified":
        action = "VERIFY_REPAIR"
    elif attempts:
        action = "REASSESS_REPAIR"
    return {"action": action, "defect_id": defect["defect_id"], "lineage": defect["lineage"],
            "owner": defect["owner"], "unresolved_dependencies": unresolved,
            "tried_methods": list(dict.fromkeys(a["method"] for a in attempts)),
            "evidence_problems": defect["ignored"],
            "criterion": defect["closure_criterion"], "authority": defect["authority"],
            "execution_command": "af-avatar finish-repair <avatar-id> --job <prepared-job.json>"}


def _require_holder(repo):
    """Every entry into the repair executor (this module's run_repair / record_repair_result, reached from the operations layer, the af-avatar CLI and the mission's
    handlers) is refused while an ownership transfer is pending or when the caller's interface is not the declared holder of writable ownership."""
    from factory.ops import ownership as OWN
    from tools.af import mission as MI
    t = MI.transfer_pending(repo)
    if t:
        raise PermissionError("%s: nothing is launched or recorded until it is recovered explicitly" % MI._transfer_words(t))
    why = OWN.holder_problem(repo)
    if why:
        raise PermissionError(why)


def _bound_defect(root, product, lineage, defect_id, candidate_sha256):
    """(defect, every defect of the inventory) when product / lineage / defect_id name a recorded TECHNICAL defect that is still open and whose recorded subject is this candidate
    or one of its recorded ancestors.  Raises ValueError naming what does not hold.  The ONE statement of "this job is bound to a recorded technical defect"."""
    inv = DI.inventory(root, product, lineage, candidate_sha256)
    defect = next((d for d in inv["defects"] if d["defect_id"] == defect_id), None)
    if not defect or defect["kind"] != "technical":
        raise ValueError("no matching technical defect for this product and lineage")
    subjects = {e["candidate_sha256"] for e in DI._jsonl(root / DI.RC.STORE)
                if e.get("schema") == DI.RC.SCHEMA_V2 and e.get("event") == "open"
                and e.get("product") == product and e.get("lineage") == lineage and e.get("defect_id") == defect_id}
    ancestors = DI.predecessors(root, product, candidate_sha256)
    if not subjects.intersection({candidate_sha256, *ancestors}):
        raise ValueError("input is neither a recorded subject nor a recorded descendant of this defect")
    if defect["status"] not in ("open", "unattempted", "attempted", "superseded"):
        raise ValueError("defect is closed or has an unresolved recorded disposition")
    return defect, inv["defects"]


def defect_binding_problem(repo, product, lineage, defect_id, candidate_sha256):
    """None when a writer job is bound to a recorded technical defect exactly as run_repair requires (_bound_defect); otherwise why it is not.  Anything that cannot be
    validated (a missing field, an unreadable store) is "not bound".  Read by tools.phase.preservation_gate.preflight to choose the reference-package stage of a writer."""
    for name, value in (("product", product), ("lineage", lineage), ("defect_id", defect_id)):
        if not isinstance(value, str) or not value.strip():
            return "the job names no %s" % name
    if not DI.RC._sha(candidate_sha256):
        return "the job names no valid candidate hash"
    try:
        _bound_defect(Path(repo), product, lineage, defect_id, candidate_sha256)
    except Exception as exc:  # noqa: BLE001 - whatever stops the validation, the job is not shown to be bound
        return str(exc) or type(exc).__name__
    return None


def run_repair(repo, job):
    """Execute one prepared, candidate-bound repair.  EVERY caller enters here: the operations layer, the af-avatar CLI and the mission's handlers.

    Before anything else it takes the LAUNCH STEP (factory.ops.ownership.register_launch): inside the mission's owner lock, the authority check (no transfer
    pending, the caller's interface is the declared holder, the operation was not explicitly resolved) and a durable launch registration are one step.  A holder
    check followed by a launch was a race: a handover could complete in between and the old holder still launched (Codex review, 2026-11-06).  Now either the
    registration exists and a handover refuses until this job's outcome is recorded, or the handover completed and this step refuses.  A caller that already
    took the step for this operation in this process (the operations layer) is not asked twice.  The registration ends with a recorded outcome."""
    root = Path(repo)
    if not isinstance(job, dict) or not isinstance(job.get("product"), str) or not job["product"].strip():
        _require_holder(root)
        return _run_repair_registered(root, job)                         # malformed: the validation below refuses it before anything could start
    done = _launch_step(root, job)
    try:
        return _run_repair_registered(root, job)
    finally:
        done()


def _launch_step(root, job):
    import os  # noqa: F401
    from factory.ops import jobs as J, ownership as OWN
    product = job["product"]
    spec = job.get("spec") if isinstance(job.get("spec"), dict) else {}
    report = Path(spec.get("report") or "report.json")
    receipt = (report if report.is_absolute() else root / report).with_suffix(".execution.json")
    op_id = J.repair_identity(job)
    if not OWN.registered_by_this_process(root, product, op_id):
        why = OWN.register_launch(root, product, op_id, epoch=None, receipt=receipt, label="finish:%s:%s" % (product, job.get("defect_id")))
        if why:
            raise PermissionError(why[1])
    return lambda: OWN.settle_launch(root, product, op_id, receipt)


def _run_repair_registered(repo, job):
    """Execute one prepared, candidate-bound repair via the shared registered writer.

    A job supplies the diagnosed method and its region parameters; this function never
    guesses them from a symptom. It appends an unverified/failed attempt to the existing
    store. A successful writer is work to VERIFY, never closure or visual approval.
    """
    root = Path(repo)
    if not isinstance(job, dict) or job.get("schema") != "af-finish-repair/1":
        raise ValueError("a prepared af-finish-repair/1 job is required")
    for name in ("product", "lineage", "defect_id", "candidate_sha256", "item_class", "defect_kind", "method"):
        if not isinstance(job.get(name), str) or not job[name].strip():
            raise ValueError("repair job requires %s" % name)
    if not DI.RC._sha(job["candidate_sha256"]):
        raise ValueError("repair job requires a valid candidate hash")
    defect, all_defects = _bound_defect(root, job["product"], job["lineage"], job["defect_id"], job["candidate_sha256"])
    action = _next_action(defect, all_defects)
    if action["unresolved_dependencies"]:
        raise ValueError("unresolved dependencies: %s" % action["unresolved_dependencies"])
    policy = json.loads((root / "contracts/pipeline/repair-methods.json").read_text(encoding="utf-8"))
    fp = repair_fingerprint(root, job, policy)
    if fp in {a.get("fingerprint") for a in defect["attempts"]}:
        raise ValueError("an IDENTICAL attempt (same method, parameters, input bytes, hypothesis revision and implementation) was already executed; revise the hypothesis or the implementation, or verify its result")
    if job["method"] in action["tried_methods"] and not str(job.get("hypothesis_rev", "")).strip():
        raise ValueError("this method was already tried on this defect: a repeat names a revised hypothesis (hypothesis_rev) or carries a revised implementation; attempt budgets carry over")
    cls = policy.get(job["item_class"], {})
    allowed = cls.get("allowed", {})
    methods = allowed.get(job["defect_kind"], []) + allowed.get("*", [])
    if job["method"] not in methods or job["method"] in cls.get("forbidden", []):
        raise ValueError("method is not allowed for the declared item class and defect")
    ok, why = DI.RC.executable(policy, job["method"])
    if not ok or not isinstance(policy.get("implemented", {}).get(job["method"]), str):
        raise ValueError("IMPLEMENT_REPAIR: %s" % why)
    spec = job.get("spec")
    if not isinstance(spec, dict) or not all(spec.get(k) for k in ("blend", "report")) or not any(spec.get(k) for k in ("out_blend", "out_atlas", "out_normal")):
        raise ValueError("repair spec requires blend, report and a new output (out_blend, or out_atlas / out_normal for a texture-only writer)")
    from factory.avatar import region_mechanics as RM
    scope_why = RM.writer_gate_problems(root, job)                    # retained regions of this exact candidate: no declared region / scope / dependencies, no launch
    if scope_why:
        raise ValueError("PRESERVATION_SCOPE_REQUIRED: " + "; ".join(scope_why))
    from factory.avatar import reference_package as RP
    # A job that can alter appearance needs its region's reference package.  Whether it can is derived from the writer's registered class, the declared mutable_scope and the
    # outputs, not from a purpose label; this job is bound to a recorded technical defect (validated above), so without an authoring purpose or a target its stage is scoped_repair.
    ref_why = RP.writer_gate_problems(root, job.get("product"), job.get("candidate_sha256"), job.get("region_change"), writer_class=_writer_class(root, policy["implemented"][job["method"]]),
                                      mutable_scope=spec.get("mutable_scope"), texture_output=bool(spec.get("out_atlas") or spec.get("out_normal")), defect_bound=True)
    if ref_why:
        raise ValueError("REFERENCE_PACKAGE_REQUIRED: " + "; ".join(ref_why))
    identity = {k: job[k] for k in ("product", "lineage", "defect_id", "candidate_sha256")}
    identity["component"] = defect["component"]
    for key, value in identity.items():
        if key in spec and spec[key] != value:
            raise ValueError("writer spec conflicts with repair %s" % key)
    # Keep identity first: legacy plan/authority guards scan a bounded prefix.
    spec = {**identity, **spec}
    if isinstance(job.get("region_change"), dict):                    # the registered runner's preflight (preservation gate) reads the declaration from the spec: it must be the job's
        if "region_change" in spec and spec["region_change"] != job["region_change"]:
            raise ValueError("writer spec conflicts with repair region_change")
        spec["region_change"] = job["region_change"]
    source = Path(spec["blend"])
    source = source if source.is_absolute() else root / source
    if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != job["candidate_sha256"]:
        raise ValueError("input candidate bytes do not match the repair job")
    # Bind the immutable job before launching. Existing writer authority and capacity
    # checks still run in the executor; dispatch does not create their receipts.
    report = Path(spec["report"])
    report = report if report.is_absolute() else root / report
    receipt = report.with_suffix(".execution.json")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump({"state": "PREPARED", "job": job}, fh, indent=2)
    module, function = policy["implemented"][job["method"]].split(":")
    try:
        result = getattr(importlib.import_module(module), function)(spec, label="finish:%s:%s" % (job["product"], job["defect_id"]), repo_root=root)
    except Exception as exc:
        # A refusal is not a completed attempt. Keep the receipt for diagnosis and
        # propagate it: never keep launching while the writer gate says no.
        receipt.write_text(json.dumps({"state": "REFUSED", "job": job, "reason": str(exc)}, indent=2), encoding="utf-8")
        raise
    return _record_result(root, job, spec, defect, policy, fp, result, receipt)


def _writer_class(root, implemented):
    """the writer-gate class of the script a method launches ("module:function" -> tools.phase.finish_methods.writer_script -> contracts/pipeline/writer-gate.json), or None when
    it cannot be read.  None is treated as "can alter appearance" by the reference-package gate."""
    try:
        from tools.phase import writer_gate as WG
        module, function = implemented.split(":")
        script = getattr(importlib.import_module(module), "writer_script")(function)
        return (WG.classify(root / script, root) or {}).get("class") if script else None
    except Exception:  # noqa: BLE001 - an unreadable registry or method is an unknown class, never a harmless one
        return None


def _record_result(root, job, spec, defect, policy, fp, result, receipt):
    """Record what a writer did: the final receipt and the attempt in the defect store.  The ONE place both happen (run_repair, and reconcile_repair for a dispatch that died before it got here)."""
    output = Path(spec.get("out_blend") or spec.get("out_atlas") or spec["out_normal"])          # the repaired bytes: the blend, or the PNG of a texture-only writer
    output = output if output.is_absolute() else root / output
    output_sha = hashlib.sha256(output.read_bytes()).hexdigest() if output.is_file() else None
    from factory.avatar import region_mechanics as RM
    pres = []
    if result["returncode"] == 0:
        pres = RM.preservation_record_problems(root, job, output)        # region records protect this candidate: the preservation gate's OWN record (from snapshots, never the writer's report) must show the run kept them
        result["preservation_problems"] = pres
    result.update(state=("PRESERVATION_NOT_PROVEN" if pres else "AWAITING_VERIFICATION") if result["returncode"] == 0 else "REPAIR_FAILED",
                  product=job["product"], lineage=job["lineage"], defect_id=job["defect_id"],
                  candidate_sha256=job["candidate_sha256"], output_sha256=output_sha, output_path=str(output))
    receipt.write_text(json.dumps({"job": job, **result}, indent=2), encoding="utf-8")
    DI.RC.append_event({"event": "attempt", "product": job["product"], "lineage": job["lineage"],
        "component": defect["component"], "defect_id": job["defect_id"], "candidate_sha256": job["candidate_sha256"],
        "attempt": {"method": job["method"], "writer": policy["implemented"][job["method"]],
            "outcome": "unverified" if (result["returncode"] == 0 and not pres) else "failed", "fingerprint": fp, "hypothesis_rev": str(job.get("hypothesis_rev", "")),
            "output_sha256": output_sha, "evidence": [{"path": str(receipt), "sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}]}}, repo=root)
    return result


STARTING_GRACE_S = 120.0
SETTLE_S = 10.0


def reconcile_repair(repo, receipt_path, *, adopt=False, holders=None, now=None):
    """What a repair whose receipt still says PREPARED actually did, judged from what it left behind -- and, with `adopt`, the completion of its record.  It NEVER launches a writer.

    run_repair writes PREPARED, runs the writer, then records the result.  A dispatcher that dies in between leaves PREPARED for ever (the receipt is created exclusively, so the job cannot be
    dispatched again).  This reads the same things run_writer checks after a run -- the unchanged input, the declared outputs, the writer's report and its `invariants` block -- plus the two
    records that say whether a writer is or was running: the Blender queue (blender_lock.holders, label finish:<product>:<defect>) and, for a part-gated product, `<out>.preservation.json`,
    which the queue's postflight writes only after the process exited 0.  Returns {state, recorded, job, missing[], problems[], waiting_on, ...}:
      <a final state>        the receipt already records REFUSED / AWAITING_VERIFICATION / REPAIR_FAILED: returned as recorded
      RUNNING                the queue holds this job
      STARTING               prepared less than STARTING_GRACE_S ago and nothing is there yet: the dispatcher may still be on its way to the queue
      QUEUED                 not complete, and another Blender job holds the capacity-one queue: this one may be waiting behind it
      FINISHING              everything is present and the newest artifact is younger than SETTLE_S: a live dispatcher would be recording it right now
      COMPLETED_UNRECORDED   the writer finished and everything a recorded success needs is present (adopt -> AWAITING_VERIFICATION and an `unverified` attempt, exactly as run_repair records)
      REJECTED_UNRECORDED    the writer finished and its own report or the gate's record says it failed (adopt -> REPAIR_FAILED and a `failed` attempt)
      INTERRUPTED            not running and incomplete: `missing` names exactly what is absent.  Nothing is recorded (no attempt was completed) and nothing is relaunched; another attempt is a NEW prepared job
      RECONCILING            another caller is adopting this job right now"""
    import os
    import time
    root, receipt = Path(repo), Path(receipt_path)
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    job = doc.get("job") or {}
    if doc.get("state") != "PREPARED":
        return {**doc, "recorded": True}
    spec = job.get("spec") or {}
    at = lambda p: Path(p) if Path(p).is_absolute() else root / p
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if holders is None:                                                                # read only now: a receipt with a final state never touches the queue registry
        from factory.avatar import blender_lock as BL
        holders = BL.holders(root)
    elif callable(holders):
        holders = holders()
    label = "finish:%s:%s" % (job.get("product"), job.get("defect_id"))
    out = {"state": None, "recorded": False, "job": job, "missing": [], "problems": [], "waiting_on": None}
    mine = [h for h in holders if h.get("label") == label]
    if mine:
        return {**out, "state": "RUNNING", "waiting_on": "%s (pid %s)" % (label, mine[0].get("blender_pid"))}
    missing, problems = out["missing"], out["problems"]
    source = at(spec.get("blend") or "")
    if not spec.get("blend") or not source.is_file():
        missing.append("the input candidate %s" % spec.get("blend"))
    elif sha(source) != job.get("candidate_sha256"):
        problems.append("repair changed its input candidate")
    outputs = [at(spec[k]) for k in ("out_blend", "out_atlas", "out_normal") if spec.get(k)]
    missing += ["the declared output %s" % p for p in outputs if not p.is_file() or p.stat().st_size == 0]
    report_path, report = at(spec.get("report") or "report.json"), None
    if not report_path.is_file():
        missing.append("the writer's report %s" % report_path)
    else:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            problems.append("invalid report: %s" % exc)
        if not isinstance(report, dict) or not isinstance(report.get("invariants"), dict) or report["invariants"].get("ok") is not True:
            problems.append("writer has no passing invariant report")
    proven = None
    blend_out = at(spec["out_blend"]) if spec.get("out_blend") else None
    if blend_out is not None and blend_out.is_file() and source.is_file():
        rec_path, rec = Path(str(blend_out) + ".preservation.json"), None
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else None
        except ValueError:
            problems.append("the preservation record %s cannot be read" % rec_path)
        if isinstance(rec, dict):
            if (rec.get("input") or {}).get("sha256") != job.get("candidate_sha256") or (rec.get("output") or {}).get("sha256") != sha(blend_out):
                problems.append("the preservation record beside the output is for other bytes")
            elif rec.get("ok") is not True:
                problems += [str(x) for x in rec.get("problems") or ["the preservation record is not ok"]]
            else:
                proven = str(rec_path)
        elif rec is None and not rec_path.is_file() and _part_gated(root, job.get("product"), job.get("candidate_sha256")):
            missing.append("the preservation record %s (the queue's postflight did not finish, so nothing shows that the writer exited 0 or what it changed)" % rec_path)
    if missing:
        age = (now if now is not None else time.time()) - receipt.stat().st_mtime
        if not any(p.exists() for p in outputs + [report_path]) and age < STARTING_GRACE_S:
            return {**out, "state": "STARTING"}
        if holders:
            return {**out, "state": "QUEUED", "waiting_on": "; ".join("%s (pid %s)" % (h.get("label"), h.get("blender_pid")) for h in holders)}
        return {**out, "state": "INTERRUPTED"}
    newest = max(p.stat().st_mtime for p in outputs + [report_path] + ([Path(proven)] if proven else []))
    if (now if now is not None else time.time()) - newest < SETTLE_S:                     # the dispatcher may be alive and about to record this itself: wait, never record it twice
        return {**out, "state": "FINISHING"}
    if not adopt:
        return {**out, "state": "REJECTED_UNRECORDED" if problems else "COMPLETED_UNRECORDED", "exit_zero_proven_by": proven}
    lock = Path(str(receipt) + ".reconciling")
    try:
        os.close(os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY))                # one adopter: the attempt is recorded once
    except FileExistsError:
        return {**out, "state": "RECONCILING"}
    try:
        again = json.loads(receipt.read_text(encoding="utf-8"))
        if again.get("state") != "PREPARED":
            return {**again, "recorded": True}
        inv = DI.inventory(root, job["product"], job["lineage"], job["candidate_sha256"])
        defect = next(d for d in inv["defects"] if d["defect_id"] == job["defect_id"])
        policy = json.loads((root / "contracts/pipeline/repair-methods.json").read_text(encoding="utf-8"))
        result = {"returncode": 1 if problems else 0, "problems": list(problems), "report_binding": "HOST_OBSERVED_AFTER_INTERRUPTION", "verification": "NOT_ESTABLISHED",
                  "input_sha256": job["candidate_sha256"], "report_path": str(report_path), "report": report,
                  "outputs": [{"path": str(p), "sha256": sha(p)} for p in [report_path] + outputs],
                  "reconciled": {"how": "the dispatcher ended after the writer finished and before its result was recorded; adopted from the writer's own artifacts, no writer was started",
                                 "exit_status_observed": False, "exit_zero_proven_by": proven}}
        return {**_record_result(root, job, spec, defect, policy, repair_fingerprint(root, job, policy), result, receipt), "recorded": True}
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def _part_gated(root, product, candidate_sha256):
    """True when the preservation gate applied to a writer on this input: the product declares parts and the input is a retained candidate with a pinned membership (read from the snapshot the
    gate's own preflight cached; nothing is launched).  Unknown (no cached snapshot for a part-declaring product) counts as gated: a missing proof is reported, never assumed away."""
    from tools.phase import component_digest as CD, component_membership as CM, preservation_gate as PG
    try:
        if not product or PG.declaration(root, product) is None:
            return False
    except PG.DeclarationInvalid:
        return True                                                    # a damaged declaration is not "no parts": the missing proof is reported, never assumed away
    base = PG.snapshot_dir(root) / str(candidate_sha256)
    if not (base.with_suffix(".json").is_file() and base.with_suffix(".npz").is_file()):
        return True
    try:
        return CM.for_snapshot(root, product, CD.load(base)) is not None
    except Exception:  # noqa: BLE001
        return True


def repair_fingerprint(repo, job, policy):
    """Identity of an ATTEMPT: method + explicit parameters (output/report paths excluded) + input candidate bytes + the hypothesis revision + a digest of the implementation that will run.  A repeat with any of these revised is a different attempt;
    the SAME method name alone is not what is refused."""
    spec = {k: v for k, v in (job.get("spec") or {}).items() if k not in ("out_blend", "report", "out_atlas", "out_normal", "derivation", "blend")}
    impl = (policy.get("implemented") or {}).get(job["method"])
    digest = ""
    try:
        mod = importlib.import_module(impl.split(":")[0])
        digest = hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
        writer = getattr(mod, "WRITER_SCRIPTS", {}).get(job["method"])
        if writer:
            digest += hashlib.sha256((Path(repo) / writer).read_bytes()).hexdigest()
    except Exception:                                                                       # noqa: BLE001
        digest = "unresolved"
    body = json.dumps({"method": job["method"], "spec": spec, "candidate": job["candidate_sha256"], "hypothesis_rev": str(job.get("hypothesis_rev", "")), "implementation": digest}, sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def record_repair_result(repo, event):
    """Validate a technical closure and append it INSIDE the mission's owner lock, after the authority check: recording is a state change, so it is refused for a caller
    that is not the declared holder and it cannot interleave with a handover (the handover waits for the lock, or finds it held and refuses)."""
    from factory.ops import ownership as OWN
    product = event.get("product") if isinstance(event, dict) else None
    if not isinstance(product, str) or not product.strip():
        _require_holder(repo)
        return _record_repair_result_checked(repo, event)
    box = {}
    why = OWN.under_authority(repo, product, None, lambda: box.update(result=_record_repair_result_checked(repo, event)))
    if why:
        raise PermissionError(why[1])
    return box["result"]


def _record_repair_result_checked(repo, event):
    """Validate a technical closure before appending it; never manufacture a verdict."""
    if not isinstance(event, dict) or event.get("event") != "closure":
        raise ValueError("a defect closure event with bound measurement evidence is required")
    DI.RC.validate_event(event, repo)
    rows = [r for r in DI._jsonl(Path(repo) / DI.RC.STORE)
            if r.get("schema") == DI.RC.SCHEMA_V2 and r.get("event") == "open"
            and all(r.get(k) == event[k] for k in ("product", "lineage", "component", "defect_id"))]
    if not rows or rows[-1].get("kind") != "technical":
        raise ValueError("no matching technical defect; aesthetic approval is not a repair result")
    related = {event["candidate_sha256"], *DI.predecessors(repo, event["product"], event["candidate_sha256"])}
    if not any(r["candidate_sha256"] in related for r in rows):
        raise ValueError("closure candidate is not a recorded subject or descendant")
    measured, problems = DI.closure_measurements(rows[-1], event, event["candidate_sha256"], repo)
    if problems:
        raise ValueError("; ".join(problems))
    row = DI.RC.append_event(event, repo=repo)
    return {"state": "DEFECT_VERIFIED", "defect_id": event["defect_id"], "candidate_sha256": event["candidate_sha256"],
            "measured": measured, "event_id": row["id"], "approval": "NOT_GRANTED"}


def resolve_candidate(repo, manifest):
    """(product, tag, candidate_sha256) of a ship manifest through its provenance.master_pointer (avatar-projects/<product>/ship/SHIP-CANDIDATE-<tag>.json)."""
    target = ((manifest.get("provenance") or {}).get("master_pointer") or "").replace("\\", "/")
    parts = target.split("/")
    if len(parts) < 4 or parts[0] != "avatar-projects" or not parts[-1].startswith("SHIP-CANDIDATE-"):
        raise ValueError("the manifest names no SHIP-CANDIDATE pointer (provenance.master_pointer = %r)" % target)
    ptr = json.loads((Path(repo) / target).read_text(encoding="utf-8"))
    return parts[1], parts[-1][len("SHIP-CANDIDATE-"):-len(".json")], ptr.get("current_sha256")
