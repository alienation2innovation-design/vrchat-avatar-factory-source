"""The factory operations.  Each one CALLS an existing production function and shapes its answer into the envelope (factory/ops/envelope.py); none decides policy, schedules work or stores a result.

    context               the current avatar / region context         factory.ops.context.get_context (W2), else learning.current_candidate + finish.finish_status
    inspect               captures of a region, declared pose set     AFCapture.Run through tools.runtime_probe.unity_run.run_project_job; bound candidate -> export -> capture
    finish-repair         execute a prepared registered repair        factory.avatar.finish.run_repair, and nothing else (the job carries mutable_scope)
    preservation-verify   what changed between a parent and a successor   tools.phase.component_digest.compare + regional_authority.preservation_problems on the cached snapshots
    preview-open          open the verified preview (best effort)     tools.phase.ship_finish_chain.publish_verified_preview
    job-status | job-resume | job-cancel   a job found by its operation id or request id in the executor's own records (factory/ops/jobs.py)

What this layer adds is ORDER and WORDS, never authority.  ORDER: every request is first RECONCILED against the record its executor already wrote (a repair's receipt, a capture's marker and
run manifest) -- a duplicate, a request repeated after a lost connection and a request repeated after a dead worker all find the same job, and nothing is launched while that job is running,
finished or adoptable.  Then capacity (ship_finish_chain.capacity_preflight) and the host's real holders (the Blender queue, the Unity lease) are checked, and a replaced owner is fenced
(tools.af.mission.fence).  WORDS: an existing gate's refusal is returned in the gate's own words under one closed category.
The operation identity lives in those existing records (jobs.py); this layer keeps no ledger and no index.
`B` holds the application boundaries.  Tests replace its attributes, or stub the application underneath the real launchers; no test starts Blender, Unity or a worker."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from factory.ops import envelope as E
from factory.ops import jobs as J
from factory.ops.registry import Arg, register

LIVE_UNMET = "a capture or a preview is not a live inspection: the interactive review of the exact candidate in the Unity Editor is still required and still unmet"
NOT_APPROVAL = "this is not verification of the repair, visual approval or a runtime result"
SETS = {"wrist": ("wrist", "poses"), "fingers": ("fingers", "poses"), "head": ("head", "head_motion_poses")}          # AFCapture -afPoseFocus mode, tools.phase.pose_spec function
ACTION_OP = {"INSPECT": "inspect", "PREPARE_REPAIR": "finish-repair", "REASSESS_REPAIR": "finish-repair", "VERIFY_REPAIR": "preservation-verify", "VERIFY_EXISTING_EVIDENCE": "preservation-verify"}
# an existing gate's words -> the closed category they belong to (first match; anything else a gate says is POLICY_REFUSED)
REFUSAL_WORDS = (("WRONG_CANDIDATE", ("input candidate bytes do not match", "neither a recorded subject nor a recorded descendant", "valid candidate hash", "does not name the selected avatar's current candidate")),
                 ("UNSUPPORTED", ("IMPLEMENT_REPAIR", "the method is not executable")),
                 ("LEASE_HELD", ("Blender busy after",)),
                 ("MISSING_SOURCE", ("no matching technical defect",)))
REJECTED_WORDS = ("outside the authorized scope", "the job did not name", "no scope authorizes", "was removed", "new vertices", "changed its input candidate", "invariant", "preservation record")

# Which operations can be resumed or cancelled, and how or why not (registered with each operation; registry.capabilities(); docs/FACTORY-OPERATIONS.md).
NO_JOB = (False, "it starts no job: it reads and derives, so it is simply repeated")
RESUME_REPAIR = (True, "re-send the same request, or job-resume with its operation id or request id.  The job is reconciled from its receipt, the writer's artifacts and the Blender queue: a writer that "
                       "finished before its result was recorded is adopted (the final receipt and the attempt are recorded once); a running, queued or just-prepared job is PENDING; an interrupted "
                       "one names exactly what is missing.  A prepared job is never launched again")
CANCEL_REPAIR = (False, "once its receipt exists the writer is on its way to, or inside, the capacity-one Blender queue, which has no cancel signal, and a writer is never terminated mid-save; before "
                        "the receipt exists nothing was accepted (a PENDING / LEASE_HELD answer holds nothing), so there is nothing to cancel")
RESUME_CAPTURE = (True, "re-send the same request, or job-resume with its operation id or request id.  A capture the Editor completed is adopted from its DONE.json, outputs and run manifest "
                        "without another Editor run, also when the runner died before finalising the manifest; while Unity is in use the request is PENDING; an incomplete capture names exactly "
                        "what is missing, is kept as it is, and a retry writes a fresh directory")
CANCEL_CAPTURE = (False, "the sanctioned Unity entry point (unity_run.run_project_job) exposes no cancel signal and a running Editor is never terminated from here: the job ends at the runner's own "
                         "time limit and watchdog.  A request answered PENDING holds nothing, so there is nothing to cancel")
RESUME_PREVIEW = (False, "it is not a job: opening again publishes a new preview, which supersedes the earlier one by the preview ledger's own rule")
CANCEL_PREVIEW = (False, "closing a preview is the existing af-avatar preview-close; this interface terminates no viewer")


class Boundaries:
    """Where an application, a host probe or a writer is reached.  Production calls the existing functions; a test assigns fakes, or stubs the process underneath them."""

    def run_repair(self, repo, job):
        from factory.avatar import finish
        return finish.run_repair(repo, job)

    def run_controller_repair(self, repo, job):
        from tools.phase import controller_repair
        return controller_repair.run(repo, job)

    def capacity(self, repo, product):
        from tools.phase import ship_finish_chain as SFC
        return SFC.capacity_preflight(_jload(Path(repo) / "avatar-projects" / str(product) / "ship" / "chain.json") or {})

    def host_locks(self, repo):
        from tools.af import mission as MI
        return MI.host_locks(repo)

    def storage_measure(self, repo):
        """The live disk reading the job's storage reservation is assessed against (factory.storage.measure)."""
        from factory import storage as ST
        return ST.measure(repo)

    def repair_need_gb(self, repo, product, source):
        """What ONE repair job may need at its peak, from accepted request to recorded outcome: the output it keeps (about the size of its input) plus the larger of the
        writer's transient files (a backup and a part snapshot: about twice the input) and the Unity import that verifies the successor (the chain's own estimate)."""
        from factory import storage as ST
        blend = Path(source).stat().st_size / ST.GB
        return round(blend + max(2.0 * blend, self.unity_need_gb(repo, product)), 2)

    def unity_need_gb(self, repo, product):
        """What the Unity import that verifies a successor needs (the ship chain's own estimate): the amount a repair job keeps reserved after its writer ended."""
        cfg = _jload(Path(repo) / "avatar-projects" / str(product) / "ship" / "chain.json") or {}
        return float(cfg.get("preflight_disk_gb", 2.5))

    def blender_holders(self, repo):
        from factory.avatar import blender_lock as BL
        return BL.holders(repo)

    def unity_busy(self, repo):
        """None, or what holds Unity: a running Editor (the host probe), or the capacity-one Unity writer lease every run_project_job job holds for its whole life."""
        held = self.host_locks(repo).get("unity")
        if held:
            return held
        from factory.supervisor.lease import LeaseError, WriterLease
        lease = WriterLease(repo, resource="unity", timeout=0)
        try:
            lease.acquire()
        except LeaseError as exc:
            return "the Unity writer lease is not free (%s)" % str(exc)[:160]
        nested = lease.nested
        lease.release()
        return "the Unity writer lease is held by a job of this process" if nested else None

    def unity_runner(self, repo, project, method, log, args, *, identity, candidate, outputs):
        from tools.runtime_probe import unity_run
        env = dict(os.environ, AF_AVATAR_ID=str(identity.get("avatar_id") or ""), AF_OPERATION=str(identity.get("operation") or ""))
        return unity_run.run_project_job(project, method, log, args, batch=False, timeout=1800, env=env, repo=repo, identity=identity, candidate=candidate, outputs=outputs)

    def publish_preview(self, product, lineage, tag, *, region=None, repo=None):
        from tools.phase import ship_finish_chain as SFC
        return SFC.publish_verified_preview(product, lineage, tag, region=region, repo=repo)

    def find_editor(self, repo):
        from factory.avatar import bridge
        return bridge.find_editor(repo)


B = Boundaries()


# --------------------------------------------------------------------------- small helpers
def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _at(repo, p):
    p = Path(str(p))
    return p if p.is_absolute() else Path(repo) / p


def _load_json(repo, value):
    """(document, problem) of a `json` argument: the object itself, or the JSON file a string names."""
    if isinstance(value, (dict, list)):
        return value, None
    p = _at(repo, value)
    if not p.is_file():
        return None, "no such file: %s" % value
    doc = _jload(p)
    return (doc, None) if doc is not None else (None, "%s is not JSON" % value)


def _tag_of(repo, product, sha):
    from factory.recipes import learning as LN
    try:
        return LN._candidate_tag(repo, product, sha) if (product and sha) else None
    except Exception:  # noqa: BLE001 - naming a candidate never fails an operation
        return None


def _named(repo, product, sha):
    tag = _tag_of(repo, product, sha)
    return "%s (%s)" % (tag, str(sha)[:12]) if tag else str(sha)[:12]


def _resolve(repo, avatar):
    """{product, avatar_id, tag, sha256, how, newest, problem} of the avatar a caller names: an avatar id with a manifest (its ship pointer), or a product / alias (the open plan's source
    candidate, with the newest recorded successor beside it).  Nothing is chosen by recency or file name; what cannot be joined is a `problem`."""
    from factory.avatar import finish as FIN
    repo = Path(repo)
    out = {"product": None, "avatar_id": None, "tag": None, "sha256": None, "how": None, "newest": None, "problem": None}
    man = repo / "manifests" / ("%s.json" % avatar)
    if man.is_file() and not (repo / "avatar-projects" / str(avatar) / "PROJECT.json").is_file():        # a project's own name is the product, whatever older manifest shares it
        out["avatar_id"] = avatar
        try:
            out["product"], out["tag"], out["sha256"] = FIN.resolve_candidate(repo, _jload(man) or {})
        except (ValueError, OSError) as exc:
            out["problem"] = str(exc)
            return out
        out["how"] = "the ship pointer the manifest %s names (SHIP-CANDIDATE-%s)" % (avatar, out["tag"])
        if not out["sha256"]:
            out["problem"] = "the ship pointer of %s records no current_sha256" % avatar
        return out
    try:
        from factory.chronicle import lessons as LL
        product = LL.product_scope(repo, avatar)["product"]
    except Exception:  # noqa: BLE001 - a name no identity contract claims is its own product
        product = avatar
    out["product"] = product
    if not (repo / "avatar-projects" / str(product) / "PROJECT.json").is_file():
        have = sorted(d.name for d in (repo / "avatar-projects").iterdir() if (d / "PROJECT.json").is_file()) if (repo / "avatar-projects").is_dir() else []
        out["problem"] = "no avatar project or manifest is named %r (projects: %s)" % (avatar, ", ".join(have) or "none")
        return out
    from factory.recipes import learning as LN
    newest = LN.current_candidate(repo, product)
    if newest is None:
        out["problem"] = "no open plan names a candidate for %s (factory.recipes.learning.current_candidate); nothing is chosen by recency or file name" % product
        return out
    try:
        from factory.avatar import active_mission as AM
        sha = ((AM.derive(repo, product=product) or {}).get("candidate") or {}).get("sha256")
    except Exception:  # noqa: BLE001
        sha = None
    sha = sha or newest["sha256"]
    tag = _tag_of(repo, product, sha)
    out.update(sha256=sha, tag=tag, how="the open plan's source candidate" + ("" if tag else " (not a recorded ship candidate)"), newest=(newest if newest["sha256"] != sha else None))
    if tag and (repo / "manifests" / ("%s-ship-%s.json" % (product, tag))).is_file():
        out["avatar_id"] = "%s-ship-%s" % (product, tag)
    return out


def _who(r):
    return {"product": r["product"], "avatar_id": r["avatar_id"], "tag": r["tag"]}


def _cand(r):
    return {"sha256": r["sha256"], "tag": r["tag"], "how": r["how"]}


def _classify(text):
    for category, words in REFUSAL_WORDS:
        if any(w in text for w in words):
            return category
    return "POLICY_REFUSED"


def _under_fence(repo, product, epoch, action=lambda: None):
    """Run `action` inside the mission's owner lock after the authority check (factory.ops.ownership.under_authority): no ownership transfer pending, the declaration names the acting
    interface, and a given epoch is current.  Returns None, or (category, detail) and `action` did not run.  A job that names no product has no mission to fence: it runs as before."""
    if not product:
        action()
        return None
    from factory.ops import ownership as OWN
    return OWN.under_authority(repo, product, epoch, action)


def _not_carried(repo, product, parent_sha, child_sha):
    """What a rejected or changed output does NOT inherit from its parent: [{id, why}] from factory.avatar.coverage.carry_forward in its write-nothing mode (None when it cannot be computed).
    The parent's own evidence is untouched: it still holds for the parent, and none of it is evidence for the output."""
    if not child_sha:
        return [{"id": "*", "why": "no output exists, so nothing of the parent's evidence applies to it"}]
    try:
        from factory.avatar import coverage as CV
        return CV.carry_forward(repo, product, parent_sha, child_sha, Path(repo) / "builds" / "_unused", record_rows=False)["not_inherited"]
    except Exception:  # noqa: BLE001
        return None


def _preservation_record(output):
    rec = _jload(str(output) + ".preservation.json") if output else None
    if not isinstance(rec, dict):
        return {"ok": None, "record": None, "problems": []}
    return {"ok": rec.get("ok"), "record": (str(output) + ".preservation.json").replace("\\", "/"), "problems": list(rec.get("problems") or [])}


# --------------------------------------------------------------------------- context
ARM_WORDS = ("arm", "shoulder", "elbow", "wrist", "hand", "armband", "cuff")


def _arm_motion_context(repo, product, sha, tag, region, doc):
    """The candidate's independent motion reviews (verdict, whole-arm coverage, currency) and, for an arm region or no region, its matched arm evidence sheets: hash-bound records Studio shows as
    evidence.  Read-only; a manifest for other bytes is reported as not applying, never shown as this candidate's."""
    from factory.avatar import coverage as CV
    from factory.motion import review_status as RS
    try:
        rs = RS.derive(repo, CV._builds_root(repo), product, tag, sha)
        doc["motion_reviews"] = [{k: r.get(k) for k in ("task_id", "work_state", "verdict", "counts", "currently_applicable", "why_not_current", "arm_coverage")} for r in rs["reviews"] if r.get("applies")]
    except Exception as exc:  # noqa: BLE001 - reported, never read as "no review"
        doc["unknown"].append("motion reviews could not be read: %s" % str(exc)[:200])
    if region and not any(w in str(region).lower() for w in ARM_WORDS):
        return
    man = Path(repo) / "avatar-projects" / product / "motion" / "arm-evidence.json"
    m = _jload(man)
    if not isinstance(m, dict):
        return
    if m.get("candidate_sha256") != sha:
        doc["unknown"].append("arm evidence %s is for %s, not this candidate" % (man.name, str(m.get("candidate_sha256"))[:12]))
        return
    doc["arm_evidence"] = {"capture": m.get("capture"), "pose_check": m.get("pose_check"), "scope": m.get("scope"), "sheets": [x["name"] for x in m.get("sheets") or []]}
    doc["records"].append((man, "arm-evidence-manifest"))
    for x in m.get("sheets") or []:
        doc["records"].append((Path(x["path"]), "arm-matched:%s" % x["name"]))


def _fallback_context(repo, avatar, region=None):
    """The minimal join used until factory.ops.context (W2) is present: candidate under test and how it was chosen, newest recorded successor, the per-part checklist rows of the region, open
    defects, applicable recipes, methods already tried without success, and the finish route's next actions.  Derived on every call; nothing is stored."""
    repo = Path(repo)
    r = _resolve(repo, avatar)
    doc = {"product": r["product"], "avatar_id": r["avatar_id"], "region": region, "candidate": None, "newest_successor": None, "state": None, "coverage": None, "checklist": [], "open_defects": [],
           "recipes": [], "rejected_methods": [], "next_actions": [], "unknown": [], "records": []}
    if r["problem"]:
        doc["unknown"].append(r["problem"])
        return doc
    doc["candidate"], doc["newest_successor"] = _cand(r), r["newest"]
    product, sha, tag = r["product"], r["sha256"], r["tag"]
    if tag:
        from factory.avatar import defect_inventory as DI, finish as FIN
        from factory.recipes import learning as LN
        st = FIN.finish_status(repo, product, sha, tag=tag)
        want = LN._words(region) if region else set()
        parts = st.get("components") or []
        rel = [c for c in parts if want & LN._words(c["id"], c["label"])] if want else parts
        if want and not rel:
            doc["unknown"].append("no declared part matches region %r (parts: %s)" % (region, ", ".join(c["id"] for c in parts) or "none declared"))
        dids = {d["defect_id"] for c in rel for d in c["open_defects"]}
        oids = {m["id"] for c in rel for s in c["states"].values() for m in s["missing"]}
        scoped = bool(want and rel)
        doc.update(state=st["state"], coverage={"covered": len(st["coverage"]["covered"]), "obligations": len(st["coverage"]["obligations"])})
        doc["unverified_checks"] = [u for u in st["coverage"]["unverified"] if not scoped or u["id"] in oids]
        doc["checklist"] = [{"id": c["id"], "label": c["label"], "states": {k: v["state"] for k, v in c["states"].items()}, "open_defects": [d["defect_id"] for d in c["open_defects"]], "next_action": c["next_action"]} for c in rel]
        doc["open_defects"] = [{k: d.get(k) for k in ("defect_id", "status", "component", "region", "symptom", "failed_attempts")} for d in st["technical_open"] if not scoped or d["defect_id"] in dids]
        doc["next_actions"] = [{k: a.get(k) for k in ("action", "defect_id", "obligation", "owner", "tried_methods")} for a in st["next_actions"]
                               if not scoped or a.get("defect_id") in dids or a.get("obligation") in oids]
        for d in DI.inventory(repo, product, None, sha).get("defects") or []:
            bad = [a for a in d.get("attempts") or [] if a.get("outcome") in ("failed", "worse", "unchanged")]
            if bad and (not scoped or d["defect_id"] in dids):
                doc["rejected_methods"].append({"defect_id": d["defect_id"], "methods": sorted({a.get("method") for a in bad if a.get("method")}), "count": len(bad)})
        doc["records"].append((repo / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag), "ship-pointer"))
        _arm_motion_context(repo, product, sha, tag, region, doc)
    else:
        doc["unknown"].append("%s is not a recorded ship candidate of %s: no finish status or per-part checklist can be derived" % (str(sha)[:12], product))
    try:
        from factory import recipes as R
        doc["recipes"] = [{k: x.get(k) for k in ("recipe_id", "version", "applies_because")} for x in R.recipe_set(repo, regions=[region] if region else [], text=region or "")["recipes"]]
    except Exception as exc:  # noqa: BLE001 - an unreadable recipe registry is reported, never read as "no recipe applies"
        doc["unknown"].append("recipes could not be resolved: %s" % str(exc)[:200])
    doc["records"] += [(repo / "avatar-projects" / product / "coverage.json", "coverage-declaration"), (repo / "contracts" / "pipeline" / "defect-records.jsonl", "defect-records"),
                       (repo / "contracts" / "pipeline" / "coverage-evidence.jsonl", "coverage-evidence")]
    return doc


def _permitted(doc):
    out, seen = [], set()
    for n in doc.get("next_permitted") or []:
        if isinstance(n, dict) and n.get("operation"):
            out.append({"operation": n["operation"], "why": n.get("why")})
    for a in doc.get("next_actions") or []:
        if not isinstance(a, dict):
            continue
        op = ACTION_OP.get(a.get("action"), "af-avatar mission")
        why = "%s %s" % (a.get("action"), a.get("defect_id") or a.get("obligation") or "")
        if (op, why) not in seen and len(out) < 12:
            seen.add((op, why))
            out.append({"operation": op, "why": why.strip()})
    return out


@register("context", "Current avatar / region context: the candidate under test and how it was chosen, the newest recorded successor, per-part checklist rows, open defects, applicable recipes, "
                     "rejected methods and the next permitted actions. Read-only.",
          (Arg("avatar", "string", True, "a product, an alias of it, or an avatar id with a manifest (lord-z, relay, lord-z-ship-z4c)"),
           Arg("region", "string", False, "a region or part to narrow to (hands, cuffs, head)"),
           Arg("selection", "json", False, "optional Studio {product, candidate:{tag, sha256}|null}; exact evidence scope, not production authority")), mutating=False, resume=NO_JOB, cancel=NO_JOB)
def context(repo, args):
    op_id = J.operation_id("context", args)
    selected = None
    avatar = args["avatar"]
    if args.get("selection") is not None:
        from factory.ops.selection import resolve
        try:
            selected = resolve(repo, args["selection"])
            if avatar not in (selected["product"], selected["avatar_id"]):
                raise ValueError("context avatar differs from the bound Studio selection")
            avatar = selected["avatar_id"]
        except ValueError as exc:
            return E.make("context", op_id, state="REFUSED", summary="selected evidence was not read",
                          failure=E.failure("WRONG_CANDIDATE", str(exc)))
    try:
        from factory.ops.context import get_context
    except ImportError:
        get_context = _fallback_context
    doc = get_context(repo, avatar, args.get("region")) or {}
    cand = doc.get("candidate") if isinstance(doc.get("candidate"), dict) else {}
    if selected and selected["candidate"]:
        expected = selected["candidate"]
        if doc.get("product") != selected["product"] or any(cand.get(k) != expected[k] for k in ("tag", "sha256")):
            return E.make("context", op_id, state="REFUSED", summary="context did not match the selected candidate",
                          failure=E.failure("WRONG_CANDIDATE", "the context producer returned another candidate; no evidence was accepted"))
        doc["selection"] = selected
    who = {"product": doc.get("product"), "avatar_id": doc.get("avatar_id"), "tag": cand.get("tag")}
    ev = [E.evidence(p, kind) for p, kind in doc.get("records") or [] if Path(str(p)).is_file()]
    data = {k: v for k, v in doc.items() if k != "records"}
    from factory.qa import approval_readiness
    data["approval_readiness"] = approval_readiness.status(
        repo, doc.get("product"), cand.get("sha256"), args.get("region") or "whole-avatar")
    if args.get("region") and doc.get("product"):
        data["reference_package"] = _reference_summary(repo, doc["product"], args["region"], cand.get("sha256"))
    unknown = "; ".join(str(u) for u in doc.get("unknown") or [])
    if not cand.get("sha256"):
        return E.make("context", op_id, state="UNKNOWN", avatar=who, failure=E.failure("MISSING_SOURCE", unknown or "no current candidate could be joined for %s" % args["avatar"]), data=data,
                      summary="no current candidate is known for %s; nothing is assumed" % args["avatar"])
    cov = doc.get("coverage") or {}
    summary = "%s: candidate %s (%s), %s" % (who["product"], cand.get("tag") or "untagged", str(cand["sha256"])[:12], doc.get("state") or "finish state unknown")
    if selected:
        summary += "; selected evidence only, not approval or runtime test-menu identity"
    if cov:
        summary += ", %s of %s checks covered" % (cov.get("covered"), cov.get("obligations"))
    summary += "; %d open defect(s)%s" % (len(doc.get("open_defects") or []), (" in region %s" % args["region"]) if args.get("region") else "")
    if isinstance(doc.get("newest_successor"), dict):
        summary += "; newest recorded successor %s is not the candidate under test until it is verified" % doc["newest_successor"].get("tag")
    return E.make("context", op_id, state="OK", avatar=who, candidate=cand, stage=doc.get("state"), evidence=ev, next_permitted=_permitted(doc), data=data, summary=summary)


# --------------------------------------------------------------------------- inspect: a capture job of the Unity runner
@register("approval-readiness", "Read the internal visual prescreen for an exact proposal and scope. Missing, stale or failed evidence stays with the Lead; previews and real Gary feedback remain available.",
          (Arg("product", "string", True, "Avatar project id"),
           Arg("sha256", "string", True, "Exact candidate or proposed-target manifest hash"),
           Arg("scope", "string", True, "Exact part/region id or whole-avatar"),
           Arg("purpose", "string", False, "appearance (default), shape_target or motion"),
           Arg("subject_kind", "string", False, "candidate (default) or target")), mutating=False, resume=NO_JOB, cancel=NO_JOB)
def approval_readiness(repo, args):
    from factory.qa import approval_readiness as AR
    result = AR.status(repo, args["product"], args["sha256"], args["scope"],
                       purpose=args.get("purpose") or "appearance", subject_kind=args.get("subject_kind") or "candidate")
    return E.make("approval-readiness", J.operation_id("approval-readiness", args), state="OK",
                  data=result, summary=result["state"] + ": " + result["action"])


def _reference_summary(repo, product, region, sha):
    """The region's reference-package state and unresolved tasks for `context`; a read that fails is reported, never read as "nothing is missing"."""
    from factory.avatar import reference_package as RP
    try:
        return RP.summary(repo, product, region, sha)
    except Exception as exc:  # noqa: BLE001
        return {"package": "UNKNOWN", "problems": ["the reference package could not be read: %s" % str(exc)[:200]], "unresolved_tasks": []}


@register("source-part-scan", "Read what the intake scan of a generated source found for one declared body part: how the part was identified (faces, side, evidence, ambiguity), "
                             "its measurements and views, each finding under the avatar's standing rejections, and whether the bound scan is still current. Read-only; a scan is not approval.",
          (Arg("product", "string", True, "Avatar project id"),
           Arg("region", "string", True, "Exact declared region (forearm-left)"),
           Arg("sha256", "string", False, "Exact subject hash (candidate or target geometry) to read the scan for; omit for the source alone")), mutating=False, resume=NO_JOB, cancel=NO_JOB)
def source_part_scan(repo, args):
    from factory.generation import part_scan as PS
    op_id = J.operation_id("source-part-scan", args)
    ev = PS.evaluate(repo, args["product"], args["region"], args.get("sha256"))
    binding = _jload(PS.binding_path(repo, args["product"], args["region"]))
    known = [f["finding"] for r in ev["rows"] if (r.get("subject") or {}).get("kind") == "source" for f in r.get("findings") or [] if f.get("disposition") == "KNOWN_REJECTED_DEFECT"]
    if ev["scanned"] and known and not ev["rework"] and not args.get("sha256"):
        return E.make("source-part-scan", op_id, state="OK", data={"evaluation": ev, "binding": binding},
                      summary="%s / %s: the SOURCE carries %s, which Gary rejected; a subject built from it needs its own scan showing it gone%s. A scan measures and shows; it approves nothing."
                              % (args["product"], args["region"], ", ".join(known), ("; %d further reason(s)" % len(ev["problems"])) if ev["problems"] else ""))
    state = ("no scan is bound" if not ev["problems"] else "the scan binding cannot be read: " + ev["problems"][0]) if not ev["scanned"] else ("REWORK: %d rejected defect(s) found in this subject" % len(ev["rework"]) if ev["rework"] else
                                                          "%d reason(s) to stay in internal review" % len(ev["problems"]) if ev["problems"] else "current; nothing blocks on the scan")
    return E.make("source-part-scan", op_id, state="OK", data={"evaluation": ev, "binding": binding},
                  summary="%s / %s: %s. A scan measures and shows; it approves nothing." % (args["product"], args["region"], state))


@register("reference-package", "Read an avatar region's reference package: declared anatomy and region type, the hash-bound references, landmarks, dimensions, recipes, prior rejections, "
                               "retained components and the SPECIFIC unresolved tasks; without a region, the index of every required or packaged region. Read-only; it approves and authorizes nothing.",
          (Arg("product", "string", True, "Avatar project id"),
           Arg("region", "string", False, "Exact region or part id (forearm-left, hand-right, collar); omit for the index of all regions"),
           Arg("sha256", "string", False, "Exact candidate hash: a package describing other bytes is reported stale")), mutating=False, resume=NO_JOB, cancel=NO_JOB)
def reference_package(repo, args):
    from factory.avatar import reference_package as RP
    op_id = J.operation_id("reference-package", args)
    if not args.get("region"):
        doc = RP.index(repo, args["product"])
        have = sum(1 for r in doc["regions"].values() if r["package"] == "PRESENT")
        return E.make("reference-package", op_id, state="OK", data=doc,
                      summary="%s: %d of %d region(s) have a reference package; anatomy contract %s. An index is not approval." % (args["product"], have, len(doc["regions"]), doc["anatomy_contract"]))
    doc = RP.resolve(repo, args["product"], args["region"], args.get("sha256"))
    present = isinstance(doc["package"], dict)
    ev = [E.evidence(_at(repo, doc["package_path"]), "reference-package")] if present else []
    open_stages = [s for s, unmet in doc["stages"].items() if not unmet]
    return E.make("reference-package", op_id, state="OK", evidence=ev, data=doc,
                  summary="%s / %s: package %s%s; %d blocking problem(s), %d unresolved task(s); stages open: %s (unmet requirements per stage are in data.stages). "
                          "Reading it authorizes no authoring and is not approval."
                          % (args["product"], args["region"], "PRESENT" if present else "MISSING", " (STALE)" if doc["stale"] else "", len(doc["blocking"]), len(doc["unresolved_tasks"]),
                             ", ".join(open_stages) or "none"))


def _capture_path(repo, product, tag):
    """(path, None) | (None, why): the sanctioned capture path of a ship candidate -- its own chain-built Unity project, runtime prefab and export record.  Declared by the product, never defaulted."""
    from factory.avatar import coverage as CV
    ship = Path(repo) / "avatar-projects" / product / "ship"
    chain, exp = _jload(ship / "chain.json") or {}, _jload(ship / ("export-%s.json" % tag))
    root = ((CV.components(repo, product) or {}).get("unity") or {}).get("asset_root")
    if not chain.get("prefab_stem") or not root:
        return None, "%s declares no Unity capture path (ship/chain.json prefab_stem and coverage.json components.unity.asset_root)" % product
    if not isinstance(exp, dict) or not (exp.get("export") or {}).get("path"):
        return None, "no export record avatar-projects/%s/ship/export-%s.json: this candidate was not exported through the chain" % (product, tag)
    project = Path(os.environ.get("AF_CANONICAL_ROOT", "C:/Projects/vrchat-avatar-factory")) / "builds" / "_unity" / ("%s-ship-%s" % (product, tag))
    prefab = "%s/Prefabs/%s_%s_rt.prefab" % (root, chain["prefab_stem"], tag)
    if not (project / prefab).is_file():
        return None, "no runtime prefab %s in %s" % (prefab, project)
    return {"project": project, "prefab": prefab, "fbx": Path(exp["export"]["path"]), "fbx_sha256": exp["export"].get("sha256"), "source_sha256": exp.get("source_sha256"),
            "export_record": ship / ("export-%s.json" % tag), "avatar_id": "%s-ship-%s" % (product, tag)}, None


def _capture_evidence(cap, st, region, export_record=None):
    cap = Path(cap)
    ev = ([E.evidence(export_record, "export-record")] if export_record else []) + [E.evidence(cap / "DONE.json", "capture-run")]
    ev += [E.evidence(cap / n, n.split(".")[0]) for n in ("capture.json", "assembly.json") if (cap / n).is_file()]
    ev += [E.evidence(st["manifest"], "run-manifest")] if st.get("manifest") else []
    return ev + [E.evidence(p, "capture:%s/%s" % (region, p.relative_to(cap).as_posix())) for p in sorted(cap.rglob("*.png"))]


def _capture_dirs(base, name):
    """The capture directories of one (region, candidate), oldest first: <name>, then the fresh directories of later attempts <name>-r2, -r3, ..."""
    found = [d for d in Path(base).glob(name + "*") if d.is_dir() and (d.name == name or d.name[len(name):].startswith("-r"))] if Path(base).is_dir() else []
    return sorted(found, key=lambda d: (len(d.name), d.name))


def _capture_binding(st):
    return ("bound by the runner's manifest" if st["binding"] == "RUN_MANIFEST"
            else "the runner ended before it finalised its manifest: adopted from the Editor's own completion marker (run id, model and operation echoed by the Editor) and its outputs")


@register("inspect", "Capture a region of the exact candidate with a declared pose/view set (wrist, fingers, head) through the existing Unity capture path, and return evidence bound to the "
                     "candidate. VISUAL_UNAVAILABLE when no sanctioned capture path exists. A capture is never a live inspection.",
          (Arg("avatar", "string", True, "a product or an avatar id"), Arg("region", "string", True, "the declared pose/view set: wrist | fingers | head")),
          mutating=True, resume=RESUME_CAPTURE, cancel=CANCEL_CAPTURE)
def inspect(repo, args):
    repo = Path(repo)
    r = _resolve(repo, args["avatar"])
    region = args["region"]
    op_id = J.operation_id("inspect", {"product": r["product"], "tag": r["tag"], "region": region}, r["sha256"])
    base = dict(avatar=_who(r), candidate=_cand(r))

    def out(state, summary, category=None, detail=None, **kw):
        return E.make("inspect", op_id, state=state, summary=summary, failure=(E.failure(category, detail) if category else None), **{**base, **kw})
    if r["problem"]:
        return out("REFUSED", "inspect stopped: the avatar or its candidate is not known", "MISSING_SOURCE", r["problem"], avatar=_who(r), candidate=None)
    if region not in SETS:
        return out("REFUSED", "inspect stopped: %s is not a declared pose/view set" % region, "UNSUPPORTED", "declared sets: %s (the AFCapture pose-focus modes)" % ", ".join(SETS))
    unmet = [{"operation": "preview-open", "why": LIVE_UNMET}]
    if not r["tag"]:
        return out("REFUSED", "no capture path: the candidate is not a recorded ship candidate; " + LIVE_UNMET, "VISUAL_UNAVAILABLE", "%s has no ship pointer, so no Unity project holds it" % str(r["sha256"])[:12], next_permitted=unmet)
    path, why = _capture_path(repo, r["product"], r["tag"])
    if path is None:
        return out("REFUSED", "no sanctioned capture path for %s %s; %s" % (r["product"], r["tag"], LIVE_UNMET), "VISUAL_UNAVAILABLE", why, next_permitted=unmet)
    if path["source_sha256"] != r["sha256"]:
        return out("REFUSED", "inspect stopped: the export on record is not of this candidate", "WRONG_CANDIDATE",
                   "export-%s.json records source blend %s; the candidate is %s" % (r["tag"], str(path["source_sha256"])[:12], str(r["sha256"])[:12]))
    if not path["fbx"].is_file():
        return out("REFUSED", "inspect stopped: the exported model is missing", "MISSING_ARTIFACT", "the exported FBX %s is absent; re-export through the chain (nothing older is used instead)" % path["fbx"])
    if J.sha256(path["fbx"]) != path["fbx_sha256"]:
        return out("UNKNOWN", "inspect stopped: the exported model changed since its export record", "STALE_EVIDENCE", "%s no longer hashes to the sha256 its export record binds; regenerate the export" % path["fbx"])
    # RECONCILE FIRST: what earlier runs of this exact operation left (a duplicate, a lost connection and a dead runner all arrive here)
    operation = J.capture_operation(region, op_id)
    folder = J.builds(repo) / "_avatar" / path["avatar_id"] / "captures"
    name = "%s%s-%s" % (J.CAPTURE_PREFIX, region, r["sha256"][:12])
    earlier = [(d, J.capture_state(d, path["fbx_sha256"], operation)) for d in _capture_dirs(folder, name)]
    whole = [(d, st) for d, st in earlier if st["state"] == "COMPLETE"]
    left = [{"directory": str(d).replace("\\", "/"), "state": st["state"], "missing": st["missing"], "problems": st["problems"]} for d, st in earlier if st["state"] != "COMPLETE"]
    if whole:
        d, st = whole[-1]
        ev = _capture_evidence(d, st, region, path["export_record"])
        return out("OK", "the capture of %s for %s already exists and is adopted (%d files; no Editor was started; %s); %s" % (_named(repo, r["product"], r["sha256"]), region, len(ev), _capture_binding(st), LIVE_UNMET),
                   stage="CAPTURED", evidence=ev, next_permitted=unmet, data={"binding": st["binding"], "run_id": st["run_id"], "directory": str(d).replace("\\", "/"), "interrupted": left})
    held = B.unity_busy(repo)
    if held:
        return out("PENDING", "inspect not started: Unity is in use (%s); no competing Editor was opened and nothing was closed. If that is this capture, it is adopted when it ends" % held, "LEASE_HELD",
                   "waiting for: %s" % held, next_permitted=[{"operation": "inspect", "why": "re-send the same request when the holder ends: a completed capture is adopted, never repeated"}], data={"interrupted": left})
    cap_ok = B.capacity(repo, r["product"])
    if not cap_ok.get("ok"):
        return out("REFUSED", "inspect not started: the host is short of resources; nothing was deleted", "RESOURCE_SHORTAGE", cap_ok.get("why"))
    try:
        B.find_editor(repo)
    except Exception as exc:  # noqa: BLE001
        return out("REFUSED", "no Unity Editor is available for the capture; " + LIVE_UNMET, "VISUAL_UNAVAILABLE", str(exc), next_permitted=unmet)
    from tools.phase import pose_spec as PS
    focus, fn = SETS[region]
    cap, n = folder / name, 1
    while cap.exists():                                                   # an interrupted capture is kept exactly as it is; this attempt writes a fresh directory
        n += 1
        cap = folder / ("%s-r%d" % (name, n))
    folder.mkdir(parents=True, exist_ok=True)
    spec = folder / (cap.name + ".pose-spec.json")
    spec.write_text(json.dumps({"poses": getattr(PS, fn)()}, indent=1), encoding="utf-8", newline="\n")
    identity = {"avatar_id": path["avatar_id"], "candidate_sha256": path["fbx_sha256"], "operation": operation, "operation_id": op_id}
    if args.get("request_id"):
        identity["request_id"] = args["request_id"]
    res = B.unity_runner(repo, path["project"], "AFCapture.Run", folder / (cap.name + ".log"),
                         ["-afCaptureOut", str(cap), "-afPrefab", path["prefab"], "-afPoseSpec", str(spec), "-afPoseOnly", "1", "-afPoseFocus", focus],
                         identity=identity, candidate=path["fbx"], outputs=[cap / "capture.json", cap / "DONE.json"]) or {}
    if res.get("status") == "REFUSED_VERSION":
        return out("REFUSED", "the Unity runner refused the job before the Editor started", "POLICY_REFUSED", res.get("reason") or "; ".join(res.get("refusals") or []))
    st = J.capture_state(cap, path["fbx_sha256"], operation)
    data = {"binding": st["binding"], "run_id": st["run_id"], "directory": str(cap).replace("\\", "/"), "runner_status": res.get("status"), "interrupted": left}
    if res.get("status") != "COMPLETED" or st["state"] != "COMPLETE":
        lacking = "; ".join(st["missing"] + st["problems"]) or "nothing is missing on disk, but the runner did not confirm completion"
        return out("FAILED", "the capture did not complete; no image is offered as evidence and the partial directory is kept; " + LIVE_UNMET, "VISUAL_UNAVAILABLE",
                   "runner status %s (%s). Missing: %s" % (res.get("status"), res.get("cause") or res.get("message") or "", lacking), next_permitted=unmet, data=data)
    ev = _capture_evidence(cap, st, region, path["export_record"])
    return out("OK", "captured %s for %s (%d files, bound candidate -> export -> capture); %s" % (_named(repo, r["product"], r["sha256"]), region, len(ev), LIVE_UNMET), stage="CAPTURED", evidence=ev,
               next_permitted=unmet, data=data)


def _capture_job_envelope(repo, operation, op_id, cap):
    """The envelope of a capture found by its id: judged from the Editor's marker, the runner's manifest and the outputs (the model hash is the one the marker itself binds)."""
    cap = Path(cap)
    done = _jload(cap / "DONE.json") or {}
    st = J.capture_state(cap, done.get("candidate_sha256"))
    region = cap.name[len(J.CAPTURE_PREFIX):].split("-")[0]
    who = {"product": None, "avatar_id": cap.parent.parent.name, "tag": None}
    data = {"job_state": st["state"], "job_operation": "inspect", "binding": st["binding"], "run_id": st["run_id"], "directory": str(cap).replace("\\", "/")}
    if st["state"] == "COMPLETE":
        return E.make(operation, op_id, state="OK", avatar=who, stage="CAPTURED", evidence=_capture_evidence(cap, st, region), data=data,
                      next_permitted=[{"operation": "inspect", "why": "the same request returns this capture bound to the candidate and its export record, without an Editor run"}],
                      summary="the capture job completed (%s); %s" % (_capture_binding(st), LIVE_UNMET))
    return E.make(operation, op_id, state="FAILED", avatar=who, stage=st["state"], data=data, failure=E.failure("WORKER_LOST" if st["state"] == "INCOMPLETE" else "STALE_EVIDENCE", "; ".join(st["missing"] + st["problems"])),
                  next_permitted=[{"operation": "inspect", "why": "re-send the request: it reconciles first, keeps this directory as it is and captures into a fresh one only when Unity is free"}],
                  summary="the capture is not complete and is not used; nothing was relaunched by this query")


# --------------------------------------------------------------------------- finish-repair, and the state of a repair job read from its own records
def _repair_artifacts(repo, receipt, job):
    spec = job.get("spec") or {}
    out = [E.evidence(receipt, "receipt")]
    for key, kind in (("report", "writer-report"), ("out_blend", "unverified-output"), ("out_atlas", "unverified-output"), ("out_normal", "unverified-output")):
        if spec.get(key):
            p = _at(repo, spec[key])
            if p.is_file():
                out.append(E.evidence(p, kind))
            if key == "report" and p.with_suffix(".spec.json").is_file():
                out.append(E.evidence(p.with_suffix(".spec.json"), "writer-spec"))
            if key == "out_blend" and Path(str(p) + ".preservation.json").is_file():
                out.append(E.evidence(str(p) + ".preservation.json", "preservation-record"))
    return out


def _repair_job_envelope(repo, operation, receipt, *, adopt=False, epoch=None):
    """The envelope of a repair job, from factory.avatar.finish.reconcile_repair.  With `adopt`, a writer that finished before its result was recorded has its record completed (never relaunched).
    The candidate named is always the retained INPUT; an output is evidence awaiting verification, or rejected, never the candidate."""
    from factory.avatar import finish as FIN
    receipt = Path(receipt)
    holders = lambda: B.blender_holders(repo)                             # asked only for a receipt that still says PREPARED
    try:
        st = FIN.reconcile_repair(repo, receipt, holders=holders)
    except (OSError, ValueError) as exc:
        return E.make(operation, J.operation_id(operation, {"receipt": str(receipt)}), state="UNKNOWN", failure=E.failure("STALE_EVIDENCE", "the receipt %s cannot be read (%s)" % (receipt, exc)),
                      evidence=[E.evidence(receipt, "receipt")], summary="the job's receipt cannot be read; no result is claimed and nothing was launched")
    job = st.get("job") or {}
    op_id = J.repair_identity(job)
    product, parent = job.get("product"), job.get("candidate_sha256")
    retained = _named(repo, product, parent)
    who = {"product": product, "avatar_id": None, "tag": _tag_of(repo, product, parent)}
    cand = {"sha256": parent, "tag": who["tag"], "how": "the input candidate the job names; it stays the candidate until a successor is verified"}
    adopted = None
    if adopt and st["state"] in ("COMPLETED_UNRECORDED", "REJECTED_UNRECORDED"):
        box = {}
        fenced = _under_fence(repo, product, epoch, lambda: box.update(FIN.reconcile_repair(repo, receipt, adopt=True, holders=holders)))
        if fenced:
            return E.make(operation, op_id, state="REFUSED", avatar=who, candidate=cand, stage=st["state"], failure=E.failure(*fenced),
                          summary="%s; nothing was adopted and nothing ran" % ("this owner was replaced" if fenced[0] == "WORKER_LOST" else "this caller does not hold writable ownership"))
        adopted, st = st["state"], box
    ev = _repair_artifacts(repo, receipt, job)
    data = {"job_state": st["state"], "job_operation": "finish-repair", "defect_id": job.get("defect_id"), "method": job.get("method"), "request_id": job.get("request_id"), "receipt": str(receipt).replace("\\", "/")}
    if adopted:
        data["reconciled"] = {"from": adopted, **(st.get("reconciled") or {})}
    how = "adopted from the artifacts of an interrupted dispatch (no writer was started): " if adopted else ""

    def out(state, summary, category=None, detail=None, **kw):
        return E.make(operation, op_id, state=state, summary=summary, avatar=who, candidate=cand, stage=st["state"], evidence=ev, failure=(E.failure(category, detail) if category else None), data=data, **kw)
    again = [{"operation": "job-status", "why": "query again; the state is derived from the executor's records each time"}]
    resume = [{"operation": "job-resume", "why": "adopts the finished writer's result from its artifacts (the final receipt and the attempt, recorded once); no writer is started"}]
    s = st["state"]
    if s == "RUNNING":
        return out("PENDING", "running: %s; nothing else is started" % st["waiting_on"], next_permitted=again)
    if s == "STARTING":
        return out("PENDING", "prepared moments ago: its dispatcher is on its way to the Blender queue; nothing else is started", next_permitted=again)
    if s == "QUEUED":
        return out("PENDING", "prepared and not complete; %s holds the capacity-one queue. No competing writer is started and nothing is terminated" % st["waiting_on"], "LEASE_HELD", "waiting for: %s" % st["waiting_on"], next_permitted=again)
    if s in ("FINISHING", "RECONCILING"):
        return out("PENDING", "the writer has just finished and its result is being recorded; nothing else is started", next_permitted=again)
    if s == "COMPLETED_UNRECORDED":
        return out("PENDING", "the writer FINISHED and its dispatcher ended before recording the result. Everything a recorded result needs is present; it is adopted on resume and no writer is started; %s stays the candidate" % retained,
                   next_permitted=resume)
    if s == "REJECTED_UNRECORDED":
        return out("PENDING", "the writer finished with a result its own report or the gate rejects (%s), and its dispatcher ended before recording it. Resume records the failed attempt; no writer is started; %s stays the candidate"
                   % ("; ".join(st["problems"])[:300], retained), next_permitted=resume)
    if s == "INTERRUPTED":
        return out("FAILED", "the dispatch was interrupted before the writer completed; it is NOT relaunched and no attempt is recorded; %s stays the candidate" % retained, "WORKER_LOST",
                   "missing: %s. The receipt stays PREPARED as the record of this dispatch" % "; ".join(st["missing"]),
                   next_permitted=[{"operation": "finish-repair", "why": "another attempt is a NEW prepared job (new report and output paths); this receipt cannot be dispatched again"}])
    if s == "REFUSED":
        reason = str(st.get("reason") or "refused at launch")
        return out("REFUSED", "the writer was refused before it changed anything; %s stays the candidate" % retained, _classify(reason), reason)
    output = st.get("output_path")
    if s == "AWAITING_VERIFICATION":
        if not output or not Path(output).is_file():
            return out("UNKNOWN", "the recorded output is gone; the recorded result cannot be shown and no older result stands in for it; %s stays the candidate" % retained, "MISSING_ARTIFACT",
                       "the receipt records output %s (%s) and that file is absent; regenerate: re-run the repair with a new output path" % (output, str(st.get("output_sha256"))[:12]),
                       next_permitted=[{"operation": "finish-repair", "why": "regenerate the output (a new report and output path)"}])
        if J.sha256(output) != st.get("output_sha256"):
            return out("UNKNOWN", "the receipt is stale: the output file is not the bytes it recorded; %s stays the candidate" % retained, "STALE_EVIDENCE",
                       "the receipt records output sha256 %s and %s now hashes differently; regenerate: preservation-verify against the exact parent, then the repair's own measurement" % (str(st.get("output_sha256"))[:12], output),
                       next_permitted=[{"operation": "preservation-verify", "why": "recompute what the present bytes changed against the exact parent"}])
        return out("OK", "%sthe repair ran; its output %s AWAITS VERIFICATION and is not a candidate; %s stays the candidate; %s" % (how, str(st.get("output_sha256"))[:12], retained, NOT_APPROVAL),
                   preservation=_preservation_record(output),
                   next_permitted=[{"operation": "preservation-verify", "why": "recompute what changed against the exact parent"}, {"operation": "inspect", "why": "the repaired region must be looked at"},
                                   {"operation": "af-avatar finish-repair --closure", "why": "a typed closure with the measurement of the actual successor"}])
    if s != "REPAIR_FAILED":
        return out("UNKNOWN", "the receipt records a state this interface does not know (%s); no result is claimed" % s, "STALE_EVIDENCE", "receipt state %r" % s, next_permitted=again)
    problems = "; ".join(str(p) for p in st.get("problems") or []) or str(st.get("stderr_tail") or "")[-300:] or "the writer returned %s" % st.get("returncode")
    lost = _not_carried(repo, product, parent, st.get("output_sha256"))
    data.update(output_rejected={"path": output, "sha256": st.get("output_sha256")}, evidence_not_carried=lost)
    category = "REGRESSION_REJECTED" if any(w in problems for w in REJECTED_WORDS) else ("MISSING_ARTIFACT" if "missing new outputs" in problems else "INTERNAL")
    return out("FAILED", "%sthe repair's output was REJECTED and is not used; %s is retained as the last verified candidate; no older appearance is substituted" % (how, retained), category,
               "%s. Retained: %s. Evidence of the parent that does not carry to the rejected output: %s" % (problems, retained, ("unknown" if lost is None else ", ".join(x["id"] for x in lost) or "none declared")),
               preservation=_preservation_record(output), next_permitted=[{"operation": "context", "why": "the defect is still open; the failed attempt is recorded and an identical attempt is refused"}])


@register("finish-repair", "Execute ONE prepared, candidate-bound af-finish-repair/1 job through the registered repair route (factory.avatar.finish.run_repair). The job must carry spec.mutable_scope. "
                           "A success is AWAITING_VERIFICATION, never closure or approval.",
          (Arg("job", "json", True, "the prepared af-finish-repair/1 job: the object, or the path of its JSON file"),
           Arg("avatar", "string", False, "an avatar id: the job must then name that avatar's current ship candidate (the check af-avatar finish-repair makes)"),
           Arg("owner_epoch", "integer", False, "the caller's mission ownership epoch (tools.af.mission): a superseded owner is refused")), mutating=True, resume=RESUME_REPAIR, cancel=CANCEL_REPAIR)
def finish_repair(repo, args):
    from factory.avatar import finish as FIN
    repo = Path(repo)
    job, problem = _load_json(repo, args["job"])
    if problem or not isinstance(job, dict):
        return E.make("finish-repair", J.operation_id("finish-repair", args), state="REFUSED", failure=E.failure("MISSING_ARTIFACT", problem or "the job is not a JSON object"), summary="no prepared job could be read; nothing ran")
    asked = J.strip_identity(job)
    product, parent, rid = asked.get("product"), asked.get("candidate_sha256"), args.get("request_id")
    op_id = J.operation_id("finish-repair", {"job": asked}, parent)
    who = {"product": product, "avatar_id": args.get("avatar"), "tag": _tag_of(repo, product, parent)}
    cand = {"sha256": parent, "tag": who["tag"], "how": "the input candidate the prepared job names; it stays the candidate until a successor is verified"}

    def out(state, summary, category=None, detail=None, **kw):
        return E.make("finish-repair", op_id, state=state, summary=summary, avatar=who, candidate=cand, failure=(E.failure(category, detail) if category else None), **kw)
    spec = asked.get("spec")
    if asked.get("schema") != "af-finish-repair/1" or not isinstance(spec, dict):
        return out("REFUSED", "not a prepared repair job; nothing ran", "POLICY_REFUSED", "a prepared af-finish-repair/1 job is required")
    if spec.get("mutable_scope") is None:
        return out("REFUSED", "the job declares no mutable_scope; nothing ran", "POLICY_REFUSED",
                   "a repair run through this interface carries spec.mutable_scope [{component, data_types, rows}]: completed parts are protected, so the job says exactly what it may change")
    # RECONCILE FIRST, against the receipt this job's executor writes: a duplicate, a request repeated after a lost connection and one repeated after a dead worker all arrive here
    receipt = _at(repo, spec.get("report") or "report.json").with_suffix(".execution.json")
    if rid:
        other = [p for p, d in J.find_repairs(repo, rid, product) if J.repair_identity(d["job"]) != op_id]
        if other:
            return out("REFUSED", "this request_id already names another operation; nothing ran", "POLICY_REFUSED", "request_id %s is bound in %s to a different job" % (rid, other[0]))
    if receipt.is_file():
        bound = (_jload(receipt) or {}).get("job")
        if isinstance(bound, dict) and J.repair_identity(bound) != op_id:
            return out("REFUSED", "the job's report path already holds the receipt of another job; nothing ran", "POLICY_REFUSED",
                       "%s records operation %s; another attempt needs a new report and output path (evidence is never reused)" % (receipt, J.repair_identity(bound)), evidence=[E.evidence(receipt, "receipt")])
        doc = _repair_job_envelope(repo, "finish-repair", receipt, adopt=True, epoch=args.get("owner_epoch"))
        return {**doc, "avatar": {**doc["avatar"], "avatar_id": args.get("avatar")}}
    if args.get("avatar"):
        man = _jload(repo / "manifests" / ("%s.json" % args["avatar"]))
        if man is None:
            return out("REFUSED", "the avatar is not known; nothing ran", "MISSING_SOURCE", "no manifest manifests/%s.json" % args["avatar"])
        try:
            m_product, m_tag, m_sha = FIN.resolve_candidate(repo, man)
        except (ValueError, OSError) as exc:
            return out("REFUSED", "the avatar's current candidate cannot be resolved; nothing ran", "MISSING_SOURCE", str(exc))
        if product != m_product or parent != m_sha:
            return out("REFUSED", "wrong candidate; nothing ran", "WRONG_CANDIDATE", "job does not name the selected avatar's current candidate (%s is on %s %s; the job names %s %s)"
                       % (args["avatar"], m_tag, str(m_sha)[:12], product, str(parent)[:12]))
    source = _at(repo, spec.get("blend") or "")
    if not spec.get("blend") or not source.is_file():
        return out("REFUSED", "the input candidate file is missing; nothing ran", "MISSING_ARTIFACT", "the job's input %s does not exist; no other file is used instead" % spec.get("blend"))
    if J.sha256(source) != parent:
        return out("REFUSED", "wrong candidate; nothing ran", "WRONG_CANDIDATE", "input candidate bytes do not match the repair job (%s is not %s)" % (source, str(parent)[:12]))
    cap = B.capacity(repo, product)
    if not cap.get("ok"):
        return out("REFUSED", "repair not started: the host is short of resources; nothing was deleted", "RESOURCE_SHORTAGE", cap.get("why"))
    held = B.host_locks(repo).get("blender")
    if held:
        return out("PENDING", "repair not started: Blender is in use (%s); no competing writer was started and nothing was terminated. Nothing was accepted: re-send when the holder ends" % held, "LEASE_HELD",
                   "waiting for: %s" % held, next_permitted=[{"operation": "finish-repair", "why": "re-send the same request when the holder ends"}])
    bound = {**asked, "operation_id": op_id, **({"request_id": rid} if rid else {})}        # the identity travels IN the job, into the receipt run_repair writes before the writer starts
    box = {}

    def dispatch():
        try:
            B.run_repair(repo, bound)
        except FileExistsError:                                         # another dispatcher created this job's receipt or writer spec first: report ITS state, start nothing
            box["raced"] = True
        except Exception as exc:  # noqa: BLE001 - every existing gate refuses by raising; its own words are returned
            box["refused"] = str(exc)
    # THE LAUNCH STEP: inside the owner lock, the final authority check and a durable launch registration are one step, so a handover either sees this job or refuses it.
    # The writer then runs outside the lock, as the mission's own launches do; the registration ends only with a recorded outcome.
    from factory.ops import ownership as OWN
    fenced = OWN.register_launch(repo, product, op_id, epoch=args.get("owner_epoch"), receipt=receipt, label="finish:%s:%s" % (product, asked.get("defect_id"))) if product else None
    if fenced:
        if fenced[0] == "LEASE_HELD":
            return out("PENDING", "this operation is already being dispatched; nothing was started twice", *fenced, next_permitted=[{"operation": "job-status", "why": "query the running dispatch"}])
        return out("REFUSED", "%s; nothing ran" % ("this owner was replaced" if fenced[0] == "WORKER_LOST" else "this caller does not hold writable ownership"), *fenced)
    # ONE storage reservation for the whole job, keyed by the operation id: this writer is its first phase; the Unity import that verifies the successor joins it
    # (reserve(key=<operation id>); the chain reads AF_STORAGE_KEY), so the job is never counted twice and keeps its space between the two.  It is closed at the
    # job's recorded outcome: here when nothing awaits verification, otherwise when the successor's disposition is recorded.
    from factory import storage as ST
    phase = None
    try:
        phase = ST.open_lifecycle(repo, op_id, "finish-repair %s %s" % (product, asked.get("defect_id")), B.repair_need_gb(repo, product, source), phase="blender-writer",
                                  measured=B.storage_measure(repo))
    except ST.StorageRefused as exc:
        if product:
            OWN.settle_launch(repo, product, op_id, receipt)
        return out("REFUSED", "repair not started: the disk budget refuses this job; nothing was deleted and nothing ran", "RESOURCE_SHORTAGE", str(exc))
    except Exception as exc:  # noqa: BLE001 - the budget cannot be read: that is a reason not to start, never a pass
        if product:
            OWN.settle_launch(repo, product, op_id, receipt)
        return out("REFUSED", "repair not started: the disk budget could not be read; nothing ran", "RESOURCE_SHORTAGE", "storage reservation failed: %s" % exc)
    dispatch()
    # the writer's output is on disk now (it is in the free reading): from here the job keeps reserved only what its Unity verification still needs
    phase.release(next_need_gb=B.unity_need_gb(repo, product))
    if product:
        OWN.settle_launch(repo, product, op_id, receipt)
    if box.get("refused") is not None and not receipt.is_file():
        ST.close_lifecycle(repo, op_id, "refused")
        return out("REFUSED", "refused by the existing gates; %s stays the candidate and nothing was changed" % _named(repo, product, parent), _classify(box["refused"]), box["refused"])
    if not receipt.is_file():
        return out("UNKNOWN", "the dispatch left no receipt; no result is claimed", "STALE_EVIDENCE", "run_repair returned without writing %s" % receipt)
    doc = _repair_job_envelope(repo, "finish-repair", receipt)
    if (doc.get("data") or {}).get("job_state") not in ("AWAITING_VERIFICATION", "PREPARED") and doc.get("state") != "PENDING":
        ST.close_lifecycle(repo, op_id, str((doc.get("data") or {}).get("job_state") or doc.get("state")).lower())       # nothing awaits verification: the job's space is released now
    return {**doc, "avatar": {**doc["avatar"], "avatar_id": args.get("avatar")}}


# --------------------------------------------------------------------------- controller-repair
RESUME_CONTROLLER = (False, "a controller repair that was interrupted leaves its receipt PREPARED or REPAIR_FAILED with the reason; it is never resumed or adopted: another attempt is a new job with a new successor tag")
CANCEL_CONTROLLER = (False, "the Unity jobs run through the sanctioned runner with their own time limits; nothing is terminated from here")


def _bound_disposition(repo, job, doc, receipt, op_id):
    """(disposition, verification summary, problem) of a finished controller repair.  A disposition counts only when its pointer names THIS job's successor bytes and exact parent, and a verification record
    in the defect store, hash-checked, names this operation, successor, parent, blend and these receipt bytes and states the same disposition.  (None, None, None) = nothing is recorded yet."""
    from factory.avatar import defect_inventory as DI
    tag, parent_tag, parent = (doc.get("successor") or {}).get("tag"), job.get("parent_tag"), job.get("candidate_sha256")
    if not tag:
        return None, None, None
    ptr = _jload(Path(repo) / "avatar-projects" / str(job.get("product")) / "ship" / ("SHIP-CANDIDATE-%s.json" % tag))
    judged = ptr.get("lead_disposition") if isinstance(ptr, dict) else None
    if not isinstance(judged, dict) or not judged.get("state"):
        return None, None, None
    succeeds = ptr.get("succeeds") if isinstance(ptr.get("succeeds"), dict) else {}
    wrong = []
    if tag != job.get("tag"):
        wrong.append("the receipt names successor %s, the job %s" % (tag, job.get("tag")))
    if ptr.get("current_sha256") != parent or doc.get("output_sha256") != parent:
        wrong.append("the pointer of %s names blend %s, not the job's byte-identical %s" % (tag, str(ptr.get("current_sha256"))[:12], str(parent)[:12]))
    if succeeds.get("tag") != parent_tag or succeeds.get("current_sha256") != parent:
        wrong.append("the pointer of %s succeeds %s (%s), not the job's parent %s (%s)" % (tag, succeeds.get("tag"), str(succeeds.get("current_sha256"))[:12], parent_tag, str(parent)[:12]))
    parent_ptr = _jload(Path(repo) / "avatar-projects" / str(job.get("product")) / "ship" / ("SHIP-CANDIDATE-%s.json" % parent_tag))
    if not isinstance(parent_ptr, dict) or parent_ptr.get("current_sha256") != parent:
        wrong.append("the parent %s's own pointer does not name %s" % (parent_tag, str(parent)[:12]))
    if wrong:
        return judged, None, "; ".join(wrong)
    receipt_sha = hashlib.sha256(Path(receipt).read_bytes()).hexdigest()
    why = "no verification record in the defect store names this operation"
    for row in reversed(DI._jsonl(Path(repo) / DI.RC.STORE)):
        if row.get("event") != "measure" or row.get("defect_id") != job.get("defect_id"):
            continue
        for ev in row.get("evidence") or []:
            path = _at(repo, ev.get("path")) if isinstance(ev, dict) and ev.get("path") else None
            if path is None or not path.is_file():
                continue
            raw = path.read_bytes()
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("schema") != "af-controller-repair-verification/1" or rec.get("operation_id") != op_id:
                continue
            if hashlib.sha256(raw).hexdigest() != ev.get("sha256"):
                return judged, None, "the verification record %s does not match the hash its defect row holds" % path.name
            for field, want in (("successor", tag), ("parent", parent_tag), ("blend_sha256", parent), ("receipt_sha256", receipt_sha)):
                if rec.get(field) != want:
                    return judged, None, "the verification record says %s %s, this job has %s" % (field, str(rec.get(field))[:16], str(want)[:16])
            if not str(rec.get("disposition") or "").startswith(judged["state"] + ":"):
                return judged, None, "the verification record does not state the recorded disposition %s" % judged["state"]
            return judged, {"record": str(path).replace("\\", "/"), "defect_row": row.get("id"), "successor": tag, "rollback": parent_tag, "still_open": rec.get("still_open"), "test_bundle": _test_bundle_tag(job.get("product"))}, None
    return judged, None, why


def _test_bundle_tag(product):
    """The ship tag of the bundle in VRChat's local test menu now, or None: read from the folder VRChat lists, never from a record."""
    from factory.avatar import localtest as LT
    try:
        names = [p.stem for p in Path(LT.DEFAULT_AVATARS_DIR).glob("*" + LT.SUFFIX)]
    except OSError:
        return None
    prefix = "%s-ship-" % product
    tags = sorted(n[len(prefix):] for n in names if n.startswith(prefix))
    return tags[-1] if len(tags) == 1 else None


def _controller_job_envelope(repo, operation, receipt):
    """The envelope of a controller-repair job from its receipt alone (the executor writes PREPARED, then AWAITING_VERIFICATION or REPAIR_FAILED)."""
    from factory.ops import ownership as OWN
    receipt = Path(receipt)
    doc = _jload(receipt)
    if not isinstance(doc, dict) or not isinstance(doc.get("job"), dict):
        return E.make(operation, J.operation_id(operation, {"receipt": str(receipt)}), state="UNKNOWN", failure=E.failure("STALE_EVIDENCE", "the receipt %s cannot be read" % receipt),
                      evidence=[E.evidence(receipt, "receipt")], summary="the job's receipt cannot be read; no result is claimed and nothing was launched")
    job = doc["job"]
    op_id = job.get("operation_id") or J.operation_id("controller-repair", {"job": J.strip_identity(job)}, job.get("candidate_sha256"))
    product, parent = job.get("product"), job.get("candidate_sha256")
    who = {"product": product, "avatar_id": None, "tag": job.get("parent_tag") or _tag_of(repo, product, parent)}     # the job names its parent: the successor holds the same blend bytes, so a lookup by hash could name the successor
    cand = {"sha256": parent, "tag": who["tag"], "how": "the parent candidate the job names; its bytes are the successor's bytes, and it stays the candidate until the successor is verified"}
    ev = [E.evidence(receipt, "receipt")] + [E.evidence(_at(repo, e["path"]), "measurement", e.get("sha256")) for e in doc.get("evidence") or [] if isinstance(e, dict) and e.get("path")]
    data = {"job_state": doc.get("state"), "job_operation": "controller-repair", "defect_id": job.get("defect_id"), "successor": doc.get("successor"), "measured": doc.get("measured"),
            "request_id": job.get("request_id"), "receipt": str(receipt).replace("\\", "/")}

    def out(state, summary, category=None, detail=None, **kw):
        return E.make(operation, op_id, state=state, summary=summary, avatar=who, candidate=cand, stage=doc.get("state"), evidence=ev, failure=(E.failure(category, detail) if category else None), data=data, **kw)
    s = doc.get("state")
    if s == "PREPARED":
        reg = OWN.launch_dir(repo, product) / ("%s.json" % op_id)
        st = OWN.launch_state(repo, reg) if reg.is_file() else None
        if st and st["state"] == OWN.IN_FLIGHT:
            return out("PENDING", "running: %s; nothing else is started" % st["why"], next_permitted=[{"operation": "job-status", "why": "query again"}])
        return out("FAILED", "the job was prepared and its outcome is not recorded (its dispatcher is gone); it is NOT relaunched and nothing is inferred: another attempt is a new job", "WORKER_LOST",
                   "receipt %s says PREPARED with no live dispatcher" % receipt)
    if s == "INCOMPLETE":
        return out("FAILED", "the successor %s was built but NOT measured; nothing here is evidence of a repair, and the job is not resumed: another attempt is a new job and tag"
                   % (doc.get("successor") or {}).get("tag"), "MISSING_ARTIFACT", "; ".join(doc.get("missing") or []) or str(doc.get("error")))
    if s == "AWAITING_VERIFICATION":
        m = doc.get("measured") or {}
        succ = (doc.get("successor") or {}).get("tag")
        judged, verification, problem = _bound_disposition(repo, job, doc, receipt, op_id)
        if problem:
            data["disposition_problem"] = problem                                                    # the receipt stays as written; a disposition that does not bind to this job is shown as what it is, and is not shown as a result
            return out("UNKNOWN", "a disposition is recorded for %s but it does not bind to this job, so it is not shown as this repair's outcome; nothing was changed and nothing will be retried" % succ, "WRONG_CANDIDATE", problem)
        if judged:
            data["lead_disposition"] = {k: judged.get(k) for k in ("state", "by", "recorded_utc", "reason", "retained_instead")}
            data["verification"] = verification
            feedback = _jload(Path(repo) / "avatar-projects" / str(product) / "ship" / ("SHIP-CANDIDATE-%s.json" % succ))
            feedback = feedback.get("appearance_feedback") if isinstance(feedback, dict) else None
            data["appearance_review"] = ({"state": feedback.get("state"), "detail": feedback.get("what")} if isinstance(feedback, dict) and feedback.get("state") in ("APPROVED_BY_GARY", "REJECTED_BY_GARY", "CHANGE_REQUESTED_BY_GARY") else
                                         {"state": "INTERNAL_REVIEW_REQUIRED", "detail": "The Lead must complete the exact successor's internal visual review before requesting Gary's approval. A technical disposition is not visual readiness."})
            return out("OK", "the successor %s was verified against its parent %s and recorded %s by %s. This is the Lead's technical disposition, not a visual approval or a runtime result. %s"
                       % (succ, job.get("parent_tag"), judged["state"], judged.get("by"), judged.get("reason")), next_permitted=[{"operation": "context", "why": "the defect's own state is derived from its records"}])
        return out("OK", "the successor %s was built and measured; it awaits verification against its parent (matched views, the recorded limits) and a recorded disposition. Unity classes changed: %s"
                   % (succ, ", ".join(m.get("unity_classes_changed") or []) or "none"),
                   next_permitted=[{"operation": "context", "why": "the defect stays open until a disposition is recorded (python -m tools.af.recipes disposition)"}])
    return out("FAILED", "the controller repair failed; %s stays the candidate and nothing was changed on it" % ("%s (%s)" % (who["tag"], str(parent)[:12]) if who["tag"] else str(parent)[:12]), "INTERNAL", str(doc.get("error") or s)[:600])


@register("controller-repair", "Execute ONE prepared af-controller-repair/1 job: a successor whose Blender candidate is byte-identical to its parent and whose Unity FX controller is rebuilt from the "
                               "job's spec, through the existing ship chain (project, build, readback, captures, regression) plus the job's extra measured poses. A success is AWAITING_VERIFICATION, never "
                               "closure or approval.",
          (Arg("job", "json", True, "the prepared af-controller-repair/1 job: the object, or the path of its JSON file"),
           Arg("avatar", "string", False, "an avatar id: the job must then name that avatar's current ship candidate"),
           Arg("owner_epoch", "integer", False, "the caller's mission ownership epoch (tools.af.mission): a superseded owner is refused")), mutating=True, resume=RESUME_CONTROLLER, cancel=CANCEL_CONTROLLER)
def controller_repair(repo, args):
    from factory import storage as ST
    from factory.avatar import finish as FIN
    from factory.ops import ownership as OWN
    from tools.phase import controller_repair as CR
    repo = Path(repo)
    job, problem = _load_json(repo, args["job"])
    if problem or not isinstance(job, dict):
        return E.make("controller-repair", J.operation_id("controller-repair", args), state="REFUSED", failure=E.failure("MISSING_ARTIFACT", problem or "the job is not a JSON object"), summary="no prepared job could be read; nothing ran")
    asked = J.strip_identity(job)
    product, parent, rid = asked.get("product"), asked.get("candidate_sha256"), args.get("request_id")
    op_id = J.operation_id("controller-repair", {"job": asked}, parent)
    who = {"product": product, "avatar_id": args.get("avatar"), "tag": _tag_of(repo, product, parent)}
    cand = {"sha256": parent, "tag": who["tag"], "how": "the parent candidate the job names; it stays the candidate until the successor is verified"}

    def out(state, summary, category=None, detail=None, **kw):
        return E.make("controller-repair", op_id, state=state, summary=summary, avatar=who, candidate=cand, failure=(E.failure(category, detail) if category else None), **kw)
    if asked.get("schema") != CR.SCHEMA:
        return out("REFUSED", "not a prepared controller repair job; nothing ran", "POLICY_REFUSED", "an %s job is required" % CR.SCHEMA)
    try:
        receipt = CR.receipt_path(repo, asked)
    except Exception as exc:  # noqa: BLE001
        return out("REFUSED", "the job names no report path; nothing ran", "POLICY_REFUSED", str(exc))
    if receipt.is_file():
        bound = (_jload(receipt) or {}).get("job")
        if isinstance(bound, dict) and (bound.get("operation_id") or J.operation_id("controller-repair", {"job": J.strip_identity(bound)}, bound.get("candidate_sha256"))) != op_id:
            return out("REFUSED", "the job's report path already holds the receipt of another job; nothing ran", "POLICY_REFUSED", "%s records another operation; a new attempt needs a new report path" % receipt)
        doc = _controller_job_envelope(repo, "controller-repair", receipt)
        return {**doc, "avatar": {**doc["avatar"], "avatar_id": args.get("avatar")}}
    if args.get("avatar"):
        man = _jload(repo / "manifests" / ("%s.json" % args["avatar"]))
        if man is None:
            return out("REFUSED", "the avatar is not known; nothing ran", "MISSING_SOURCE", "no manifest manifests/%s.json" % args["avatar"])
        try:
            m_product, m_tag, m_sha = FIN.resolve_candidate(repo, man)
        except (ValueError, OSError) as exc:
            return out("REFUSED", "the avatar's current candidate cannot be resolved; nothing ran", "MISSING_SOURCE", str(exc))
        if product != m_product or parent != m_sha or asked.get("parent_tag") != m_tag:
            return out("REFUSED", "wrong candidate; nothing ran", "WRONG_CANDIDATE", "job does not name the selected avatar's current candidate (%s is on %s %s; the job names %s %s / %s)"
                       % (args["avatar"], m_tag, str(m_sha)[:12], product, asked.get("parent_tag"), str(parent)[:12]))
    try:
        CR.validate(repo, asked)
    except ValueError as exc:
        return out("REFUSED", "refused before anything started; nothing ran", "POLICY_REFUSED", str(exc))
    cap = B.capacity(repo, product)
    if not cap.get("ok"):
        return out("REFUSED", "repair not started: the host is short of resources; nothing was deleted", "RESOURCE_SHORTAGE", cap.get("why"))
    held = B.host_locks(repo).get("unity")
    if held:
        return out("PENDING", "repair not started: Unity is in use (%s); nothing was started. Re-send when it ends" % held, "LEASE_HELD", "waiting for: %s" % held)
    bound = {**asked, "operation_id": op_id, **({"request_id": rid} if rid else {})}
    fenced = OWN.register_launch(repo, product, op_id, epoch=args.get("owner_epoch"), receipt=receipt, label="controller:%s:%s" % (product, asked.get("defect_id")))
    if fenced:
        if fenced[0] == "LEASE_HELD":
            return out("PENDING", "this operation is already being dispatched; nothing was started twice", *fenced)
        return out("REFUSED", "%s; nothing ran" % ("this owner was replaced" if fenced[0] == "WORKER_LOST" else "this caller does not hold writable ownership"), *fenced)
    try:
        phase = ST.open_lifecycle(repo, op_id, "controller-repair %s %s" % (product, asked.get("defect_id")), round(1.5 + B.unity_need_gb(repo, product), 2), phase="unity-chain", measured=B.storage_measure(repo))
    except Exception as exc:  # noqa: BLE001
        OWN.settle_launch(repo, product, op_id, receipt)
        return out("REFUSED", "repair not started: the disk budget refuses this job; nothing ran", "RESOURCE_SHORTAGE", str(exc))
    box = {}
    try:
        B.run_controller_repair(repo, bound)
    except FileExistsError:
        box["raced"] = True
    except Exception as exc:  # noqa: BLE001
        box["refused"] = str(exc)
    phase.release(next_need_gb=0.0)
    OWN.settle_launch(repo, product, op_id, receipt)
    if box.get("refused") is not None and not receipt.is_file():
        ST.close_lifecycle(repo, op_id, "refused")
        return out("REFUSED", "refused by the executor's own checks; %s stays the candidate and nothing was changed" % _named(repo, product, parent), _classify(box["refused"]), box["refused"])
    if not receipt.is_file():
        return out("UNKNOWN", "the dispatch left no receipt; no result is claimed", "STALE_EVIDENCE", "run returned without writing %s" % receipt)
    doc = _controller_job_envelope(repo, "controller-repair", receipt)
    if (doc.get("data") or {}).get("job_state") != "AWAITING_VERIFICATION":
        ST.close_lifecycle(repo, op_id, str((doc.get("data") or {}).get("job_state") or doc.get("state")).lower())
    return {**doc, "avatar": {**doc["avatar"], "avatar_id": args.get("avatar")}}


# --------------------------------------------------------------------------- preservation-verify
def _scope_of(doc):
    if isinstance(doc, list):
        return doc
    if isinstance(doc, dict):
        return doc.get("mutable_scope") if "mutable_scope" in doc else (doc.get("spec") or {}).get("mutable_scope")
    return None


@register("preservation-verify", "Recompute what changed between an exact parent blend and a successor (cached component snapshots; no application) and say whether every difference lies inside "
                                 "the declared scope. An out-of-scope or regressing successor is REGRESSION_REJECTED and the parent is named as the retained candidate. Read-only.",
          (Arg("product", "string", True, "the product whose component membership applies"), Arg("parent", "string", True, "the exact parent .blend"), Arg("successor", "string", True, "the successor .blend"),
           Arg("scope", "json", False, "the declared mutable_scope: {\"mutable_scope\": [...]}, a prepared job, or the path of either; default: the scope in <successor>.preservation.json when bound to these bytes")),
          mutating=False, resume=NO_JOB, cancel=NO_JOB)
def preservation_verify(repo, args):
    from factory.avatar import coverage as CV, regional_authority as RA
    from tools.phase import component_digest as CD, component_membership as CM, preservation_gate as PG
    repo = Path(repo)
    product = args["product"]
    parent, succ = _at(repo, args["parent"]), _at(repo, args["successor"])
    missing = [str(p) for p in (parent, succ) if not p.is_file()]
    if missing:
        return E.make("preservation-verify", J.operation_id("preservation-verify", args), state="REFUSED", avatar={"product": product},
                      failure=E.failure("MISSING_ARTIFACT", "absent: %s" % ", ".join(missing)), summary="nothing was compared: a file is missing, and no other file stands in for it")
    psha, ssha = J.sha256(parent), J.sha256(succ)
    op_id = J.operation_id("preservation-verify", args, psha)
    who = {"product": product, "avatar_id": None, "tag": _tag_of(repo, product, psha)}
    cand = {"sha256": psha, "tag": who["tag"], "how": "the exact parent; it stays the retained candidate whatever this check finds"}
    retained = _named(repo, product, psha)
    rec_path = Path(str(succ) + ".preservation.json")
    rec = _jload(rec_path) if rec_path.is_file() else None
    bound = isinstance(rec, dict) and (rec.get("input") or {}).get("sha256") == psha and (rec.get("output") or {}).get("sha256") == ssha
    ev = [E.evidence(parent, "parent", psha), E.evidence(succ, "successor", ssha)] + ([E.evidence(rec_path, "preservation-record")] if rec is not None else [])
    pres = {"ok": None, "record": str(rec_path).replace("\\", "/") if rec is not None else None, "problems": []}
    regen = [{"operation": "tools/phase/component_snapshot.py", "why": "take the component snapshot of %s through the Blender queue, then verify again" % s[:12]}
             for s in (psha, ssha) if not (PG.snapshot_dir(repo) / s).with_suffix(".npz").is_file()]

    def out(state, summary, category=None, detail=None, **kw):
        return E.make("preservation-verify", op_id, state=state, summary=summary, avatar=who, candidate=cand, evidence=ev, failure=(E.failure(category, detail) if category else None), **{"preservation": pres, **kw})
    scope = None
    if args.get("scope") is not None:
        doc, problem = _load_json(repo, args["scope"])
        if problem:
            return out("REFUSED", "the declared scope could not be read; nothing was compared", "MISSING_ARTIFACT", problem)
        scope = _scope_of(doc)
    elif bound:
        scope = rec.get("mutable_scope")
    if scope is None:
        return out("UNKNOWN", "no declared scope: nothing says what the successor was allowed to change, so nothing is called preserved; %s stays the candidate" % retained, "MISSING_SOURCE",
                   "pass scope (the job's mutable_scope); the record beside the successor is %s" % ("for other bytes" if rec is not None else "absent"))
    source = None
    if not regen:
        sa, sb = CD.load(PG.snapshot_dir(repo) / psha), CD.load(PG.snapshot_dir(repo) / ssha)
        ev += [E.evidence((PG.snapshot_dir(repo) / s).with_suffix(".npz"), "component-snapshot") for s in (psha, ssha)]
        if (sa.get("blend") or {}).get("sha256") != psha or (sb.get("blend") or {}).get("sha256") != ssha:
            return out("UNKNOWN", "a cached snapshot is not of the file it is filed under; nothing is concluded", "STALE_EVIDENCE", "regenerate the component snapshots of %s and %s" % (psha[:12], ssha[:12]))
        if CV.components(repo, product) is None:
            return out("REFUSED", "the product declares no components, so nothing can be shown unchanged", "UNSUPPORTED", "avatar-projects/%s/coverage.json declares no `components`" % product)
        pin = CM.for_snapshot(repo, product, sa)
        if pin is None:
            return out("UNKNOWN", "the parent is not a retained candidate with a pinned part membership; nothing is concluded", "MISSING_SOURCE", "candidate %s has no pinned component membership for %s" % (psha[:12], product))
        try:
            cmp_ = CD.compare(sa, sb, pin)
        except (CD.AmbiguousMapping, CD.MembershipError) as exc:
            return out("UNKNOWN", "the two files cannot be put in correspondence; nothing is called preserved and nothing is guessed", "AMBIGUOUS_ANATOMY", "%s: %s" % (type(exc).__name__, exc))
        problems = RA.preservation_problems(cmp_, scope or [])
        changed = [[c, t, cmp_["components"][c][t]["row_count"]] for c, t in CD.changed(cmp_)]
        source = "recomputed from the two component snapshots"
        if bound and rec.get("ok") is not None and bool(rec.get("ok")) != (not problems):
            pres["problems"] = problems
            return out("UNKNOWN", "contradictory evidence: the gate's record and the recomputation disagree; neither is used", "STALE_EVIDENCE",
                       "<successor>.preservation.json says ok=%s; recomputing from the snapshots finds %d problem(s). Regenerate both snapshots and re-run the writer's postflight" % (rec.get("ok"), len(problems)),
                       data={"changed": changed})
    elif bound:
        problems, changed, source = list(rec.get("problems") or []), rec.get("changed"), "the gate's own record, bound to exactly these bytes (not recomputed: no cached snapshot)"
        if rec.get("ok") is None:
            return out("UNKNOWN", "the gate's record states no verdict; nothing is concluded", "STALE_EVIDENCE", "regenerate the component snapshots", next_permitted=regen)
    else:
        why = ("the record beside the successor is bound to other bytes (input %s, output %s): a stale record, not used" % (str((rec.get("input") or {}).get("sha256"))[:12], str((rec.get("output") or {}).get("sha256"))[:12])
               if isinstance(rec, dict) else "no cached component snapshot and no preservation record exist for these bytes")
        return out("UNKNOWN", "preservation is UNVERIFIED for this pair; no earlier PASS is used; %s stays the candidate" % retained, "STALE_EVIDENCE" if isinstance(rec, dict) else "MISSING_ARTIFACT",
                   "%s. Regenerate: %s" % (why, "; ".join(x["why"] for x in regen)), next_permitted=regen)
    pres["problems"] = problems
    # A REGRESSION is a check the parent PASSES whose newest bound result on the successor is a failure (coverage's own newest-result rule).  A check that fails on both is an unrepaired
    # defect, reported as still failing: it rejects nothing (found on the real z4c -> z4d pair, where the finger checks fail on both and the 14 changed rows are exactly the declared ones).
    try:
        fails = [u for u in CV.status(repo, product, ssha)["unverified"] if str(u["why"]).startswith("a later ")]
        passed = set(CV.status(repo, product, psha)["covered"]) if fails else set()
    except Exception:  # noqa: BLE001
        fails, passed = [], set()
    failing, still = [u for u in fails if u["id"] in passed], [u for u in fails if u["id"] not in passed]
    data = {"changed": changed, "source": source, "scope": scope, "regressions": failing, "still_failing": still}
    if problems or failing:
        lost = _not_carried(repo, product, psha, ssha)
        data["evidence_not_carried"] = lost
        pres["ok"] = not problems
        detail = "; ".join(problems + ["%s: %s" % (u["id"], u["why"]) for u in failing])
        return out("REFUSED", "the successor is REJECTED (%s); %s is retained as the last verified candidate and no older appearance is substituted" % ("out of scope" if problems else "regressing", retained),
                   "REGRESSION_REJECTED", "%s. Retained: %s. Evidence of the parent that does not carry to it: %s"
                   % (detail, retained, "unknown" if lost is None else ", ".join("%s (%s)" % (x["id"], x["why"]) for x in lost) or "none declared"), data=data,
                   next_permitted=[{"operation": "context", "why": "the defect stays open on the retained candidate"}])
    pres["ok"] = True
    unrepaired = ("; %d check(s) fail on the successor as they do on the parent (%s): not a regression, and not repaired" % (len(still), ", ".join(u["id"] for u in still))) if still else ""
    return out("OK", "every difference between %s and the successor %s lies inside the declared scope (%s)%s; %s" % (retained, ssha[:12], source, unrepaired, NOT_APPROVAL), stage="PRESERVED", data=data,
               next_permitted=[{"operation": "inspect", "why": "the changed region must be looked at"}, {"operation": "af-avatar finish-repair --closure", "why": "a typed closure needs the repair's own measurement"}])


# --------------------------------------------------------------------------- preview-open
@register("preview-open", "Open the verified candidate in the existing live preview (best effort). It reads and changes no gate; a preview is not approval and not a live inspection by itself.",
          (Arg("avatar", "string", True, "a product or an avatar id"), Arg("tag", "string", False, "the ship tag to open (default: the candidate under test)"),
           Arg("lineage", "string", False, "the lineage the preview is bound to (default: the product's single defect lineage)"), Arg("region", "string", False, "a region to frame")),
          mutating=True, resume=RESUME_PREVIEW, cancel=CANCEL_PREVIEW)
def preview_open(repo, args):
    repo = Path(repo)
    r = _resolve(repo, args["avatar"])
    tag = args.get("tag") or r["tag"]
    op_id = J.operation_id("preview-open", {"product": r["product"], "tag": tag, "lineage": args.get("lineage"), "region": args.get("region")}, r["sha256"])
    base = dict(avatar={**_who(r), "tag": tag}, candidate=_cand(r))

    def out(state, summary, category=None, detail=None, **kw):
        return E.make("preview-open", op_id, state=state, summary=summary, failure=(E.failure(category, detail) if category else None), **{**base, **kw})
    if r["problem"] or not tag:
        return out("REFUSED", "no preview: the avatar or its candidate is not known; " + LIVE_UNMET, "MISSING_SOURCE", r["problem"] or "the candidate is not a recorded ship candidate", candidate=None)
    if not (repo / "avatar-projects" / r["product"] / "ship" / ("export-%s.json" % tag)).is_file():
        return out("REFUSED", "no preview: %s was not exported through the chain; %s" % (tag, LIVE_UNMET), "VISUAL_UNAVAILABLE", "no export record avatar-projects/%s/ship/export-%s.json" % (r["product"], tag))
    lineage = args.get("lineage")
    if not lineage:
        from factory.avatar import defect_inventory as DI
        found = sorted({d["lineage"] for d in DI.inventory(repo, r["product"]).get("defects") or [] if d.get("lineage")})
        if len(found) != 1:
            return out("REFUSED", "no preview: the lineage is not unique; name it", "MISSING_SOURCE", "lineages on record for %s: %s" % (r["product"], ", ".join(found) or "none"))
        lineage = found[0]
    try:
        res = B.publish_preview(r["product"], lineage, tag, region=args.get("region"), repo=repo) or {}
    except Exception as exc:  # noqa: BLE001 - opening is best effort and never changes a gate
        return out("REFUSED", "the preview was not opened (no gate is affected); %s. Fallback: press Win+PrtScn with the Editor on %s %s and say 'look at my screen'" % (LIVE_UNMET, r["product"], tag),
                   "VISUAL_UNAVAILABLE", "%s: %s" % (type(exc).__name__, exc))
    data = {k: res.get(k) for k in ("preview_id", "state", "queued", "opened", "message")}
    if res.get("queued"):
        return out("PENDING", "preview queued: the application is in use; no competing Editor was opened; " + LIVE_UNMET, "LEASE_HELD", str(res.get("message")), data=data)
    if res.get("opened") is False:
        return out("FAILED", "the preview was not opened (no gate is affected); " + LIVE_UNMET, "VISUAL_UNAVAILABLE", str(res.get("message") or res.get("error")), data=data)
    return out("OK", "preview of %s %s opened (%s); it is not approval, and the live inspection still has to be carried out in it" % (r["product"], tag, res.get("state")), stage=res.get("state"), data=data)


# --------------------------------------------------------------------------- jobs, found by operation id or request id in the executors' own records
def _find_job(repo, ident, operation, *, adopt=False, epoch=None):
    """The envelope of the job `ident` names: a repair (its receipt) or a capture (its manifest / marker); None when no record carries it."""
    repairs = J.find_repairs(repo, ident)
    if repairs:
        doc = _repair_job_envelope(repo, operation, repairs[-1][0], adopt=adopt, epoch=epoch)
        if len(repairs) > 1:
            doc.setdefault("data", {})["other_receipts"] = [str(p).replace("\\", "/") for p, _ in repairs[:-1]]
        return doc
    caps = J.find_captures(repo, ident)
    return _capture_job_envelope(repo, operation, ident, caps[-1]) if caps else None


def _no_job(operation, ident):
    return E.make(operation, ident, state="UNKNOWN", failure=E.failure("MISSING_ARTIFACT", "no repair receipt and no capture manifest or marker carries the id %s" % ident), data={"job_state": "NOT_RECORDED"},
                  summary="no record of %s exists: nothing was accepted under this id, so nothing is running, finished or resumable" % ident)


ID_ARG = Arg("operation_id", "string", True, "the operation id of the job, or the request_id it was sent with")


@register("job-status", "The state of a job, found by its operation id or request id in the executor's own records and derived now: a repair from its receipt, the writer's artifacts and the "
                        "Blender queue; a capture from the Editor's marker, the runner's manifest and its outputs. Read-only.", (ID_ARG,), mutating=False, resume=NO_JOB, cancel=NO_JOB)
def job_status(repo, args):
    return _find_job(repo, args["operation_id"], "job-status") or _no_job("job-status", args["operation_id"])


@register("storage-status", "The shared storage budget as it stands now (factory/storage.py): level OK / EXPOSED / LOW / CRITICAL, free space, what running jobs have reserved, what each external "
                            "writer (VRChat cache, page file, other applications) may still write, growth rate and time to the floor, and stale reservations of jobs that died. "
                            "Read-only; with record it appends one observation to the bounded growth history.",
          (Arg("need_gb", "integer", False, "the peak a job about to start would need, to ask whether it could launch now"),
           Arg("record", "boolean", False, "append this reading to the growth history (the bridge does, at most every few minutes)")),
          mutating=False, resume=NO_JOB, cancel=NO_JOB)
def storage_status(repo, args):
    from factory import storage as ST
    op_id = J.operation_id("storage-status", {"need_gb": args.get("need_gb") or 0})
    try:
        st = ST.status(repo, record=bool(args.get("record")), need_gb=float(args.get("need_gb") or 0))
    except Exception as exc:  # noqa: BLE001 - an unreadable budget or disk is UNKNOWN, never OK
        return E.make("storage-status", op_id, state="UNKNOWN", failure=E.failure("INTERNAL", "the storage status could not be read: %r" % (exc,)), summary="storage status unknown")
    low = st["level"] in ("LOW", "CRITICAL") or not st["launch_ok_for_need"]
    nxt = [{"operation": "storage-status", "why": "re-read after a person has run the reviewed reclaim (python -m factory.storage retention / tools/worktree_reclaim_manifest.py write the manifests)"}] if st["level"] != "OK" else []
    # The READ succeeded, so the state is OK and carries no failure (an OK envelope never does); a shortage is the stage, the summary and data.shortage.
    return E.make("storage-status", op_id, state="OK", stage=st["level"], data={**st, "shortage": bool(low)}, next_permitted=nxt,
                  summary="%s%s: %s" % (st["level"], " (a job needing this much could NOT start now)" if low else "", st["why"]))


@register("job-resume", "Reconcile an interrupted job without retrying it: a repair whose writer finished before its result was recorded is adopted from its artifacts (final receipt and attempt, "
                        "once); a running or queued job is PENDING; an interrupted one names exactly what is missing. Nothing is launched.",
          (ID_ARG, Arg("owner_epoch", "integer", False, "the caller's mission ownership epoch: a superseded owner may not adopt")), mutating=True,
          resume=(False, "it IS the resume of finish-repair and inspect, and is itself safely repeated"), cancel=NO_JOB)
def job_resume(repo, args):
    return _find_job(repo, args["operation_id"], "job-resume", adopt=True, epoch=args.get("owner_epoch")) or _no_job("job-resume", args["operation_id"])


@register("job-cancel", "Answer a cancel request. No operation of this interface can be cancelled (see each operation's stated reason); this reports the job's state and terminates nothing.",
          (ID_ARG,), mutating=False, resume=NO_JOB, cancel=(False, "it is where a cancel request is answered; it starts no job"))
def job_cancel(repo, args):
    from factory.ops import registry
    doc = _find_job(repo, args["operation_id"], "job-cancel")
    if doc is None:
        return _no_job("job-cancel", args["operation_id"])
    kind = (doc.get("data") or {}).get("job_operation") or "finish-repair"
    why = registry.operations()[kind].cancel[1]
    return E.make("job-cancel", doc["operation_id"], state="REFUSED", avatar=doc["avatar"], candidate=doc["candidate"], stage=doc["stage"], evidence=doc["evidence"], data=doc.get("data"),
                  failure=E.failure("UNSUPPORTED", "%s cannot be cancelled: %s" % (kind, why)),
                  next_permitted=[{"operation": "job-status", "why": "its outcome is reported from its executor's records"}],
                  summary="not cancelled: the job is %s; nothing was terminated" % doc["stage"])
