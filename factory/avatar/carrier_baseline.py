"""MANDATORY WHOLE-AVATAR BASELINE GATE.

Gary's standing direction (2026-10-10, after the Relay carrier rejections): every generated avatar must have a VERIFIED WHOLE-AVATAR CARRIER BASELINE before eyes, hands, rigging, skinning, export, Unity, certification or human testing.
An untouched region is not acceptable merely because it matches a defective parent; regional success cannot establish whole-avatar readiness.

STATE IS DERIVED, NEVER READ FROM ONE RECORD (record_not_live).  Nothing here accepts a verification file, a handwritten verdict or a path on its own say-so.  BASELINE_READY(product) holds only when ALL of these join live:

  1. OPERATION   a canonical completion of kind ``carrier`` in the product's chronicle, resolved BY OPERATION ID through ``factory.qa.operation_ledger`` (the reviewed trusted-operations registry pin, the launcher attestation,
                 the plan/writer receipts, exact input/output roles, every item re-hashed).  The REAL registry is EMPTY, so nothing real can satisfy this until Codex approves a registration.
  2. CANDIDATE   a real candidate file named by the operation; repository-relative paths resolve against ``repo_root``; the bytes are re-hashed on EVERY read; a missing, moved, changed, ruled (REJECTED / SUPERSEDED / NOT_IN_CHAIN),
                 REGION_ONLY or foreign-lineage candidate refuses.
  3. SOURCE      the approved construction source resolved through the canonical avatar-project resolver (the project's one SCHEDULABLE whole-character EXACT_SOURCE_EXTRACTION writer -> ``project.source`` -> ``project.verify_source``,
                 which re-hashes the bytes), approved in ``source_approval``, not a recorded candidate and not ruled.  The operation must have consumed exactly these bytes.
  4. EVIDENCE    the operation's verification evidence says ok with no violated check and is bound to this candidate, this source, the recipe version, the tool code hash and the consumed COMPLETE parameters' digest.
  5. VISUAL      Gary's VERIFIED console verdict (``face_records`` ceremony, gate GATE-CARRIER-BASELINE-VISUAL) for these exact candidate bytes, whose recorded bindings equal the LIVE source hash, evidence hash, candidate and lineage and
                 a matched-view coverage manifest whose current bytes and every capture re-hash and which covers textured, clay and wireframe.  There is NO other way to establish a visual verdict; a string such as ``by="Gary"`` is nothing.

A numeric verification alone is NEVER ready (VERIFIED_PENDING_VISUAL).  Every product requires the baseline (no exemption list).  Method parameters are per product and are never read from another.  The stage policy is
``contracts/carrier-baseline-stage-policy.json`` (exact names, fail closed)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

POLICY = "contracts/carrier-baseline-policy.json"
STAGE_POLICY = "contracts/carrier-baseline-stage-policy.json"
KIND = "carrier"
KIND_COMPONENTS = "assembly_baseline"
KIND_REPAIR = "repair_base"
KINDS = (KIND, KIND_COMPONENTS, KIND_REPAIR)
COMPONENT_EVIDENCE_SCHEMA = "af-component-baseline-verification/2"
REPAIR_EVIDENCE_SCHEMA = "af-component-repair-base/1"
REGISTERED_STAGE = "source_carrier_verify"
EVIDENCE_SCHEMA = "af-source-carrier-verification/1"
ORDER = ("BASELINE_READY", "VERIFIED_PENDING_VISUAL", "REPAIR_BASE_READY", "VISUAL_FAIL", "STALE", "AMBIGUOUS", "UNVERIFIED_OPERATION", "REQUIRED_MISSING")
_HEX = set("0123456789abcdef")


class BaselineRefused(RuntimeError):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _is_sha(x) -> bool:
    return isinstance(x, str) and len(x) == 64 and not set(x) - _HEX


def policy(repo_root, product) -> dict:
    """EVERY product requires the baseline.  There is no exemption list: a product whose lineage predates the rule reports REQUIRED_MISSING (baseline migration needed) and is not bypassed."""
    p = Path(repo_root) / POLICY
    doc = json.loads(p.read_text("utf-8")) if p.is_file() else {}
    if doc.get("grandfathered"):
        raise BaselineRefused("carrier-baseline-policy.json lists exemptions; the mandatory whole-avatar baseline gate admits none")
    return {"required": True}


# ------------------------------------------------------------------------------------------ stage policy (explicit, exact names, fail closed)
def stage_policy(repo_root=None) -> dict:
    """{'exempt': {stage: class}, 'repair_writers': set, 'never_repair': set, 'problem': str|None}.  Exact names only.  ``repair_writers`` are the corrective Blender writers the constrained REPAIR_BASE_READY state may authorize;
    ``never_repair`` (Unity handoff, export, scene assembly, certification, human test, promotion, publication) can never be authorized by it.  Overlap or an unreadable policy fails closed: no exemption, no repair writer."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    try:
        doc = json.loads((root / STAGE_POLICY).read_text("utf-8"))
        if doc.get("schema") != "af-carrier-baseline-stage-policy/1":
            raise ValueError("schema")

        def names(key):
            out = []
            for name in (doc.get(key) or {}).get("stages") or []:
                if not isinstance(name, str) or not name or name != name.strip():
                    raise ValueError(f"bad stage name {name!r}")
                out.append(name)
            return out
        exempt = {}
        for key in ("read_only_diagnostic", "source_intake", "carrier_operation"):
            for name in names(key):
                exempt[name] = key
        repair, never = set(names("repair_writers")), set(names("never_repair"))
        if repair & never or repair & set(exempt):
            raise ValueError("a repair writer is also exempt or never-repair")
        return {"exempt": exempt, "repair_writers": repair, "never_repair": never, "problem": None}
    except (OSError, ValueError, AttributeError) as exc:
        return {"exempt": {}, "repair_writers": set(), "never_repair": set(), "problem": f"the stage policy cannot be read ({exc}): every stage requires the baseline"}


def stage_requires_baseline(stage, repo_root=None) -> bool:
    """FAIL CLOSED.  True unless the EXACT stage name is registered as READ_ONLY_DIAGNOSTIC, SOURCE_INTAKE or the carrier operation itself.  A renamed stage, an unlisted stage and a name that merely contains a diagnostic word
    all require the baseline; no pattern is consulted."""
    if not isinstance(stage, str) or not stage.strip():
        return True
    return stage not in stage_policy(repo_root)["exempt"]


# ------------------------------------------------------------------------------------------ live joins
def _fr():
    from factory.qa import face_records
    return face_records


def resolve_approved_source(repo_root, product) -> dict:
    """{'id','path','sha256','project_sha256','lineage'} of the product's approved construction source, through the CANONICAL project resolver, with its CURRENT bytes re-hashed.  Raises BaselineRefused otherwise."""
    from factory.avatar import project as P
    from factory.qa import packet_guard as PG
    try:
        project = P.load_project(repo_root, product)
        writers = [(n, w) for n, w in (project.get("writers") or {}).items()
                   if w.get("derivation") == "EXACT_SOURCE_EXTRACTION" and w.get("region") == "whole-character" and w.get("status") == "SCHEDULABLE"]
        if len(writers) != 1:
            raise BaselineRefused(f"{product!r} registers {len(writers)} whole-character EXACT_SOURCE_EXTRACTION writers; the approved construction source must be named by exactly one (baseline migration needed otherwise)")
        name, w = writers[0]
        ids = list(w.get("source_ids") or [])
        if len(ids) != 1:
            raise BaselineRefused(f"writer {name!r} names {len(ids)} construction sources, not one")
        src = P.source(project, ids[0])
        if src.get("kind") != "3d":
            raise BaselineRefused(f"source {ids[0]!r} is {src.get('kind')}, not a 3D construction source")
        bound = P.verify_source(repo_root, src)                      # re-hashes the bytes; refuses missing / stale / REGION_ONLY
    except P.ProjectError as exc:
        raise BaselineRefused(f"the approved construction source cannot be resolved: {exc}") from exc
    if ids[0] not in ((project.get("source_approval") or {}).get("source_ids") or []):
        raise BaselineRefused(f"source {ids[0]!r} is not named by the project's source_approval: it is not an approved source")
    if bound["sha256"] in set((project.get("candidates") or {}).get("all_known", [])):
        raise BaselineRefused("the construction source is a recorded candidate, not an approved source")
    ruled = PG.rejection_ruling(repo_root, product, bound["sha256"])
    if ruled:
        raise BaselineRefused(f"the construction source carries a standing {ruled.get('ruling')} ruling: superseded or refused source authority")
    return {"id": ids[0], "path": bound["path"], "sha256": bound["sha256"], "project_sha256": project["_sha256"], "lineage": project.get("lineage_id"), "product": project["product_id"]}


def candidate_problems(repo_root, product, path, expected_sha=None) -> tuple:
    """(sha256 | None, problems).  The candidate must be a real readable file (repository-relative paths resolve against repo_root), is RE-HASHED now, and must be eligible by the live rulings."""
    from factory.qa import packet_guard as PG
    if not path:
        return None, ["no candidate path: a baseline is a verdict about a real, current file"]
    p = Path(path)
    if not p.is_absolute():
        p = Path(repo_root) / p
    if not p.is_file():
        return None, [f"the candidate {path} is missing (moved or deleted): UNMEASURED"]
    try:
        sha = sha256_file(p)
    except OSError as exc:
        return None, [f"the candidate {path} cannot be read: {exc}"]
    out = []
    if expected_sha and sha != expected_sha:
        out.append(f"the candidate's current bytes {sha[:12]} are not the verified bytes {expected_sha[:12]}: changed after verification")
    elig = PG.candidate_eligibility(repo_root, product, p)
    out += [f"the candidate is not eligible: {r}" for r in elig["reasons"]]
    project_candidates = {}
    try:
        from factory.avatar import project as P
        project_candidates = P.load_project(repo_root, product).get("candidates") or {}
    except Exception:
        pass
    if sha in {str(x.get("sha256")) for x in project_candidates.get("refused", []) if isinstance(x, dict)}:
        out.append("the candidate is in the project's refused candidate list")
    return sha, out


def _item(entry, side, role):
    return next((i for i in entry.get(side) or [] if i.get("role") == role), None)


def coverage_problems(repo_root, product, manifest_ref, candidate_sha, source_sha) -> tuple:
    """(manifest sha256 | None, problems): the matched-view manifest must exist NOW, hash to what was bound, be bound to THIS candidate and THIS source, have every capture re-hash and cover textured, clay and wireframe."""
    from factory.qa import carrier_visual_coverage as CV
    if not isinstance(manifest_ref, dict) or not manifest_ref.get("path") or not _is_sha(manifest_ref.get("sha256")):
        return None, ["no coverage manifest {path, sha256} is bound"]
    p = Path(manifest_ref["path"])
    p = p if p.is_absolute() else Path(repo_root) / p
    if not p.is_file():
        return None, [f"the coverage manifest {manifest_ref['path']} is missing"]
    sha = sha256_file(p)
    out = []
    if sha != manifest_ref["sha256"]:
        out.append("the coverage manifest's current bytes are not the bound manifest")
    try:
        ev = json.loads(p.read_text("utf-8"))
    except ValueError:
        return sha, out + ["the coverage manifest is not valid JSON"]
    if ev.get("source_sha256") != source_sha:
        out.append("the coverage manifest was captured against a different source")
    if ev.get("carrier_sha256") != candidate_sha:
        out.append("the coverage manifest was captured for a different candidate")
    cov = CV.coverage(p)
    if not cov["complete"]:
        out.append(f"matched visual coverage is incomplete ({len(cov['missing'])} missing views, {len(cov['capture_problems'])} capture problems)")
    return sha, out


def _common_candidate(repo_root, product, scope, entry, res):
    cand_item = _item(entry, "inputs", "candidate")
    if entry.get("product") != scope["product"] or entry.get("lineage") != scope["lineage"]:
        return None, {**res, "state": "STALE", "reason": f"the operation is for {entry.get('product')}/{entry.get('lineage')}, not the live {scope['product']}/{scope['lineage']}"}
    sha, bad = candidate_problems(repo_root, product, cand_item["path"], expected_sha=cand_item["sha256"])
    if bad:
        return None, {**res, "state": "STALE", "reason": "; ".join(bad)}
    return sha, None


def _component_eval(repo_root, product, scope, entry, sha, kind):
    """Shared evaluation of a component-authority operation (assembly_baseline or repair_base).  Returns (info, ev, ev_item, extras, why, early_problems)."""
    from factory.avatar import component_baseline as CB
    auth_item = _item(entry, "inputs", "authority")
    info, ap = CB.authority_check(repo_root, product, scope, auth_item, sha)
    if ap:
        return None, None, None, None, None, ap
    ev_item = _item(entry, "outputs", "evidence")
    try:
        ev = json.loads((Path(repo_root) / ev_item["path"]).read_text("utf-8"))
    except (OSError, ValueError):
        return None, None, None, None, None, ["the verification evidence cannot be read"]
    why = []
    want = COMPONENT_EVIDENCE_SCHEMA if kind == KIND_COMPONENTS else REPAIR_EVIDENCE_SCHEMA
    if not isinstance(ev, dict) or ev.get("schema") != want:
        return info, ev, ev_item, {}, [f"the evidence is not {want}"], []
    if not ev.get("ok") or (ev.get("preflight") or {}).get("violated"):
        why.append("the verification is not ok or violates a check")
    if ev.get("candidate_sha256") != sha or ev.get("authority_sha256") != info["authority_sha256"]:
        why.append("the evidence is not bound to this candidate and this component authority")
    why += CB.attribution_problems(ev.get("attribution"), info, sha)
    extras = {}
    if kind == KIND_REPAIR:
        plan_item = _item(entry, "inputs", "repair_plan")
        psha, pp, plan = CB.repair_plan_problems(repo_root, plan_item, info, sha, stage_policy(repo_root)["repair_writers"])
        why += pp
        if ev.get("repair_plan_sha256") != psha:
            why.append("the evidence is not bound to this repair plan")
        frozen = (plan or {}).get("frozen_regions") or []
        digs = ev.get("frozen_region_digests")
        if not isinstance(digs, dict) or set(digs) != set(frozen) or not all(CB._sha(v) for v in digs.values()):
            why.append("the evidence carries no digest for exactly the frozen regions")
        extras = {"plan": plan, "plan_sha256": psha}
    return info, ev, ev_item, extras, why, []


def _evaluate_completion(repo_root, product, scope, source_fn, entry, problems) -> dict:
    """One completion (carrier, assembly_baseline or repair_base) -> its state, joined against the live candidate, authority, lineage, rulings and verdict."""
    FR = _fr()
    kind = entry.get("kind")
    cand_item = _item(entry, "inputs", "candidate")
    res = {"operation_id": entry.get("operation_id"), "kind": kind, "candidate_sha256": (cand_item or {}).get("sha256"), "candidate_path": (cand_item or {}).get("path")}
    if problems:
        return {**res, "state": "UNVERIFIED_OPERATION", "reason": "; ".join(problems)}
    sha, early = _common_candidate(repo_root, product, scope, entry, res)
    if early:
        return early
    tool = entry.get("tool") or {}
    if kind in (KIND_COMPONENTS, KIND_REPAIR):
        info, ev, ev_item, extras, why, hard = _component_eval(repo_root, product, scope, entry, sha, kind)
        if hard:
            return {**res, "state": "STALE", "reason": "; ".join(hard)}
        if isinstance(ev, dict) and (ev.get("recipe_version") != tool.get("version") or ev.get("tool_code_sha256") != tool.get("code_sha256")):
            why = list(why) + ["the evidence's recipe version or tool code hash is not the registered tool the operation ran"]
        if why:
            return {**res, "state": "STALE", "reason": "; ".join(why), "candidate_sha256": sha}
        binding_key = info["authority_sha256"]
        if kind == KIND_REPAIR:
            aux = {a["role"]: {"source_id": a["source_id"], "path": info["source_paths"][a["source_id"]], "sha256": info["sources"][a["source_id"]]} for a in extras["plan"].get("auxiliary_sources", [])}
            return {**res, "candidate_sha256": sha, "state": "REPAIR_BASE_READY", "binding_key": binding_key, "writers": list(extras["plan"]["writers"]), "auxiliary": aux,
                    "authority": "constrained repair only: the declared corrective writers and diagnostic previews; never Unity, export, certification, human testing, promotion or publication",
                    "plan_sha256": extras["plan_sha256"]}
        bindings_base = {"authority_sha256": info["authority_sha256"], "component_sources_digest": info["component_sources_digest"], "appearance_target_sha256": info["appearance_target_sha256"],
                         "reference_contract_sha256": info["reference_contract_sha256"], "motif_authority_sha256": info["motif_authority_sha256"]}
        coverage_expected = {"candidate_sha256": sha, **bindings_base}
    else:
        ev_item = _item(entry, "outputs", "evidence")
        ev_path = Path(repo_root) / ev_item["path"]
        try:
            ev = json.loads(ev_path.read_text("utf-8"))
        except (OSError, ValueError):
            return {**res, "state": "STALE", "reason": "the verification evidence cannot be read"}
        try:
            source = source_fn()
        except BaselineRefused as exc:
            return {**res, "state": "STALE", "reason": str(exc)}
        src_item, par_item = _item(entry, "inputs", "source"), _item(entry, "inputs", "parameters")
        if src_item["sha256"] != source["sha256"] or Path(src_item["path"]).as_posix() != Path(source["path"]).as_posix():
            return {**res, "state": "STALE", "reason": "the operation did not consume this product's current approved construction source (path and bytes)"}
        pb = ev.get("parameter_binding") or {}
        why = []
        if ev.get("schema") != EVIDENCE_SCHEMA:
            why.append("the evidence is not an af-source-carrier-verification/1 record")
        if not ev.get("ok") or (ev.get("preflight_from_file") or {}).get("violated"):
            why.append("the verification is not ok or violates a check")
        if ev.get("candidate_sha256") != sha or ev.get("source_sha256") != source["sha256"]:
            why.append("the evidence is not bound to this candidate and this approved source")
        if pb.get("status") != "COMPLETE" or pb.get("recipe_version") != ev.get("recipe_version") or pb.get("tool_code_sha256") != ev.get("tool_code_sha256") or pb.get("file_sha256") != par_item["sha256"] or not _is_sha(pb.get("parameters_sha256")):
            why.append("the evidence does not bind COMPLETE parameters of this recipe version and tool code to the parameters the operation consumed")
        if (ev.get("support") or {}).get("materials") != "SINGLE_MATERIAL_ONLY":
            why.append("the evidence does not declare the single-material scope")
        if ev.get("recipe_version") != tool.get("version") or ev.get("tool_code_sha256") != tool.get("code_sha256"):
            why.append("the evidence's recipe version or tool code hash is not the registered tool the operation ran")
        if why:
            return {**res, "state": "STALE", "reason": "; ".join(why), "candidate_sha256": sha}
        binding_key = source["sha256"]
        bindings_base = {"source_sha256": source["sha256"]}
        coverage_expected = None
    verdict = FR.resolve_verdict(repo_root, product, FR.GATE_CARRIER, sha)
    expected = {"candidate_sha256": sha, "evidence_sha256": ev_item["sha256"], "lineage": scope["lineage"], "operation_id": entry["operation_id"], **bindings_base}
    base = {**res, "candidate_sha256": sha, "verdict": verdict["resolution"], "binding_key": binding_key, "coverage_expected": coverage_expected}
    if verdict["resolution"] in ("PENDING", "SUPERSEDED"):
        return {**base, "state": "VERIFIED_PENDING_VISUAL", "reason": f"no VERIFIED human visual verdict ({verdict['resolution']}: {verdict['why']})", "expected_bindings": expected}
    if verdict["resolution"] == "REJECTED":
        return {**base, "state": "VISUAL_FAIL", "reason": "the newest VERIFIED console verdict for these bytes is not an approval"}
    b = dict(verdict.get("bindings") or {})
    manifest = {"path": b.pop("coverage_manifest_path", None), "sha256": b.pop("coverage_manifest_sha256", None)}
    if b != expected:
        return {**base, "state": "STALE", "reason": "the approval was given against different bindings than the live authority, evidence, lineage and operation", "expected_bindings": expected}
    if coverage_expected is None:
        _, cp = coverage_problems(repo_root, product, manifest, sha, expected["source_sha256"])
    else:
        from factory.avatar import component_baseline as CB
        _, cp = CB.coverage_problems(repo_root, manifest, coverage_expected)
    if cp:
        return {**base, "state": "STALE", "reason": "; ".join(cp)}
    return {**base, "state": "BASELINE_READY", "verdict_by": verdict.get("decided_by"), "verdict_event_id": verdict.get("event_id")}


def status(repo_root, product) -> dict:
    """DERIVED state: BASELINE_READY | VERIFIED_PENDING_VISUAL | VISUAL_FAIL | STALE | UNVERIFIED_OPERATION | REQUIRED_MISSING (also the state of a product that predates the rule and needs migration).  Two different ready
    candidates are an ambiguity, not an answer."""
    from factory.qa import operation_ledger as OL
    repo_root = Path(repo_root)
    policy(repo_root, product)
    FR = _fr()
    try:
        scope = FR.scope(repo_root, product)
    except Exception as exc:
        return {"state": "REQUIRED_MISSING", "reason": f"the product and lineage cannot be resolved ({exc})"}
    try:
        ch = FR._chronicle(repo_root, product)
        FR._integrity(ch)
        rows = [r for r in FR._live_rows(ch, "operation_completed") if (r.get("entry") or {}).get("kind") in KINDS]
    except Exception as exc:
        return {"state": "UNVERIFIED_OPERATION", "reason": f"the operation ledger cannot be read as live ({exc})"}
    if not rows:
        return {"state": "REQUIRED_MISSING", "reason": "no verified whole-avatar carrier baseline operation is recorded (a product that predates the rule needs baseline migration; there is no exemption)"}
    cache = {}

    def source_fn():
        if "v" not in cache:
            cache["v"] = resolve_approved_source(repo_root, product)
        return cache["v"]
    seen, evaluated = set(), []
    for r in rows:
        opid = (r.get("entry") or {}).get("operation_id")
        if opid in seen:
            continue
        seen.add(opid)
        kind = (r.get("entry") or {}).get("kind")
        entry, problems = OL.resolve_completion(repo_root, product, kind, opid)
        evaluated.append(_evaluate_completion(repo_root, product, scope, source_fn, entry or r["entry"], problems))
    ready = {e["candidate_sha256"] for e in evaluated if e["state"] == "BASELINE_READY"}
    if len(ready) > 1:
        return {"state": "STALE", "reason": f"{len(ready)} different candidates are ready: an ambiguity is not a baseline", "candidates": evaluated}
    # one candidate, one live operation per kind: several live operations (or different authority bindings) for the same candidate are an ambiguity the gate REFUSES to resolve
    groups = {}
    for e in evaluated:
        if e["state"] != "UNVERIFIED_OPERATION":
            groups.setdefault((e["candidate_sha256"], e["kind"]), []).append(e)
    amb = {k: v for k, v in groups.items() if len(v) > 1}
    if amb:
        k, v = next(iter(amb.items()))
        return {"state": "AMBIGUOUS", "reason": f"{len(v)} live {k[1]} operations exist for candidate {str(k[0])[:12]} (binding keys {sorted({str(x.get('binding_key'))[:12] for x in v})}); the gate refuses to select one", "candidates": evaluated}
    best = min(evaluated, key=lambda e: ORDER.index(e["state"]))
    return {**best, "candidates": evaluated}


def require_baseline(repo_root, product, *, where) -> dict:
    st = status(repo_root, product)
    if st["state"] == "BASELINE_READY":
        return st
    raise BaselineRefused(f"{where}: {product!r} has no ready whole-avatar baseline ({st['state']}: {st.get('reason')}); eyes, hands, rigging, Unity, certification and human testing "
                          "need a verified whole-avatar carrier operation and Gary's bound visual verdict first")


def repair_bases(repo_root, product) -> list:
    """The live REPAIR_BASE_READY entries (exact candidate, plan hash, exact corrective writers).  Never a BASELINE.  Empty when the overall state is AMBIGUOUS."""
    st = status(repo_root, product)
    if st["state"] == "AMBIGUOUS":
        return []
    return [c for c in st.get("candidates", []) if c.get("state") == "REPAIR_BASE_READY"]


GEOMETRY_EXT = (".blend", ".glb", ".gltf", ".fbx", ".obj", ".ply", ".stl", ".usd", ".usda", ".usdc", ".abc")
JOB_INPUT_KEYS = ("construction_source", "candidate", "source", "input", "inputs", "parent", "base")


def _resolve(repo_root, path):
    p = Path(str(path))
    return (p if p.is_absolute() else Path(repo_root) / p).resolve()


def _geometry_pins(obj, key=None, _depth=0):
    """Every {path[, sha256]} pin or input-keyed string in a job that names a geometry file (the primary-candidate block `repair` is excluded by the caller)."""
    out = []
    if _depth > 12:
        return out
    if isinstance(obj, dict):
        p = obj.get("path")
        if isinstance(p, str) and p.lower().endswith(GEOMETRY_EXT):
            out.append(p)
        for k, v in obj.items():
            if k != "path":
                out += _geometry_pins(v, k, _depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            out += _geometry_pins(v, key, _depth + 1)
    elif isinstance(obj, str) and key in JOB_INPUT_KEYS and obj.lower().endswith(GEOMETRY_EXT):
        out.append(obj)
    return out


def repair_job_problems(repo_root, rb, job) -> list:
    """The repair job contract: ``job["repair"] = {"primary_candidate": {"path", "sha256"}, "auxiliary": [{"role", "path", "sha256"}]}``.  The primary candidate is the ONE file the writer edits: it must exist, re-hash to the repair plan's
    candidate AND be the file the repair base was verified on.  Auxiliary sources are allowed only as the plan's role-bound live authority sources.  Any other geometry input is refused; incidental evidence, receipt or reference
    hashes never satisfy the candidate check."""
    if not isinstance(job, dict) or not isinstance(job.get("repair"), dict):
        return ["the job declares no `repair` block (primary_candidate + auxiliary): a repair writer's candidate is bound by role, not found among incidental hashes"]
    rep = job["repair"]
    prim = rep.get("primary_candidate")
    out = []
    if not (isinstance(prim, dict) and isinstance(prim.get("path"), str) and isinstance(prim.get("sha256"), str)):
        return ["repair.primary_candidate must be {path, sha256}"]
    pf = _resolve(repo_root, prim["path"])
    if not pf.is_file():
        return [f"the primary candidate {prim['path']} does not exist"]
    live = sha256_file(pf)
    if live != prim["sha256"].lower():
        out.append(f"the job declares primary candidate sha256 {prim['sha256'][:12]} but the file's current bytes are {live[:12]}")
    if live != rb["candidate_sha256"]:
        out.append(f"the primary candidate's current bytes {live[:12]} are not the repair plan's candidate {rb['candidate_sha256'][:12]}")
    if _resolve(repo_root, rb["candidate_path"]) != pf:
        out.append("the primary candidate is not the file the repair base was verified on")
    allowed = {pf}
    aux = rep.get("auxiliary", [])
    if not isinstance(aux, list):
        return out + ["repair.auxiliary must be a list"]
    for a in aux:
        planned = rb["auxiliary"].get(a.get("role")) if isinstance(a, dict) else None
        if not planned:
            out.append(f"auxiliary input {a!r} has no role binding in the repair plan")
            continue
        af = _resolve(repo_root, a.get("path", ""))
        if af != _resolve(repo_root, planned["path"]) or not af.is_file() or sha256_file(af) != planned["sha256"] or str(a.get("sha256", "")).lower() != planned["sha256"]:
            out.append(f"auxiliary {a.get('role')!r} is not the plan's live authority source {planned['source_id']!r} at its current bytes")
        allowed.add(af)
    rest = {k: v for k, v in job.items() if k != "repair"}
    for gp in _geometry_pins(rest):
        if _resolve(repo_root, gp) not in allowed:
            out.append(f"undeclared geometry-producing input {gp!r}: only the primary candidate and the plan's role-bound auxiliary sources are permitted")
    return out


def authorize_stage(repo_root, product, stage, *, job=None, where=None) -> dict:
    """The launcher gate.  An exempt stage (read-only diagnostic, source intake, the carrier operation) passes.  Otherwise BASELINE_READY is required - EXCEPT that a corrective writer registered in the stage policy, named by EXACTLY
    ONE live REPAIR_BASE_READY plan, whose job declares that plan's exact candidate as its primary candidate (``job["repair"]``), may run.  An AMBIGUOUS state always refuses.  Unity handoff, export, certification, human
    testing, promotion and publication (and every unlisted stage) never pass on a repair base."""
    where = where or stage
    if not stage_requires_baseline(stage, repo_root):
        return {"authority": "EXEMPT_DIAGNOSTIC_OR_INTAKE"}
    st = status(repo_root, product)
    if st["state"] == "BASELINE_READY":
        return {"authority": "BASELINE_READY", "candidate_sha256": st["candidate_sha256"]}
    if st["state"] == "AMBIGUOUS":
        raise BaselineRefused(f"{where}: the live operations are ambiguous ({st.get('reason')}); nothing is authorized until exactly one remains")
    pol = stage_policy(repo_root)
    if isinstance(stage, str) and stage in pol["repair_writers"] and stage not in pol["never_repair"]:
        prim = ((job or {}).get("repair") or {}).get("primary_candidate") if isinstance(job, dict) and isinstance(job.get("repair"), dict) else None
        sha = None
        if isinstance(prim, dict) and isinstance(prim.get("path"), str):
            pf = _resolve(repo_root, prim["path"])
            sha = sha256_file(pf) if pf.is_file() else None
        matches = [rb for rb in st.get("candidates", []) if rb.get("state") == "REPAIR_BASE_READY" and stage in rb["writers"] and sha is not None and rb["candidate_sha256"] == sha]
        if len(matches) != 1:
            raise BaselineRefused(f"{where}: {len(matches)} live REPAIR_BASE_READY plans name writer {stage!r} for the job's primary candidate; exactly one is required ({st['state']}: {st.get('reason')})")
        problems = repair_job_problems(repo_root, matches[0], job)
        if problems:
            raise BaselineRefused(f"{where}: the repair job does not satisfy its plan: " + "; ".join(problems))
        return {"authority": "REPAIR_BASE_READY", "candidate_sha256": matches[0]["candidate_sha256"], "plan_sha256": matches[0]["plan_sha256"]}
    raise BaselineRefused(f"{where}: {product!r} has no ready whole-avatar baseline ({st['state']}: {st.get('reason')}); a repair base authorizes only the declared corrective writers, never this stage")


def require_for_avatar(repo_root, avatar_id, *, where):
    """Hold the gate for a stage that only knows an avatar id (human-test receipt, Unity handoff).  An id that resolves to no product with a project package is not judged here."""
    repo_root = Path(repo_root)
    if not avatar_id:
        return None
    try:
        from factory.chronicle import lessons as LL
        product = LL.product_scope(repo_root, str(avatar_id))["product"]
    except Exception:
        return None
    if not (repo_root / "avatar-projects" / product / "PROJECT.json").is_file():
        return None
    return require_baseline(repo_root, product, where=where)


# ------------------------------------------------------------------------------------------ the ONLY way to record a visual verdict
def record_visual_verdict(repo_root, product, candidate_path, coverage_manifest, **console) -> dict:
    """Run Gary's local-console verdict ceremony (``face_records.record_gary_verdict``: refuses redirected stdio, agent environments and agent ancestry) for the candidate the carrier operation verified, with the live bindings the
    baseline later re-joins.  Refuses unless the operation verifies now and the coverage manifest is complete and bound.  Writes no verdict by itself and accepts no ``by``/``reason`` text."""
    FR = _fr()
    st = status(Path(repo_root), product)
    sha, bad = candidate_problems(repo_root, product, candidate_path)
    if bad or sha is None:
        raise BaselineRefused("cannot ask for a verdict: " + "; ".join(bad))
    match = [c for c in st.get("candidates", []) if c.get("candidate_sha256") == sha and c.get("expected_bindings")]
    live = [c for c in st.get("candidates", []) if c.get("candidate_sha256") == sha and c.get("state") != "UNVERIFIED_OPERATION"]
    if len(live) > 1:
        raise BaselineRefused(f"cannot ask for a verdict on {sha[:12]}: {len(live)} live operations exist for these bytes; refusing to select one")
    if len(match) != 1:
        raise BaselineRefused(f"cannot ask for a verdict on {sha[:12]}: no single live verified operation for these bytes ({st.get('state')}: {st.get('reason')})")
    expected = dict(match[0]["expected_bindings"])
    p = Path(coverage_manifest)
    p = p if p.is_absolute() else Path(repo_root) / p
    ref = {"path": FR._rel(repo_root, p), "sha256": sha256_file(p) if p.is_file() else None}
    if match[0]["kind"] == KIND:
        _, cp = coverage_problems(repo_root, product, ref, sha, expected["source_sha256"])
    else:
        from factory.avatar import component_baseline as CB
        _, cp = CB.coverage_problems(repo_root, ref, match[0]["coverage_expected"])
    if cp:
        raise BaselineRefused("cannot ask for a verdict: " + "; ".join(cp))
    bindings = {**expected, "coverage_manifest_path": ref["path"], "coverage_manifest_sha256": ref["sha256"]}
    return FR.record_gary_verdict(repo_root, product, FR.GATE_CARRIER, sha, bindings=bindings, **console)
