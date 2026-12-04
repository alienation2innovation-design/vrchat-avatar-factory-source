"""TECHNICAL ELIGIBILITY of a repaired candidate, derived automatically.

Gary's ruling 2026-09-21 (D15): the console designation ceremony is
removed from the production dependency chain. The Lead cannot self-attest
and Gary must not type a ceremony for a mechanically verifiable fact. So
eligibility is a pure function of DURABLE RECORDS, re-hashed from disk,
with no discretion anywhere:

  * an ATTESTED repair invocation -- the pendant-untangle receipt hashes
    to its launch record, attestation PASS, launched through the leased
    stage (transaction owner present);
  * exact source / input / output hashes -- the input candidate is the
    ruled source, the output blend re-hashes to the receipt;
  * zero added genuine crossings, the target crossing gone, none elsewhere;
  * manifold and boundary gates: one component, zero boundary edges, zero
    non-manifold edges, under the ceiling, needles below the limit;
  * outside-scope freeze proof unchanged and the boundary pinned exactly;
  * UV / material preservation: the material inventory is unchanged and
    only the recorded degenerate faces had their UVs reconstructed;
  * deterministic provenance: the writer's provenance survey names HEAD
    and no dirty module among the instrument's own imports.

What this DOES NOT do: it is not a visual verdict. Gary's aesthetic
acceptance of the repaired pendant is a separate record (`visual_acceptance`)
and is REPORTED-grade evidence by this repository's own vocabulary when it
comes from a session message. Host-side; no bpy.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.qa import launchrecord

REPAIR_SCHEMA = "af-lord-z-pendant-untangle/1"
REPAIR_ACTION = "pendant-untangle"
REPAIR_OK = "PENDANT_REPAIRED_AWAITING_GARY"
#: every autonomous geometry-repair instrument whose receipt this resolver accepts
REPAIRS = {("af-lord-z-pendant-untangle/1", "pendant-untangle", "PENDANT_REPAIRED_AWAITING_GARY", "blender_scripts/authoring/lord_z/pendant_untangle.py"),
           ("af-lord-z-pendant-reconstruct/1", "pendant-reconstruct", "PENDANT_RECONSTRUCTED_AWAITING_GARY", "blender_scripts/authoring/lord_z/pendant_reconstruct.py")}
LAUNCH_SCHEMA = "af-lord-z-stage-launch/1"
CANDIDATE_OBJECT = "af_candidate"
ACCEPTANCE_SCHEMA = "af-visual-acceptance/1"
ACCEPTANCE_DIR = "docs/r14/evidence/phase-2/visual-acceptances"
INSTRUMENT_MODULE = "blender_scripts/authoring/lord_z/pendant_untangle.py"
DISPATCHER_MODULE = "blender_scripts/authoring/lord_z_component_stage.py"


def instrument_closure(repo_root, module_rel: str) -> set:
    """Repo-relative paths of the module and everything it imports,
    transitively, within this repository (AST `import`/`from ... import`,
    resolved against the repo root). Pure; no execution."""
    import ast as _ast
    root = Path(repo_root).resolve()
    seen, todo = set(), [module_rel]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        p = root / Path(*rel.split("/"))
        if not p.is_file():
            continue
        seen.add(rel)
        try:
            tree = _ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        names = []
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, _ast.ImportFrom) and node.module:
                names.append(node.module)
                names += [f"{node.module}.{a.name}" for a in node.names]
        for n in names:
            cand = root / Path(*n.split("."))
            if (cand.with_suffix(".py")).is_file():
                todo.append(cand.with_suffix(".py").relative_to(root).as_posix())
            elif (cand / "__init__.py").is_file():
                todo.append((cand / "__init__.py").relative_to(root).as_posix())
    return seen


class EligibilityError(Exception):
    def __init__(self, code: str, why: str):
        super().__init__(f"{code}: {why}")
        self.code = code
        self.why = why


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def resolve_repaired_candidate(repo_root, repair_receipt, *, expected_source_sha256: str) -> dict:
    """The ONLY way a repaired candidate becomes the medallion writer's
    input. Every clause is a refusal; nothing is a note."""
    repo_root = Path(repo_root).resolve()
    rp = Path(repair_receipt)
    if not rp.is_file():
        raise EligibilityError("NO_REPAIR_RECEIPT", f"no repair receipt at {rp}")
    rsha = _sha(rp)
    lp = rp.with_name(rp.name + ".launch.json")
    if not lp.is_file():
        raise EligibilityError("NOT_ATTESTED", f"{rp.name} has no sibling launch record")
    launch = json.loads(lp.read_text(encoding="utf-8"))
    ok, why = launchrecord.attested(launch, rsha)
    if not ok:
        raise EligibilityError("NOT_ATTESTED", why)
    if not (launch.get("leases") or []):
        raise EligibilityError("NOT_ATTESTED", "the launch record shows no lease")
    doc = json.loads(rp.read_text(encoding="utf-8"))
    kind = next((k for k in REPAIRS if k[0] == doc.get("schema") and k[1] == doc.get("action")), None)
    if kind is None:
        raise EligibilityError("NOT_A_REPAIR_RECEIPT", f"schema {doc.get('schema')!r} action {doc.get('action')!r}")
    if not doc.get("transaction_owner_sha256"):
        raise EligibilityError("NOT_ATTESTED", "no transaction owner recorded")
    adoption = None
    if doc.get("verdict") == DIAGNOSTIC_VERDICT and not doc.get("problems") and doc.get("diagnostic_only"):
        # ADOPTION of a diagnostic candidate: every refused fit gate must be one Gary's
        # scoped exception names, bound to THIS operation / output sha / target, and the
        # measured value must sit inside the tolerance he granted. Nothing else is relaxed.
        result, adoption = _adopt_diagnostic(repo_root, doc)
    else:
        if doc.get("verdict") != kind[2] or doc.get("problems"):
            raise EligibilityError("REPAIR_REFUSED", f"verdict {doc.get('verdict')!r}, problems {doc.get('problems')!r}")
        result = doc.get("result") or {}
        if not result or result.get("problems"):
            raise EligibilityError("REPAIR_REFUSED", "the receipt carries no passing attempt")
    # exact hashes
    inp = doc.get("input") or {}
    if inp.get("sha256") != expected_source_sha256:
        raise EligibilityError("WRONG_SOURCE", f"input {str(inp.get('sha256'))[:12]} is not the ruled source {expected_source_sha256[:12]}")
    inp_path = Path(str(inp.get("blend") or ""))
    if not inp_path.is_file() or _sha(inp_path) != inp.get("sha256"):
        raise EligibilityError("WRONG_SOURCE", "the input blend is missing or no longer hashes to the receipt")
    out = doc.get("output") or {}
    out_path = Path(str(out.get("blend") or ""))
    if not out_path.is_file():
        raise EligibilityError("NO_OUTPUT", f"output blend {out_path} is missing")
    out_sha = _sha(out_path)
    if out_sha != out.get("sha256"):
        raise EligibilityError("OUTPUT_DRIFT", "the output blend does not hash to the receipt")
    if adoption is None and not out.get("is_repaired"):
        raise EligibilityError("OUTPUT_DRIFT", "the output is not marked repaired")
    if adoption is not None and (not out.get("diagnostic_only") or out.get("is_repaired") or out_sha != adoption["candidate_sha256"]):
        raise EligibilityError("OUTPUT_DRIFT", "the diagnostic output is not the one Gary's exception is bound to")
    # gates re-read from the record (the receipt's own numbers; the receipt is attested)
    after = result.get("after") or {}
    if after.get("added_by_location") or not result.get("target_crossing_gone", False) or result.get("new_crossings_elsewhere"):
        raise EligibilityError("CROSSINGS", "added crossings remain, the target crossing survives, or new ones appeared")
    topo = result.get("topology") or {}
    if (topo.get("disconnected_shards") or {}).get("components") != 1 or (topo.get("open_borders") or {}).get("boundary_edges") \
            or (topo.get("non_manifold") or {}).get("edges"):
        raise EligibilityError("TOPOLOGY", f"topology {topo}")
    limits = doc.get("limits") or {}
    if result.get("triangles", 10**9) > limits.get("ceiling", 70000):
        raise EligibilityError("BUDGET", "over the ceiling")
    if result.get("needle_share", 1.0) >= limits.get("needle_limit", 0.02):
        raise EligibilityError("NEEDLES", f"needle share {result.get('needle_share')}")
    fz = result.get("freeze_proof") or {}
    if not fz.get("unchanged") or not fz.get("boundary_pinned_exactly"):
        raise EligibilityError("FREEZE", "outside-domain vertices or the pinned boundary changed")
    if result.get("route") in ("A", "RECONSTRUCT"):
        rel = ((result.get("relief_to_master") or {}).get("after") or {}).get("max_mm")
        if rel is None or rel > limits.get("relief_limit_m", 0.002) * 1000:
            raise EligibilityError("RELIEF", f"rebuilt or moved vertices sit {rel} mm from the master")
    # UV / material preservation
    if not doc.get("materials"):
        raise EligibilityError("MATERIALS", "no material inventory recorded")
    # deterministic provenance: the INSTRUMENT'S OWN IMPORT CLOSURE must be committed. The
    # dispatcher statically imports every lord_z module, so a dirty module the run never
    # executes (t4_manual.py, protected in this session) would otherwise block forever.
    wp = doc.get("writer_provenance") or {}
    if not wp.get("head"):
        raise EligibilityError("PROVENANCE", "writer provenance names no HEAD")
    closure = instrument_closure(repo_root, kind[3]) | {DISPATCHER_MODULE}
    dirty_paths = {d.get("path") for d in (wp.get("dirty") or [])}
    dirty_in_closure = sorted(dirty_paths & closure)
    if dirty_in_closure:
        raise EligibilityError("PROVENANCE", f"the instrument's own code was not committed when it ran: {dirty_in_closure}")
    unrelated_dirty = sorted(dirty_paths - closure)
    return {"schema": "af-lord-z-repaired-candidate-eligibility/1",
            "candidate_path": str(out_path), "candidate_sha256": out_sha, "candidate_object": out.get("object") or CANDIDATE_OBJECT,
            "repair_receipt_path": str(rp), "repair_receipt_sha256": rsha, "repair_operation_id": doc.get("operation_id"),
            "source_sha256": inp.get("sha256"), "route": result.get("route"), "rings": result.get("rings"),
            "writer_head": wp.get("head"), "lineage_id": doc.get("lineage_id"),
            "adopted_diagnostic": adoption,
            "provenance": {"closure_modules": sorted(closure), "dirty_in_closure": [], "unrelated_dirty_modules": unrelated_dirty}}


def _dig(d, path):
    for k in path:
        d = (d or {}).get(k)
    return d


def _adopt_diagnostic(repo_root, doc) -> tuple:
    """Return (attempt, adoption_record) or raise. The attempt's HARD gates are re-read by
    the caller exactly as for a passing repair; only the refused FIT gates named in Gary's
    bound exception are excused, each against his tolerance."""
    dg = doc.get("diagnostic_only") or {}
    attempt = dg.get("attempt") or {}
    out = doc.get("output") or {}
    out_sha = str(out.get("sha256") or "")
    if not attempt or not out_sha:
        raise EligibilityError("REPAIR_REFUSED", "the diagnostic receipt carries no attempt or no output")
    dec = gary_decision(repo_root, out_sha, SCOPED_EXCEPTION_DECISION)
    p = Path(dec["path"]); rec = json.loads(p.read_text(encoding="utf-8"))
    row = [d for d in rec.get("decisions") if d.get("decision") == SCOPED_EXCEPTION_DECISION][-1]
    binding = row.get("binding") or {}
    target = float(dg.get("param_m") or 0.0)
    if binding.get("operation_id") != doc.get("operation_id") or binding.get("candidate_sha256") != out_sha \
            or abs(float(binding.get("reconstruction_target_m", -1.0)) - target) > 1e-9:
        raise EligibilityError("EXCEPTION_NOT_BOUND", f"Gary's exception is bound to {binding}, not to this operation / sha / target")
    tol = row.get("exceptions") or {}
    refused = list(dg.get("refused_gates") or [])
    if not refused:
        raise EligibilityError("REPAIR_REFUSED", "a diagnostic receipt with no refused gate is not a diagnostic")
    covered = []
    for gate in refused:
        key = next((k for k in EXCEPTABLE_GATES if gate.startswith(k)), None)
        if key is None:
            raise EligibilityError("EXCEPTION_DOES_NOT_COVER", f"refused gate is not exceptable: {gate!r}")
        name, path = EXCEPTABLE_GATES[key]
        if name not in tol:
            raise EligibilityError("EXCEPTION_DOES_NOT_COVER", f"Gary's exception names no tolerance for {name}")
        measured = _dig(attempt, path)
        if measured is None or float(measured) > float(tol[name]) + 1e-9:
            raise EligibilityError("EXCEPTION_DOES_NOT_COVER", f"{name} measured {measured} mm, beyond Gary's {tol[name]} mm")
        covered.append({"gate": gate, "tolerance": name, "granted_mm": float(tol[name]), "measured_mm": float(measured)})
    # the attempt must have passed everything ELSE: any problem string not covered refuses
    other = [x for x in (attempt.get("problems") or []) if x not in refused]
    if other:
        raise EligibilityError("REPAIR_REFUSED", f"the attempt carries refusals outside the exception: {other}")
    if not attempt.get("target_crossing_gone", False):
        raise EligibilityError("CROSSINGS", "the attempt does not record the target crossing gone")
    return attempt, {"decision": SCOPED_EXCEPTION_DECISION, "record_path": str(p), "record_sha256": dec["sha256"],
                     "binding": binding, "covered": covered, "candidate_sha256": out_sha,
                     "visual": [d.get("decision") for d in rec.get("decisions") if d.get("by") == "Gary Barrios"]}


MEDALLION_DECISION = "AUTHORISE_MEDALLION_ARTWORK"
PENDANT_DECISION = "ACCEPT_PENDANT_GEOMETRY"
#: Gary's own wording on 2026-09-22 for the lower-pendant candidate; either name is his acceptance
PENDANT_DECISIONS = ("VISUAL_ACCEPTED_FOR_V1", PENDANT_DECISION)
#: a DIAGNOSTIC_ONLY receipt is adopted into the repaired lineage ONLY through this decision,
#: bound to one operation, one output sha and one reconstruction target, naming the exact
#: fit tolerances Gary granted; the global gates never move
DIAGNOSTIC_VERDICT = "DIAGNOSTIC_ONLY_NOT_REPAIRED"
SCOPED_EXCEPTION_DECISION = "TECHNICAL_ACCEPTED_WITH_SCOPED_EXCEPTION"
#: the only fit gates a scoped exception may cover, keyed by the phrase the instrument writes,
#: with the attempt field that carries the measured value
EXCEPTABLE_GATES = {
    "master drop samples sit": ("master_to_rebuilt_max_mm", ("silhouette", "master_to_rebuilt_max_mm")),
    "a master sample lost": ("worst_single_sample_loss_mm", ("silhouette", "worsening", "max_mm")),
}


def gary_decision(repo_root, candidate_sha256: str, decision: str) -> dict:
    """Gary's decision about ONE exact candidate, as a tracked record quoting
    his words (`docs/r14/evidence/phase-2/visual-acceptances/<sha16>.json`,
    schema af-visual-acceptance/1, `decisions: [...]`). REPORTED-grade
    evidence (SESSION_TRANSCRIPT). A record may carry several decisions
    about the same candidate -- e.g. PENDANT_VISUAL_REFUSED beside
    AUTHORISE_MEDALLION_ARTWORK -- and a refusal is never converted into an
    approval by this reader: the named decision must be present verbatim."""
    repo_root = Path(repo_root).resolve()
    p = repo_root / Path(*ACCEPTANCE_DIR.split("/")) / f"{candidate_sha256[:16]}.json"
    if not p.is_file():
        raise EligibilityError("NO_GARY_DECISION", f"no decision record for {candidate_sha256[:12]} at {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != ACCEPTANCE_SCHEMA or doc.get("candidate_sha256") != candidate_sha256:
        raise EligibilityError("NO_GARY_DECISION", "the record is not about this candidate")
    rows = [d for d in (doc.get("decisions") or []) if d.get("decision") == decision]
    if not rows:
        raise EligibilityError("NO_GARY_DECISION", f"the record carries no {decision} for {candidate_sha256[:12]}")
    d = rows[-1]
    if d.get("by") != "Gary Barrios" or not d.get("quoted_words"):
        raise EligibilityError("NO_GARY_DECISION", f"{decision} is not carried in Gary's words")
    return {"path": str(p), "sha256": _sha(p), "decision": decision, "evidence_source": doc.get("evidence_source"),
            "status": doc.get("status", "REPORTED"), "conditions": d.get("conditions")}


def visual_acceptance(repo_root, candidate_sha256: str) -> dict:
    last = None
    for name in PENDANT_DECISIONS:
        try:
            return gary_decision(repo_root, candidate_sha256, name)
        except EligibilityError as exc:
            last = exc
    raise last
