"""The OPERATION LEDGER for the Relay baseline: which registered tool, run by the launcher, completed which operation (HOST ONLY, pure Python).

WHAT THIS IS - AND IS NOT.  It is a reviewed WORKFLOW INVARIANT that keeps accidental, stale, incomplete, hand-edited-by-mistake and out-of-chain files from being read as evidence.  It is NOT
non-forgeable provenance.  Code running as the same OS user can write a repository file, can append a chronicle row, and can write a complete, internally consistent attestation pair (the real
`attest.verify` returns PASS for one).  That code is TRUSTED: nothing here stops it from minting a record, and nothing here claims to.  A separate trust boundary (a broker under another OS
identity that launches the registered stage itself and owns the only write path) is the only thing that would change that; it is not built, and no signature, key or token stands in for it.

What IS checked, on every read, so that a record which is merely stale, partial, mismatched or misplaced cannot count:
  1. A REVIEWED PIN.  `contracts/assembly/trusted-operations.json` names each tool's code files and an immutable `code_sha256`; the file must equal its committed (HEAD) bytes, so a local
     edit is not a reviewed identity.  Registry pin == current code hash == the hash the operation declares.
  2. A CANONICAL COMPLETION ROW resolved BY OPERATION ID in the chronicle (`face_assembly_record` kind `operation_completed`); a receipt's path to a record is never followed on its own authority.
  3. LAUNCHER CORRELATION: the launcher attestation (parent + child halves) verifies PASS, return code 0, written by tools/lb_qa.py for this stage and run id.  It correlates two files; it
     is cooperative lease evidence, not authenticity.  At admission the writer additionally requires that THIS process holds the Blender lease and is the one that just spawned exactly
     that pair (`attest.launched_by_this_process`), so a pair that merely sits in the workspace is not admitted by the supported path.
  4. EXACT ROLE SETS and re-hashed inputs/outputs: producer inputs = source, left_packet, right_packet, interface and outputs = candidate; fidelity inputs = candidate, source,
     capture_manifest and outputs = evidence.  Missing, extra and duplicate roles are refused; every hash is joined against the candidate rulings, the approved source's current bytes, and
     the plan/writer receipts.

The registry is EMPTY today (no producer, no fidelity tool), so nothing here can be satisfied for real Relay evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

REGISTRY = "contracts/assembly/trusted-operations.json"
EVENT = "face_assembly_record"
KIND = "operation_completed"
LAUNCHER = "tools/lb_qa.py"
ROLES = {"producer": {"inputs": ("source", "left_packet", "right_packet", "interface"), "outputs": ("candidate",)},
         "fidelity": {"inputs": ("candidate", "source", "capture_manifest"), "outputs": ("evidence",)},
         # the whole-avatar source-preserving CARRIER verification (factory.avatar.carrier_baseline): the verified candidate, the approved source, the parameters consumed -> the verification evidence
         "carrier": {"inputs": ("candidate", "source", "parameters"), "outputs": ("evidence",)},
         # the COMPONENT-authority baseline for a legacy component-built avatar (no single whole-character source): the candidate and a hash-bound component authority manifest -> verification evidence
         "assembly_baseline": {"inputs": ("candidate", "authority"), "outputs": ("evidence",)},
         # the constrained REPAIR_BASE for a known-defective legacy candidate: authority + scoped repair plan -> inspection evidence (authorizes only the declared corrective writers)
         "repair_base": {"inputs": ("candidate", "authority", "repair_plan"), "outputs": ("evidence",)}}
_HEX = set("0123456789abcdef")


class LedgerRefused(Exception):
    """A completion was not recorded (or could not be resolved)."""


def _fr():
    from factory.qa import face_records
    return face_records


def _file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def item_sha(f, item):
    """Current hash of an operation item: the file's bytes, or - with `json_pointer` - the canonical hash of that part of a JSON file."""
    if not item.get("json_pointer"):
        return _file_sha(f)
    try:
        cur = json.loads(Path(f).read_text("utf-8"))
        for key in item["json_pointer"].split("/"):
            cur = cur[key]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return canon_sha(cur)


# ------------------------------------------------------------------ the reviewed registry
def _git_head_bytes(repo_root, rel):
    """The committed (HEAD) bytes of a repo file, or None.  Injectable so scratch repos can stand in for a reviewed commit."""
    try:
        done = subprocess.run(["git", "-C", str(repo_root), "show", f"HEAD:{rel}"], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def registry_state(repo_root) -> dict:
    """{'tools': [...], 'problem': str|None}.  The registry counts only when its working bytes EQUAL its committed bytes (a local edit is not a reviewed identity)."""
    p = Path(repo_root) / REGISTRY
    try:
        raw = p.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return {"tools": [], "problem": "the trusted-operations registry cannot be read"}
    head = _git_head_bytes(repo_root, REGISTRY)
    if head is None:
        return {"tools": [], "problem": "the trusted-operations registry has no committed (reviewed) version"}
    if head.replace(b"\r\n", b"\n") != raw.replace(b"\r\n", b"\n"):
        return {"tools": [], "problem": "the trusted-operations registry differs from its committed bytes: a local edit is not a reviewed identity"}
    tools, unpinned = [], []
    for t in doc.get("tools", []):
        pin = str(t.get("code_sha256") or "") if isinstance(t, dict) else ""
        if len(pin) != 64 or set(pin) - _HEX:
            unpinned.append(str(t.get("name") if isinstance(t, dict) else t))
        elif t.get("kind") in ROLES and t.get("name") and t.get("version") and t.get("stage") and t.get("code_files"):
            tools.append(t)
    if unpinned:
        return {"tools": [], "problem": f"registry entr{'y' if len(unpinned) == 1 else 'ies'} {unpinned} carry no reviewed code_sha256 pin: nothing in the registry is trusted"}
    return {"tools": tools, "problem": None}


def registered_tools(repo_root, kind) -> list:
    """Reviewed, PINNED tools of this kind.  EMPTY today."""
    return [t for t in registry_state(repo_root)["tools"] if t["kind"] == kind]


def registered_stage(repo_root, stage):
    """The reviewed, pinned tool kind registered for this launcher stage, or None (always None while the registry is empty)."""
    for t in registry_state(repo_root)["tools"]:
        if t["stage"] == stage:
            return t["kind"]
    return None


def code_sha(repo_root, tool):
    h = hashlib.sha256()
    for rel in sorted(tool["code_files"]):
        f = Path(repo_root) / rel
        if not f.is_file():
            return None
        h.update(rel.encode("utf-8") + b"\0" + _file_sha(f).encode("ascii") + b"\n")
    return h.hexdigest()


# ------------------------------------------------------------------ verification of one completion
def _roles_problems(label, items, expected) -> list:
    roles = [i.get("role") for i in items]
    out = []
    for r in expected:
        if roles.count(r) == 0:
            out.append(f"{label} role {r!r} is missing")
        elif roles.count(r) > 1:
            out.append(f"{label} role {r!r} is duplicated ({roles.count(r)} times)")
    for r in sorted({x for x in roles if x not in expected}, key=str):
        out.append(f"{label} role {r!r} is not allowed (exact roles: {list(expected)})")
    return out


def verify_completion(repo_root, product, kind, entry) -> list:
    """Problems with one canonical completion entry, re-derived from live state.  Empty means it holds NOW."""
    FR = _fr()
    from factory.qa import face_assembly as FA, packet_guard as PG
    from factory.supervisor import attest
    root = Path(repo_root)
    out = []
    sc = FR.scope(repo_root, product)
    if entry.get("product") != sc["product"] or entry.get("lineage") != sc["lineage"]:
        out.append(f"the completion is for {entry.get('product')}/{entry.get('lineage')}, not {sc['product']}/{sc['lineage']}")
    if entry.get("kind") != kind:
        out.append(f"the completion is for kind {entry.get('kind')!r}, not {kind!r}")
    state = registry_state(repo_root)
    if state["problem"]:
        out.append(state["problem"])
    tool = entry.get("tool") or {}
    cands = [t for t in state["tools"] if t["kind"] == kind and t["name"] == tool.get("name") and t["version"] == tool.get("version")]
    if not cands:
        out.append(f"no reviewed, pinned {kind} tool {tool.get('name')!r} version {tool.get('version')!r} is registered: the completion is not evidence")
    else:
        reg = cands[0]
        live = code_sha(repo_root, reg)
        if live is None:
            out.append("a registered tool code file is missing")
        elif not (reg["code_sha256"] == live == tool.get("code_sha256")):
            out.append("the registry pin, the tool's current code hash and the code hash the operation declares are not all equal (dirty or unreviewed tool code)")
        if reg["stage"] != entry.get("stage"):
            out.append(f"the registered tool runs stage {reg['stage']!r}, not {entry.get('stage')!r}")
    # the operation record, bound by hash
    rec_ref = entry.get("record") or {}
    rec_path = root / str(rec_ref.get("path") or "")
    rec = None
    if not rec_path.is_file():
        out.append("the operation record file is missing")
    else:
        if _file_sha(rec_path) != rec_ref.get("sha256"):
            out.append("the operation record's current bytes are not the record the completion binds")
        try:
            rec = json.loads(rec_path.read_text("utf-8"))
        except ValueError:
            out.append("the operation record is not valid JSON")
    if rec is not None:
        out += [f"operation record schema: {m}" for m in FA.validate(rec, "af-operation-record")]
        for k in ("kind", "tool", "stage", "operation_id", "plan_id", "writer_id", "product", "lineage", "inputs", "outputs", "invocation"):
            if rec.get(k) != entry.get(k):
                out.append(f"the operation record's {k!r} differs from the canonical completion")
    inv = entry.get("invocation") or {}
    inv_path = root / str(inv.get("path") or "")
    if not inv_path.is_file() or _file_sha(inv_path) != inv.get("sha256"):
        out.append("the invocation file is missing or its bytes differ from the completion's invocation hash")
    # the launcher's attestation: COOPERATIVE lease-correlation evidence only (it checks that two files agree, not who wrote them)
    att = entry.get("attestation") or {}
    pp, cp = root / str((att.get("parent") or {}).get("path") or ""), root / str((att.get("child") or {}).get("path") or "")
    if not (pp.is_file() and cp.is_file()):
        out.append("the launcher attestation (parent and child halves) is missing")
    else:
        if _file_sha(pp) != att["parent"].get("sha256") or _file_sha(cp) != att["child"].get("sha256"):
            out.append("a launcher attestation half changed since the completion")
        verdict = attest.verify_paths(pp, cp)
        if verdict.get("transaction_attestation") != attest.PASS:
            out.append(f"the launcher attestation is {verdict.get('transaction_attestation')}, not PASS: {verdict.get('problems') or verdict.get('evidence_contradicts')}")
        if verdict.get("stage_returncode") != 0:
            out.append(f"the launched stage's return code is {verdict.get('stage_returncode')}, not 0")
        parent = attest.load(pp) or {}
        if parent.get("launcher") != LAUNCHER or parent.get("stage") != entry.get("stage") or parent.get("run_id") != entry.get("operation_id"):
            out.append("the attestation was not written by tools/lb_qa.py for this stage and operation id")
    # plan / writer receipts
    if kind in ("assembly_baseline", "repair_base"):      # a component-built avatar has no single source: the plan binds NONE or the exact candidate
        src = next((i.get("sha256") for i in entry.get("inputs") or [] if i.get("role") == "candidate"), None)
    elif kind == "carrier":          # the carrier's source is the project's own approved construction source, bound as the `source` input (the baseline layer joins it to the project package)
        src = next((i.get("sha256") for i in entry.get("inputs") or [] if i.get("role") == "source"), None)
    else:
        src = FR.approved_source_sha_or_none(repo_root)
    out += FR._iteration_problems(repo_root, product, entry.get("plan_id"), entry.get("writer_id"), src)
    # exact roles, re-hashed items, rulings join
    expected = ROLES.get(kind)
    if expected is None:
        out.append(f"unknown operation kind {kind!r}")
        return out
    out += _roles_problems("input", entry.get("inputs") or [], expected["inputs"])
    out += _roles_problems("output", entry.get("outputs") or [], expected["outputs"])
    for label, items in (("input", entry.get("inputs") or []), ("output", entry.get("outputs") or [])):
        for i in items:
            f = root / str(i.get("path") or "")
            if not f.is_file():
                out.append(f"{label} {i.get('role')!r} at {i.get('path')} is missing: UNMEASURED")
            elif item_sha(f, i) != i.get("sha256"):
                out.append(f"{label} {i.get('role')!r} at {i.get('path')} changed since the operation")
            if PG.rejection_ruling(repo_root, product, str(i.get("sha256") or "")):
                out.append(f"{label} {i.get('role')!r} {str(i.get('sha256'))[:12]} carries a standing refusal ruling")
    return out


# ------------------------------------------------------------------ the ledger (chronicle), written by admit_launched
def build_entry(repo_root, product, kind, *, record_path, invocation_path, attestation_parent, attestation_child) -> dict:
    FR = _fr()
    root = Path(repo_root)
    rec = json.loads(Path(record_path).read_text("utf-8"))
    sc = FR.scope(repo_root, product)
    rel = lambda p: FR._rel(repo_root, p)
    return {"operation_id": rec["operation_id"], "kind": kind, "stage": rec["stage"], "plan_id": rec["plan_id"], "writer_id": rec["writer_id"],
            "product": sc["product"], "lineage": sc["lineage"], "tool": rec["tool"], "inputs": rec["inputs"], "outputs": rec["outputs"],
            "invocation": rec.get("invocation") or {"path": rel(invocation_path), "sha256": _file_sha(invocation_path)},
            "record": {"path": rel(record_path), "sha256": _file_sha(record_path)},
            "attestation": {"parent": {"path": rel(attestation_parent), "sha256": _file_sha(attestation_parent)},
                            "child": {"path": rel(attestation_child), "sha256": _file_sha(attestation_child)}}}


def _append(repo_root, product, entry):
    FR = _fr()
    ch = FR._chronicle(repo_root, product)
    return ch.append(EVENT, actor_type="lead", status="VERIFIED", subject={"sha256": entry["record"]["sha256"]}, logical_key=f"operation:{entry['operation_id']}",
                     kind="operation_completed", entry=entry, admitted_by="lead")


def _owned_transaction_problems(attestation_parent, attestation_child) -> list:
    """Admission runs only inside the launcher process that holds the Blender lease and wrote the parent half.  A workflow check, not a security boundary."""
    from factory.supervisor import attest, lease as L
    out = []
    if L.BLENDER not in L._HELD:
        out.append("this process does not hold the Blender lease: completions are admitted only inside the launcher's owned transaction")
    parent = attest.load(attestation_parent) or {}
    if parent.get("launcher_pid") != os.getpid():
        out.append("the parent attestation was not written by this launcher process")
    if not attest.launched_by_this_process(attestation_parent, attestation_child):
        out.append("the attestation pair is not, byte for byte, the pair this launcher process produced by spawning the stage: a pair that merely sits in the workspace is not admitted")
    return out


def admit_launched(repo_root, product, kind, *, record_path, invocation_path, attestation_parent, attestation_child) -> tuple:
    """Admit a completed operation to the ledger.  The supported caller is the launcher (tools/lb_qa.py, in its owned transaction); it admits only if this process holds the lease and
    spawned exactly this attestation pair, and the operation verifies NOW against the pinned registry, the attestation, the exact roles and the live dependencies.  This is a workflow
    invariant, not a security boundary: other code running as this user can append a row directly (see the module docstring)."""
    problems = _owned_transaction_problems(attestation_parent, attestation_child)
    if problems:
        raise LedgerRefused("the operation is not admitted to the ledger: " + "; ".join(problems))
    entry = build_entry(repo_root, product, kind, record_path=record_path, invocation_path=invocation_path,
                        attestation_parent=attestation_parent, attestation_child=attestation_child)
    problems = verify_completion(repo_root, product, kind, entry)
    if problems:
        raise LedgerRefused("the operation is not admitted to the ledger: " + "; ".join(problems))
    return _append(repo_root, product, entry)


def resolve_completion(repo_root, product, kind, operation_id) -> tuple:
    """(entry, problems) for the ONE live canonical completion with this operation id.  Absent, ambiguous, superseded or failing verification -> problems."""
    FR = _fr()
    ch = FR._chronicle(repo_root, product)
    rows = [r for r in FR._live_rows(ch, "operation_completed") if (r.get("entry") or {}).get("operation_id") == operation_id]
    if not rows:
        return None, [f"no canonical completion row for operation id {operation_id!r}: a record file alone is not evidence"]
    if len(rows) > 1:
        return None, [f"{len(rows)} conflicting canonical completions for operation id {operation_id!r}"]
    entry = rows[0]["entry"]
    return entry, verify_completion(repo_root, product, kind, entry)
