"""The records a Relay FIDELITY measurement leaves behind (HOST ONLY, pure Python, deterministic; no Blender, no Unity).

Given a `factory.qa.face_fidelity.measure` result this writes, in order:
  (a) the invocation JSON,
  (b) the `af-operation-record/2` (kind fidelity; EXACT roles: inputs candidate, source, capture_manifest; output evidence, which points INTO the receipt via json_pointer 'evidence'),
  (c) the `face-fidelity-receipt/2` that `factory.qa.face_records.fidelity_receipt_problems` accepts once the registered tool, the launcher and the ledger row exist.

The receipt carries NUMBERS and bindings only - no verdict boolean anywhere.  Pass or fail is recomputed by the reader from the numbers against the contract's frozen thresholds, so a
candidate that exceeds the limits is still RECORDED (honestly, with its numbers) and the reader's problems list is what rejects it.

These records are CLAIMS.  They are evidence only through the canonical operation-ledger row of a REGISTERED tool, re-verified live (factory.qa.operation_ledger).  A synthetic control is only
ever written under a 'synthetic-control' path component and the reader refuses it as Relay evidence.  Every document is validated against its schema BEFORE anything is written; any
refusal writes nothing.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from factory.qa import face_appearance as APP, face_assembly as FA, operation_ledger as OL
from factory.qa import face_producer_record as PR

FIDELITY_STAGE = "relay_baseline_fidelity"
TOOL_NAME = "relay-baseline-fidelity"
TOOL_VERSION_UNREGISTERED = "0-unregistered"
DEFAULT_CODE_FILES = ("factory/qa/face_fidelity.py", "factory/qa/face_appearance.py", "factory/qa/face_local_defects.py", "factory/qa/face_fidelity_record.py", "blender_scripts/authoring/relay_baseline_fidelity.py")
SYNTHETIC_DIR = PR.SYNTHETIC_DIR
ROLE_FILES = OL.ROLES["fidelity"]["inputs"]
RESULT_KEYS = ("state", "candidate", "source", "capture_manifest", "camera_set_sha256", "thresholds", "thresholds_sha256", "threshold_class", "evidence")

RecordRefused = PR.RecordRefused
file_sha, dumps, rel, location_problems = PR.file_sha, PR.dumps, PR.rel, PR.location_problems
_is_sha, _write = PR._is_sha, PR._write
canon_sha = OL.canon_sha
FF_CLASSES = ("source_copy_integrity", "optimized_carrier")          # = factory.qa.face_fidelity.THRESHOLD_CLASSES (kept literal here so the record writer needs no measurer import)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _bools(obj, where="evidence") -> list:
    """Any boolean inside the evidence is a verdict-shaped field; the receipt is numbers only."""
    out = []
    if isinstance(obj, bool):
        out.append(where)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += _bools(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _bools(v, f"{where}[{i}]")
    return out


# ------------------------------------------------------------------ the measure() result
def result_problems(result) -> list:
    if not isinstance(result, dict):
        return ["the measurement result is not an object"]
    out = [f"the measurement result lacks {k!r}" for k in RESULT_KEYS if k not in result]
    if out:
        return out
    if result["state"] != "MEASURED":
        out.append(f"the measurement state is {result['state']!r}, not 'MEASURED' (UNMEASURED never becomes a receipt)")
    for k in ("candidate", "source", "capture_manifest"):
        v = result[k]
        if not (isinstance(v, dict) and v.get("path") and _is_sha(v.get("sha256"))):
            out.append(f"{k} must be {{path, sha256}}")
    for k in ("camera_set_sha256", "thresholds_sha256"):
        if not _is_sha(result[k]):
            out.append(f"{k} is not a full 64-character sha256")
    if not (isinstance(result["thresholds"], dict) and result["thresholds"]):
        out.append("thresholds is missing")
    elif _is_sha(result["thresholds_sha256"]) and canon_sha(result["thresholds"]) != result["thresholds_sha256"]:
        out.append("thresholds_sha256 is not the canonical hash of the thresholds")
    tc = result["threshold_class"]
    if not (isinstance(tc, dict) and tc.get("name") in FF_CLASSES and _is_sha(tc.get("sha256"))):
        out.append(f"threshold_class must be {{name: one of {list(FF_CLASSES)}, sha256}}: a measurement names the class it used")
    ev = result["evidence"]
    if not (isinstance(ev, dict) and isinstance(ev.get("cameras"), list) and ev["cameras"]):
        return out + ["evidence carries no camera measurements"]
    names = [c.get("name") for c in ev["cameras"] if isinstance(c, dict)]
    if len(names) != len(ev["cameras"]) or len(set(names)) != len(names):
        out.append("evidence cameras are not uniquely named objects")
    for c in ev["cameras"]:
        if not isinstance(c, dict):
            continue
        m = c.get("measurements")
        if not (isinstance(m, dict) and m and all(_num(v) for v in m.values())):
            out.append(f"camera {c.get('name')!r} measurements are not all finite numbers")
        for k in ("source_capture", "candidate_capture"):
            if not (isinstance(c.get(k), dict) and c[k].get("path") and _is_sha(c[k].get("sha256"))):
                out.append(f"camera {c.get('name')!r} {k} must be {{path, sha256}}")
    for sec, key in (("normal_continuity", "p99_deg"), ("material_continuity", "mismatch_fraction")):
        if not (isinstance(ev.get(sec), dict) and _num(ev[sec].get(key))):
            out.append(f"evidence.{sec}.{key} is not a finite number")
    out += APP.evidence_shape_problems(ev.get("appearance"))
    from factory.qa import face_local_defects as FLD
    out += FLD.evidence_shape_problems(ev.get("local_defects"))
    from factory.qa import face_fidelity as FF
    out += FF.registration_shape_problems(ev.get("registration"))
    bad = _bools(ev)
    if bad:
        out.append(f"the evidence carries boolean (verdict-shaped) fields {bad}: the receipt is numbers only")
    if "evidence_sha256" in result and result["evidence_sha256"] != canon_sha(ev):
        out.append("evidence_sha256 is not the canonical hash of the evidence")
    return out


def _path_hash_problems(repo_root, result) -> list:
    root = Path(repo_root)
    checks = [("candidate", result["candidate"]), ("source", result["source"]), ("capture manifest", result["capture_manifest"])]
    for c in result["evidence"]["cameras"]:
        checks += [(f"source capture {c['name']}", c["source_capture"]), (f"candidate capture {c['name']}", c["candidate_capture"])]
    for c in result["evidence"]["appearance"]["cameras"]:
        checks += [(f"source appearance layers {c['name']}", c["source_layers"]), (f"candidate appearance layers {c['name']}", c["candidate_layers"])]
    out = []
    for label, item in checks:
        f = Path(item["path"]) if Path(item["path"]).is_absolute() else root / item["path"]
        if not f.is_file():
            out.append(f"the {label} file {item['path']} is missing: UNMEASURED")
        elif file_sha(f) != item["sha256"]:
            out.append(f"the {label} file {item['path']} hashes {file_sha(f)[:12]}, not the {item['sha256'][:12]} the result claims")
    return out


# ------------------------------------------------------------------ tool identity
def tool_identity(repo_root, registered=None) -> dict:
    """From the reviewed registry entry for the fidelity stage when there is exactly one (code hash is the LIVE hash of its files), else the default files labelled unregistered (never admissible)."""
    if registered is None:
        entries = [t for t in OL.registered_tools(repo_root, "fidelity") if t.get("stage") == FIDELITY_STAGE]
        registered = entries[0] if len(entries) == 1 else None
    if registered is not None:
        sha = OL.code_sha(repo_root, registered)
        if sha is None:
            raise RecordRefused("a registered tool code file is missing")
        return {"name": registered["name"], "version": registered["version"], "code_sha256": sha, "code_files": list(registered["code_files"]), "registered": True}
    tool = {"code_files": list(DEFAULT_CODE_FILES)}
    sha = OL.code_sha(repo_root, tool)
    if sha is None:
        raise RecordRefused("the fidelity code files are missing: " + ", ".join(DEFAULT_CODE_FILES))
    return {"name": TOOL_NAME, "version": TOOL_VERSION_UNREGISTERED, "code_sha256": sha, "code_files": list(DEFAULT_CODE_FILES), "registered": False}


# ------------------------------------------------------------------ builders
def build_invocation(result, *, product, lineage, plan_id, writer_id, operation_id, tool, synthetic) -> dict:
    return {"schema": "relay-baseline-fidelity-invocation/1", "tool": tool["name"], "stage": FIDELITY_STAGE, "operation_id": operation_id, "product": product, "lineage": lineage,
            "plan_id": plan_id, "writer_id": writer_id, "synthetic_control": synthetic,
            "arguments": {"candidate": result["candidate"]["path"], "source": result["source"]["path"], "capture_manifest": result["capture_manifest"]["path"]}}


def _parameters(result, synthetic) -> dict:
    return {"thresholds_sha256": result["thresholds_sha256"], "camera_set_sha256": result["camera_set_sha256"], "evidence_sha256": canon_sha(result["evidence"]),
            "appearance_thresholds_sha256": result["evidence"]["appearance"]["thresholds_sha256"], "registration_id": result["evidence"]["registration"]["registration_id"],
            "synthetic_control": synthetic, "result_state": "MEASURED",
            "local_defect_thresholds_sha256": result["evidence"]["local_defects"]["thresholds_sha256"], "threshold_class": result["threshold_class"]["name"],
            "threshold_class_sha256": result["threshold_class"]["sha256"]}


def build_operation_record(repo_root, result, *, receipt_path, product, lineage, plan_id, writer_id, operation_id, tool, invocation_ref, synthetic) -> dict:
    inputs = [{"role": r, "path": result[r]["path"], "sha256": result[r]["sha256"]} for r in ("candidate", "source", "capture_manifest")]
    outputs = [{"role": "evidence", "path": rel(repo_root, receipt_path), "sha256": canon_sha(result["evidence"]), "json_pointer": "evidence"}]
    return {"schema": "af-operation-record/2", "kind": "fidelity", "tool": {"name": tool["name"], "version": tool["version"], "code_sha256": tool["code_sha256"]},
            "stage": FIDELITY_STAGE, "operation_id": operation_id, "plan_id": plan_id, "writer_id": writer_id, "product": product, "lineage": lineage,
            "parameters": _parameters(result, synthetic), "inputs": inputs, "outputs": outputs, "invocation": invocation_ref}


def build_receipt(result, *, product, lineage, plan_id, writer_id, operation_id, record_ref, synthetic) -> dict:
    return {"schema": "face-fidelity-receipt/2", "product": product, "lineage": lineage, "candidate": dict(result["candidate"]), "source": dict(result["source"]),
            "capture_manifest": dict(result["capture_manifest"]), "camera_set_sha256": result["camera_set_sha256"], "thresholds": result["thresholds"],
            "thresholds_sha256": result["thresholds_sha256"], "threshold_class": dict(result["threshold_class"]), "evidence": result["evidence"],
            "operation": {"stage": FIDELITY_STAGE, "plan_id": plan_id, "writer_id": writer_id, "operation_id": operation_id}, "operation_record": record_ref,
            "synthetic_control": synthetic}


# ------------------------------------------------------------------ validation of a record / receipt pair (pure)
def record_problems(rec) -> list:
    out = [f"operation record schema: {m}" for m in FA.validate(rec, "af-operation-record")]
    if not isinstance(rec, dict):
        return out
    if rec.get("kind") != "fidelity":
        out.append(f"operation record kind is {rec.get('kind')!r}, not 'fidelity'")
    if rec.get("stage") != FIDELITY_STAGE:
        out.append(f"operation record stage is {rec.get('stage')!r}, not {FIDELITY_STAGE!r}")
    roles = OL.ROLES["fidelity"]
    ins = [i for i in rec.get("inputs") or [] if isinstance(i, dict)]
    outs = [i for i in rec.get("outputs") or [] if isinstance(i, dict)]
    out += OL._roles_problems("input", ins, roles["inputs"])
    out += OL._roles_problems("output", outs, roles["outputs"])
    for o in outs:
        if o.get("role") == "evidence" and o.get("json_pointer") != "evidence":
            out.append("the evidence output must point into the receipt with json_pointer 'evidence'")
    p = rec.get("parameters") if isinstance(rec.get("parameters"), dict) else {}
    for k in ("thresholds_sha256", "camera_set_sha256", "evidence_sha256", "appearance_thresholds_sha256", "registration_id", "local_defect_thresholds_sha256", "threshold_class_sha256"):
        if not _is_sha(p.get(k)):
            out.append(f"parameters.{k} is missing")
    if p.get("threshold_class") not in FF_CLASSES:
        out.append("parameters.threshold_class is missing or unknown")
    if not isinstance(p.get("synthetic_control"), bool):
        out.append("parameters.synthetic_control is missing")
    return out


def receipt_problems(receipt, rec) -> list:
    out = [f"receipt schema: {m}" for m in FA.validate(receipt, "face-fidelity-receipt")]
    if out or not isinstance(rec, dict):
        return out
    p = rec.get("parameters") or {}
    ins = {i.get("role"): i for i in rec.get("inputs") or [] if isinstance(i, dict)}
    outs = {i.get("role"): i for i in rec.get("outputs") or [] if isinstance(i, dict)}
    for role in ROLE_FILES:
        if role in ins and (ins[role].get("sha256"), ins[role].get("path")) != (receipt[role]["sha256"], receipt[role]["path"]):
            out.append(f"the receipt's {role} differs from the operation record's {role} input")
    ev = receipt["evidence"]
    if "evidence" in outs and outs["evidence"].get("sha256") != canon_sha(ev):
        out.append("the operation record's evidence output is not the canonical hash of the receipt's evidence")
    for k, v in (("thresholds_sha256", receipt["thresholds_sha256"]), ("camera_set_sha256", receipt["camera_set_sha256"]), ("evidence_sha256", canon_sha(ev)),
                 ("appearance_thresholds_sha256", (ev.get("appearance") or {}).get("thresholds_sha256")), ("registration_id", (ev.get("registration") or {}).get("registration_id")),
                 ("local_defect_thresholds_sha256", (ev.get("local_defects") or {}).get("thresholds_sha256")),
                 ("threshold_class", (receipt.get("threshold_class") or {}).get("name")), ("threshold_class_sha256", (receipt.get("threshold_class") or {}).get("sha256"))):
        if p.get(k) != v:
            out.append(f"{k} differs between the receipt and the operation record")
    if p.get("synthetic_control") != receipt["synthetic_control"]:
        out.append("synthetic_control differs between the receipt and the operation record")
    if canon_sha(receipt["thresholds"]) != receipt["thresholds_sha256"]:
        out.append("the receipt's thresholds_sha256 is not the canonical hash of its thresholds")
    bad = _bools(ev)
    if bad:
        out.append(f"the receipt's evidence carries boolean (verdict-shaped) fields {bad}")
    op = receipt["operation"]
    if op["stage"] != FIDELITY_STAGE or (op["plan_id"], op["writer_id"], op["operation_id"]) != (rec.get("plan_id"), rec.get("writer_id"), rec.get("operation_id")):
        out.append("the receipt's operation block differs from the operation record")
    return out


# ------------------------------------------------------------------ the writer
def write_fidelity_records(repo_root, result, *, product, lineage, plan_id, writer_id, operation_id, record_path, invocation_path, receipt_path, extra_paths=None,
                           synthetic_control=False, tool=None) -> dict:
    """Validate, then write invocation -> operation record -> receipt (in that order).  Refuses (nothing written) on any problem.  Returns {'invocation','record','receipt'} -> {'path','sha256'}."""
    problems = result_problems(result)
    if problems:
        raise RecordRefused("; ".join(problems))
    synthetic = bool(synthetic_control)
    paths = {"record": record_path, "invocation": invocation_path, "receipt": receipt_path, **(extra_paths or {})}   # the candidate is an INPUT here: only what is WRITTEN is located
    problems = location_problems(repo_root, {"synthetic_control": synthetic}, paths)
    problems += _path_hash_problems(repo_root, result)
    if problems:
        raise RecordRefused("; ".join(problems))
    tool = tool or tool_identity(repo_root)
    common = dict(product=product, lineage=lineage, plan_id=plan_id, writer_id=writer_id, operation_id=operation_id)
    inv = build_invocation(result, tool=tool, synthetic=synthetic, **common)
    inv_ref = {"path": rel(repo_root, invocation_path), "sha256": hashlib.sha256(dumps(inv)).hexdigest()}
    rec = build_operation_record(repo_root, result, receipt_path=receipt_path, tool=tool, invocation_ref=inv_ref, synthetic=synthetic, **common)
    problems = record_problems(rec)
    if problems:
        raise RecordRefused("; ".join(problems))
    rec_ref = {"path": rel(repo_root, record_path), "sha256": hashlib.sha256(dumps(rec)).hexdigest()}
    rcp = build_receipt(result, record_ref=rec_ref, synthetic=synthetic, **common)
    problems = receipt_problems(rcp, rec)
    if problems:
        raise RecordRefused("; ".join(problems))
    _write(invocation_path, inv)
    _write(record_path, rec)
    _write(receipt_path, rcp)
    return {"invocation": inv_ref, "record": rec_ref, "receipt": {"path": rel(repo_root, receipt_path), "sha256": hashlib.sha256(dumps(rcp)).hexdigest()}}
