"""The records a Relay baseline PRODUCER leaves behind (HOST ONLY, pure Python, deterministic; no Blender, no Unity).

Given a producer result (the fixed API of `factory.qa.face_producer.produce`) this writes, in order:
  (a) the invocation JSON,
  (b) the `af-operation-record/2` (kind producer; EXACT roles: inputs source, left_packet, right_packet, interface; output candidate),
  (c) the `face-producer-receipt/2` that `factory.qa.face_records.producer_receipt_problems` accepts (once the registered tool, the launcher and the ledger row exist).

OPTION B (Codex binding ruling).  `Relay_Body` is built from the EXACT reviewed interface mesh and the two accepted packets are spliced in through their index maps.  The record therefore carries
the Meshy source path + sha256 (the binding appearance/construction source), the interface hash and its role (the approved derivative TOPOLOGY CARRIER, never the appearance authority), both packet
hashes, both index-map hashes, the budget<->source registration transform and the protected-region proof.

These records are CLAIMS.  They are evidence only through the canonical operation-ledger row of a REGISTERED tool, re-verified live (factory.qa.operation_ledger); writing them here grants nothing.
Every document is validated against its schema BEFORE it is written; a refusal writes nothing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from factory.qa import face_assembly as FA, face_producer as FP, operation_ledger as OL

PRODUCER_STAGE = "relay_baseline_assemble"
TOOL_NAME = "relay-baseline-producer"
TOOL_VERSION_UNREGISTERED = "0-unregistered"
DEFAULT_CODE_FILES = ("factory/qa/face_producer.py", "factory/qa/face_producer_record.py", "blender_scripts/authoring/relay_baseline_assemble.py", "factory/qa/face_carrier_bake.py")
SYNTHETIC_DIR = "synthetic-control"                  # a synthetic control may only be written under a path with this component; a real record may never be
SIDES = ("left", "right")
ROLE_FILES = ("source", "left_packet", "right_packet", "interface")
RESULT_KEYS = ("candidate_path", "candidate_sha256", "source", "interface_sha256", "packets", "registration", "protected_region_proof", "control_set_hash",
               "synthetic_control", "result_kind", "appearance_authority", "interface_role", "reconstruction")
RECON_KEYS = ("schema", "evidence_path", "evidence_file_sha256", "evidence_sha256", "hits_path", "hits_file_sha256", "policy_sha256", "position_policy", "source_sha256",
              "source_triangle_array_sha256", "registration_id", "synthetic_control", "totals", "reconstructed_groups", "native_groups_untouched", "channels_baked")
_HEX = set("0123456789abcdef")


class RecordRefused(Exception):
    """The producer records were refused; nothing was written."""


def _is_sha(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and not set(v) - _HEX


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dumps(doc) -> bytes:
    """Deterministic bytes: sorted keys, 2-space indent, LF, trailing newline."""
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write(path, doc) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = dumps(doc)
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def rel(repo_root, path) -> str:
    p = Path(path)
    p = p if p.is_absolute() else Path(repo_root) / p
    try:
        return p.resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return str(p.resolve())


# ------------------------------------------------------------------ the producer result (Worker A's fixed API)
def result_problems(result) -> list:
    """Shape problems with a producer result.  Missing keys, a null registration and an absent or non-true protected-region proof are refused here, before any file is written."""
    if not isinstance(result, dict):
        return ["the producer result is not an object"]
    out = [f"the producer result lacks {k!r}" for k in RESULT_KEYS if k not in result]
    if out:
        return out
    for k in ("candidate_sha256", "interface_sha256", "control_set_hash"):
        if not _is_sha(result[k]):
            out.append(f"{k} is not a full 64-character sha256")
    src = result["source"]
    if not (isinstance(src, dict) and src.get("path") and _is_sha(src.get("sha256"))):
        out.append("source must be {path, sha256} naming the Meshy source")
    if not result["candidate_path"]:
        out.append("candidate_path is empty")
    pk = result["packets"]
    if not (isinstance(pk, dict) and set(pk) == set(SIDES)):
        out.append(f"packets must have exactly the sides {list(SIDES)}")
    else:
        for side in SIDES:
            p = pk[side]
            if not isinstance(p, dict):
                out.append(f"packets.{side} is not an object")
                continue
            for k in ("path", "index_map_path"):
                if not p.get(k):
                    out.append(f"packets.{side}.{k} is missing")
            for k in ("sha256", "index_map_sha256"):
                if not _is_sha(p.get(k)):
                    out.append(f"packets.{side}.{k} is missing or not a full sha256" + (" (the index-map hash is required)" if k == "index_map_sha256" else ""))
    if not (isinstance(result["registration"], dict) and result["registration"]):
        out.append("registration is missing: the budget<->source registration transform must be recorded")
    out += _proof_problems(result["protected_region_proof"])
    if not isinstance(result["synthetic_control"], bool):
        out.append("synthetic_control must be a boolean")
    reg_id = result["registration"].get("registration_id") if isinstance(result["registration"], dict) else None
    out += reconstruction_block_problems(result["reconstruction"], source_sha=(src or {}).get("sha256") if isinstance(src, dict) else None, registration_id=reg_id,
                                         synthetic=result["synthetic_control"] if isinstance(result["synthetic_control"], bool) else None)
    for k in ("result_kind", "appearance_authority", "interface_role"):
        if not (isinstance(result[k], str) and result[k].strip()):
            out.append(f"{k} is missing")
    return out


def reconstruction_block_problems(b, *, source_sha=None, registration_id=None, synthetic=None) -> list:
    """Shape and meaning of the source-reconstruction block: present, current policy, zero exterior misses, something actually baked, bound to this source / registration."""
    if not isinstance(b, dict) or not b:
        return ["reconstruction evidence block is missing: a producer result must carry the source reconstruction (no normals-only repair)"]
    out = [f"reconstruction.{k} is missing" for k in RECON_KEYS if k not in b]
    if out:
        return out
    if b["schema"] != FP.RECON_SCHEMA:
        out.append(f"reconstruction.schema is {b['schema']!r}, not {FP.RECON_SCHEMA!r}")
    for k in ("evidence_file_sha256", "evidence_sha256", "hits_file_sha256", "policy_sha256", "source_sha256", "source_triangle_array_sha256", "registration_id"):
        if not _is_sha(b[k]):
            out.append(f"reconstruction.{k} is not a full sha256")
    if _is_sha(b["policy_sha256"]) and b["policy_sha256"] != FP.reconstruction_policy_sha256():
        out.append("reconstruction.policy_sha256 is not the current reconstruction policy (stale or foreign evidence)")
    if b["position_policy"] != FP.RECON_POLICY["position"]:
        out.append(f"reconstruction.position_policy {b['position_policy']!r} is not the declared policy")
    tot = b["totals"] if isinstance(b["totals"], dict) else {}
    for k in ("vertex_miss", "texel_miss", "exterior_miss"):
        if tot.get(k) != 0 or isinstance(tot.get(k), bool):
            out.append(f"reconstruction.totals.{k} is {tot.get(k)!r}: an unresolved exterior miss refuses the production")
    for k in ("texel_hit", "chart_texels"):
        if not (isinstance(tot.get(k), int) and not isinstance(tot.get(k), bool) and tot[k] > 0):
            out.append(f"reconstruction.totals.{k} is {tot.get(k)!r}: nothing was baked from the source")
    if not (isinstance(b["reconstructed_groups"], list) and b["reconstructed_groups"]):
        out.append("reconstruction.reconstructed_groups is empty")
    if not (isinstance(b["channels_baked"], list) and "base" in b["channels_baked"]):
        out.append("reconstruction.channels_baked does not include the base colour")
    if source_sha is not None and b["source_sha256"] != source_sha:
        out.append("reconstruction was made against a different source than the one this result names (foreign evidence)")
    if registration_id is not None and b["registration_id"] != registration_id:
        out.append("reconstruction was made against a different registration than the one this result names (foreign evidence)")
    if synthetic is not None and b["synthetic_control"] is not synthetic:
        out.append("reconstruction.synthetic_control differs from the result's")
    return out


def _proof_problems(proof) -> list:
    if not isinstance(proof, dict) or not proof:
        return ["protected_region_proof is missing"]
    out = []
    if proof.get("identical") is not True:
        out.append("protected_region_proof does not establish identical: true (the protected regions are not proven preserved)")
    bad = sorted(k for k, v in proof.items() if k != "identical" and k.endswith("_identical") and v is not True)
    if bad:
        out.append(f"protected_region_proof flags {bad} are not true")
    return out


# ------------------------------------------------------------------ tool identity
def tool_identity(repo_root, registered=None) -> dict:
    """{'name','version','code_sha256','code_files','registered'}.  From the reviewed registry entry for the producer stage when there is one (the code hash is the LIVE hash of its files, so a dirty tool
    is recorded truthfully and the ledger refuses it), else from the default code files and labelled unregistered (never admissible by the ledger)."""
    if registered is None:
        entries = [t for t in OL.registered_tools(repo_root, "producer") if t.get("stage") == PRODUCER_STAGE]
        registered = entries[0] if len(entries) == 1 else None
    if registered is not None:
        sha = OL.code_sha(repo_root, registered)
        if sha is None:
            raise RecordRefused("a registered tool code file is missing")
        return {"name": registered["name"], "version": registered["version"], "code_sha256": sha, "code_files": list(registered["code_files"]), "registered": True}
    tool = {"code_files": list(DEFAULT_CODE_FILES)}
    sha = OL.code_sha(repo_root, tool)
    if sha is None:
        raise RecordRefused("the producer code files are missing: " + ", ".join(DEFAULT_CODE_FILES))
    return {"name": TOOL_NAME, "version": TOOL_VERSION_UNREGISTERED, "code_sha256": sha, "code_files": list(DEFAULT_CODE_FILES), "registered": False}


# ------------------------------------------------------------------ builders
def _path_hash_problems(repo_root, result, interface_path) -> list:
    """Re-hash every file the result names against the hash the result claims."""
    root = Path(repo_root)
    out = []
    checks = [("candidate", result["candidate_path"], result["candidate_sha256"]), ("source", result["source"]["path"], result["source"]["sha256"]),
              ("interface", interface_path, result["interface_sha256"])]
    for side in SIDES:
        p = result["packets"][side]
        checks += [(f"{side} packet", p["path"], p["sha256"]), (f"{side} index map", p["index_map_path"], p["index_map_sha256"])]
    for label, path, want in checks:
        f = Path(path) if Path(path).is_absolute() else root / path
        if not f.is_file():
            out.append(f"the {label} file {path} is missing: UNMEASURED")
        elif file_sha(f) != want:
            out.append(f"the {label} file {path} hashes {file_sha(f)[:12]}, not the {want[:12]} the result claims")
    return out


def location_problems(repo_root, result, paths) -> list:
    """A synthetic control is only ever written under a `synthetic-control` directory; a real record is never written under one."""
    synth = bool(result.get("synthetic_control"))
    out = []
    for label, p in paths.items():
        has = SYNTHETIC_DIR in Path(rel(repo_root, p)).parts
        if synth and not has:
            out.append(f"a synthetic control may not write {label} {rel(repo_root, p)} outside a '{SYNTHETIC_DIR}' directory (it is never a Relay record)")
        if has and not synth:
            out.append(f"{label} {rel(repo_root, p)} is under '{SYNTHETIC_DIR}' but the result is not a synthetic control")
    return out


def build_invocation(repo_root, result, *, interface_path, product, lineage, plan_id, writer_id, operation_id, tool) -> dict:
    return {"schema": "relay-baseline-assemble-invocation/1", "tool": tool["name"], "stage": PRODUCER_STAGE, "operation_id": operation_id, "product": product, "lineage": lineage,
            "plan_id": plan_id, "writer_id": writer_id, "synthetic_control": result["synthetic_control"], "control_set_hash": result["control_set_hash"],
            "arguments": {"source": rel(repo_root, result["source"]["path"]), "interface": rel(repo_root, interface_path),
                          "left_packet": rel(repo_root, result["packets"]["left"]["path"]), "right_packet": rel(repo_root, result["packets"]["right"]["path"])}}


def build_operation_record(repo_root, result, *, interface_path, product, lineage, plan_id, writer_id, operation_id, tool, invocation_ref) -> dict:
    inputs = [{"role": "source", "path": rel(repo_root, result["source"]["path"]), "sha256": result["source"]["sha256"]},
              {"role": "left_packet", "path": rel(repo_root, result["packets"]["left"]["path"]), "sha256": result["packets"]["left"]["sha256"]},
              {"role": "right_packet", "path": rel(repo_root, result["packets"]["right"]["path"]), "sha256": result["packets"]["right"]["sha256"]},
              {"role": "interface", "path": rel(repo_root, interface_path), "sha256": result["interface_sha256"]}]
    outputs = [{"role": "candidate", "path": rel(repo_root, result["candidate_path"]), "sha256": result["candidate_sha256"]}]
    params = {"control_set_hash": result["control_set_hash"], "synthetic_control": result["synthetic_control"], "result_kind": result["result_kind"],
              "appearance_authority": result["appearance_authority"], "interface_role": result["interface_role"], "registration": result["registration"],
              "protected_region_proof": result["protected_region_proof"], "reconstruction": result["reconstruction"],
              "index_maps": {s: {"path": rel(repo_root, result["packets"][s]["index_map_path"]), "sha256": result["packets"][s]["index_map_sha256"]} for s in SIDES}}
    return {"schema": "af-operation-record/2", "kind": "producer", "tool": {"name": tool["name"], "version": tool["version"], "code_sha256": tool["code_sha256"]},
            "stage": PRODUCER_STAGE, "operation_id": operation_id, "plan_id": plan_id, "writer_id": writer_id, "product": product, "lineage": lineage, "parameters": params,
            "inputs": inputs, "outputs": outputs, "invocation": invocation_ref}


def build_receipt(repo_root, result, *, product, lineage, plan_id, writer_id, operation_id, record_ref) -> dict:
    src, pk = result["source"], result["packets"]
    return {"schema": "face-producer-receipt/2", "product": product, "lineage": lineage, "candidate_path": rel(repo_root, result["candidate_path"]),
            "candidate_sha256": result["candidate_sha256"], "left_packet_sha256": pk["left"]["sha256"], "right_packet_sha256": pk["right"]["sha256"],
            "source_sha256": src["sha256"], "control_set_hash": result["control_set_hash"], "interface_sha256": result["interface_sha256"],
            "inputs": [{"role": "source", "sha256": src["sha256"]}, {"role": "left_packet", "sha256": pk["left"]["sha256"]},
                       {"role": "right_packet", "sha256": pk["right"]["sha256"]}, {"role": "interface", "sha256": result["interface_sha256"]}],
            "operation": {"stage": PRODUCER_STAGE, "plan_id": plan_id, "writer_id": writer_id, "operation_id": operation_id}, "operation_record": record_ref,
            "synthetic_control": result["synthetic_control"],
            "source": {"path": rel(repo_root, src["path"]), "sha256": src["sha256"]},
            "index_maps": {s: {"path": rel(repo_root, pk[s]["index_map_path"]), "sha256": pk[s]["index_map_sha256"]} for s in SIDES},
            "registration": result["registration"], "protected_region_proof": result["protected_region_proof"], "interface_role": result["interface_role"],
            "reconstruction": result["reconstruction"], "appearance_authority": result["appearance_authority"], "result_kind": result["result_kind"]}


# ------------------------------------------------------------------ validation of a record / receipt pair (pure)
def record_problems(rec) -> list:
    """Schema + the producer's EXACT role sets + the Option B parameters the record must carry."""
    out = [f"operation record schema: {m}" for m in FA.validate(rec, "af-operation-record")]
    if not isinstance(rec, dict):
        return out
    if rec.get("kind") != "producer":
        out.append(f"operation record kind is {rec.get('kind')!r}, not 'producer'")
    if rec.get("stage") != PRODUCER_STAGE:
        out.append(f"operation record stage is {rec.get('stage')!r}, not {PRODUCER_STAGE!r}")
    roles = OL.ROLES["producer"]
    out += OL._roles_problems("input", [i for i in rec.get("inputs") or [] if isinstance(i, dict)], roles["inputs"])
    out += OL._roles_problems("output", [i for i in rec.get("outputs") or [] if isinstance(i, dict)], roles["outputs"])
    p = rec.get("parameters") if isinstance(rec.get("parameters"), dict) else {}
    if not _is_sha(p.get("control_set_hash")):
        out.append("parameters.control_set_hash is missing")
    maps = p.get("index_maps") if isinstance(p.get("index_maps"), dict) else {}
    for side in SIDES:
        if not _is_sha((maps.get(side) or {}).get("sha256") if isinstance(maps.get(side), dict) else None):
            out.append(f"parameters.index_maps.{side}.sha256 is missing: the {side} packet's index map is not bound")
    if set(maps) - set(SIDES):
        out.append("parameters.index_maps names a side other than left/right")
    if not (isinstance(p.get("registration"), dict) and p["registration"]):
        out.append("parameters.registration is missing")
    out += [m.replace("protected_region_proof", "parameters.protected_region_proof", 1) for m in _proof_problems(p.get("protected_region_proof"))]
    src_in = next((i for i in rec.get("inputs") or [] if isinstance(i, dict) and i.get("role") == "source"), {})
    out += ["parameters." + m for m in reconstruction_block_problems(p.get("reconstruction"), source_sha=src_in.get("sha256"),
                                                                     registration_id=(p.get("registration") or {}).get("registration_id") if isinstance(p.get("registration"), dict) else None,
                                                                     synthetic=p.get("synthetic_control") if isinstance(p.get("synthetic_control"), bool) else None)]
    if not (isinstance(p.get("interface_role"), str) and p["interface_role"].strip()):
        out.append("parameters.interface_role is missing")
    if not isinstance(p.get("synthetic_control"), bool):
        out.append("parameters.synthetic_control is missing")
    return out


def receipt_problems(receipt, rec) -> list:
    """Schema + the receipt's agreement with its operation record: the source (path and sha), every input hash, the index maps, registration, proof and interface role."""
    out = [f"receipt schema: {m}" for m in FA.validate(receipt, "face-producer-receipt")]
    if out or not isinstance(rec, dict):
        return out
    p = rec.get("parameters") or {}
    ins = {i.get("role"): i for i in rec.get("inputs") or [] if isinstance(i, dict)}
    outs = {i.get("role"): i for i in rec.get("outputs") or [] if isinstance(i, dict)}
    if receipt["source"]["sha256"] != receipt["source_sha256"]:
        out.append("receipt.source.sha256 differs from receipt.source_sha256")
    if "source" in ins and (ins["source"].get("sha256") != receipt["source_sha256"] or ins["source"].get("path") != receipt["source"]["path"]):
        out.append("the receipt's source (path or sha256) differs from the operation record's source input")
    for role, key in (("left_packet", "left_packet_sha256"), ("right_packet", "right_packet_sha256"), ("interface", "interface_sha256")):
        if role in ins and ins[role].get("sha256") != receipt[key]:
            out.append(f"the receipt's {key} differs from the operation record's {role} input")
    if "candidate" in outs and (outs["candidate"].get("sha256") != receipt["candidate_sha256"] or outs["candidate"].get("path") != receipt["candidate_path"]):
        out.append("the receipt's candidate differs from the operation record's candidate output")
    for side in SIDES:
        if ((p.get("index_maps") or {}).get(side) or {}).get("sha256") != receipt["index_maps"][side]["sha256"]:
            out.append(f"the {side} index-map hash differs between the receipt and the operation record")
    for k in ("registration", "protected_region_proof", "interface_role", "control_set_hash", "reconstruction"):
        if p.get(k) != receipt.get(k):
            out.append(f"{k} differs between the receipt and the operation record")
    if p.get("synthetic_control") != receipt["synthetic_control"]:
        out.append("synthetic_control differs between the receipt and the operation record")
    ids = receipt["inputs"]
    out += OL._roles_problems("receipt input", ids, ROLE_FILES)
    out += _proof_problems(receipt["protected_region_proof"])
    reg_id = receipt["registration"].get("registration_id") if isinstance(receipt.get("registration"), dict) else None
    out += ["receipt " + m for m in reconstruction_block_problems(receipt.get("reconstruction"), source_sha=receipt["source_sha256"], registration_id=reg_id,
                                                                  synthetic=receipt["synthetic_control"])]
    return out


# ------------------------------------------------------------------ the writer
def write_producer_records(repo_root, result, *, interface_path, product, lineage, plan_id, writer_id, operation_id, record_path, invocation_path, receipt_path, tool=None) -> dict:
    """Validate, then write invocation -> operation record -> receipt (in that order).  Refuses (nothing written) on any problem.  Returns {'invocation','record','receipt'} -> {'path','sha256'}."""
    problems = result_problems(result)
    if problems:
        raise RecordRefused("; ".join(problems))
    problems = location_problems(repo_root, result, {"record": record_path, "invocation": invocation_path, "receipt": receipt_path, "candidate": result["candidate_path"]})
    problems += _path_hash_problems(repo_root, result, interface_path)
    if problems:
        raise RecordRefused("; ".join(problems))
    tool = tool or tool_identity(repo_root)
    common = dict(product=product, lineage=lineage, plan_id=plan_id, writer_id=writer_id, operation_id=operation_id)
    inv = build_invocation(repo_root, result, interface_path=interface_path, tool=tool, **common)
    inv_ref = {"path": rel(repo_root, invocation_path), "sha256": hashlib.sha256(dumps(inv)).hexdigest()}
    rec = build_operation_record(repo_root, result, interface_path=interface_path, tool=tool, invocation_ref=inv_ref, **common)
    problems = record_problems(rec)
    if problems:
        raise RecordRefused("; ".join(problems))
    rec_ref = {"path": rel(repo_root, record_path), "sha256": hashlib.sha256(dumps(rec)).hexdigest()}
    rcp = build_receipt(repo_root, result, record_ref=rec_ref, **common)
    problems = receipt_problems(rcp, rec)
    if problems:
        raise RecordRefused("; ".join(problems))
    _write(invocation_path, inv)
    _write(record_path, rec)
    _write(receipt_path, rcp)
    return {"invocation": inv_ref, "record": rec_ref, "receipt": {"path": rel(repo_root, receipt_path), "sha256": hashlib.sha256(dumps(rcp)).hexdigest()}}


def receipt_extension_problems(repo_root, receipt_path) -> list:
    """Re-read a written receipt and its operation record from disk and apply the Option B cross-checks (the part `face_records.producer_receipt_problems` does not yet read)."""
    try:
        rcp = json.loads(Path(receipt_path).read_text("utf-8"))
        rec_path = Path(repo_root) / rcp["operation_record"]["path"]
        rec = json.loads(rec_path.read_text("utf-8"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"the receipt or its operation record cannot be read: {exc}"]
    out = record_problems(rec) + receipt_problems(rcp, rec)
    if file_sha(rec_path) != rcp["operation_record"]["sha256"]:
        out.append("the operation record's bytes are not the record the receipt binds")
    out += reconstruction_file_problems(repo_root, rcp)
    return out


def reconstruction_file_problems(repo_root, rcp, *, candidate_path=None) -> list:
    """Re-read the reconstruction evidence file, the hit arrays and the candidate bytes that the receipt binds, and refuse stale or foreign evidence: the evidence must hash as recorded,
    belong to THIS candidate / source / interface / registration, agree with the receipt's block, and describe the normals and material images the candidate really contains."""
    blk = rcp.get("reconstruction") if isinstance(rcp, dict) else None
    if not isinstance(blk, dict) or not blk:
        return ["the receipt carries no reconstruction block"]
    root = Path(repo_root)
    cand = Path(candidate_path) if candidate_path else root / rcp["candidate_path"]
    ev_path, hits_path = cand.parent / str(blk.get("evidence_path", "")), cand.parent / str(blk.get("hits_path", ""))
    out = []
    for label, p, want in (("evidence file", ev_path, blk.get("evidence_file_sha256")), ("hit-array file", hits_path, blk.get("hits_file_sha256"))):
        if not p.is_file():
            out.append(f"the reconstruction {label} {p.name} is missing: UNMEASURED")
        elif file_sha(p) != want:
            out.append(f"the reconstruction {label} {p.name} hashes {file_sha(p)[:12]}, not the {str(want)[:12]} the receipt binds (stale evidence)")
    if out:
        return out
    try:
        doc = json.loads(ev_path.read_text("utf-8"))
        ev = doc["evidence"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"the reconstruction evidence file cannot be read: {exc}"]
    if doc.get("schema") != FP.RECON_SCHEMA + "-file":
        out.append("the reconstruction evidence file has the wrong schema")
    for k, want in (("candidate_sha256", rcp["candidate_sha256"]), ("interface_sha256", rcp["interface_sha256"]), ("source_sha256", rcp["source_sha256"]),
                    ("registration_id", (rcp.get("registration") or {}).get("registration_id")), ("synthetic_control", rcp["synthetic_control"]), ("hits_file_sha256", blk.get("hits_file_sha256"))):
        if doc.get(k) != want:
            out.append(f"the reconstruction evidence file's {k} is not this receipt's (foreign or stale evidence)")
    body = {k: v for k, v in ev.items() if k != "evidence_sha256"}
    if FP._canon_sha(body) != ev.get("evidence_sha256") or ev.get("evidence_sha256") != blk.get("evidence_sha256"):
        out.append("the reconstruction evidence does not hash to its recorded evidence_sha256 (edited or foreign)")
    if ev.get("policy_sha256") != FP.reconstruction_policy_sha256() or ev.get("policy") != FP.RECON_POLICY:
        out.append("the reconstruction evidence was made under a different policy than the current one")
    if (ev.get("source") or {}).get("sha256") != rcp["source_sha256"]:
        out.append("the reconstruction evidence names a different source")
    if ev.get("totals") != blk.get("totals") or (ev.get("totals") or {}).get("exterior_miss") != 0:
        out.append("the reconstruction evidence totals differ from the receipt's block or record an exterior miss")
    if (ev.get("source") or {}).get("triangle_array_sha256") != blk.get("source_triangle_array_sha256"):
        out.append("the source triangle identity digest differs between the evidence and the receipt")
    if not cand.is_file():
        return out + ["the candidate is missing: reconstruction staleness UNMEASURED"]
    try:
        g = FP._Glb(cand)
        node = [n for n in g.js["nodes"] if n.get("name") == FP.FACE_NODE]
        face = g.face(node[0])
        written = {hashlib.sha256(d).hexdigest() for d, _m in g.images}
        nrm_sha = FP._arr_sha(np.ascontiguousarray(face["nrm"], np.float32))
    except (FP.ProducerRefused, IndexError, KeyError, TypeError, ValueError) as exc:
        return out + [f"the candidate cannot be re-read for the reconstruction check: {exc}"]
    if nrm_sha != (ev.get("outputs") or {}).get("normals_sha256"):
        out.append("the candidate's normals are not the reconstruction the evidence hashes (stale evidence)")
    if not set((ev.get("outputs") or {}).get("material_images_sha256") or []) <= written:
        out.append("the candidate does not contain the reconstructed material images the evidence hashes (stale evidence)")
    return out
