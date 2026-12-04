"""Relay face assembly: node inventory, state machines, protected-region comparison, region acceptance (HOST ONLY, pure Python).

Born from the 9f03d8ed false green (a whole-face GLB with no Relay_LeftEye printed OVERALL PASS).  Nothing here launches Blender/Unity.
Missing evidence is UNMEASURED / REFUSED, never PASS.  Eligibility of a candidate is a LIVE JOIN through an injected callable
(the Lead's packet_guard.candidate_eligibility); no hash denylist lives in this module.
"""
from __future__ import annotations

import json
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REQUIRED_OBJECTS = ("Relay_Body", "Relay_LeftEye", "Relay_RightEye")
OPERATIONS = ("NORMAL_COMPLETE_ASSEMBLY", "BASELINE_CONSTRUCTION")

REGION_STATES = ("FOCUSED_DIAGNOSTIC_PASS", "FOCUSED_DIAGNOSTIC_FAIL", "REGION_REVIEW_REQUIRED", "REGION_ACCEPTED")
ASSEMBLY_STATES = ("REGION_ACCEPTED", "COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "VERIFIED_COMPLETE_BASELINE")
_EDGES = {
    "region": {("FOCUSED_DIAGNOSTIC_PASS", "REGION_REVIEW_REQUIRED"), ("REGION_REVIEW_REQUIRED", "REGION_ACCEPTED")},
    "assembly": {("REGION_ACCEPTED", "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"),
                 ("COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "VERIFIED_COMPLETE_BASELINE")},
}

BASELINE_PRECONDITIONS = {
    "accepted_left_region_packet": "no accepted LEFT region packet (REGION_ACCEPTED record) supplied",
    "accepted_right_region_packet": "no accepted RIGHT region packet (REGION_ACCEPTED record) supplied",
    "valid_sockets": "bilateral eye sockets not verified",
    "continuous_normals_materials": "normal and material continuity across the seam not verified",
    "matched_meshy_comparison": "full matched comparison against the original Meshy source not performed",
    "complete_inventory": "object/material/texture/shape-key inventory not complete",
}

SCHEMAS = {"face-assembly": "face-assembly-1", "region-packet": "region-packet-1", "region-acceptance": "region-acceptance-1",
           "face-producer-receipt": "face-producer-receipt-2", "face-fidelity-receipt": "face-fidelity-receipt-2",
           "af-operation-record": "af-operation-record-2"}


# ------------------------------------------------------------------ state machines
def transition_allowed(machine: str, src: str, dst: str) -> bool:
    # A TABLE of permitted edges. It records nothing and moves nothing: no operation applies any of these transitions yet (see factory.qa.operations).
    if machine not in _EDGES:
        raise ValueError(f"unknown machine {machine!r}")
    return (src, dst) in _EDGES[machine]


def authority_of(state: str) -> dict:
    """Only VERIFIED_COMPLETE_BASELINE may be current; nothing here certifies or promotes (those are separate gates).
    COMPLETE_ASSEMBLY_REVIEW_REQUIRED is never current, certified or promoted."""
    return {"current": state == "VERIFIED_COMPLETE_BASELINE", "certified": False, "promoted": False}


# ------------------------------------------------------------------ GLB inventory
def glb_node_names(path) -> list[str]:
    """Node names from the GLB JSON chunk only.  Refuses anything that is not a GLB."""
    b = Path(path).read_bytes()
    if len(b) < 20 or b[:4] != b"glTF":
        raise ValueError(f"{path}: not a GLB (missing glTF magic)")
    n, typ = struct.unpack_from("<II", b, 12)
    if typ != 0x4E4F534A or 20 + n > len(b):
        raise ValueError(f"{path}: first chunk is not a complete JSON chunk")
    doc = json.loads(b[20:20 + n].decode("utf-8"))
    return [str(x.get("name", "")) for x in doc.get("nodes", [])]


def _eligible(eligibility, sha, what):
    """eligibility(sha) -> bool | (bool, reason) | {"eligible": bool, "reason": str}.  Returns a problem string or None."""
    if eligibility is None or not sha:
        return None
    r = eligibility(sha)
    if isinstance(r, dict):
        ok, why = bool(r.get("eligible")), r.get("reason", "")
    elif isinstance(r, tuple):
        ok, why = bool(r[0]), (r[1] if len(r) > 1 else "")
    else:
        ok, why = bool(r), ""
    return None if ok else f"{what} {sha[:8]} is not eligible (rejected predecessor){': ' + str(why) if why else ''}"


def inventory_problems(node_names) -> list[str]:
    out = []
    names = list(node_names)
    for obj in REQUIRED_OBJECTS:
        c = names.count(obj)
        if c == 0:
            out.append(f"{obj} is missing")
        elif c > 1:
            out.append(f"{obj} is duplicated ({c} nodes)")
    return out


def assembly_problems(node_names, *, baseline=None, operation="NORMAL_COMPLETE_ASSEMBLY", eligibility=None,
                      candidate_sha256=None) -> list[str]:
    """Problems that REFUSE an assembly.  baseline: dict {sha256, state} of a VERIFIED_COMPLETE_BASELINE (required for NORMAL_COMPLETE_ASSEMBLY)."""
    if operation not in OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}")
    out = inventory_problems(node_names)
    if operation == "NORMAL_COMPLETE_ASSEMBLY":
        if baseline is None:
            out.append("no verified complete baseline: NORMAL_COMPLETE_ASSEMBLY is refused")
        else:
            if baseline.get("state") != "VERIFIED_COMPLETE_BASELINE":
                out.append(f"baseline is not VERIFIED_COMPLETE_BASELINE (state {baseline.get('state')!r})")
            p = _eligible(eligibility, baseline.get("sha256"), "baseline")
            if p:
                out.append(p)
    p = _eligible(eligibility, candidate_sha256, "candidate")
    if p:
        out.append(p)
    return out


def baseline_construction_report(node_names, *, evidence=None, synthetic_control=False, eligibility=None,
                                 candidate_sha256=None, product="relay") -> dict:
    """BASELINE_CONSTRUCTION needs no prior baseline but cannot verify its own preconditions: each is `unmet` unless the caller supplies
    truthy evidence for it.  Source fidelity and visual review are never satisfied here (separate gates); a synthetic control
    never carries authority."""
    evidence = evidence or {}
    problems = assembly_problems(node_names, baseline=None, operation="BASELINE_CONSTRUCTION", eligibility=eligibility,
                                 candidate_sha256=candidate_sha256)
    unmet = [{"id": k, "reason": why} for k, why in BASELINE_PRECONDITIONS.items() if not evidence.get(k)]
    ok = not problems and not unmet
    if not synthetic_control:  # nothing can produce a real complete face yet, so a non-synthetic completion claim is refused, not reported
        problems = problems + ["no complete-face producer exists (operation 'complete_face_producer' is unavailable); only a SYNTHETIC control can reach a completion state"]
    ok = ok and bool(synthetic_control)
    rec = {"schema": "face-assembly/1", "operation": "BASELINE_CONSTRUCTION", "product": product,
           "candidate_sha256": candidate_sha256, "baseline_sha256": None, "node_names": list(node_names),
           "problems": problems, "unmet": unmet, "ok": ok, "synthetic_control": bool(synthetic_control),
           "satisfies_source_fidelity": False, "satisfies_visual_review": False,
           "producer_available": False, "preconditions_are_caller_asserted": True}
    if ok:
        rec["state"] = "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
    rec["authority"] = authority_of(rec.get("state", "REGION_ACCEPTED"))
    return rec


# ------------------------------------------------------------------ protected-region comparison (NORMAL_COMPLETE_ASSEMBLY)
def protected_region_problems(baseline: dict, candidate: dict, *, transition_vertices=(), atol=1e-6) -> list[str]:
    """Compare inventories {objects, materials, shape_keys{name: (n,3)}, positions, uvs, normals}; vertices in `transition_vertices` may differ."""
    out = []
    if list(baseline.get("objects", [])) != list(candidate.get("objects", [])):
        out.append("object identity changed")
    if baseline.get("materials") != candidate.get("materials"):
        out.append("materials changed")
    bk, ck = baseline.get("shape_keys", {}), candidate.get("shape_keys", {})
    if sorted(bk) != sorted(ck):
        out.append(f"shape key set changed: {sorted(set(bk) ^ set(ck))}")
    n = len(baseline.get("positions", []))
    keep = np.ones(n, bool)
    tv = np.asarray(list(transition_vertices), dtype=np.int64)
    if len(tv):
        if tv.min() < 0 or tv.max() >= n:
            out.append("transition vertex index out of range")
        else:
            keep[tv] = False

    def arr(rec, name):
        v = rec.get(name)
        return None if v is None else np.asarray(v, float)

    for name in ("positions", "uvs", "normals"):
        a, b = arr(baseline, name), arr(candidate, name)
        if a is None or b is None:
            out.append(f"{name} inventory missing (UNMEASURED)")
        elif a.shape != b.shape:
            out.append(f"{name} count changed {a.shape} -> {b.shape}")
        elif not np.allclose(a[keep], b[keep], atol=atol):
            bad = int((~np.isclose(a[keep], b[keep], atol=atol)).reshape(int(keep.sum()), -1).any(axis=1).sum())
            out.append(f"{name} changed outside the transition region ({bad} vertices)")
    for k in sorted(set(bk) & set(ck)):
        a, b = np.asarray(bk[k], float), np.asarray(ck[k], float)
        if a.shape != b.shape or (a.shape[:1] == keep.shape and not np.allclose(a[keep], b[keep], atol=atol)):
            out.append(f"shape key {k!r} changed outside the transition region")
    return out


# ------------------------------------------------------------------ region acceptance
def region_acceptance_problems(record: dict, *, live_packet_sha256: str | None = None, superseded=False, verdict_lookup=None) -> list[str]:
    """Shape, staleness and supersession of a region-acceptance RECORD. This is NOT region acceptance and returning [] never means a region is accepted.

    The `verdict_ref` is only checked for presence unless the caller supplies `verdict_lookup(record) -> (ok, why)`: a LIVE, hash-bound lookup of a human verdict row
    (packet sha256, source sha256, product, lineage, side and control set). Without one the verdict is reported UNVERIFIED and the record never validates clean.
    The live answer is `factory.qa.face_records.resolve_region_acceptance`; `face_records.region_accept` is the only entry point that records an acceptance."""
    out = [f"schema: {m}" for m in validate(record, "region-acceptance")]
    if verdict_lookup is None:
        out.append("verdict reference UNVERIFIED: no live, hash-bound verdict_lookup was supplied (use factory.qa.face_records.resolve_region_acceptance)")
    else:
        ok, why = verdict_lookup(record)
        if not ok:
            out.append(f"verdict lookup refused: {why}")
    if live_packet_sha256 is None:
        out.append("live packet sha256 not supplied (staleness UNMEASURED)")
    elif record.get("packet_sha256") != live_packet_sha256:
        out.append("stale: packet bytes changed since acceptance")
    if superseded or record.get("superseded_by"):
        out.append("voided: acceptance superseded")
    if not str(record.get("verdict_ref") or "").strip():
        out.append("no human verdict reference")
    if record.get("synthetic_control"):
        out.append("synthetic control is never Relay evidence")
    return out


# ------------------------------------------------------------------ schemas
@lru_cache(maxsize=None)
def _schema(name: str) -> dict:
    return json.loads((REPO / "schema" / f"{SCHEMAS[name]}.schema.json").read_text("utf-8"))


def validate(record, schema_name: str) -> list[str]:
    """Schema violations (empty list = valid)."""
    from jsonschema import Draft202012Validator
    if schema_name not in SCHEMAS:
        raise ValueError(f"unknown schema {schema_name!r}")
    errs = sorted(Draft202012Validator(_schema(schema_name)).iter_errors(record), key=lambda e: list(e.path))
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errs]


# ------------------------------------------------------------------ operations that DO NOT EXIST (fail closed; see factory.qa.operations)
# region acceptance, the baseline review/verify transitions and their live resolvers exist in factory.qa.face_records; only the producer is still missing.
def produce_complete_face(*args, **kwargs):
    """Build a complete Body + LeftEye + RightEye face (BASELINE_CONSTRUCTION). UNAVAILABLE."""
    from factory.qa import operations
    operations.require("complete_face_producer")
