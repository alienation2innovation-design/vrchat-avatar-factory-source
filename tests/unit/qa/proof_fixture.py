"""Builds a real `af-source-consumption-proof/1` artifact set for tests.

The postflight (factory/qa/sourcegate.py) reads ARTIFACTS, not a receipt's
declarations: the candidate file, the proof file, both re-hashed, and the
proof's raw per-object samples recomputed against the JOB's bound
acceptance. This helper produces the bytes a correct stage would write, so
each negative test can break exactly one thing.

    files, receipt = artifacts(job)          # {rel: bytes}, receipt dict
    write(job, files, receipt)
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

PROOF_SCHEMA = "af-source-consumption-proof/1"

MEANING = ("unsigned nearest-surface distance in millimetres, measured in BOTH "
           "directions: every candidate vertex plus area-weighted face-interior "
           "samples to the source surface, and every source vertex plus "
           "area-weighted face-interior samples to the candidate surface; nothing "
           "excluded; percentile is numpy's default linear interpolation over all "
           "samples of one object")

APPEARANCE_MEANING = (
    "UV displacement: at every candidate face-interior sample, the distance in "
    "texels (of the bound appearance source's base-colour atlas, its larger "
    "side) between the candidate's own UV and the source's UV at the nearest "
    "source surface point; the fraction of samples over the threshold is the "
    "area fraction whose texture is displaced")

#: The fixture acceptance: the Lead's real thresholds and appearance block,
#: with a small interior sample floor so a proof stays a few hundred numbers.
ACCEPTANCE = {
    "correspondence": {
        "meaning": MEANING,
        "candidate_to_source": {"p99_mm": 0.5, "max_mm": 1.0},
        "source_to_candidate": {"p99_mm": 0.8, "max_mm": 2.0},
        "min_face_interior_samples": 8},
    "appearance": {"meaning": APPEARANCE_MEANING, "uv_offset_texels": 8.0,
                   "max_area_fraction": 0.01}}

ATLAS_PX = 4096

CANDIDATE_VERTICES = 5
SOURCE_VERTICES = 6


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def summary_of(values) -> dict:
    arr = np.asarray(values, dtype=float)
    with np.errstate(invalid="ignore"):          # a poisoned proof is the point
        return {"p50_mm": float(np.percentile(arr, 50)),
                "p99_mm": float(np.percentile(arr, 99)),
                "max_mm": float(arr.max()), "n": int(arr.size)}


def _samples(n, top):
    return [float(x) for x in np.linspace(0.01, top, n)]


def appearance_fraction(values, threshold) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr > threshold))


def proof_doc(job, candidate_sha, *, interior=None):
    cs = job["construction_source"]
    bound_appearance = (job.get("acceptance") or {}).get("appearance")
    interior = interior or ACCEPTANCE["correspondence"]["min_face_interior_samples"]
    per_object = {}
    for index, obj in enumerate(cs["objects"]):
        per_object[obj] = {
            "candidate_object": f"Pilot_{obj}",
            "candidate_vertex_count": CANDIDATE_VERTICES,
            "source_vertex_count": SOURCE_VERTICES,
            "source_face_ids": [index * 10 + k for k in range(4)],
            "samples": {
                "candidate_to_source_mm": _samples(CANDIDATE_VERTICES + interior, 0.3),
                "source_to_candidate_mm": _samples(SOURCE_VERTICES + interior, 0.6)},
            "sampling": {"candidate_vertices": CANDIDATE_VERTICES,
                         "candidate_face_interior": interior,
                         "source_vertices": SOURCE_VERTICES,
                         "source_face_interior": interior}}
        if bound_appearance:
            # every sample under the bound texel threshold: fraction 0.0
            per_object[obj]["appearance_samples"] = {
                "uv_offset_texels": [float(x) for x in np.linspace(0.0, 4.0, interior)],
                "atlas_px": ATLAS_PX}
    return {"schema": PROOF_SCHEMA, "operation_id": job["operation_id"],
            "action": job["action"],
            "candidate": {"path": "candidate.blend", "sha256": candidate_sha},
            "construction_source": {k: copy.deepcopy(cs[k])
                                    for k in ("id", "path", "sha256", "objects")},
            "appearance_sources": copy.deepcopy(cs["appearance_sources"]),
            "per_object": per_object,
            "diagnostics": {"note": "free-form; the gate never reads this"}}


def artifacts(job, *, candidate=b"BLEND:candidate", mutate_proof=None,
              mutate_receipt=None, interior=None):
    """({staging-relative path: bytes}, receipt dict) for a correct stage.

    `mutate_proof(proof)` runs before the proof is serialised and hashed, so
    the receipt binds the mutated bytes honestly; `mutate_receipt(receipt)`
    runs last."""
    proof = proof_doc(job, sha(candidate), interior=interior)
    if mutate_proof:
        mutate_proof(proof)
    proof_bytes = json.dumps(proof, indent=1).encode("utf-8")
    summary = {obj: {"candidate_to_source": summary_of(row["samples"]["candidate_to_source_mm"]),
                     "source_to_candidate": summary_of(row["samples"]["source_to_candidate_mm"])}
               for obj, row in proof["per_object"].items()
               if isinstance(row, dict) and "samples" in row}
    bound_appearance = (job.get("acceptance") or {}).get("appearance")
    for obj, row in proof["per_object"].items():
        block = row.get("appearance_samples") if isinstance(row, dict) else None
        if bound_appearance and obj in summary and isinstance(block, dict):
            with np.errstate(invalid="ignore"):
                summary[obj]["appearance"] = {"area_fraction_over": appearance_fraction(
                    block["uv_offset_texels"], bound_appearance["uv_offset_texels"])}
    receipt = {"schema": "af-lord-z-cuff-source-pilot/1",
               "operation_id": job["operation_id"], "action": job["action"],
               "candidate": {"path": "candidate.blend", "sha256": sha(candidate)},
               "source_consumption": {
                   "proof": {"path": "proof/source-consumption.json",
                             "sha256": sha(proof_bytes)},
                   "summary": summary}}
    if mutate_receipt:
        mutate_receipt(receipt)
    return ({"candidate.blend": candidate,
             "proof/source-consumption.json": proof_bytes}, receipt)


def write(job, files, receipt=None):
    staging = Path(job["staging"])
    for rel, data in files.items():
        path = staging / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if receipt is not None:
        path = Path(job["receipt"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt), encoding="utf-8")
