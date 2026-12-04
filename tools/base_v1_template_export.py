"""Export the approved BEERUZ_BODY_A template (deterministic) as arrays: mesh, weights, fitted skeleton, and the proof that it IS the approved body (no network, no credits).

    python -m tools.base_v1_template_export --out <dir>

BEERUZ_BODY_A "Lean Deity" (GATE-LB-BODY, Gary 2026-08-27) is a pure vector over the CC0 production base (Blender.org Human Base Meshes v1.4.1, GEO-body_female_realistic, ingested as `lb1-r9-body`).  It is
regenerated here by the factory's own morphology engine and the mesh hash is compared with the recorded witness; the weights come from the factory's `weights3.generate` and the skeleton from
`skeleton_fit.fit_skeleton`.  Nothing is invented: a mismatch with the witness stops the export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "blender_scripts"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--params-json", help="a declared vector (JSON {param: value}) over the same canonical base; NOT the Gary-approved BEERUZ_BODY_A witness (the proof then records match=false)")
    a = ap.parse_args(argv)
    from builder.v2 import base_data, body_landmarks, body_morphology as bm, body_presets, skeleton_fit, weights3
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    body_doc = body_landmarks.load_body_landmarks()
    ctx = bm.build_context(base, landmarks, body_doc, sym)
    witness = body_presets.BODY_APPROVAL["witnesses"]
    custom = bool(a.params_json)
    if custom:
        declared = json.loads(Path(a.params_json).read_text("utf-8"))
        vec = bm.validate_params(dict(declared["params"]))
        vec_digest = base_data.sha256_of_canonical({"engine": bm.BODY_MORPHOLOGY_VERSION, "canonical_revision": base_data.CANONICAL_REVISION, "params": vec})
    else:
        vec = body_presets.resolve_approved_body()
        vec_digest = body_presets.vector_digest(body_presets.APPROVED_BODY)
    body, report = bm.morph(base, landmarks, body_doc, sym, vec, ctx=ctx)
    mesh_hash = base_data.canonical_mesh_hash(body)
    if not custom and (mesh_hash != witness["derived_mesh_hash"] or vec_digest != witness["vector_digest"]):
        print("REFUSED: the regenerated body is not the approved BEERUZ_BODY_A")
        return 2
    generated = weights3.generate(body, landmarks, sym, weights3.load_overrides())
    wdoc = generated["weights_doc"]["weights"]
    layout = skeleton_fit.fit_skeleton(body, landmarks)
    bones = sorted({b for w in wdoc for b in w})
    idx = {b: i for i, b in enumerate(bones)}
    W = np.zeros((len(wdoc), len(bones)), np.float32)
    for i, w in enumerate(wdoc):
        for b, v in w.items():
            W[i, idx[b]] = v
    V = np.array(body["verts"], float)
    faces = body["faces"]
    flat = np.array([len(f) for f in faces], np.int32)
    F = np.array([v for f in faces for v in f], np.int32)
    uv = body.get("uv") or {}
    np.savez_compressed(out / "body_a.npz", V=V, F=F, face_len=flat, W=W, bones=np.array(bones), head_verts=np.array(sorted(ctx["regions"]["head_verts"]), np.int32))
    (out / "body_a_skeleton.json").write_text(json.dumps(layout, default=list) if not isinstance(layout, str) else layout, "utf-8")
    rec = {"schema": "af-base-template-proof/1", "template": ("DECLARED_VECTOR " + declared.get("name", "?")) if custom else "BEERUZ_BODY_A (Lean Deity)", "gate": "NONE: declared vector, not Gary-approved" if custom else "GATE-LB-BODY, Gary Barrios, 2026-08-27", "vector_digest": vec_digest,
           "witness_vector_digest": witness["vector_digest"], "derived_mesh_hash": mesh_hash, "witness_mesh_hash": witness["derived_mesh_hash"], "match": (not custom), "declared_params": (vec if custom else None),
           "height_m": round(float(V[:, 2].max() - V[:, 2].min()), 6), "verts": int(len(V)), "faces": int(len(faces)), "triangles": int(sum(len(f) - 2 for f in faces)),
           "bones_weighted": bones, "uv_layer_present": bool(uv), "engine": body_presets.BODY_APPROVAL["engine"], "canonical_revision": body_presets.BODY_APPROVAL["canonical_revision"],
           "npz_sha256": hashlib.sha256((out / "body_a.npz").read_bytes()).hexdigest()}
    (out / "template-proof.json").write_bytes((json.dumps(rec, indent=1) + "\n").encode())
    print(json.dumps({k: rec[k] for k in ("match", "height_m", "verts", "triangles", "derived_mesh_hash")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
