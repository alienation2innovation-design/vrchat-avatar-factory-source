"""Classify torso relief evidence by derived/authored construction authority."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factory.avatar import c5_torso  # noqa: E402
from factory.avatar import relief_partition as R  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack_faces(flat, lengths):
    out, at = [], 0
    for n in lengths:
        n = int(n)
        out.append([int(x) for x in flat[at:at + n]])
        at += n
    if at != len(flat):
        raise ValueError("face length array does not consume flattened face array")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=800000)
    args = ap.parse_args(argv)
    plan_path, master_path, out_path = map(Path, (args.plan, args.master, args.out))
    plan = np.load(plan_path)
    faces = unpack_faces(plan["F"], plan["F_len"])
    vertices = plan["V"].astype(float)
    authored = plan["authored_face"].astype(bool)
    vm, fm, _ = c5_torso.load_master(str(master_path), legacy_frame=True)
    normals = c5_torso.master_vertex_normals(vm, fm)
    bands = {k: c5_torso.RELIEF_BANDS[k] for k in ("chest_front", "obliques_front", "back")}
    folds = R.fold_classes(vertices, faces, authored, bands=bands)
    correlation = R.correlation_classes(vertices, faces, authored, vm, normals,
                                        plan["relief_idx"], bands=bands,
                                        n_samples=args.samples)
    total_folds = sum(folds[b]["total_folds"] for b in bands)
    non_interior_folds = sum(
        folds[b]["classes"]["authored"]["folds"]
        + folds[b]["classes"]["derived_boundary_2"]["folds"]
        for b in bands
    )
    fold_share = non_interior_folds / total_folds if total_folds else None
    oblique_loss_share = correlation["obliques_front"]["threshold_failure_attribution"]["authored_or_boundary_share"]
    measured_region_defect = bool(fold_share is not None and fold_share >= 0.90
                                  and oblique_loss_share is not None and oblique_loss_share >= 0.90)
    fclass, _, dist = R.face_classes(faces, authored)
    report = {
        "schema": "af-relief-authority-partition/1",
        "purpose": "read-only diagnosis before any relief-gate change",
        "inputs": {
            "plan": {"path": str(plan_path), "sha256": sha256(plan_path)},
            "master": {"path": str(master_path), "sha256": sha256(master_path)},
        },
        "class_definition": {
            "authored": "AUTHORED_UNDER_GARMENT polygon face",
            "derived_boundary_2": "derived polygon face within two shared-edge hops of an authored face; mixed authored/derived edges also use this class",
            "derived_interior": "derived polygon face more than two shared-edge hops from every authored face",
        },
        "face_counts": {c: int((fclass == c).sum()) for c in R.CLASSES},
        "unreached_derived_faces": int(((~authored) & (dist < 0)).sum()),
        "folds": folds,
        "correlation": correlation,
        "decision": {
            "rule": "measured-region defect iff authored+boundary contain >=90% of folds across the three named bands and explain >=90% of the oblique deficit below its frozen threshold",
            "folds_total": int(total_folds),
            "folds_authored_or_boundary": int(non_interior_folds),
            "fold_share_authored_or_boundary": round(float(fold_share), 6) if fold_share is not None else None,
            "oblique_threshold_failure_share_authored_or_boundary": oblique_loss_share,
            "measured_region_defect": measured_region_defect,
            "next_branch": "correct_relief_gate" if measured_region_defect else "collapse_defect_lock_seq51_polylines_and_replan",
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1), "utf-8")
    print(json.dumps(report["decision"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

