"""Cut the four B0 spike crops from the full-body probe package and write
`contracts/preserve/lord-z/spike-crops.json` (Plan 1 Task 16).

Every crop is selected by GEOMETRY against the probe's own face classes,
the foundation's MEASURED stations and `body_core.region_masks`' recorded
DECISIONS; no face id and no station is typed. The file binds the probe
digest and the sha256 of every crop's face-id array, so the attestation
that later binds this file cannot be satisfied by other faces.

    python tools\\af\\preserve_spike_crops.py --probe builds\\_preserve\\probe\\lord-z-full-body --out contracts\\preserve\\lord-z\\spike-crops.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.lord_z import body_core as BC  # noqa: E402
from factory.preserve import formats, mesh  # noqa: E402

SCHEMA = "af-preserve-spike-crops/1"
CROP_NAMES = ("chest_beside_vest", "strand_beside_skin", "fold_beside_thigh", "front_back_near")
# projection parameters (spec 3.5 / plan Task 16). edge_m: the plan's 0.012 was a
# STARTING density only; MEASURED 2026-09-12 on the four crops (B0 runs 1-4 at
# 12 mm, diag-density-4 at 4 mm): at 12 mm QuadriFlow cannot follow the 10-30 mm
# bands and folds (interior drift p90 up to 16 mm, ring drift up to 35 mm, most
# patch components below four quads and preserved as source); at 4 mm interior
# drift is p90 <= 0.9 mm and ring drift p90 <= 2.6 mm. 4 mm is the spike density.
PARAMS = {"edge_m": 0.004, "radius_m": 0.05, "min_normal_dot": 0.0, "ambiguity_margin_m": 0.002,
          # Amendment 5: edge_m is the STARTING density of the 3.3 request per carrier
          # component (min(edge_m, width / feature_width_ratio)); the 6.6 ladder refines
          # failing components by refine_factor within these declared machine limits
          "ladder": {"refine_factor": 2.0, "feature_width_ratio": 3.0, "max_levels": 4,
                     "wall_clock_s": 14400.0, "max_candidate_faces": 4_000_000}}
PROVISIONAL_TOLERANCE_M = 1e-6          # Task 19's control replaces this with the measured value


def _owner_and_kind(face_class: np.ndarray, rules: dict):
    """Per-face domain index and per-domain kind from the ownership rules."""
    names = list(rules["domains"])
    owner = -np.ones(len(face_class), dtype=np.int64)
    for d, name in enumerate(names):
        for cls in rules["domains"][name]["classes"]:
            owner[face_class == cls] = d
    kinds = [rules["domains"][n]["kind"] for n in names]
    return owner, names, kinds


def _cells(points: np.ndarray, size: float) -> np.ndarray:
    return np.floor(points / size).astype(np.int64)


def _cell_key(c: np.ndarray) -> np.ndarray:
    return (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791)


def faces_within(centroids: np.ndarray, seeds: np.ndarray, radius: float, *, mask=None) -> np.ndarray:
    """Face ids whose centroid lies within `radius` of any seed point (grid hashed)."""
    if len(seeds) == 0:
        return np.zeros(0, dtype=np.int64)
    sel = np.arange(len(centroids)) if mask is None else np.flatnonzero(mask)
    C = centroids[sel]
    ckey = _cell_key(_cells(C, radius))
    order = np.argsort(ckey, kind="stable"); ckey_s = ckey[order]
    hit = np.zeros(len(sel), dtype=bool)
    scell = _cells(seeds, radius)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                keys = _cell_key(scell + np.array([dx, dy, dz]))
                lo = np.searchsorted(ckey_s, keys, side="left"); hi = np.searchsorted(ckey_s, keys, side="right")
                for s, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
                    if a == b:
                        continue
                    idx = order[a:b]
                    d = np.linalg.norm(C[idx] - seeds[s], axis=1)
                    hit[idx[d <= radius]] = True
    return sel[hit]


def opposite_hemisphere_near(centroids, normals, query: np.ndarray, radius: float) -> np.ndarray:
    """Of the `query` faces, those with a face of opposite normal hemisphere within `radius`."""
    ckey = _cell_key(_cells(centroids, radius))
    order = np.argsort(ckey, kind="stable"); ckey_s = ckey[order]
    out = np.zeros(len(query), dtype=bool)
    qcell = _cells(centroids[query], radius)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                keys = _cell_key(qcell + np.array([dx, dy, dz]))
                lo = np.searchsorted(ckey_s, keys, side="left"); hi = np.searchsorted(ckey_s, keys, side="right")
                for q, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
                    if out[q] or a == b:
                        continue
                    idx = order[a:b]
                    fi = query[q]
                    d = np.linalg.norm(centroids[idx] - centroids[fi], axis=1)
                    opp = (normals[idx] @ normals[fi]) < 0.0
                    if np.any((d <= radius) & opp):
                        out[q] = True
    return query[out]


def cut_crops(arrays: dict, meta: dict, foundation: dict, rules: dict) -> dict:
    V = np.asarray(arrays["V"], dtype=np.float64); F = np.asarray(arrays["F"], dtype=np.int64)
    fc = np.asarray(arrays["face_class"], dtype=np.int64)
    owner, names, kinds = _owner_and_kind(fc, rules)
    kind_of = np.array([kinds[d] if d >= 0 else "unresolved" for d in range(-1, len(names))])[owner + 1]
    centroids = mesh.face_centroids(V, F); normals = mesh.face_normals(V, F)
    # stations: measured neck-torso; the hip is region_masks' recorded DECISION
    edges = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    region = BC.region_masks(V, edges, foundation)["torso-back-pelvis"]
    z_neck = float(region.stations["neck-torso"]); z_hip = float(region.decisions["hip"]["value"])
    z_mid = z_neck - 0.5 * (z_neck - z_hip)
    # class-boundary edges between domain KINDS, as midpoints
    de = mesh.domain_edges(F, owner)
    ka, kb = kind_of[de[:, 2]], kind_of[de[:, 3]]
    mid = 0.5 * (V[de[:, 0]] + V[de[:, 1]])
    garment_body = ((ka == "garment") & (kb == "body")) | ((ka == "body") & (kb == "garment"))
    item_body = ((ka == "item") & (kb == "body")) | ((ka == "body") & (kb == "item"))
    # MEASURED on this probe (2026-09-12): below the hip decision the trousers
    # meet NO skin at all -- the hem meets the gold anklets (cloth_dark|gold,
    # z ~ -0.8) and the feet's skin meets gold. So the thigh-side fold crop is
    # cut at the trouser domain's boundary with any NON-garment domain below
    # the hip; the rule is recorded on the crop, not assumed to be skin.
    oa, ob = owner[de[:, 2]], owner[de[:, 3]]
    trouser_edge = (((ka == "garment") & (kb != "garment") & (ob >= 0)) |
                    ((kb == "garment") & (ka != "garment") & (oa >= 0)))
    chest_band = (mid[:, 2] < z_neck) & (mid[:, 2] >= z_mid) & (mid[:, 1] < 0.0)
    below_hip = mid[:, 2] < z_hip
    seeds = {
        "chest_beside_vest": mid[garment_body & chest_band],
        "strand_beside_skin": mid[item_body & (mid[:, 2] < z_neck) & (mid[:, 2] >= z_hip)],
        "fold_beside_thigh": mid[trouser_edge & below_hip],
    }
    rules_used = {
        "chest_beside_vest": "faces within 40 mm of a garment|body boundary, front, neck-torso to mid-torso",
        "strand_beside_skin": "faces within 25 mm of an item|body boundary between the hip decision and neck-torso",
        "fold_beside_thigh": "faces within 40 mm of a garment|non-garment boundary below the hip decision "
                             "(measured: no cloth|skin boundary exists below the hip on this probe; the hem meets gold)",
        "front_back_near": "faces within 12 mm of a front-centre (|x| < 0.04 m) garment face of the torso band that has an "
                           "opposite-hemisphere face within 12 mm (the fold's two sides, as connected patches)",
    }
    crops = {
        "chest_beside_vest": faces_within(centroids, seeds["chest_beside_vest"], 0.040),
        "strand_beside_skin": faces_within(centroids, seeds["strand_beside_skin"], 0.025),
        "fold_beside_thigh": faces_within(centroids, seeds["fold_beside_thigh"], 0.040),
    }
    front_garment = np.flatnonzero((kind_of == "garment") & (centroids[:, 1] < 0.0)
                                   & (centroids[:, 2] < z_neck) & (centroids[:, 2] >= z_hip)
                                   & (np.abs(centroids[:, 0]) < 0.04))
    folded = opposite_hemisphere_near(centroids, normals, front_garment, 0.012)
    seeds["front_back_near"] = centroids[folded]
    crops["front_back_near"] = faces_within(centroids, seeds["front_back_near"], 0.012)
    doc = {"schema": SCHEMA, "probe_digest": meta["digest"], "source_sha256": meta["source_sha256"],
           "stations": {"neck_torso_z_m": z_neck, "mid_torso_z_m": z_mid,
                        "hip_z_m": z_hip, "hip_decision": region.decisions["hip"]},
           "crops": {}, **PARAMS, "tolerance_m": PROVISIONAL_TOLERANCE_M, "tolerance_provisional": True}
    for name in CROP_NAMES:
        ids = np.sort(np.asarray(crops[name], dtype=np.int64))
        if ids.size == 0:
            raise SystemExit(f"crop {name!r} selected no faces; the rule did not find its boundary on this probe")
        doc["crops"][name] = {"rule": rules_used[name], "face_ids": ids.tolist(), "faces": int(ids.size),
                              "sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                              "seeds": int(len(seeds[name])),
                              "classes": {names[d]: int(c) for d, c in enumerate(np.bincount(owner[ids] + 1, minlength=len(names) + 1)[1:]) if c}}
    return doc


def cut_torso(arrays: dict, meta: dict, foundation: dict) -> dict:
    """The torso crop for Delivery B (Plan 1 Task 18): every probe face whose
    three vertices lie in `body_core.region_masks`' torso-back-pelvis region
    (trunk between the hip DECISION and the shoulder station, arms and tail
    excluded, plus the shoulder-band centre inside the deltoid planes)."""
    V = np.asarray(arrays["V"], dtype=np.float64); F = np.asarray(arrays["F"], dtype=np.int64)
    edges = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    region = BC.region_masks(V, edges, foundation)["torso-back-pelvis"]
    ids = np.flatnonzero(np.all(region.mask[F], axis=1)).astype(np.int64)
    return {"schema": "af-preserve-crop/1", "component_id": "torso-back-pelvis",
            "probe_digest": meta["digest"], "source_sha256": meta["source_sha256"],
            "rule": region.rule, "decisions": region.decisions, "stations": region.stations,
            "faces": int(ids.size), "vertices": int(np.unique(F[ids]).size),
            "sha256": hashlib.sha256(ids.tobytes()).hexdigest(), "face_ids": ids.tolist()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rules", default=str(REPO_ROOT / "contracts/preserve/lord-z/ownership-rules.json"))
    ap.add_argument("--foundation", default=str(REPO_ROOT / "contracts/components/lord-z/foundation.json"))
    ap.add_argument("--torso", action="store_true", help="write the Delivery B torso crop instead of the four spike crops")
    args = ap.parse_args(argv)
    arrays, meta = formats.read_package(Path(args.probe))
    if args.torso:
        doc = cut_torso(arrays, meta, json.loads(Path(args.foundation).read_text("utf-8")))
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"torso crop: {doc['faces']} faces, {doc['vertices']} vertices, sha256 {doc['sha256'][:12]}; wrote {out}")
        return 0
    doc = cut_crops(arrays, meta, json.loads(Path(args.foundation).read_text("utf-8")),
                    json.loads(Path(args.rules).read_text("utf-8")))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name in CROP_NAMES:
        c = doc["crops"][name]
        print(f"{name}: {c['faces']} faces, seeds {c['seeds']}, classes {c['classes']}, sha256 {c['sha256'][:12]}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
