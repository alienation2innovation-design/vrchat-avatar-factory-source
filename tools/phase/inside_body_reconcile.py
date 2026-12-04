"""Reconcile the inside-body detectors on a garment pose pass (numpy only): for one pose of the candidate's Unity pose-pass dump, which host-garment vertices are inside the body according to
  A. nearest body VERTEX and that vertex's normal  (the test AFGarment reports as inside_body_fraction: cheap, local, wrong wherever the nearest vertex belongs to another limb or a fold),
  B. nearest body TRIANGLE and that triangle's side (local, exact distance),
  C. the generalized winding number of the body's triangles (> 0.5: inside the solid; no nearest-anything involved),
and where they disagree.

    python -m tools.phase.inside_body_reconcile <pose-pass dump dir> <pose> <out.json>

WHY (lord-z, 2026-11-05): `lz-trouser-clipping` stands at 5.2 % against a 5 % limit on detector A while a host-side fit detector counted 128 vertices where A counts 189.  A repair cannot be judged, and a limit cannot be said to be
met or missed by 0.2 points, while the instruments disagree by a third.  This tool does not change the criterion or any record: it measures the same pose three ways and names the vertices each test alone calls inside."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from tools.phase import surface_clearance as SC


def measure(dump, pose, chunk=400):
    D = Path(dump)
    geo = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
    host = np.asarray(geo["host"], np.int64)
    BT = np.asarray(geo["body_triangles"], np.int64).reshape(-1, 3)
    G = np.fromfile(D / ("%s_V.f32" % pose), dtype=np.float32).reshape(-1, 3).astype(np.float64)[host]
    B = np.fromfile(D / ("%s_body.f32" % pose), dtype=np.float32).reshape(-1, 3).astype(np.float64)
    # A: nearest vertex + its (area-weighted, position-welded) normal
    wid = np.unique(np.round(B / 1e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    fn = np.cross(B[BT[:, 1]] - B[BT[:, 0]], B[BT[:, 2]] - B[BT[:, 0]])
    vn = np.zeros((int(wid.max()) + 1, 3))
    for k in range(3):
        np.add.at(vn, wid[BT[:, k]], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    A = np.zeros(len(G), bool)
    dA = np.zeros(len(G))
    for s in range(0, len(G), chunk):
        d = np.linalg.norm(G[s:s + chunk, None, :] - B[None, :, :], axis=2)
        j = d.argmin(axis=1)
        dA[s:s + chunk] = d[np.arange(len(j)), j]
        A[s:s + chunk] = np.einsum("ij,ij->i", G[s:s + chunk] - B[j], vn[wid[j]]) < 0
    # C: winding number
    orient = 1.0 if SC.signed_volume(B, BT) >= 0 else -1.0
    w = SC.winding_number(B, BT, G) * orient
    C = w > 0.5
    # B: nearest triangle side (only where A and C disagree or either says inside: the expensive exact test is not needed elsewhere)
    idx = np.flatnonzero(A | C)
    dist, side = SC.triangle_side_signed(B, BT, G[idx]) if len(idx) else (np.zeros(0), np.zeros(0))
    Bt = np.zeros(len(G), bool)
    Bt[idx] = side < 0
    depth = np.zeros(len(G))
    depth[idx] = dist * 1000.0
    n = len(G)
    only_A, only_C = A & ~C, C & ~A
    out = {"schema": "af-inside-body-reconcile/1", "pose": pose, "host_vertices": int(n),
           "A_nearest_vertex_normal": {"inside": int(A.sum()), "fraction": round(float(A.mean()), 4)},
           "B_nearest_triangle_side": {"inside": int(Bt.sum()), "fraction": round(float(Bt.mean()), 4), "note": "evaluated on the vertices A or C call inside"},
           "C_winding_number": {"inside": int(C.sum()), "fraction": round(float(C.mean()), 4), "winding_between_0.25_and_0.75": int(((w > 0.25) & (w < 0.75)).sum())},
           "agreement": {"A_and_C": int((A & C).sum()), "only_A": int(only_A.sum()), "only_C": int(only_C.sum()), "B_agrees_with_C_on_those": int((Bt[idx] == C[idx]).sum()), "of": int(len(idx))},
           "depth_mm_of_C_inside": {"median": round(float(np.median(depth[C])), 2) if C.any() else None, "p90": round(float(np.percentile(depth[C], 90)), 2) if C.any() else None, "max": round(float(depth[C].max()), 2) if C.any() else None,
                                    "deeper_than_2mm": int((depth[C] > 2.0).sum()), "deeper_than_5mm": int((depth[C] > 5.0).sum())},
           "only_A_nearest_vertex_distance_mm": {"median": round(float(np.median(dA[only_A]) * 1000), 2) if only_A.any() else None, "max": round(float(dA[only_A].max() * 1000), 2) if only_A.any() else None},
           "only_A_vertices": [int(host[i]) for i in np.flatnonzero(only_A)[:60]], "only_C_vertices": [int(host[i]) for i in np.flatnonzero(only_C)[:60]]}
    return out


if __name__ == "__main__":
    res = measure(sys.argv[1], sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_vertices")}, indent=1))
