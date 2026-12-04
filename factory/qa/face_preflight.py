"""MANDATORY PREFLIGHT for a carrier candidate, on the FACE ARRAYS, before any GLB may be written (Phase 5 repair lane, Codex ruling on SUCC2 build 1).  Host only: numpy + scipy.

Build 1 wrote its GLB first and was verified afterwards: 97 faces with an unresolved corner at (0,0,0), a horizontal shard band at a repair seam, a torn collar edge and 91 seam faces off the source by up to 3.9 mm
were all structural facts that existed in the arrays and should have refused publication.  `run` evaluates every condition of the ruling and returns `ok`; the construction command exits nonzero and writes nothing when it is False.

Conditions (all limits declared here, none fitted to a result; the 1.0 mm bound is the unchanged source-deviation bound):
  finite_values            non-finite position / UV / normal, an index outside the vertex range, a missing UV / normal / material               -> 0
  origin_corner_faces      a corner at or within ORIGIN_M of (0,0,0) that is not an exact source vertex position                             -> 0
  unit_normal_errors       a corner normal whose length differs from 1 by more than UNIT_TOL                                                  -> 0
  max_extent_m             the largest bounding-box side of any triangle (a web across empty space); legitimate flat-panel triangles are ~0.09 m -> <= MAX_EXTENT_M
  faces_over_bound         faces whose sampled surface distance (centroid, edge midpoints and edge quarter points) exceeds DEV_MM             -> 0 outside the frozen zone
  deviation_max_mm         the worst such distance                                                                                           -> <= DEV_MM
  sliver_off_surface       faces with shape quality below SLIVER_Q standing off the source by more than SLIVER_DEV_MM                           -> 0
  components_added         welded connected components of the candidate beyond the source's                                                  -> 0
  boundary_edges_outside   open edges whose midpoint is outside the frozen zone (the source is watertight)                                    -> 0
  nonmanifold_edges_outside  non-manifold edges outside the frozen zone                                                                       -> 0
  fold_edges_excess        fold-back edges (adjacent faces turned more than FOLD_DEG) outside the frozen zone beyond the source's count         -> 0
  seam_cross_layer         retained seam clusters whose source members form several welded pieces (a weld across layers)                      -> 0
Edges and faces INSIDE the frozen zone (the successful SUCC1 face region, bit-identical by ruling) are REPORTED, never gated, and must not exceed SUCC1's own counts there."""
from __future__ import annotations

import numpy as np

from factory.qa import face_carrier_defects as D

TOOL_NAME = "face_preflight"
TOOL_VERSION = "1"
ORIGIN_M = 1e-3
UNIT_TOL = 1e-3
MAX_EXTENT_M = 0.15
DEV_MM = 1.0
SLIVER_Q, SLIVER_DEV_MM, FOLD_DEG = D.SLIVER_Q, D.SLIVER_DEV_MM, D.FOLD_DEG
QUARTERS = (0.25, 0.75)
MAX_QUERY_M = 0.012

LIMITS = {"finite_values": 0, "origin_corner_faces": 0, "unit_normal_errors": 0, "max_extent_m": MAX_EXTENT_M, "faces_over_bound": 0, "deviation_max_mm": DEV_MM, "sliver_off_surface": 0, "components_added": 0,
          "boundary_edges_outside": 0, "nonmanifold_edges_outside": 0, "fold_edges_excess": 0, "seam_cross_layer": 0}


def declaration() -> dict:
    return {"tool": f"{TOOL_NAME}/{TOOL_VERSION}", "limits": dict(LIMITS), "origin_m": ORIGIN_M, "unit_tol": UNIT_TOL, "max_extent_m": MAX_EXTENT_M, "dev_mm": DEV_MM, "sliver_q": SLIVER_Q,
            "sliver_dev_mm": SLIVER_DEV_MM, "fold_deg": FOLD_DEG, "quarters": list(QUARTERS)}


def sample_points(P, F):
    """Per face: centroid, the three edge midpoints and the points at 1/4 and 3/4 along each edge (10 samples).  Returns (n_faces*10, 3), owner (n_faces*10,)."""
    P = np.asarray(P, np.float64)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    pts = [(a + b + c) / 3.0]
    for u, v in ((a, b), (b, c), (c, a)):
        pts.append((u + v) / 2.0)
        for q in QUARTERS:
            pts.append(u + (v - u) * q)
    pts = np.stack(pts, axis=1)
    return pts.reshape(-1, 3), np.repeat(np.arange(len(F)), pts.shape[1])


def sampled_deviation_mm(S, P, F, face_ids, *, max_distance=MAX_QUERY_M, chunk=150_000) -> np.ndarray:
    """Per listed face, the largest sampled distance (mm) to the nearest source surface point.  A sample with no source surface within max_distance (12 mm, twelve times the bound) reads max_distance: a web across empty space is reported as 12 mm without searching empty space ring by ring."""
    pts, owner = sample_points(P, np.asarray(F)[face_ids])
    d = S.query(pts, None, max_distance=max_distance, facing_min=-2.0, chunk=chunk)["dist"]
    d = np.where(np.isfinite(d), d, max_distance)
    out = np.zeros(len(face_ids))
    np.maximum.at(out, owner, d)
    return out * 1e3


def run(S, P, F, cuv, cn, FM, *, frozen_zone, source_vertex_tree, source_components, source_fold_edges, seam_cross_layer=0, frozen_face_mask=None, face_ids_for_deviation=None) -> dict:
    """Evaluate every condition on the candidate arrays (positions P (n,3), faces F (m,3), per-corner UV cuv (m,3,2) / normals cn (m,3,3), material FM (m,)).  frozen_zone(points)->bool mask."""
    P = np.asarray(P, np.float64)
    F = np.asarray(F, np.int64)
    k = {key: 0 for key in LIMITS}
    ok_idx = (F >= 0) & (F < len(P))
    k["finite_values"] = int((~np.isfinite(P)).any(axis=1).sum() + (~np.isfinite(cuv)).any(axis=(1, 2)).sum() + (~np.isfinite(cn)).any(axis=(1, 2)).sum() + (~ok_idx).any(axis=1).sum() + (np.asarray(FM) < 0).sum())
    if k["finite_values"]:                                                  # nothing else is meaningful: report the worst and stop
        k.update({"origin_corner_faces": -1, "faces_over_bound": -1, "deviation_max_mm": float("inf")})
        return _result(k, {"stopped": "non-finite or unresolved values"})
    corner_pos = P[F]
    near_origin = (np.linalg.norm(corner_pos, axis=2) < ORIGIN_M)
    if near_origin.any():
        d, _ = source_vertex_tree.query(corner_pos[near_origin], k=1)
        bad = np.zeros_like(near_origin)
        bad[near_origin] = d > 1e-6
        k["origin_corner_faces"] = int(bad.any(axis=1).sum())
    ln = np.linalg.norm(cn, axis=2)
    k["unit_normal_errors"] = int((np.abs(ln - 1.0) > UNIT_TOL).any(axis=1).sum())
    ext = (corner_pos.max(axis=1) - corner_pos.min(axis=1)).max(axis=1)
    k["max_extent_m"] = float(ext.max()) if len(ext) else 0.0
    cen = corner_pos.mean(axis=1)
    frozen_f = frozen_zone(cen) if frozen_face_mask is None else np.asarray(frozen_face_mask, bool)
    ids = np.nonzero(~frozen_f)[0] if face_ids_for_deviation is None else np.asarray(face_ids_for_deviation)
    dev = sampled_deviation_mm(S, P, F, ids)
    k["deviation_max_mm"] = float(dev.max()) if len(dev) else 0.0
    k["faces_over_bound"] = int((dev > DEV_MM).sum())
    q = D.shape_quality(P, F[ids])
    k["sliver_off_surface"] = int(((q < SLIVER_Q) & (dev > SLIVER_DEV_MM)).sum())
    used = np.unique(F)
    remap = np.full(len(P), -1, np.int64)
    remap[used] = np.arange(len(used))
    k["components_added"] = max(0, D.components(P[used], remap[F]) - int(source_components))
    e, cnt, first, second, mid = D.edge_table(P, F)
    in_frozen = frozen_zone(mid)
    k["boundary_edges_outside"] = int(((cnt == 1) & ~in_frozen).sum())
    k["nonmanifold_edges_outside"] = int(((cnt > 2) & ~in_frozen).sum())
    fn = D.face_normals(P, F)
    two = (cnt == 2) & ~in_frozen
    dot = np.clip((fn[first[two]] * fn[second[two]]).sum(1), -1.0, 1.0)
    folds = int((np.degrees(np.arccos(dot)) > FOLD_DEG).sum())
    k["fold_edges_excess"] = max(0, folds - int(source_fold_edges))
    k["seam_cross_layer"] = int(seam_cross_layer)
    bnd_mid = mid[(cnt == 1) & ~in_frozen]
    nm_mid = mid[(cnt > 2) & ~in_frozen]
    two_idx = np.nonzero(two)[0]
    fold_sel = two_idx[np.degrees(np.arccos(dot)) > FOLD_DEG]
    report = {"boundary_edge_midpoints": bnd_mid[:300].tolist(), "nonmanifold_edge_midpoints": nm_mid[:300].tolist(), "fold_edge_midpoints": mid[fold_sel][:400].tolist(), "faces": int(len(F)), "faces_in_frozen_zone": int(frozen_f.sum()), "faces_gated": int(len(ids)), "boundary_edges_inside_frozen_zone_reported": int(((cnt == 1) & in_frozen).sum()),
              "nonmanifold_edges_inside_frozen_zone_reported": int(((cnt > 2) & in_frozen).sum()), "fold_edges_outside": folds, "source_fold_edges": int(source_fold_edges),
              "over_bound_face_centres": cen[ids[dev > DEV_MM]][:200].tolist(), "origin_face_ids": np.nonzero(near_origin.any(axis=1))[0][:50].tolist()}
    return _result(k, report)


def _result(k, report) -> dict:
    bad = sorted(key for key, lim in LIMITS.items() if not (k[key] <= lim) or k[key] == -1)
    return {"keys": k, "violated": bad, "ok": not bad, "report": report}
