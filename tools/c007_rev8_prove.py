"""c007 rev 8 F1 + F2 (read-only): are the offset's fold-back edges where the offset-side radius of curvature is below t_zone?

F1 fold-back edges per stage (from the rev 7 O1 table).  F2 on the SMOOTHED pre-offset sheet: per-vertex offset-side
curvature (quadric fit on the X2 v2 neighbourhoods), R_c distribution, and the share of fold-back vertices (vertices
of edges whose fold-back is INTRODUCED by the offset) versus other vertices with R_c < t_zone, plus where they are.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as P
from tools.c007_rev7_orientation import jwrite

OUT = P.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev8"


def fold_edges(v, f):
    n = C._sheet_face_normals(v, f)
    fa, fb, same = C._sheet_edge_pairs(f)
    bad = (~same) & ((n[fa] * n[fb]).sum(axis=1) < 0.0)
    e = []
    for a, b in zip(fa[bad], fb[bad]):
        shared = set(f[a].tolist()) & set(f[b].tolist())
        e.append(sorted(shared))
    return np.asarray(e, np.int64).reshape(-1, 2)


def pct(x, qs=(0, 5, 25, 50, 75, 95, 100)):
    return {f"p{q}": round(float(np.percentile(x, q)) * 1000, 3) for q in qs} if len(x) else {}


def main() -> int:
    prepared = P._prepare_loops()
    cv = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cf = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = prepared["cut"]["cloth"]["hem_loop"]
    rem = [lp for lp in D.boundary_loops_tri(cf) if set(lp) != set(loop)]
    hip = sorted(rem, key=lambda lp: float(cv[np.asarray(lp), 2].mean()))[:2]
    h = float(prepared["target_edge"])
    m8 = C.smooth_then_offset_cloth_sheet(cv, cf, hem_loop=loop, hip_loops=hip, t_mean_mm=float(prepared["gap"]["signed_mean_mm"]),
                                          iterations=200, allow_irregular_taubin=True, feather_rings=3, radial_only=True)
    sm = np.asarray(m8["smoothed_reference"], float)
    off = np.asarray(m8["vertices"], float)
    t_zone = float(m8["report"]["t_zone_mm"]) / 1000.0
    u = off - sm
    mag = np.linalg.norm(u, axis=1)
    e = np.where(mag[:, None] > 1e-12, u / np.maximum(mag, 1e-12)[:, None], 0.0)
    # vertices with no displacement (weight 0) get the standard inward direction so they have a defined curvature
    nrm = D.tri_vertex_normals(sm, cf)
    e[mag <= 1e-12] = -nrm[mag <= 1e-12]
    cur = C.offset_side_curvature(sm, cf, e, spacing_m=h, normals=nrm)
    R = cur["radius_m"]; known = cur["known"]
    before = fold_edges(sm, cf); after = fold_edges(off, cf)
    old = {tuple(x) for x in before.tolist()}
    new_e = np.asarray([x for x in after.tolist() if tuple(x) not in old], np.int64).reshape(-1, 2)
    fb = np.zeros(len(sm), bool); fb[np.unique(new_e)] = True
    below = known & (R < t_zone)
    cen = sm
    def where(mask):
        if not mask.any():
            return None
        c = cen[mask]
        return {"z_m": [round(float(c[:, 2].min()), 3), round(float(c[:, 2].max()), 3)], "x_m": [round(float(c[:, 0].min()), 3), round(float(c[:, 0].max()), 3)],
                "y_m": [round(float(c[:, 1].min()), 3), round(float(c[:, 1].max()), 3)]}
    hem_z = float(sm[np.asarray(loop)][:, 2].mean())
    zb = cen[fb][:, 2]
    doc = {"schema": "af-c007-rev8-f1f2/1", "t_zone_mm": t_zone * 1000, "spacing_m": h, "vertices": len(sm), "curvature_known": int(known.sum()),
           "F1": {"fold_back_edges": {"smoothed_before_offset": int(len(before)), "after_offset": int(len(after)), "introduced": int(len(new_e))},
                  "per_stage_from_rev7_O1": "O1-orientation-by-stage.json (59 / 67 / 9 / 6 / 6 / 899 / 1045): flat through cut and smoothing, jump at the offset"},
           "F2": {"R_c_mm_over_vertices_with_offset_side_curvature": pct(R[known & np.isfinite(R)]), "vertices_with_finite_R_c": int((known & np.isfinite(R)).sum()),
                  "R_c_below_t_zone_vertices": int(below.sum()), "R_c_below_t_zone_over_known": round(float(below.sum() / max(known.sum(), 1)), 4),
                  "fold_back_vertices": int(fb.sum()),
                  "fraction_of_fold_back_vertices_with_R_c_below_t_zone": round(float((fb & below).sum() / max(fb.sum(), 1)), 4),
                  "fraction_of_other_vertices_with_R_c_below_t_zone": round(float((~fb & below).sum() / max((~fb & known).sum(), 1)), 4),
                  "fold_back_vertices_R_c_mm": pct(R[fb & known & np.isfinite(R)]),
                  "where_fold_back_vertices": where(fb), "where_fold_back_z_histogram_m": np.histogram(zb, bins=[0.6, 0.74, 0.78, 0.82, 0.86, 0.90, 1.0, 1.2])[0].tolist(),
                  "hem_z_m": round(hem_z, 3), "where_R_c_below_t_zone": where(below)}}
    jwrite(OUT / "F1-F2-prove.json", doc)
    print(json.dumps(doc, indent=1)[:5000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
