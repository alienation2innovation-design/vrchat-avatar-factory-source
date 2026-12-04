"""c007 rev 9 I1-I3 + I5 (standalone viability, read-only): the t_zone isosurface of the smoothed cloth sheet.

I1 signed distance on a voxel grid of target_edge/2 with the sign verified on the loft's own skin ring (inside); I2 the -t_zone
isosurface (surface nets), clipped to the hem..hip slab, largest component; I3 Gaussian low-pass at cutoff wavelengths of
2 / 2.5 / 3 x target_edge (the directive's choice, 2.5 recorded) and, as DATA for the director, 4 / 6 / 8 x; I5 detectors:
fold-back edges, winding disagreement, deviation from t_zone, self-intersection, components, and the X2-style roughness ratio.
This is the zone surface ALONE: the loft join (I4) and the pipeline swap are not part of this measurement.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_orientation import jwrite
from tools.c007_rev9_s0 import SKIN_BAND_RMS_MM, measure

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev9"
HALF_POWER = 0.1874          # sigma = HALF_POWER * cutoff wavelength gives a Gaussian response of 0.5 at that wavelength


def largest_component(v, f):
    n = len(v)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    used = np.zeros(n, bool); used[f.ravel()] = True
    count = np.bincount(lab[f[:, 0]], minlength=k)
    keep = int(np.argmax(count))
    fk = f[lab[f[:, 0]] == keep]
    remap = -np.ones(n, np.int64); u = np.unique(fk); remap[u] = np.arange(len(u))
    return v[u], remap[fk], int((count > 0).sum())


def self_intersection(v, f, h):
    surf = D.SourceSurface(v, f)
    q, d, fi = surf.closest(v, k=48)
    n = len(v)
    inc = [set() for _ in range(n)]
    for k, face in enumerate(f):
        for x in face:
            inc[int(x)].add(k)
    nbr = [set() for _ in range(n)]
    for face in f:
        for a in face:
            nbr[int(a)].update(int(b) for b in face)
    bad = 0
    for i in range(n):
        near_faces = set()
        for j in nbr[i]:
            near_faces |= inc[j]
        if fi[i] not in near_faces and d[i] < h / 2.0:
            bad += 1
    return bad


def main() -> int:
    prepared = R._prepare_loops()
    cv = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cf = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = prepared["cut"]["cloth"]["hem_loop"]
    hip = sorted([lp for lp in D.boundary_loops_tri(cf) if set(lp) != set(loop)], key=lambda lp: float(cv[np.asarray(lp), 2].mean()))[:2]
    h = float(prepared["target_edge"])
    m8 = C.smooth_then_offset_cloth_sheet(cv, cf, hem_loop=loop, hip_loops=hip, t_mean_mm=float(prepared["gap"]["signed_mean_mm"]),
                                          iterations=200, allow_irregular_taubin=True, feather_rings=3, radial_only=True)
    sm = np.asarray(m8["smoothed_reference"], float)
    t = float(m8["report"]["t_zone_mm"]) / 1000.0
    z_hem = float(sm[np.asarray(loop)][:, 2].mean())
    z_hip = float(min(sm[np.asarray(lp)][:, 2].mean() for lp in hip))

    grid = C.sheet_signed_distance_grid(sm, cf, spacing_m=h / 2.0, band_m=t + 3 * h / 2.0)
    # I1: sign verification on known-inside samples = the skin ring that the loft starts from (it lies INSIDE the cloth)
    skin = np.asarray(prepared["skin_points"], float)
    cloth_surf = D.SourceSurface(sm, cf)
    q, _d, fi = cloth_surf.closest(skin, k=48)
    inside = ((skin - q) * cloth_surf.N[fi]).sum(axis=1) < 0.0
    sign_check = {"known_inside_samples": int(len(skin)), "negative": int(inside.sum())}
    # and the grid itself at the known-inside points
    idx = np.clip(np.round((skin - grid["origin"]) / grid["spacing"]).astype(int), 0, np.array(grid["shape"]) - 1)
    sign_check["grid_negative_at_those_points"] = int((grid["values"][idx[:, 0], idx[:, 1], idx[:, 2]] < 0).sum())

    values = grid["values"] + t                         # zero set = the -t_zone isosurface
    v, f = C.surface_nets(values, grid["origin"], grid["spacing"])
    keep_faces = (np.abs(v[f][:, :, 2] - (z_hem + z_hip) / 2) < (z_hem - z_hip) / 2).all(axis=1)
    f = f[keep_faces]
    v, f, n_components_before = largest_component(v, f)
    stats = {"voxel_mm": grid["spacing"] * 1000, "grid_points": grid["grid_points"], "exact_distance_points": grid["near_points"],
             "extracted_vertices": int(len(v)), "extracted_faces": int(len(f)), "components_in_slab": n_components_before,
             "target_faces_for_density_rule": "35,000 (E.TARGET_FACES) after S2; this mesh is not re-meshed in this measurement"}
    surf_cloth = D.SourceSurface(sm, cf)

    def row(label, vv, ff):
        boundary = np.asarray(sorted({x for lp in D.boundary_loops_tri(ff) for x in lp}), np.int64)
        interior = np.ones(len(vv), bool)
        near_end = (vv[:, 2] > z_hem - 2 * h) | (vv[:, 2] < z_hip + 2 * h)
        interior &= ~near_end
        q, dist, fi = surf_cloth.closest(vv[interior], k=48)
        sd = np.sign(((vv[interior] - q) * surf_cloth.N[fi]).sum(axis=1)) * dist
        dev = np.abs(sd + t) * 1000
        r = measure(vv, ff, h, boundary)
        return {"label": label, "fold_back_edges": C.fold_back_edge_count(vv, ff), "winding_disagreeing_faces": int(C.winding_disagreeing_faces(ff).sum()),
                "components": int(D.components(ff)[0]), "deviation_from_t_mm": {"p50": round(float(np.percentile(dev, 50)), 3), "p95": round(float(np.percentile(dev, 95)), 3), "max": round(float(dev.max()), 3)},
                "x2_style_interior_rms_mm": r["rms_mm"], "ratio_to_skin_band": r["ratio_to_skin_band"], "samples": r["samples"],
                "mean_signed_depth_mm": round(float(-sd.mean() * 1000), 3)}

    # which vertices are the t-offset of the SHEET (|deviation| < 1.5 mm) and which are spurious membranes across the open ends
    q0, d0, f0 = surf_cloth.closest(v, k=48)
    sd0 = np.sign(((v - q0) * surf_cloth.N[f0]).sum(axis=1)) * d0
    good_v = np.abs(sd0 + t) < 0.0015
    spurious = {"vertices_off_the_offset_by_more_than_1_5_mm": int((~good_v).sum()), "of": int(len(v)),
                "where_z_m": [round(float(v[~good_v][:, 2].min()), 3), round(float(v[~good_v][:, 2].max()), 3)] if (~good_v).any() else None}
    f_all = f
    f = f[good_v[f].all(axis=1)]
    v, f, _nc = largest_component(v, f)
    rows = [row("isosurface, no low-pass (faces on the sheet offset only)", v, f)]
    for mult in (2.0, 2.5, 3.0, 4.0, 6.0, 8.0):
        sigma = HALF_POWER * mult * h
        lp = C.gaussian_lowpass_vertices(v, sigma_m=sigma)
        rows.append({**row(f"low-pass cutoff {mult} x target_edge ({mult * h * 1000:.1f} mm), sigma {sigma * 1000:.2f} mm", lp, f), "cutoff_x_target_edge": mult})
    base_si = self_intersection(v, f, h)
    doc = {"schema": "af-c007-rev9-iso/1", "t_zone_mm": t * 1000, "target_edge_mm": h * 1000, "slab_z_m": [z_hip, z_hem], "I1_sign_verification": sign_check,
           "I2_stats": stats, "spurious_membranes": spurious, "faces_kept_on_offset": int(len(f)), "self_intersection_vertices_no_lowpass": base_si, "rows": rows, "recorded_choice": "2.5 x target_edge (15.8 mm)"}
    jwrite(OUT / "I-isosurface-viability.json", doc)
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
