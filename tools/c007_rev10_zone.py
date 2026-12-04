"""c007 rev 10 Z1-Z5 + Z7 (standalone, read-only): derive_zone on the real cloth sheet.

Z1 the RAW cloth sheet is extended past every open boundary by 3 t_zone; Z2 its signed-distance grid at target_edge / 2, sign
verified on known-inside points away from the boundaries; Z3 the FIELD is Gaussian-blurred at sigma 1 / 1.5 / 2 voxels and the
-t isosurface extracted per sigma; Z4 clipped at the hem plane (exact) and by footprint at the leg openings; Z5 re-meshed at the
density rule with the chosen sigma; Z7 detectors on the re-meshed zone.  No mesh smoother touches the zone (D1, D6).
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_orientation import jwrite
from tools.c007_rev9_s0 import SKIN_BAND_RMS_MM, measure

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev10"
SIGMAS = (1.0, 1.5, 2.0)


def interior_probe(field, cv, cf, hem_z, hip_z):
    """Known-inside points away from the boundaries: centroids of the sheet's full rings at mid heights (each ring surrounds
    its centroid within a 90 degree angular gap).  Known-outside: 0.3 radii beyond the ring's most +x vertex."""
    grid = field["grid"]
    ext = field["extended"]
    surface = D.SourceSurface(ext["vertices"], ext["faces"])
    inside, outside = [], []
    for z in np.linspace(hip_z + 0.06, hem_z - 0.06, 24):
        sel = np.flatnonzero(np.abs(cv[:, 2] - z) < 0.004)
        if len(sel) < 20:
            continue
        pts = cv[sel]
        tree = cKDTree(pts[:, :2])
        k, lab = connected_components(csr_matrix(tree.sparse_distance_matrix(tree, 0.03)), directed=False)
        for c in range(k):
            ring = pts[lab == c]
            if len(ring) < 12:
                continue
            centre = ring.mean(axis=0)
            ang = np.sort(np.arctan2(ring[:, 1] - centre[1], ring[:, 0] - centre[0]))
            gap = np.max(np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]])))
            if gap > np.pi / 2:
                continue
            inside.append(centre)
            r = np.linalg.norm(ring[:, :2] - centre[:2], axis=1).mean()
            outside.append(ring[np.argmax(ring[:, 0])] + np.array([0.3 * r, 0.0, 0.0]))
    inside, outside = np.asarray(inside), np.asarray(outside)

    def read(points):
        idx = np.clip(np.round((points - grid["origin"]) / grid["spacing"]).astype(int), 0, np.array(grid["shape"]) - 1)
        grid_neg = grid["values"][idx[:, 0], idx[:, 1], idx[:, 2]] < 0
        q, d, fi = surface.closest(points, k=48)
        face_neg = ((points - q) * surface.N[fi]).sum(axis=1) < 0
        return grid_neg, face_neg

    gi, fi_ = read(inside)
    go, fo = read(outside)
    return {"inside_points": int(len(inside)), "inside_negative_grid": int(gi.sum()), "inside_negative_face_normal": int(fi_.sum()),
            "inside_fraction_grid": float(gi.mean()), "inside_fraction_face_normal": float(fi_.mean()),
            "outside_points": int(len(outside)), "outside_positive_grid": int((~go).sum()), "outside_positive_face_normal": int((~fo).sum())}


def depth_row(zone_v, field):
    depth, arr = C.zone_depth(zone_v, field)
    t = field["t_m"] * 1000
    dev = arr * 1000 - t
    return {**depth, "deviation_signed_p05_mm": float(np.percentile(dev, 5)), "deviation_signed_p95_mm": float(np.percentile(dev, 95)),
            "deviation_abs_p95_mm": float(np.percentile(np.abs(dev), 95)), "deviation_abs_max_mm": float(np.abs(dev).max())}


def x2_ratio(v, f, h):
    boundary = np.asarray(sorted({x for lp in D.boundary_loops_tri(f) for x in lp}), np.int64)
    return measure(v, f, h, boundary)


def main() -> int:
    t0 = time.time()
    prepared = R._prepare_loops()
    cut = prepared["cut"]
    cv = np.asarray(cut["cloth"]["vertices"], float)
    cf = np.asarray(cut["cloth"]["faces"], np.int64)
    loop = cut["cloth"]["hem_loop"]
    hip = sorted([lp for lp in D.boundary_loops_tri(cf) if set(lp) != set(loop)], key=lambda lp: float(cv[np.asarray(lp), 2].mean()))[:2]
    h = float(prepared["target_edge"])
    t = float(prepared["gap"]["signed_mean_mm"]) / 1000.0
    plane_z = float(cut["cloth_cut_z_m"])
    hem_z = float(cv[np.asarray(loop)][:, 2].mean())
    hip_z = float(min(cv[np.asarray(lp)][:, 2].mean() for lp in hip))
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if cache is not None and cache.exists():
        field = pickle.load(open(cache, "rb"))
    else:
        field = C.zone_field(cv, cf, t_m=t, spacing_m=h / 2.0, plane_loop=loop, max_sigma_voxels=max(SIGMAS))
        if cache is not None:
            pickle.dump(field, open(cache, "wb"))
    ext = field["extended"]
    grid = field["grid"]
    print(f"field built {time.time() - t0:.0f}s: grid {grid['grid_points']} exact {grid['near_points']} extension rows {ext['rows']} ({ext['length_mm']:.1f} mm)", flush=True)
    doc = {"schema": "af-c007-rev10-zone/1", "t_zone_mm": t * 1000, "target_edge_mm": h * 1000, "voxel_mm": h / 2.0 * 1000, "plane_z_m": plane_z,
           "base_sheet": "RAW cloth (no mesh smoother, D1/D6)",
           "Z1_extension": {"rows": ext["rows"], "length_mm": ext["length_mm"], "boundary_vertices": ext["boundary_vertices"],
                            "extension_faces": int(ext["extension_mask"].sum()), "sheet_faces": int((~ext["extension_mask"]).sum())},
           "Z2_grid": {"grid_points": grid["grid_points"], "exact_points": grid["near_points"]},
           "Z2_sign_verification_interior": interior_probe(field, cv, cf, hem_z, hip_z)}
    print(json.dumps(doc["Z2_sign_verification_interior"]), flush=True)
    rows, surfaces, blurs = [], {}, {}
    for sigma in SIGMAS:
        blurred = C.blur_field(grid["values"], sigma)
        blurs[sigma] = blurred
        iso = C.field_isosurface(field, blurred, plane_z=plane_z)
        v, f = iso["vertices"], iso["faces"]
        surfaces[sigma] = (v, f)
        row = {"sigma_voxels": sigma, "sigma_mm": sigma * h / 2 * 1000, "vertices": int(len(v)), "faces": int(len(f)), "stats": iso["stats"],
               "depth": depth_row(v, field), "x2_style": x2_ratio(v, f, h), "fold_back_edges": C.fold_back_edge_count(v, f)}
        rows.append(row)
        print(f"sigma {sigma}: depth mean {row['depth']['mean_mm']:.3f} shallow {row['depth']['shallowest_mm']:.3f} x2 {row['x2_style']['ratio_to_skin_band']} {time.time() - t0:.0f}s", flush=True)
    doc["Z3_table"] = rows
    ok = [r for r in rows if r["x2_style"]["ratio_to_skin_band"] < 0.5 and r["depth"]["shallow_margin_mm"] >= 0.0]
    chosen = min(ok, key=lambda r: r["sigma_voxels"])["sigma_voxels"] if ok else 1.5
    doc["Z3_chosen_sigma_voxels"] = chosen
    doc["Z3_chosen_reason"] = ("smallest sigma with X2 < 0.5 and shallow-side p100 >= t - 1 mm" if ok else
                               "no sigma satisfies both: sigma 1.5 by the directive; the X2 ratio is the premise finding (D5)")
    jwrite(OUT / "Z3-field-blur-table.json", doc)
    v, f = surfaces[chosen]
    rm = C.remesh_zone(v, f, blurs[chosen], grid, level=-t, target_edge_m=h)
    zv, zf = rm["vertices"], rm["faces"]
    det = C.zone_detectors(zv, zf, field, spacing_m=h)
    x2 = x2_ratio(zv, zf, h)
    problems = C.zone_detector_problems(det)
    doc["Z5_remesh"] = rm["report"]
    doc["Z7_detectors"] = {**det, "x2_v2_style": x2, "problems": problems, "x2_over_limit": x2["ratio_to_skin_band"] >= 0.5}
    doc["elapsed_s"] = round(time.time() - t0, 1)
    jwrite(OUT / "Z-derive-zone.json", doc)
    pickle.dump({"vertices": zv, "faces": zf, "sigma": chosen, "t": t, "h": h, "plane_z": plane_z}, open(sys.argv[1], "wb")) if len(sys.argv) > 1 else None
    print(json.dumps({k: doc[k] for k in ("Z3_chosen_sigma_voxels", "Z3_chosen_reason", "Z5_remesh", "Z7_detectors")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
