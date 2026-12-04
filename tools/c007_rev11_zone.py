"""c007 rev 11 Z10 + Z11 (standalone, read-only): the rev 10 zone, cleaned, remeshed with pymeshlab and re-measured.

sigma 1.5 voxels (R1); detectors with the R2 depth spec: min raw depth >= wrinkle_p95 + 1 mm (the p95 is the source's measured
normal high-pass), deep side p95 <= t + 1 mm; the fraction shallower than t - 1 mm is reported, never gated.
argv: 1 field cache (built if absent), 2 output pickle for Z12.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_orientation import jwrite
from tools.c007_rev9_s0 import measure

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev11"
SIGMA = 1.5


def x2(v, f, h):
    boundary = np.asarray(sorted({x for lp in D.boundary_loops_tri(f) for x in lp}), np.int64)
    return measure(v, f, h, boundary)


def main() -> int:
    prepared = R._prepare_loops()
    cut = prepared["cut"]
    cv = np.asarray(cut["cloth"]["vertices"], float)
    cf = np.asarray(cut["cloth"]["faces"], np.int64)
    h = float(prepared["target_edge"])
    plane_z = float(cut["cloth_cut_z_m"])
    nf0 = None
    raw_ext = None
    cache = Path(sys.argv[1])
    # the leg openings are exempt from the footprint rule (they are plane-clipped), so the field is built with their loops as plane loops
    planes = C.opening_clip_planes(cv, cf, skip_loop=cut["cloth"]["hem_loop"])
    plane_loops = set(map(int, cut["cloth"]["hem_loop"])).union(*[set(p[2]) for p in planes]) if planes else set(map(int, cut["cloth"]["hem_loop"]))
    if cache.exists():
        field = pickle.load(open(cache, "rb"))
    else:
        field = C.zone_field(cv, cf, t_m=float(prepared["gap"]["signed_mean_mm"]) / 1000.0, spacing_m=h / 2.0, plane_loop=sorted(plane_loops), max_sigma_voxels=2.0)
        pickle.dump(field, open(cache, "wb"))
    t, grid = field["t_m"], field["grid"]
    blurred = C.blur_field(grid["values"], SIGMA)
    iso = C.field_isosurface(field, blurred, plane_z=plane_z, clip_planes=planes)
    pre = {"faces": int(len(iso["faces"])), "edge_ratio": C.edge_length_ratio(iso["vertices"], iso["faces"]), "x2": x2(iso["vertices"], iso["faces"], h)}
    clean = C.clean_zone_mesh(iso["vertices"], iso["faces"])
    rm = C.isotropic_remesh(clean["vertices"], clean["faces"], target_edge_m=h, blurred=blurred, grid=grid, level=-t, plane_z=plane_z)
    v, f = rm["vertices"], rm["faces"]
    det = C.zone_detectors(v, f, field, spacing_m=h)
    # distance to the sigma-1.5 isosurface by field lookup: |value + t| / |gradient|
    gx, gy, gz = np.gradient(blurred, grid["spacing"])
    c = ((v - np.asarray(grid["origin"], float)) / grid["spacing"]).T
    val = map_coordinates(blurred, c, order=1, mode="nearest") + t
    g = np.sqrt(sum(map_coordinates(a, c, order=1, mode="nearest") ** 2 for a in (gx, gy, gz)))
    off_iso = np.abs(val) / np.maximum(g, 1e-9) * 1000
    # R2 depth against the RAW sheet
    ext = field["extended"]
    nf = int((~ext["extension_mask"]).sum())
    raw_f = ext["faces"][:nf]
    raw_v = ext["vertices"][: int(raw_f.max()) + 1]
    raw_depth = C.zone_raw_depth(v, raw_v, raw_f, grid["values"], grid)
    boundary = {x for lp in D.boundary_loops_tri(cf) for x in lp}
    movable = np.ones(len(cv), bool); movable[list(boundary)] = False
    wrinkle_p95 = float(np.percentile(C._normal_highpass_mm(cv, cf)[movable], 95)) / 1000.0
    depth_problems = C.zone_depth_problems_v2(raw_depth, wrinkle_p95_m=wrinkle_p95, t_m=t)
    x2_post = x2(v, f, h)
    other = [p for p in C.zone_detector_problems(det) if "shallower than t - 1 mm" not in p]
    problems = other + depth_problems
    if abs(x2_post["ratio_to_skin_band"] - pre["x2"]["ratio_to_skin_band"]) > 0.05:
        problems.append(f"X2 ratio moved by the re-mesh: {pre['x2']['ratio_to_skin_band']} -> {x2_post['ratio_to_skin_band']}")
    doc = {"schema": "af-c007-rev11-zone/1", "sigma_voxels": SIGMA, "sigma_mm": SIGMA * h / 2 * 1000, "t_mm": t * 1000, "target_edge_mm": h * 1000,
           "pre_remesh": pre, "clean": clean["report"], "remesh": rm["report"],
           "distance_to_isosurface_mm": {"p50": float(np.percentile(off_iso, 50)), "p99": float(np.percentile(off_iso, 99)), "max": float(off_iso.max()),
                                         "quarter_voxel_mm": 0.25 * grid["spacing"] * 1000},
           "wrinkle_p95_mm": wrinkle_p95 * 1000, "raw_depth_floor_mm": (wrinkle_p95 + C.ZONE_WRINKLE_MARGIN_M) * 1000,
           "raw_depth_mm": {"min": float(raw_depth.min() * 1000), "p01": float(np.percentile(raw_depth, 1) * 1000), "p50": float(np.percentile(raw_depth, 50) * 1000),
                            "p95": float(np.percentile(raw_depth, 95) * 1000), "max": float(raw_depth.max() * 1000)},
           "reported_not_gated": {"fraction_shallower_than_t_minus_1mm": float((raw_depth < t - 0.001).mean()), "vertices": int(len(v))},
           "Z11_detectors": {**{k: det[k] for k in ("fold_back_edges", "winding_disagreeing_faces", "self_intersection_vertices", "components", "edge_length", "faces", "vertices")},
                             "x2_v2_style": x2_post, "x2_within_0.05_of_pre": abs(x2_post["ratio_to_skin_band"] - pre["x2"]["ratio_to_skin_band"]) <= 0.05,
                             "boundary_loops": sorted((len(lp) for lp in D.boundary_loops_tri(f)), reverse=True), "problems": problems}}
    jwrite(OUT / "Z10-Z11-remesh-and-detectors.json", doc)
    pickle.dump({"vertices": v, "faces": f, "plane_z": plane_z, "t": t, "h": h}, open(sys.argv[2], "wb"))
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
