"""c007 rev 8 (read-only): X2-style quadric-residual RMS of the cloth sheet interior at each construction stage.

Answers whether the zone roughness is created by the offset or is already in the smoothed reference.  Same sampling and fit
as X2 v2 (spacing = loft density, fit radius 2h), interior = farther than the fit radius from every boundary loop."""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_orientation import jwrite

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev8"
SKIN_BAND_RMS_MM = 0.1543          # rev 6/7 O5: hem-adjacent exposed skin, same sampling


def rms_interior(v, f, h, boundary_vertices):
    samples, _ = C.uniform_surface_samples(v, f, h)
    radius = C.X2_FIT_RADIUS_FACTOR * h
    d = cKDTree(v[boundary_vertices]).query(samples)[0]
    idx = np.flatnonzero(d >= radius)
    val = C._quadric_residuals_mm(samples, idx, radius)
    val = np.asarray(val, float)
    return {"samples": int(len(val)), "rms_mm": round(float(np.sqrt(np.mean(val ** 2))), 4), "p95_mm": round(float(np.percentile(val, 95)), 4),
            "ratio_to_skin_band": round(float(np.sqrt(np.mean(val ** 2)) / SKIN_BAND_RMS_MM), 3)}


def main() -> int:
    prepared = R._prepare_loops()
    cv = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cf = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = prepared["cut"]["cloth"]["hem_loop"]
    hip = sorted([lp for lp in D.boundary_loops_tri(cf) if set(lp) != set(loop)], key=lambda lp: float(cv[np.asarray(lp), 2].mean()))[:2]
    h = float(prepared["target_edge"])
    boundary = np.asarray(sorted({v for lp in D.boundary_loops_tri(cf) for v in lp}), np.int64)
    kw = dict(hem_loop=loop, hip_loops=hip, t_mean_mm=float(prepared["gap"]["signed_mean_mm"]), feather_rings=3, radial_only=True)
    uniform = C.smooth_then_offset_cloth_sheet(cv, cf, iterations=200, allow_irregular_taubin=True, **kw)
    c1 = C.smooth_then_offset_cloth_sheet(cv, cf, iterations=200, allow_irregular_taubin=True, curvature_aware_spacing_m=h, enforce_fold_detectors=False, **kw)
    out = {"schema": "af-c007-rev8-roughness/1", "spacing_m": h, "skin_band_rms_mm": SKIN_BAND_RMS_MM,
           "raw_cloth": rms_interior(cv, cf, h, boundary),
           "smoothed_reference_taubin200": rms_interior(np.asarray(uniform["smoothed_reference"], float), cf, h, boundary),
           "uniform_offset_of_smoothed": rms_interior(np.asarray(uniform["vertices"], float), cf, h, boundary),
           "c1_offset_of_smoothed": rms_interior(np.asarray(c1["vertices"], float), cf, h, boundary)}
    jwrite(OUT / "roughness-by-stage.json", out)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
