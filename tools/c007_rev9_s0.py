"""c007 rev 9 S0 (read-only): does an unconstrained Laplacian low-pass remove the cloth sheet's 0.70 mm relief?

Plain umbrella Laplacian, lambda 0.5, no mu step, no envelope bound, no hem protection (every vertex moves, boundaries too),
50 / 200 / 800 iterations on the RAW cloth sheet.  Measure: X2-style interior quadric-residual RMS (same sampling and fit as X2 v2,
spacing = loft density, fit radius 2h, interior = farther than the fit radius from the sheet's boundary) as a ratio to the exposed
skin band (0.1543 mm); the shrinkage (volume proxy: mean radius) is reported so a ratio gained by collapsing the sheet is visible.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_orientation import jwrite

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev9"
SKIN_BAND_RMS_MM = 0.1543


def laplacian(n, faces):
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    a = ((a + a.T) > 0).astype(float)
    deg = np.asarray(a.sum(axis=1)).ravel()
    return sp.diags(1.0 / np.maximum(deg, 1)) @ a


def measure(v, f, h, boundary):
    samples, _ = C.uniform_surface_samples(v, f, h)
    radius = C.X2_FIT_RADIUS_FACTOR * h
    d = cKDTree(v[boundary]).query(samples)[0]
    val = np.asarray(C._quadric_residuals_mm(samples, np.flatnonzero(d >= radius), radius), float)
    rms = float(np.sqrt(np.mean(val ** 2)))
    return {"samples": int(len(val)), "rms_mm": round(rms, 4), "ratio_to_skin_band": round(rms / SKIN_BAND_RMS_MM, 3)}


def main() -> int:
    prepared = R._prepare_loops()
    v0 = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    h = float(prepared["target_edge"])
    boundary = np.asarray(sorted({x for lp in D.boundary_loops_tri(f) for x in lp}), np.int64)
    L = laplacian(len(v0), f)
    rows = {"raw": {**measure(v0, f, h, boundary), "mean_radius_mm": round(float(np.linalg.norm(v0[:, :2], axis=1).mean() * 1000), 3)}}
    v, done = v0.copy(), 0
    for target in (50, 200, 800):
        for _ in range(target - done):
            v = v + 0.5 * (L @ v - v)
        done = target
        move = np.linalg.norm(v - v0, axis=1) * 1000
        rows[f"laplacian_{target}"] = {**measure(v, f, h, boundary), "mean_radius_mm": round(float(np.linalg.norm(v[:, :2], axis=1).mean() * 1000), 3),
                                       "move_p50_mm": round(float(np.percentile(move, 50)), 3), "move_max_mm": round(float(move.max()), 3)}
    doc = {"schema": "af-c007-rev9-s0/1", "spacing_m": h, "skin_band_rms_mm": SKIN_BAND_RMS_MM, "rows": rows}
    jwrite(OUT / "S0-laplacian-sweep.json", doc)
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
