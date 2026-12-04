"""c007 rev 6 section 1 follow-up (host-side, read-only): where does the X2 v2 residual live on the c007 plan?

Splits the v2 zone samples by the zone label of the face they were drawn from (sheet interior / loft / rim) and by
distance from the zone/skin boundary, and reports the high-pass RMS of each next to the skin band."""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_morning_plan import majority_face_zones
from tools.c007_rev5_diagnose import build, jwrite
from tools.c007_rev6_x2 import OUT


def rms(x):
    x = np.asarray(x, float)
    return round(float(np.sqrt(np.mean(x ** 2))), 4) if len(x) else None


def main() -> int:
    prepared = R._prepare_loops()
    h = float(prepared["target_edge"])
    cloth_v = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cloth_f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = prepared["cut"]["cloth"]["hem_loop"]
    remaining = [lp for lp in D.boundary_loops_tri(cloth_f) if set(lp) != set(loop)]
    hip = sorted(remaining, key=lambda lp: float(cloth_v[np.asarray(lp), 2].mean()))[:2]
    m8 = C.smooth_then_offset_cloth_sheet(cloth_v, cloth_f, hem_loop=loop, hip_loops=hip,
                                          t_mean_mm=float(prepared["gap"]["signed_mean_mm"]), iterations=200, allow_irregular_taubin=True,
                                          feather_rings=3, radial_only=True)
    out = {"spacing_m": h}
    for label, cloth in (("M2", m8["vertices"]), ("RAW", prepared["offset"]["vertices"])):
        run = build(prepared, cloth, cloth, label)
        pts = np.asarray(run["closed"]["vertices"], float)
        faces = np.asarray(run["closed"]["faces"], np.int64)
        zones = majority_face_zones(faces, np.asarray(run["vertex_zones"], object))
        garment_face = zones != C.EXPOSED_ZONE
        radius = C.X2_FIT_RADIUS_FACTOR * h
        seen = {}
        for fi, f in enumerate(faces):
            for a, b in zip(f, np.roll(f, -1)):
                seen.setdefault((min(a, b), max(a, b)), set()).add(bool(garment_face[fi]))
        e = np.asarray([k for k, v in seen.items() if len(v) == 2], np.int64)
        length = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)
        steps = np.maximum(2, np.ceil(length / (h / 2)).astype(np.int64) + 1)
        boundary = np.vstack([pts[a] + (pts[b] - pts[a]) * np.linspace(0, 1, n)[:, None] for (a, b), n in zip(e, steps)])
        tree = cKDTree(boundary)
        near_v = tree.query(pts, k=1)[0] <= radius + 3 * h + 2 * h
        mask = garment_face | ((~garment_face) & near_v[faces].any(axis=1))
        samples, owner = C.uniform_surface_samples(pts, faces, h, mask)
        dist = tree.query(samples, k=1)[0]
        idx = np.flatnonzero(dist >= radius)
        val, ids = C._quadric_residuals_mm(samples, idx, radius, return_indices=True)
        z = np.asarray(zones, object)[owner[ids]]
        d = dist[ids]
        table = {}
        for name in sorted(set(z.tolist())):
            m = z == name
            table[name] = {"samples": int(m.sum()), "rms_mm": rms(val[m]), "p95_mm": round(float(np.percentile(val[m], 95)), 4), "max_mm": round(float(val[m].max()), 4)}
        bands = {}
        for lo, hi in ((radius, 0.02), (0.02, 0.04), (0.04, 0.08), (0.08, 1.0)):
            m = (z != C.EXPOSED_ZONE) & (d >= lo) & (d < hi)
            if m.any():
                bands[f"zone {lo*1000:.0f}-{min(hi, 9.99)*1000:.0f} mm from the boundary"] = {"samples": int(m.sum()), "rms_mm": rms(val[m])}
        sheet = z == C.UNDER_GARMENT_ZONE
        out[label] = {"by_face_zone": table, "zone_by_distance": bands,
                      "all_zone_rms": rms(val[z != C.EXPOSED_ZONE]),
                      "sheet_interior_only_rms": rms(val[sheet]),
                      "skin_band_rms": rms(val[(z == C.EXPOSED_ZONE) & (d <= radius + 3 * h)]),
                      "ratio_all_zone": round(rms(val[z != C.EXPOSED_ZONE]) / rms(val[(z == C.EXPOSED_ZONE) & (d <= radius + 3 * h)]), 3),
                      "ratio_sheet_interior_only": round(rms(val[sheet]) / rms(val[(z == C.EXPOSED_ZONE) & (d <= radius + 3 * h)]), 3)}
    jwrite(OUT / "X2-v2-where.json", out)
    print(json.dumps(out, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
