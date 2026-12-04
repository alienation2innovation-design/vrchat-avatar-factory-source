"""c007 rev 11 Z12: `x2_where` on the plan built with the derived zone (reads the join pickle of tools.c007_rev11_join).

Same split as tools/c007_rev6_x2_where.py: X2 v2 samples by the zone of the face they were drawn from and by distance from the
zone/skin boundary, plus the sector split of the under-garment samples (the hem sector where the zone could not reach the plane)."""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import c007_seamless as C
from tools import c007_rev4c_plan as R
from tools.c007_morning_plan import majority_face_zones
from tools.c007_rev7_orientation import jwrite
from tools.c007_rev6_x2_where import rms

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev11"


def main() -> int:
    prepared = R._prepare_loops()
    h = float(prepared["target_edge"])
    j = pickle.load(open(sys.argv[1], "rb"))
    pts = np.asarray(j["closed"]["vertices"], float)
    faces = np.asarray(j["closed"]["faces"], np.int64)
    zones = majority_face_zones(faces, np.asarray(j["vertex_zones"], object))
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
    near_v = tree.query(pts, k=1)[0] <= radius + 5 * h
    mask = garment_face | ((~garment_face) & near_v[faces].any(axis=1))
    samples, owner = C.uniform_surface_samples(pts, faces, h, mask)
    dist = tree.query(samples, k=1)[0]
    idx = np.flatnonzero(dist >= radius)
    val, ids = C._quadric_residuals_mm(samples, idx, radius, return_indices=True)
    z = np.asarray(zones, object)[owner[ids]]
    d = dist[ids]
    table = {n: {"samples": int((z == n).sum()), "rms_mm": rms(val[z == n]), "p95_mm": round(float(np.percentile(val[z == n], 95)), 4),
                 "max_mm": round(float(val[z == n].max()), 4)} for n in sorted(set(z.tolist()))}
    bands = {}
    for lo, hi in ((radius, 0.02), (0.02, 0.04), (0.04, 0.08), (0.08, 1.0)):
        m = (z != C.EXPOSED_ZONE) & (d >= lo) & (d < hi)
        if m.any():
            bands[f"zone {lo * 1000:.0f}-{min(hi, 9.99) * 1000:.0f} mm from the boundary"] = {"samples": int(m.sum()), "rms_mm": rms(val[m])}
    skin = rms(val[(z == C.EXPOSED_ZONE) & (d <= radius + 3 * h)])
    sheet = z == C.UNDER_GARMENT_ZONE
    p = samples[ids]
    ang = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    sector = sheet & (ang > -146) & (ang < -33) & (p[:, 2] > 0.95)
    out = {"spacing_m": h, "by_face_zone": table, "zone_by_distance": bands, "all_zone_rms": rms(val[z != C.EXPOSED_ZONE]), "skin_band_rms": skin,
           "ratio_all_zone": round(rms(val[z != C.EXPOSED_ZONE]) / skin, 3), "sheet_interior_only_rms": rms(val[sheet]),
           "ratio_sheet_interior_only": round(rms(val[sheet]) / skin, 3),
           "under_garment_near_hem_in_off_plane_sector": {"samples": int(sector.sum()), "rms_mm": rms(val[sector])},
           "under_garment_elsewhere": {"samples": int((sheet & ~sector).sum()), "rms_mm": rms(val[sheet & ~sector])}}
    jwrite(OUT / "X2-v2-where.json", out)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
