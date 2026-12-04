"""c007 rev 11 Z9 (read-only): are the zone vertices shallower than t - 1 mm explained by troughs of the raw cloth?

For each such vertex of the sigma 1.5 isosurface: the nearest raw-sheet point, and the blurred field value b at that point
(b < 0: the raw cloth lies INSIDE the blurred cloth surface there, i.e. it dips inward).  The zone sits at blurred level -t, so
the raw depth of the vertex is about t + b and the deviation t - raw_depth about -b.  Criteria fixed before the run:
dip = b <= -0.5 mm for >= 90 % of the vertices, and |(t - raw_depth) - (-b)| median <= 0.5 mm.
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_orientation import jwrite

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev11"


def stats(a):
    return {"p05": round(float(np.percentile(a, 5)), 3), "p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "min": round(float(a.min()), 3), "max": round(float(a.max()), 3)}


def main() -> int:
    field = pickle.load(open(sys.argv[1], "rb"))
    zone_meta = pickle.load(open(sys.argv[2], "rb"))
    ext, grid, t = field["extended"], field["grid"], field["t_m"]
    nf = int((~ext["extension_mask"]).sum())
    raw_f = ext["faces"][:nf]
    raw_v = ext["vertices"][: int(raw_f.max()) + 1]
    blurred = C.blur_field(grid["values"], 1.5)
    iso = C.field_isosurface(field, blurred, plane_z=zone_meta["plane_z"])
    v = iso["vertices"]
    raw = D.SourceSurface(raw_v, raw_f)
    q, d, fi = raw.closest(v, k=48)
    raw_depth = -np.sign(((v - q) * raw.N[fi]).sum(axis=1)) * np.asarray(d, float)
    shallow = raw_depth < t - 0.001
    s, o = float(grid["spacing"]), np.asarray(grid["origin"], float)
    b = map_coordinates(blurred, ((q - o) / s).T, order=1, mode="nearest")
    dip_mm = b * 1000.0
    dev_mm = (t - raw_depth) * 1000.0
    sel = np.flatnonzero(shallow)
    explained = dip_mm[sel] <= -0.5
    resid = np.abs(dev_mm[sel] - (-dip_mm[sel]))
    doc = {"schema": "af-c007-rev11-z9/1", "t_mm": t * 1000, "vertices": int(len(v)), "shallower_than_t_minus_1mm": int(len(sel)),
           "criteria": {"dip_le_minus_0.5mm_fraction_min": 0.9, "median_residual_max_mm": 0.5},
           "fraction_with_dip_le_minus_0.5mm": float(explained.mean()), "dip_mm_blurred_value_at_nearest_raw_point": stats(dip_mm[sel]),
           "deviation_t_minus_raw_depth_mm": stats(dev_mm[sel]), "residual_dev_vs_dip_mm": stats(resid),
           "all_vertices_dip_mm": stats(dip_mm), "fraction_of_all_vertices_with_dip_le_minus_0.5mm": float((dip_mm <= -0.5).mean()),
           "corr_dev_vs_minus_dip": float(np.corrcoef(dev_mm[sel], -dip_mm[sel])[0, 1]),
           "all_vertices_dev_vs_minus_dip": {"corr": float(np.corrcoef(dev_mm, -dip_mm)[0, 1]), "slope": float(np.polyfit(-dip_mm, dev_mm, 1)[0]),
                                             "median_abs_residual_mm": float(np.median(np.abs(dev_mm - (-dip_mm))))},
           "verdict": ("DIRECTIVE_CRITERION_MET_90PCT" if explained.mean() >= 0.9 else "EXPLANATION_FAILS") + ("" if np.median(resid) <= 0.5 else "; own stricter residual criterion (median <= 0.5 mm) MISSED")}
    jwrite(OUT / "Z9-trough-proof.json", doc)
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
