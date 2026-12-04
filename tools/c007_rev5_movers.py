"""c007 rev 5 D1 follow-up 2 (host-side, read-only): do the vertices the sheet smoother moved most sit where the
post-S2 loft folds are?  Reports azimuth (deg, about the cloth-loop centroid) of both sets."""
from __future__ import annotations

import json
import sys

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools import c007_rev4f_plan as E
from tools.c007_rev5_diagnose import OUT, build, dihedral_edges, jwrite


def az(points, centre):
    p = np.asarray(points, float)
    return (np.degrees(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0])) + 360.0) % 360.0


def main() -> int:
    prepared = R._prepare_loops()
    cloth_v = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cloth_f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = np.asarray(prepared["cut"]["cloth"]["hem_loop"], np.int64)
    remaining = [lp for lp in D.boundary_loops_tri(cloth_f) if set(lp) != set(loop.tolist())]
    hip_loops = sorted(remaining, key=lambda lp: float(cloth_v[np.asarray(lp), 2].mean()))[:2]
    t = float(prepared["gap"]["signed_mean_mm"])
    m8 = C.smooth_then_offset_cloth_sheet(cloth_v, cloth_f, hem_loop=loop.tolist(), hip_loops=hip_loops, t_mean_mm=t,
                                          iterations=200, allow_irregular_taubin=True, feather_rings=3, radial_only=True)
    sm, raw = np.asarray(m8["vertices"], float), np.asarray(prepared["offset"]["vertices"], float)
    centre = cloth_v[loop].mean(0)
    move = np.linalg.norm(sm - raw, axis=1) * 1000.0
    big = np.flatnonzero(move > 2.0)
    z_hem = float(cloth_v[loop, 2].mean())
    movers = [{"vertex": int(i), "move_mm": round(float(move[i]), 2), "azimuth_deg": round(float(az(cloth_v[[i]], centre)[0]), 1),
               "height_above_hem_mm": round(float((cloth_v[i, 2] - z_hem) * 1000.0), 2), "on_hem_loop": bool(i in set(loop.tolist()))}
              for i in big[np.argsort(-move[big])][:25]]
    run = build(prepared, sm, sm, "M2")
    pts = np.asarray(run["closed"]["vertices"], float)
    faces = np.asarray(run["closed"]["faces"], np.int64)
    folds = []
    for ang, (a, b), _ in sorted(dihedral_edges(pts, faces, 60.0), key=lambda r: -r[0]):
        mid = (pts[a] + pts[b]) / 2
        folds.append({"dihedral_deg": round(ang, 1), "azimuth_deg": round(float(az(mid[None], centre)[0]), 1),
                      "height_above_hem_mm": round(float((mid[2] - z_hem) * 1000.0), 2)})
    out = {"smoother_movers_over_2mm": {"count": int(len(big)), "of_cloth_sheet_vertices": int(len(sm)),
                                       "hem_loop_vertices_moved_over_2mm": int(np.isin(big, loop).sum()),
                                       "top": movers},
           "post_S2_folds_over_60deg_anywhere_on_surface": folds[:40],
           "fold_azimuth_range_deg": [min((f["azimuth_deg"] for f in folds), default=None), max((f["azimuth_deg"] for f in folds), default=None)]}
    jwrite(OUT / "D1-movers.json", out)
    print(json.dumps(out, indent=1)[:5500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
