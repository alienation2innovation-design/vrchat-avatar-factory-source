"""c007 rev 8 C1 (+ section 3 table): the curvature-aware offset on the real smoothed sheet, then the diagnostic gate table.

The offset runs with `enforce_fold_detectors=False` so the detector counts are RECORDED whether or not they fire; the plan
is only allowed to proceed (gate table on this plan) when fold-backs introduced == 0 and no face flips."""
from __future__ import annotations

import json
import sys

import numpy as np

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev5_diagnose import build
from tools.c007_rev7_gates import master_source, table
from tools.c007_rev7_orientation import jwrite

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev8"


def main() -> int:
    prepared = R._prepare_loops()
    cv = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cf = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = prepared["cut"]["cloth"]["hem_loop"]
    hip = sorted([lp for lp in D.boundary_loops_tri(cf) if set(lp) != set(loop)], key=lambda lp: float(cv[np.asarray(lp), 2].mean()))[:2]
    h = float(prepared["target_edge"])
    kw = dict(hem_loop=loop, hip_loops=hip, t_mean_mm=float(prepared["gap"]["signed_mean_mm"]), iterations=200, allow_irregular_taubin=True, feather_rings=3, radial_only=True)
    m8 = C.smooth_then_offset_cloth_sheet(cv, cf, curvature_aware_spacing_m=h, enforce_fold_detectors=False, **kw)
    rep = m8["report"]
    summary = {"t_zone_mm": rep["t_zone_mm"], "t_local_mm": rep["t_local_mm"], "fold_detectors": rep["fold_detectors"],
               "fold_back_edges_before": rep["fold_back_edges_before"], "fold_back_edges_after": rep["fold_back_edges_after"]}
    print(json.dumps(summary, indent=1))
    ok = rep["fold_detectors"]["fold_back_edges_introduced"] <= 0 and rep["fold_detectors"]["faces_flipped"] == 0
    doc = {"schema": "af-c007-rev8-c1/1", "attempt": "C1 curvature-aware offset", "spacing_m": h, "beta": C.OFFSET_CURVATURE_BETA,
           "report": {k: v for k, v in rep.items()}, "detectors_clean": ok}
    if ok:
        run = build(prepared, m8["vertices"], m8["vertices"], "C1")
        source = master_source()
        orientation = C.sheet_orientation_report(cv, cf, source=source)
        doc["gates"] = table(prepared, run, m8, orientation, "C1 curvature-aware offset")
        print(json.dumps({n: (doc["gates"][n]["status"], doc["gates"][n]["problems"][:2]) for n in doc["gates"]["order"]}, indent=1))
    jwrite(OUT / "C1-curvature-aware-offset.json", doc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
