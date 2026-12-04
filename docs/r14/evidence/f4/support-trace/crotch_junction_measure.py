"""Measure the proposed T12 replacement checks (tools/phase/crotch_junction.py) on named meshes; report only.

python -B docs/r14/evidence/f4/support-trace/crotch_junction_measure.py OUT.json NAME=PATH.npz ... [source]
  `source` adds the original registered generation (opened by the production rules, the same input as the source-crotch audit)."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import crotch_junction as CJ, trousers_instruments as TI, s6t_run as RUN, s6_shell as SH     # noqa: E402

out = Path(sys.argv[1])
res = {}
for arg in sys.argv[2:]:
    if arg == "source":
        replay = json.loads((REPO / "docs/reviews/trousers-wave-correction-2026-10-25/full-replay-02.json").read_text())
        rc = replay["receipt"]
        V, F = TI.aligned_raw_source(rc)
        W, inv, G = RUN.weld_map(V, F)
        keep, _ = SH.open_generation(W, G, rc["registration"]["anchors"], None)
        V, F = W, G[keep]
        name = "original_registered_source"
    else:
        name, path = arg.split("=", 1)
        d = np.load(path)
        V, F = d["V"].astype(float), d["F"]
    m = CJ.measure(V, F, 0.30)
    res[name] = {"first_centre_plane_crossing_z": m["first_centre_plane_crossing_z"], "join_z_contour_connectivity": m["join_z_contour_connectivity"],
                 "leg_gap": {k: v for k, v in m["leg_gap"].items() if k != "rows"}, "gap_profile_mm": [(r["z"], None if r["gap_mm"] is None else round(r["gap_mm"], 2)) for r in m["leg_gap"]["rows"]][::4]}
    print(name, json.dumps({k: res[name][k] for k in ("first_centre_plane_crossing_z", "join_z_contour_connectivity")}), res[name]["leg_gap"].get("status"), res[name]["leg_gap"].get("min_gap_mm"), flush=True)
out.write_text(json.dumps(res, indent=1, default=float) + chr(10), encoding="utf-8", newline=chr(10))
