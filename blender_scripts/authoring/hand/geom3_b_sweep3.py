"""geom3 B sweep 3 (READ ONLY): support placement/size of the palm-owned weights + raise.
Args (after --): <blend> <regions.json> <out.json>"""
import itertools
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402

blend, regions_p, out = sys.argv[sys.argv.index("--") + 1:][:3]
c = G.Ctx(blend, regions_p)
base = c.co.copy()
res = []
CONFIGS = [  # (centreF, RF, centreU, RU, height, weight_strength)
    (95, 24, 43, 30, 0, 1.0), (95, 24, 43, 30, 8, 1.0), (95, 24, 43, 30, 12, 1.0),
    (100, 28, 43, 30, 0, 1.0), (100, 28, 43, 30, 8, 1.0), (100, 28, 43, 30, 12, 1.0),
    (90, 30, 43, 34, 0, 1.0), (90, 30, 43, 34, 8, 1.0), (90, 30, 43, 34, 12, 1.0),
]
for (cF, RF, cU, RU, h, ws) in CONFIGS:
    for side in G.SIDES:
        cu = cU if side == "Left" else cU - 3
        c.co = base.copy()
        field = G.hypothenar_field(c, side, (cF, cu, 0), (RF, RU))
        rows = G.palm_owned_weights(c, side, field, ws) if ws else {}
        saved = G.apply_influences_in_memory(c, rows) if rows else {}
        if h:
            co, info = G.hypothenar_bump(c, side, h, (cF, cu, 0), (RF, RU))
            c.co = co
        curve = {}
        for a in (95, 100, 105, 110, 115):
            c.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (a, 75, 45)})
            P = c.posed()
            g = c.gaps(P, side, "Little")
            cx = c.crossings(P, side=side)
            curve[a] = (g["min_gap_mm"], sum(v for k, v in cx["by_owner_pair"].items() if "Little" in k),
                        max([v for k, v in cx["max_pen_mm"].items() if "Little" in k] or [0.0]), cx["pairs"])
        print("ROW", (cF, RF, cu, RU, h, ws), side, "verts", len(field), curve, flush=True)
        res.append({"cfg": [cF, RF, cu, RU, h, ws], "side": side, "curve": {str(k): v for k, v in curve.items()}})
        if saved:
            G.restore_influences_in_memory(c, saved)
G.write_lf_json(out, res)
