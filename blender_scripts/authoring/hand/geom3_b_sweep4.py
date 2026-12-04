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
CONFIGS = [(100, 28, 0, 0.0, 2), (100, 28, 8, 1.0, 2), (100, 28, 8, 0.75, 2), (100, 28, 8, 0.5, 2), (100, 28, 4, 0.75, 2)]
edges = np.array(sorted(c.edge_faces), dtype=np.int64)
rest_ang, _ids = c.dihedral(base)
for (cF, RF, h, ws, wr) in CONFIGS:
    for side in G.SIDES:
        cu = 43 if side == "Left" else 40
        c.co = base.copy()
        field = G.hypothenar_field(c, side, (cF, cu, 0), (RF, 30), web_rings=wr)
        rows = G.palm_owned_weights(c, side, field, ws) if ws else {}
        saved = G.apply_influences_in_memory(c, rows) if rows else {}
        if h:
            co, info = G.hypothenar_bump(c, side, h, (cF, cu, 0), (RF, 30), web_rings=wr)
            c.co = co
        curve = {}
        for a in (100, 105, 110, 115):
            c.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (a, 75, 45)})
            P = c.posed()
            g = c.gaps(P, side, "Little")
            cx = c.crossings(P, side=side)
            pa, _i = c.dihedral(P)
            gr = pa - rest_ang
            curve[a] = (g["min_gap_mm"], sum(v for k, v in cx["by_owner_pair"].items() if "Little" in k), round(float(gr.max()), 1), int((gr > 60).sum()))
        print("ROW", (cF, RF, h, ws, wr), side, curve, flush=True)
        res.append({"cfg": [cF, RF, h, ws, wr], "side": side, "curve": {str(k): v for k, v in curve.items()}})
        if saved:
            G.restore_influences_in_memory(c, saved)
G.write_lf_json(out, res)
