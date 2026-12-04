"""geom3 B sweep 2 (READ ONLY): raise height x palm-owned weights. Args: <blend> <regions> <out.json>"""
import json, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np
from blender_scripts.authoring.hand import geom3_lib as G
blend, regions_p, out = sys.argv[sys.argv.index("--") + 1:][:3]
c = G.Ctx(blend, regions_p)
base = c.co.copy()
CENTRE = {"Left": (93.0, 46.0, 7.5), "Right": (91.5, 43.0, 8.5)}
RADII = (34.0, 30.0)
res = []
for (h, wt) in ((0, 0.0), (0, 1.0), (8, 1.0), (12, 1.0), (12, 0.0)):
    for side in G.SIDES:
        c.co = base.copy()
        field = G.hypothenar_field(c, side, CENTRE[side], RADII)
        saved = {}
        if wt:
            rows = G.palm_owned_weights(c, side, field, wt)
            saved = G.apply_influences_in_memory(c, rows)
        if h:
            co, info = G.hypothenar_bump(c, side, h, CENTRE[side], RADII)
            c.co = co
        curve = {}
        for a in (80, 90, 100, 105, 110, 115, 120, 130):
            c.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (a, 75, 45)})
            P = c.posed()
            g = c.gaps(P, side, "Little")
            cx = c.crossings(P, side=side)
            lit = {k: v for k, v in cx["max_pen_mm"].items() if "Little" in k}
            curve[a] = (g["min_gap_mm"], sum(v for k, v in cx["by_owner_pair"].items() if "Little" in k), cx["pairs"])
        print("ROW h", h, "weights", wt, side, "field", len(field), curve, flush=True)
        res.append({"h": h, "w": wt, "side": side, "curve": curve})
        if saved:
            G.restore_influences_in_memory(c, saved)
G.write_lf_json(out, res)
