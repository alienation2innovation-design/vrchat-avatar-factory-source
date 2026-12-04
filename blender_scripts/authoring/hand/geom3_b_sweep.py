"""geom3 B sweep (READ ONLY): hypothenar raise height vs the Little proximal angle at which
the pad meets the palm.  Stage args (after --): <blend> <regions.json> <out.json>"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402

blend, regions_p, out = sys.argv[sys.argv.index("--") + 1:][:3]
c = G.Ctx(blend, regions_p)
base_co = c.co.copy()
CENTRE = {"Left": (93.0, 46.0, 7.5), "Right": (91.5, 43.0, 8.5)}
RADII = (32.0, 28.0)
res = {"rows": []}
for h in (0, 8, 10, 12, 14, 16):
    for side in G.SIDES:
        co = base_co.copy()
        info = {"moved": 0, "max_mm": 0.0}
        if h:
            co, info = G.hypothenar_bump(c, side, h, CENTRE[side], RADII)
        c.co = co
        curve = {}
        for a in (80, 90, 95, 100, 105, 110, 115, 120, 125, 130):
            c.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (a, 75, 45)})
            P = c.posed()
            g = c.gaps(P, side, "Little")
            cx = c.crossings(P, side=side)
            lit = {k: v for k, v in cx["max_pen_mm"].items() if "Little" in k}
            curve[a] = {"gap": g["min_gap_mm"], "tip": g["tip_point_to_palm_mm"], "pen": lit,
                        "pairs_little": sum(v for k, v in cx["by_owner_pair"].items() if "Little" in k)}
        first = next((a for a in sorted(curve) if curve[a]["gap"] <= 2.0 or curve[a]["pairs_little"] > 0), None)
        res["rows"].append({"h": h, "side": side, "moved": info["moved"], "max_mm": round(info["max_mm"], 2),
                            "first_contact_deg": first, "curve": curve})
        print("ROW", h, side, "moved", info["moved"], "max", round(info["max_mm"], 1), "contact@", first,
              {a: (curve[a]["gap"], curve[a]["pairs_little"]) for a in (90, 100, 110, 120)})
c.co = base_co
G.write_lf_json(out, res)
