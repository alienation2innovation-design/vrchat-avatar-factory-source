"""geom3 recipe compare (READ ONLY): whole-hand crossings + gaps at chosen custom-Fist recipes.
Args (after --): <blend> <regions.json> <out.json> [--little 112,130]"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
blend, regions_p, out = argv[:3]
littles = [float(x) for x in (argv[argv.index("--little") + 1] if "--little" in argv else "112,130").split(",")]
c = G.Ctx(blend, regions_p)
res = {"blend": blend, "sha256": G.sha256_file(blend), "recipes": {}}
for la in littles:
    rec = dict(G.CUSTOM_FIST, Little=(la, 75, 45))
    c.pose(rec)
    P = c.posed()
    cx = c.crossings(P)
    per_side = {}
    for side in G.SIDES:
        by = {k: v for k, v in cx["by_owner_pair"].items() if k.startswith(side)}
        pen = {k: v for k, v in cx["max_pen_mm"].items() if k.startswith(side)}
        per_side[side] = {"pairs": sum(by.values()), "by": by, "max_pen_mm": pen,
                          "little_pairs": sum(v for k, v in by.items() if "Little" in k),
                          "little_max_pen_mm": max([v for k, v in pen.items() if "Little" in k] or [0.0]),
                          "gaps": {f: c.gaps(P, side, f) for f in G.FINGERS}}
    res["recipes"][str(la)] = per_side
    print("P2", la, {s: (per_side[s]["pairs"], per_side[s]["little_pairs"], per_side[s]["little_max_pen_mm"], per_side[s]["gaps"]["Little"]["min_gap_mm"]) for s in G.SIDES})
G.write_lf_json(out, res)
