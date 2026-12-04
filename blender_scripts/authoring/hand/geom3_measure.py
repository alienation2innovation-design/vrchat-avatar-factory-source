"""geom3 measurement (READ ONLY; opens the blend in memory, never saves).

Stage args (after --): <blend> <regions.json> <out.json> [--fast]
Rest dihedral distribution, custom-Fist gaps and crossings, Little proximal
sweep (pad-to-palm), Middle proximal sweep (knuckle crossings)."""
import json, sys, time
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np
from blender_scripts.authoring.hand import geom3_lib as G

argv = sys.argv[sys.argv.index("--") + 1:]
blend, regions_p, out = argv[:3]
t0 = time.time()
c = G.Ctx(blend, regions_p)
res = {"blend": blend, "sha256": G.sha256_file(blend), "regions_sha256": c.regions["content_sha256"]}
c.pose()
res["rest"] = c.dihedral_stats(c.posed())
res["rest_gaps"] = {s: {f: c.gaps(c.posed(), s, f) for f in G.FINGERS} for s in G.SIDES}
res["rest_crossings"] = {k: v for k, v in c.crossings(c.posed()).items() if k != "rows"}
c.pose(G.CUSTOM_FIST)
P = c.posed()
res["fist_dihedral"] = c.dihedral_stats(P)
res["fist_gaps"] = {s: {f: c.gaps(P, s, f) for f in G.FINGERS} for s in G.SIDES}
cr = c.crossings(P)
res["fist_crossings"] = {k: v for k, v in cr.items() if k != "rows"}
res["fist_crossing_rows"] = cr["rows"]
# Little proximal sweep, others at recipe
sweep = {}
for s in G.SIDES:
    for a in (60, 70, 80, 90, 100, 110, 120, 130):
        c.pose(G.CUSTOM_FIST, overrides={(s, "Little"): (a, 75, 45)})
        P = c.posed()
        g = c.gaps(P, s, "Little")
        cx = c.crossings(P, side=s)
        lit = {k: v for k, v in cx["max_pen_mm"].items() if "Little" in k}
        sweep[f"{s}:{a}"] = {"gap": g, "little_pairs": sum(v for k, v in cx["by_owner_pair"].items() if "Little" in k),
                             "little_pen_mm": lit}
res["little_sweep"] = sweep
# Middle proximal sweep
msw = {}
for s in G.SIDES:
    for a in (0, 30, 45, 55, 64, 70, 75, 90):
        c.pose(None, overrides={(s, "Middle"): (a, 0, 0)})
        P = c.posed()
        cx = c.crossings(P, side=s)
        msw[f"{s}:{a}"] = {"by": {k: v for k, v in cx["by_owner_pair"].items() if "Middle" in k},
                            "pen": {k: v for k, v in cx["max_pen_mm"].items() if "Middle" in k}}
res["middle_prox_sweep"] = msw
res["seconds"] = round(time.time() - t0, 1)
G.write_lf_json(out, res)
print("<<<G3M>>>" + json.dumps({"rest": res["rest"], "fist_pairs": res["fist_crossings"]["pairs"], "seconds": res["seconds"]}) + "<<<END>>>")
