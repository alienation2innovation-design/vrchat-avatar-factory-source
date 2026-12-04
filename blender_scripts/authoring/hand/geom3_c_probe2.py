"""geom3 C probe 2 (READ ONLY): the two triangles of each Middle crossing, weights, normals.
Stage args (after --): <blend> <regions.json> <out.json>"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402

blend, regions_p, out = sys.argv[sys.argv.index("--") + 1:][:3]
c = G.Ctx(blend, regions_p)
res = {}
for side, angs in (("Left", (45, 75, 105)), ("Right", (105,))):
    head = c.bone[f"{side}MiddleProximal"][0]
    for ang in angs:
        c.pose(None, overrides={(side, "Middle"): (ang, 0, 0)})
        P = c.posed()
        cx = c.crossings(P, side=side)
        for r in [r for r in cx["rows"] if "Middle" in r["key"]][:4]:
            tA, tB = c.tris[r["a"]], c.tris[r["b"]]
            def desc(t):
                return [{"v": int(v), "rest_mm_from_MCP": ((c.co[v] - head) * 1000).round(1).tolist(),
                         "w": {b: round(w, 2) for b, w in c.skin.influences[int(v)][:3]}} for v in t]
            nA = c.tri_normals(c.co)[r["a"]]; nB = c.tri_normals(c.co)[r["b"]]
            res[f"{side}:{ang}:{r['a']}-{r['b']}"] = {"pen": r["pen_mm"], "A": desc(tA), "B": desc(tB),
                "rest_normals_dot": round(float(nA @ nB), 3),
                "min_vertex_dist_rest_mm": round(float(min(np.linalg.norm(c.co[a] - c.co[b]) for a in tA for b in tB)) * 1000, 2)}
G.write_lf_json(out, res)
for k, v in res.items():
    print("P2", k, v["pen"], "dot", v["rest_normals_dot"], "mind", v["min_vertex_dist_rest_mm"])
    for t in ("A", "B"):
        for x in v[t]:
            print("    ", t, x)
