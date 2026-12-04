"""geom3 C probe (READ ONLY): where exactly the Middle knuckle crossing lives.
Stage args (after --): <blend> <regions.json> <out.json>"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402
from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402

blend, regions_p, out = sys.argv[sys.argv.index("--") + 1:][:3]
c = G.Ctx(blend, regions_p)
res = {}
for side in G.SIDES:
    fr = hand_mod.palm_frame(records(c.arm, side))
    F, S, N = (np.array(fr[k], float) for k in ("F", "S", "N"))
    head = c.bone[f"{side}MiddleProximal"][0]

    def loc(v, P):
        d = (P[v] - head) * 1000
        return [round(float(d @ F), 1), round(float(d @ S), 1), round(float(d @ N), 1)]

    for ang in (0, 45, 64, 75, 90, 105):
        c.pose(None, overrides={(side, "Middle"): (ang, 0, 0)})
        P = c.posed()
        cx = c.crossings(P, side=side)
        rows = [r for r in cx["rows"] if "Middle" in r["key"]]
        info = []
        for r in rows:
            vs = r["verts"]
            info.append({"key": r["key"], "pen": r["pen_mm"], "n_verts": len(vs),
                         "verts": [{"v": v, "label": c.labels.get(v), "seg": c.segment.get(v), "rest_FSN": loc(v, c.co), "posed_FSN": loc(v, P)} for v in vs]})
        res[f"{side}:{ang}"] = {"pairs": len(rows), "rows": info}
    # rest reference: bone geometry
    res[f"{side}:bones_mm"] = {j: [[round(x * 1000, 1) for x in c.bone[f"{side}Middle{j}"][k]] for k in (0, 1)] for j in G.JOINTS}
    res[f"{side}:frame"] = {"F": F.tolist(), "S": S.tolist(), "N": N.tolist()}
G.write_lf_json(out, res)
for k, v in res.items():
    if isinstance(v, dict) and "pairs" in v:
        print("PROBE", k, v["pairs"], [(r["pen"], sorted({(x["seg"], tuple(x["rest_FSN"])) for x in r["verts"]})[:3]) for r in v["rows"][:2]])
