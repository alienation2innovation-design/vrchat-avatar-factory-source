"""Blender writer: relocate the single HUB vertex of a fan-shaped cavity so the fan is a consistent cone in the Basis and in every shape key, and save a NEW .blend.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/cavity_hub_relocate.py -- spec.json
spec = {blend, out_blend, report, object, hub (vertex index of the fan centre), depth_mm (how far behind the centroid of the hub's neighbour ring the hub sits, along `back`), back [0,1,0] (unit: from the lips toward the throat),
        min_agree (0.92: the fraction of fan triangles whose normal must keep the side it has in the Basis, in every key, and never below the key's own value before the repair), derivation}

WHY.  An oral cavity modelled as one triangle fan (here 56 triangles around one hub vertex 7 mm behind the lip ring) renders as a pinched starburst: every triangle meets at the hub, the hub's averaged normal points nowhere, and in the open visemes the hub's own key
displacement is unrelated to the ring's, so some fan triangles fold through the others (a grey wedge across the tongue).  The repair moves ONLY the hub: in the Basis and in each key it sits `depth_mm` behind the centroid of ITS OWN neighbour ring in that key, so the fan is a cone
following the ring.  The writer refuses unless, in every key, at least `min_agree` of the fan triangles keep the facing they have in the Basis.  Every other vertex (Basis and keys) is bit-identical (profile topology_preserving)."""
import json
import os
import sys

import bpy
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
hub = int(spec["hub"])
back = np.array(spec.get("back", [0, 1, 0]), float)
back /= np.linalg.norm(back)
depth = float(spec.get("depth_mm", 14.0)) / 1000.0
min_agree = float(spec.get("min_agree", 0.92))
fan = [tuple(int(v) for v in p.vertices) for p in me.polygons if hub in p.vertices]
if len(fan) < 8:
    raise SystemExit("REFUSED: vertex %d is not a fan hub (%d faces)" % (hub, len(fan)))
ring = sorted({v for f in fan for v in f if v != hub})
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
orig = {k.name: np.array([q.co[:] for q in k.data], np.float32).astype(np.float64) for k in KB}


def facing(P):
    out = []
    for f in fan:
        a, b, c = P[f[0]], P[f[1]], P[f[2]]
        out.append(np.cross(b - a, c - a))
    return np.array(out)


base_n = facing(orig[KB[0].name])
new, rows = {}, []
cands = [depth] + [d / 1000.0 for d in np.linspace(float(spec.get("search_from_mm", 4.0)), float(spec.get("search_to_mm", 30.0)), 14)]
for k in KB:
    P = orig[k.name].copy()
    ctr = P[ring].mean(axis=0)
    n_old = facing(orig[k.name])
    agree_old = float(((n_old * base_n).sum(axis=1) > 0).mean())
    best = None
    for d in cands:                       # the hub sits `d` behind ITS OWN ring centroid in this key: pick the depth that keeps the most fan triangles on their Basis side (ties: nearest the nominal depth)
        P[hub] = ctr + back * d
        ag = float(((facing(P) * base_n).sum(axis=1) > 0).mean())
        score = (round(ag, 6), -abs(d - depth))
        if best is None or score > best[0]:
            best = (score, d)
    P[hub] = ctr + back * best[1]
    agree_new = best[0][0]
    rows.append({"key": k.name, "fan_agree_before": round(agree_old, 3), "fan_agree_after": round(agree_new, 3), "depth_mm": round(best[1] * 1000, 1), "hub_move_mm": round(float(np.linalg.norm(P[hub] - orig[k.name][hub])) * 1000, 2)})
    new[k.name] = P
bad = [r for r in rows if r["fan_agree_after"] < min_agree or r["fan_agree_after"] + 1e-9 < r["fan_agree_before"]]
if bad:
    json.dump({"refused": bad, "rows": rows}, open(spec["report"], "w"), indent=1)
    raise SystemExit("REFUSED: the relocated fan folds in %s" % [(r["key"], r["fan_agree_after"]) for r in bad][:6])
for k in KB:
    k.data.foreach_set("co", new[k.name].astype(np.float32).ravel())
me.vertices.foreach_set("co", new[KB[0].name].astype(np.float32).ravel())
me.update()
after = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after, region=[hub], expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = {"hub": hub, "ring": len(ring), "fan_faces": len(fan), "depth_mm": depth * 1000, "rows": rows, "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("CAVITY HUB OK", json.dumps({k: v for k, v in rep.items() if k not in ("rows", "invariants")}))
