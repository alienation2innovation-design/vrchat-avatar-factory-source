"""z-blender-1: what materials/islands make up the arm region.

Needed because the s=0.10-0.15 stations read 123-133mm, which the arm
spec attributes to the ARMBAND sitting proud of the skin. If the band
is its own material, the skin profile can be measured without it; if it
is not, the reference profile has to be built another way and that
limitation gets stated rather than hidden.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

OUT = Path(sys.argv[sys.argv.index("--out") + 1])
SRC = Path(sys.argv[sys.argv.index("--src") + 1])

bpy.ops.wm.open_mainfile(filepath=str(SRC))
body = bpy.data.objects["Beeruz_Body"]
arm_ob = next(o for o in bpy.data.objects if o.type == "ARMATURE")
bones = arm_ob.data.bones

mats = [m.name if m else None for m in body.data.materials]

gidx = {g.index: g.name for g in body.vertex_groups}


def dominant(v):
    best, bw = None, 0.0
    for g in v.groups:
        if g.weight > bw:
            bw, best = g.weight, gidx.get(g.group)
    return best


dom = [dominant(v) for v in body.data.vertices]
co = [Vector(v.co) for v in body.data.vertices]

# material index per vertex (via polygons)
vmat = {}
for p in body.data.polygons:
    for vi in p.vertices:
        vmat.setdefault(vi, set()).add(p.material_index)

root = Vector(bones["LeftUpperArm"].head_local)
tip = Vector(bones["LeftHand"].head_local)
u = (tip - root).normalized()
clen = (tip - root).length

# For left-arm vertices, bucket by material and report the radius stats
buckets = {}
for i, d in enumerate(dom):
    if d not in ("LeftUpperArm", "LeftLowerArm"):
        continue
    dv = co[i] - root
    s = dv.dot(u) / clen
    perp = (dv - u * dv.dot(u)).length * 1000
    for mi in vmat.get(i, {-1}):
        key = mats[mi] if 0 <= mi < len(mats) else f"idx{mi}"
        b = buckets.setdefault(key, {"n": 0, "s_min": 9, "s_max": -9,
                                     "r_max": 0, "r_sum": 0.0})
        b["n"] += 1
        b["s_min"] = min(b["s_min"], round(s, 3))
        b["s_max"] = max(b["s_max"], round(s, 3))
        b["r_max"] = max(b["r_max"], round(perp, 3))
        b["r_sum"] += perp

for k, b in buckets.items():
    b["r_mean"] = round(b["r_sum"] / b["n"], 3)
    del b["r_sum"]

rec = {"source": str(SRC), "materials": mats,
       "left_arm_by_material": buckets,
       "body_vertex_groups": sorted(set(gidx.values()))}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
print("WROTE", OUT)
