"""P4 (harvest row 20, optimize-vrchat-avatar-v2: FBX reimport roundtrip comparison): re-import the exported FBX into an empty Blender scene and compare it with the source .blend: per skinned mesh vertex and triangle counts, bone names, shape-key
names, material slot counts, per-vertex weight-sum range, and the maximum vertex position difference (FBX Unity axes undone).  Read-only: writes only the report.
    blender -b --factory-startup --python tools/phase/fbx_roundtrip.py -- spec.json      spec = {blend, fbx, out}
"""
import json
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
src = {}
for name in ("Lord_Z_Base_Body", "Lord_Z_Garments"):
    o = bpy.data.objects[name]
    src[name] = {"verts": len(o.data.vertices), "tris": len(o.data.polygons), "co": np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices]),
                 "shape_keys": [k.name for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else [], "slots": len(o.material_slots)}
bones_src = sorted(b.name for b in bpy.data.objects["Armature"].data.bones)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=spec["fbx"])
rep = {"meshes": {}, "pass": True}
arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
rep["bones_match"] = bool(arms) and sorted(b.name for b in arms[0].data.bones) == bones_src
rep["bones"] = {"source": len(bones_src), "reimported": len(arms[0].data.bones) if arms else 0}
for name, s in src.items():
    o = next((x for x in bpy.data.objects if x.type == "MESH" and x.name.split(".")[0] == name), None)
    if o is None:
        rep["meshes"][name] = {"missing": True}
        rep["pass"] = False
        continue
    me = o.data
    co = np.array([tuple(o.matrix_world @ v.co) for v in me.vertices])
    w = [sum(g.weight for g in v.groups) for v in me.vertices]
    d = {"verts": [s["verts"], len(me.vertices)], "tris": [s["tris"], len(me.polygons)], "shape_keys_match": [k.name for k in me.shape_keys.key_blocks] == s["shape_keys"] if me.shape_keys else s["shape_keys"] == [],
         "slots": [s["slots"], len(o.material_slots)], "weight_sum_range": [round(min(w), 3), round(max(w), 3)]}
    if len(co) == s["verts"]:
        d["max_position_difference_mm"] = round(float(np.abs(np.sort(co, axis=0) - np.sort(s["co"], axis=0)).max() * 1000), 3)    # axis-order independent comparison of the sorted coordinate sets
    ok = d["verts"][0] == d["verts"][1] and d["tris"][0] == d["tris"][1] and d["shape_keys_match"] and d["slots"][0] == d["slots"][1] and d["weight_sum_range"][0] > 0.99 and d["weight_sum_range"][1] < 1.01
    d["pass"] = bool(ok)
    rep["pass"] = rep["pass"] and ok
    rep["meshes"][name] = d
rep["pass"] = bool(rep["pass"] and rep["bones_match"])
json.dump(rep, open(spec["out"], "w"), indent=1)
print("ROUNDTRIP", json.dumps(rep)[:400])
