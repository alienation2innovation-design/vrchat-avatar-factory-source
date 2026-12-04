"""S4 gate re-check on a saved .blend (independent of the writer's own report): per skinned mesh, vertices with no bone weight, vertices with more than 4 influences, vertex groups that are not bones, weight sums,
bones count, humanoid names present.   blender -b --factory-startup --python tools/phase/s4_gate_check.py -- spec.json      spec = {blend, out}"""
import json
import sys

import bpy

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
arm = bpy.data.objects["Armature"]
bones = {b.name for b in arm.data.bones}
rep = {"bones": len(bones), "meshes": {}}
for name in ("Lord_Z_Base_Body", "Lord_Z_Garments"):
    o = bpy.data.objects[name]
    me = o.data
    gname = {g.index: g.name for g in o.vertex_groups}
    unw = over = 0
    sums = []
    for v in me.vertices:
        gs = [g for g in v.groups if g.weight > 1e-6]
        if not gs:
            unw += 1
        if len(gs) > 4:
            over += 1
        sums.append(sum(g.weight for g in gs))
    rep["meshes"][name] = {"vertices": len(me.vertices), "triangles": len(me.polygons), "unweighted": unw, "over_4_influences": over, "non_bone_groups": [g.name for g in o.vertex_groups if g.name not in bones],
                           "weight_sum_min": round(min(sums), 4), "weight_sum_max": round(max(sums), 4), "armature_modifier": [m.type for m in o.modifiers], "parent": o.parent.name if o.parent else None}
need = ["Hips", "Spine", "Chest", "UpperChest", "Neck", "Head", "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes", "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
        "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes"]
rep["humanoid_required_missing"] = [n for n in need if n not in bones]
rep["fingers"] = sum(1 for b in bones if any(f in b for f in ("Thumb", "Index", "Middle", "Ring", "Little")))
rep["tail_bones"] = sum(1 for b in bones if b.startswith("Tail"))
rep["ear_bones"] = sum(1 for b in bones if "Ear" in b)
rep["shape_keys"] = [k.name for k in bpy.data.objects["Lord_Z_Base_Body"].data.shape_keys.key_blocks]
json.dump(rep, open(spec["out"], "w"), indent=1)
print("GATE", json.dumps(rep)[:300])
