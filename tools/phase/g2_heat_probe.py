"""G2 diagnosis: does Blender bone-heat (ARMATURE_AUTO) weight the ISOLATED body, and which bones fail?  Opens the rigged candidate, strips the body's vertex groups and modifiers, deletes everything except the
armature and the body, applies automatic weights with all bones, then bone subsets, and reports weighted vertices per bone plus mesh health (islands, non-manifold, loose, degenerate, scale).
    blender -b --factory-startup --python tools/phase/g2_heat_probe.py -- spec.json      spec = {blend, out}"""
import json
import sys

import bmesh
import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
arm = bpy.data.objects["Armature"]
body = bpy.data.objects["Lord_Z_Base_Body"]
for o in list(bpy.data.objects):
    if o not in (arm, body):
        bpy.data.objects.remove(o)
rep = {"scale": list(body.scale), "arm_scale": list(arm.scale), "dims": list(body.dimensions)}
bm = bmesh.new()
bm.from_mesh(body.data)
rep["verts"], rep["faces"] = len(bm.verts), len(bm.faces)
rep["non_manifold_edges"] = sum(1 for e in bm.edges if not e.is_manifold)
rep["loose_verts"] = sum(1 for v in bm.verts if not v.link_edges)
rep["zero_area_faces"] = sum(1 for f in bm.faces if f.calc_area() < 1e-12)
seen, islands = set(), 0
for v in bm.verts:
    if v.index in seen:
        continue
    islands += 1
    stack = [v]
    while stack:
        x = stack.pop()
        if x.index in seen:
            continue
        seen.add(x.index)
        stack += [e.other_vert(x) for e in x.link_edges]
rep["islands"] = islands
bm.free()


def attempt(tag, keep=None):
    for g in list(body.vertex_groups):
        body.vertex_groups.remove(g)
    for m in list(body.modifiers):
        body.modifiers.remove(m)
    body.parent = None
    bpy.ops.object.select_all(action="DESELECT")
    saved = {}
    if keep is not None:
        for b in arm.data.bones:
            saved[b.name] = b.use_deform
            b.use_deform = b.name in keep
    body.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        err = None
    except RuntimeError as e:
        err = str(e)
    per = {}
    for g in body.vertex_groups:
        w = sum(1 for v in body.data.vertices if any(x.group == g.index and x.weight > 1e-6 for x in v.groups))
        per[g.name] = w
    weighted = sum(1 for v in body.data.vertices if any(x.weight > 1e-6 for x in v.groups))
    for k, v in saved.items():
        arm.data.bones[k].use_deform = v
    rep[tag] = {"error": err, "weighted_vertices": weighted, "groups": len(per), "bones_with_weights": sum(1 for x in per.values() if x), "per_bone_top": dict(sorted(per.items(), key=lambda kv: -kv[1])[:8])}
    print("PROBE", tag, json.dumps(rep[tag])[:300], flush=True)


attempt("all_bones")
chain = {"Hips", "Spine", "Chest", "UpperChest", "Neck", "Head"}
attempt("spine_only", chain)
attempt("left_arm_only", {"LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand"})
attempt("legs_only", {"LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes"})
json.dump(rep, open(spec["out"], "w"), indent=1)
