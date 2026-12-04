"""READ the opened z4m copy: objects, what is skinned to the arm chain, the arm bones of BOTH sides as stored in the file, shape keys, materials.  Writes candidate/inventory.json.
Nothing in the scene is changed."""
import numpy as np
OUT = D / "candidate"
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
ARM_KEYS = ("Shoulder", "UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
bones = {}
for b in arm.data.bones:
    if (b.name.startswith("Left") or b.name.startswith("Right")) and any(k in b.name for k in ARM_KEYS):
        bones[b.name] = {"head": [round(x, 6) for x in b.head_local], "tail": [round(x, 6) for x in b.tail_local], "parent": b.parent.name if b.parent else None, "connected": bool(b.use_connect),
                         "x_axis": [round(x, 5) for x in b.x_axis], "z_axis": [round(x, 5) for x in b.z_axis], "length": round(b.length, 6)}
objs = []
for o in bpy.data.objects:
    row = {"name": o.name, "type": o.type, "parent": o.parent.name if o.parent else None, "parent_type": o.parent_type if o.parent else None, "parent_bone": o.parent_bone or None, "hide_viewport": bool(o.hide_viewport),
           "matrix_identity": bool(np.allclose(np.array(o.matrix_world), np.eye(4), atol=1e-6))}
    if o.type == "MESH":
        me = o.data
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        vg = {g.index: g.name for g in o.vertex_groups}
        tot = {}
        for v in me.vertices:
            for ge in v.groups:
                n = vg.get(ge.group)
                if n and (n.startswith("Left") or n.startswith("Right")) and any(k in n for k in ARM_KEYS) and ge.weight > 0.01:
                    tot[n] = tot.get(n, 0) + 1
        row.update({"vertices": len(me.vertices), "polygons": len(me.polygons), "bbox_min": co.min(0).round(4).tolist() if len(co) else None, "bbox_max": co.max(0).round(4).tolist() if len(co) else None,
                    "shape_keys": [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else [], "materials": [m.name if m else None for m in me.materials],
                    "modifiers": [[m.type, m.name, getattr(getattr(m, "object", None), "name", None)] for m in o.modifiers], "vertex_groups": len(o.vertex_groups),
                    "vertices_weighted_to_arm_bones": tot, "uv_layers": [l.name for l in me.uv_layers]})
    objs.append(row)
mats = [{"name": m.name, "users": m.users, "images": sorted({n.image.name for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}) if m.use_nodes and m.node_tree else []} for m in bpy.data.materials]
(OUT / "inventory.json").write_text(json.dumps({"schema": "lead-arm-candidate-inventory/1", "file": bpy.data.filepath, "armature": arm.name, "pose_position": arm.data.pose_position, "arm_bones": bones, "objects": objs, "materials": mats,
                                                "drivers": sum(len(x.animation_data.drivers) for x in list(bpy.data.objects) + list(bpy.data.shape_keys) if getattr(x, "animation_data", None)), "actions": [a.name for a in bpy.data.actions]}, indent=1))
