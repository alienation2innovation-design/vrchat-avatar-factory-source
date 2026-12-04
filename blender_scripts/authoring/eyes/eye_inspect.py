"""READ-ONLY inspection of eye rig facts (no save). Usage: blender -b --python eye_inspect.py -- --blend X --out J"""
import json, sys, math
from pathlib import Path
import bpy, numpy as np
from mathutils import Vector
argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
bpy.ops.wm.open_mainfile(filepath=A["blend"], load_ui=False)
out = {"objects": []}
for o in bpy.data.objects:
    r = {"name": o.name, "type": o.type, "parent": o.parent.name if o.parent else None,
         "parent_type": o.parent_type, "parent_bone": o.parent_bone,
         "mods": [(m.type, getattr(m, "object", None) and m.object.name) for m in o.modifiers]}
    if o.type == "MESH":
        r["nv"] = len(o.data.vertices)
        r["groups"] = [g.name for g in o.vertex_groups][:6]
        r["mats"] = [m.name if m else None for m in o.data.materials]
        r["shape_keys"] = len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0
    out["objects"].append(r)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
b = {}
for bone in arm.data.bones:
    if "Eye" in bone.name or bone.name in ("Head", "Neck", "Jaw"):
        b[bone.name] = {"parent": bone.parent.name if bone.parent else None,
                        "head": list(bone.head_local), "tail": list(bone.tail_local),
                        "roll_matrix": [list(r) for r in bone.matrix_local],
                        "children": [c.name for c in bone.children], "use_deform": bone.use_deform}
out["bones"] = b
out["armature"] = {"name": arm.name, "matrix": [list(r) for r in arm.matrix_world]}
# weights of eyeball vertices in body shell
for o in bpy.data.objects:
    if o.type == "MESH" and "Eye" in o.name:
        gs = {g.index: g.name for g in o.vertex_groups}
        cnt = {}
        for v in o.data.vertices:
            k = tuple(sorted((gs[e.group], round(e.weight, 3)) for e in v.groups))
            cnt[str(k)] = cnt.get(str(k), 0) + 1
        out.setdefault("eye_weights", {})[o.name] = cnt
        out.setdefault("eye_info", {})[o.name] = {
            "origin": list(o.matrix_world.translation),
            "mat_world": [list(r) for r in o.matrix_world],
            "rotation_euler": list(o.rotation_euler), "scale": list(o.scale),
            "mats": [m.name if m else None for m in o.data.materials],
            "uv": [u.name for u in o.data.uv_layers]}
Path(A["out"]).parent.mkdir(parents=True, exist_ok=True)
Path(A["out"]).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
print("INSPECT-OK")
