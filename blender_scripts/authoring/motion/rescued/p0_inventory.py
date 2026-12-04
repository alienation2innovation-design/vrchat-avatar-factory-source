"""z-blender-1 step 0a: inventory the CURRENT master.

Read-only. Writes JSON; never saves a blend.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

OUT = Path(sys.argv[sys.argv.index("--out") + 1])
SRC = Path(sys.argv[sys.argv.index("--src") + 1])

bpy.ops.wm.open_mainfile(filepath=str(SRC))

rec = {"source": str(SRC), "objects": [], "armature": None}

for ob in bpy.data.objects:
    rec["objects"].append({
        "name": ob.name, "type": ob.type,
        "verts": len(ob.data.vertices) if ob.type == "MESH" else None,
        "polys": len(ob.data.polygons) if ob.type == "MESH" else None,
        "vgroups": len(ob.vertex_groups) if ob.type == "MESH" else None,
        "shape_keys": (len(ob.data.shape_keys.key_blocks)
                       if ob.type == "MESH" and ob.data.shape_keys else 0),
    })

arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
if arm:
    bones = {}
    for b in arm.data.bones:
        bones[b.name] = {
            "head": list(b.head_local), "tail": list(b.tail_local),
            "length_mm": round(b.length * 1000.0, 4),
            "parent": b.parent.name if b.parent else None,
        }
    rec["armature"] = {"name": arm.name, "bone_count": len(bones),
                       "bones": bones}

# Ring geometry: vertex groups named Ring*, and how many verts carry weight.
ring = {}
for ob in bpy.data.objects:
    if ob.type != "MESH":
        continue
    names = [g.name for g in ob.vertex_groups if "Ring" in g.name]
    if not names:
        continue
    idx = {g.index: g.name for g in ob.vertex_groups if "Ring" in g.name}
    counts = {n: 0 for n in names}
    verts = set()
    for v in ob.data.vertices:
        for g in v.groups:
            if g.group in idx and g.weight > 0.0:
                counts[idx[g.group]] += 1
                verts.add(v.index)
    ring[ob.name] = {"groups": names, "weighted_verts_per_group": counts,
                     "distinct_verts": len(verts)}
rec["ring_geometry"] = ring
rec["armature_has_ring_bones"] = (
    [b for b in (arm.data.bones.keys() if arm else []) if "Ring" in b])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
print("WROTE", OUT)
