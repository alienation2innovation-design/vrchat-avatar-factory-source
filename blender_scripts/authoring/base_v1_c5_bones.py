"""READ-ONLY: dump the armature bone heads/tails (world space) of a candidate to <out>.json.   blender -b <candidate.blend> --python base_v1_c5_bones.py -- <out.json>"""
import json
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
bones = {b.name: {"head": list(arm.matrix_world @ b.head_local), "tail": list(arm.matrix_world @ b.tail_local), "parent": b.parent.name if b.parent else None} for b in arm.data.bones}
json.dump({"armature": arm.name, "bones": bones}, open(out, "w"), indent=1)
print("BONES_DONE", len(bones))
