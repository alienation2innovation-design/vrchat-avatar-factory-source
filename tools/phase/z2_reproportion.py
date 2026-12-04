"""Z2 (Blender writer): carry a body .blend through the measured arm re-split computed by tools/phase/z2_warp.py.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/z2_reproportion.py -- spec.json
spec = {blend, warped_npz, out_blend, report, max_move_mm}

Only vertex positions of Lord_Z_Base_Body change (topology, UVs, groups and materials are untouched); the input must have the vertex count of the npz, and every move must stay under max_move_mm (default 80).  Writes a NEW .blend.
"""
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
me = body.data
new = np.load(spec["warped_npz"])["V"].astype(np.float64)
if len(me.vertices) != len(new):
    raise SystemExit("REFUSED: vertex count %d != %d" % (len(me.vertices), len(new)))
old = np.empty(len(me.vertices) * 3, np.float64)
me.vertices.foreach_get("co", old)
old = old.reshape(-1, 3)
mat = np.array(body.matrix_world)
if not np.allclose(mat, np.eye(4), atol=1e-6):
    raise SystemExit("REFUSED: body has a non-identity world matrix")
move = np.linalg.norm(new - old, axis=1)
lim = float(spec.get("max_move_mm", 80.0)) / 1000.0
if move.max() > lim:
    raise SystemExit("REFUSED: a vertex moves %.1f mm" % (move.max() * 1000))
me.vertices.foreach_set("co", new.reshape(-1))
me.update()
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump({"out": spec["out_blend"], "vertices": len(new), "moved": int((move > 1e-6).sum()), "max_move_mm": float(move.max() * 1000)}, open(spec["report"], "w"), indent=1)
print("OK", int((move > 1e-6).sum()), "moved")
