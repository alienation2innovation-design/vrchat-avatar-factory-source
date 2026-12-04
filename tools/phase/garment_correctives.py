"""Add zero-at-rest corrective shape keys to the garment mesh of an assembled ship .blend (Blender writer, geometry-preserving) and save a NEW .blend.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/garment_correctives.py -- spec.json
spec = {blend, out_blend, report, keys_npz (name -> (N, 3) rest-space displacement, from tools/phase/joint_correctives.py), object (default Lord_Z_Garments), prefix (default Corr_)}

The Basis and every existing shape key are untouched (the script compares the Basis vertex positions before and after, bit for bit, and refuses otherwise); each new key is Basis + displacement, so at weight 0 the garment is exactly what it was.
Drivers do not travel through an FBX: the Unity side wires the weights (VRChat contact proximity -> FX blend tree, unity/review/AFCapture/AFCorrectives.cs)."""
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Garments")]
me = ob.data
n = len(me.vertices)
before = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", before)
keys = np.load(spec["keys_npz"])
if me.shape_keys is None:
    ob.shape_key_add(name="Basis", from_mix=False)
basis_before = np.array([k.co[:] for k in me.shape_keys.key_blocks[0].data], np.float32).ravel()
rep = {}
for name in keys.files:
    d = keys[name]
    if d.shape != (n, 3):
        raise SystemExit("REFUSED: key %s has shape %s, the mesh has %d vertices" % (name, d.shape, n))
    k = ob.shape_key_add(name=spec.get("prefix", "Corr_") + name, from_mix=False)
    k.data.foreach_set("co", (before.reshape(-1, 3) + d.astype(np.float32)).ravel())
    rep[k.name] = {"moved_vertices": int((np.linalg.norm(d, axis=1) > 1e-7).sum()), "max_mm": round(float(np.linalg.norm(d, axis=1).max() * 1000), 2)}
after = np.array([k.co[:] for k in me.shape_keys.key_blocks[0].data], np.float32).ravel()
cur = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", cur)
if not (np.array_equal(basis_before, after) and np.array_equal(before, cur)):
    raise SystemExit("REFUSED: the Basis changed")
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump({"keys": rep, "basis_unchanged": True, "all_shape_keys": [k.name for k in me.shape_keys.key_blocks]}, open(spec["report"], "w"), indent=1)
print("CORRECTIVES OK", json.dumps(rep)[:300], flush=True)
