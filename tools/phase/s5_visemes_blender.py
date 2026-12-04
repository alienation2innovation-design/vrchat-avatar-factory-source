"""S5 (Blender writer): add the 15 Oculus viseme shape keys (named vrc.v_<id>) to the body of a rigged (or unrigged) candidate .blend and save a NEW versioned .blend.  Also dumps the basis and every key's vertex
array to <out_npz> for the host-side self-crossing census.
    blender -b --factory-startup --python-exit-code 1 --python tools/phase/s5_visemes_blender.py -- spec.json      spec = {blend, out_blend, out_npz, report}"""
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import s5_visemes as VS  # noqa: E402

bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
me = body.data
n = len(me.vertices)
co = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", co)
V = co.reshape(-1, 3).astype(float)
Vw = np.array([tuple(body.matrix_world @ v.co) for v in me.vertices])       # masks are defined in the master frame
body.shape_key_add(name="Basis", from_mix=False)
prim = VS.primitives(Vw)
dumps = {"basis": V, "F": np.array([tuple(p.vertices) for p in me.polygons], dtype=np.int64)}
rep = {}
for name in VS.ORDER:
    d = VS.viseme_delta(Vw, name, prim=prim)
    # the delta is in world space; the body object has identity rotation/scale in this scene, but convert to be safe
    inv = np.array(body.matrix_world.to_3x3().inverted())
    dl = d @ inv.T
    key = body.shape_key_add(name=f"vrc.v_{name}", from_mix=False)
    arr = (V + dl).astype(np.float32)
    key.data.foreach_set("co", arr.ravel())
    dumps[name] = arr
    rep[name] = {"max_displacement_mm": round(float(np.linalg.norm(d, axis=1).max() * 1000), 3), "moved_vertices": int((np.linalg.norm(d, axis=1) > 1e-6).sum())}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
np.savez(spec["out_npz"], **dumps)
json.dump(rep, open(spec["report"], "w"), indent=1)
print("VISEMES", json.dumps(rep)[:400], flush=True)
