"""READ-ONLY probe: retarget the approved Body A template onto Lord Z's rig and render silhouettes against the Lord Z mesh (nothing is saved back to the source blend).

    blender -b <b328e382 rigged.blend> --python base_v1_retarget_probe.py -- <spec.json>
spec: {"template_npz": ..., "template_skeleton": ..., "out_dir": ..., "out_blend": ...}
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base_v1_common as C  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
out_dir = Path(SPEC["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
z = np.load(SPEC["template_npz"], allow_pickle=False)
V, W, bones = z["V"], z["W"], [str(b) for b in z["bones"]]
F_flat, flen = z["F"], z["face_len"]
faces, k = [], 0
for n in flen:
    faces.append(tuple(int(x) for x in F_flat[k:k + n]))
    k += n
skel = json.load(open(SPEC["template_skeleton"]))["bones"]
arm = bpy.data.objects["Beeruz_Armature"]
tb = {b.name: {"head": np.array(arm.matrix_world @ b.head_local), "tail": np.array(arm.matrix_world @ b.tail_local)} for b in arm.data.bones}
Vn, info, missing = C.retarget(V, W, bones, skel, tb)
(out_dir / "retarget-info.json").write_text(json.dumps({"per_bone": info, "unweighted_vertices": missing}, indent=1), "utf-8")
me = bpy.data.meshes.new("TEMPLATE_RETARGET")
me.from_pydata([tuple(v) for v in Vn], [], faces)
me.update()
ob = bpy.data.objects.new("TEMPLATE_RETARGET", me)
bpy.context.scene.collection.objects.link(ob)
for p in me.polygons:
    p.use_smooth = True
mt = bpy.data.materials.new("tmpl")
mt.use_nodes = True
mt.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.55, 0.15, 1)
mt.diffuse_color = (0.9, 0.55, 0.15, 1)
ob.data.materials.append(mt)
body = bpy.data.objects["Beeruz_Body"]
mb = bpy.data.materials.new("lz")
mb.use_nodes = True
mb.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.35, 0.5, 0.9, 1)
mb.diffuse_color = (0.35, 0.5, 0.9, 1)
for o in bpy.data.objects:
    if o.type == "MESH" and o.name not in ("TEMPLATE_RETARGET", "Beeruz_Body"):
        o.hide_set(True)
body.show_wire = False
body.display_type = "WIRE"
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = 900, 1100
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "OBJECT"
ob.color = (0.95, 0.55, 0.15, 1)
body.color = (0.3, 0.45, 0.95, 1)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.ortho_scale = 2.1
bpy.context.scene.collection.objects.link(cam)
sc.camera = cam
for name, loc, rot in (("front", (0, -4, 0.95), (math.pi / 2, 0, 0)), ("side", (4, 0, 0.95), (math.pi / 2, 0, math.pi / 2)), ("back", (0, 4, 0.95), (math.pi / 2, 0, math.pi))):
    cam.location = loc
    cam.rotation_euler = rot
    sc.render.filepath = str(out_dir / f"overlay_{name}.png")
    bpy.ops.render.render(write_still=True)
if SPEC.get("out_blend"):
    bpy.ops.wm.save_as_mainfile(filepath=SPEC["out_blend"])
    _sr_stage_report.write_stage_report(_SRPath(SPEC["out_blend"]), stage='base_v1_retarget_probe')
print("PROBE_DONE", missing)
