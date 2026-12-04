"""Y1 viewer (Blender, writes images only): render per-vertex colours (weights / domains) on the dumped body from fixed cameras.

    blender -b --factory-startup --python tools/phase/weight_view.py -- spec.json
    spec = {dump_npz, colors_npz, key, out_dir, tag, res: [w, h], views: {name: {target: [x,y,z], ortho: s, dir: [dx,dy,dz]}}}
colors_npz[key] is (n,3) RGB in 0..1.  Camera looks at `target` from `dir` (Blender world, +Y is the avatar's back, front view dir = [0,-1,0]).
"""
import json
import os
import sys

import bpy
import mathutils
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
d = np.load(spec["dump_npz"])
C = np.load(spec["colors_npz"])[spec["key"]]
V, F = d["V"], d["F"]
os.makedirs(spec["out_dir"], exist_ok=True)
W, H = spec.get("res", [1400, 1600])
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.display.shading.light = "FLAT"
sc.display.shading.color_type = "VERTEX"
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.12, 0.12, 0.14)
me = bpy.data.meshes.new("body")
me.vertices.add(len(V))
me.vertices.foreach_set("co", V.astype(np.float32).reshape(-1))
me.loops.add(len(F) * 3)
me.polygons.add(len(F))
me.loops.foreach_set("vertex_index", F.astype(np.int32).reshape(-1))
me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.int32))
me.polygons.foreach_set("loop_total", np.full(len(F), 3, dtype=np.int32))
me.update()
col = me.color_attributes.new("c", "FLOAT_COLOR", "POINT")
rgba = np.concatenate([C, np.ones((len(C), 1))], axis=1).astype(np.float32)
col.data.foreach_set("color", rgba.reshape(-1))
ob = bpy.data.objects.new("body", me)
sc.collection.objects.link(ob)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
for name, v in spec["views"].items():
    t = mathutils.Vector(v["target"])
    dv = mathutils.Vector(v["dir"]).normalized()
    cam.location = t + dv * 6
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = v["ortho"]
    sc.render.filepath = os.path.abspath(os.path.join(spec["out_dir"], "%s_%s.png" % (spec["tag"], name)))
    bpy.ops.render.render(write_still=True)
print("VIEWED", spec["tag"], flush=True)
