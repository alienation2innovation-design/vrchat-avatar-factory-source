"""Read-only review renders of an intake blend (factory/generation/intake.py): the imported source from four matched directions, textured and clay, plus one wireframe close-up.  Never saves the blend.

    blender -b --factory-startup --python tools/phase/meshy_intake_render.py -- <intake.blend> <out dir> [<size px>]

Workbench only (no lighting or material is authored): `textured` shows the file's own base-colour texture flat-lit, `clay` shows the same geometry in one grey so shape is not hidden by paint, and the
wireframe close-up (upper quarter of the model, front) shows edge flow where topology needs checking.  The wireframe uses an in-memory Wireframe modifier on a linked duplicate; nothing is written back."""
import json
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
blend, out = argv[0], argv[1]
size = int(argv[2]) if len(argv) > 2 else 900
os.makedirs(out, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=blend)
scene = bpy.context.scene
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
lo, hi = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
for o in meshes:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        lo = Vector((min(lo[i], w[i]) for i in range(3)))
        hi = Vector((max(hi[i], w[i]) for i in range(3)))
centre, ext = (lo + hi) / 2, hi - lo
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = scene.render.resolution_y = size
scene.render.film_transparent = False
scene.display.shading.light = "STUDIO"
scene.display.shading.show_cavity = True
scene.view_settings.view_transform = "Standard"
if scene.world is None:
    scene.world = bpy.data.worlds.new("review")
scene.world.color = (0.78, 0.78, 0.80)
cam_data = bpy.data.cameras.new("review")
cam_data.type = "ORTHO"
cam = bpy.data.objects.new("review", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
VIEWS = {"front": (0.0, -1.0), "side": (1.0, 0.0), "back": (0.0, 1.0), "threeq": (0.7071, -0.7071)}


def aim(direction, target, scale):
    d = Vector((direction[0], direction[1], 0.0)).normalized()
    cam.location = target + d * (max(ext) * 3.0)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.ortho_scale = scale
    cam_data.clip_start, cam_data.clip_end = 0.01, max(ext) * 10.0


written = []
for mode in ("textured", "clay"):
    scene.display.shading.color_type = "TEXTURE" if mode == "textured" else "SINGLE"
    scene.display.shading.single_color = (0.72, 0.72, 0.72)
    for name, d in VIEWS.items():
        aim(d, centre, max(ext[2], ext[0], ext[1]) * 1.08)
        scene.render.filepath = os.path.join(out, "%s_%s.png" % (mode, name))
        bpy.ops.render.render(write_still=True)
        written.append(scene.render.filepath)
# wireframe close-up: the upper quarter, from the front
scene.display.shading.color_type = "SINGLE"
scene.display.shading.single_color = (0.85, 0.85, 0.85)
wires = []
for o in meshes:
    w = bpy.data.objects.new(o.name + "_wire", o.data)
    w.matrix_world = o.matrix_world
    scene.collection.objects.link(w)
    m = w.modifiers.new("wire", "WIREFRAME")
    m.thickness = max(ext) * 0.0006
    m.use_replace = True
    w.color = (0.05, 0.05, 0.05, 1.0)
    wires.append(w)
scene.display.shading.color_type = "OBJECT"
for o in meshes:
    o.color = (0.85, 0.85, 0.85, 1.0)
top = Vector((centre[0], centre[1], hi[2] - ext[2] * 0.125))
aim(VIEWS["front"], top, ext[2] * 0.27)
scene.render.filepath = os.path.join(out, "wireframe_head_front.png")
bpy.ops.render.render(write_still=True)
written.append(scene.render.filepath)
json.dump({"schema": "af-meshy-intake-render/1", "blend": blend, "bounds": [list(lo), list(hi)], "views": [os.path.basename(p) for p in written], "engine": "BLENDER_WORKBENCH", "saved_blend": False},
          open(os.path.join(out, "renders.json"), "w"), indent=1)
print("MESHY INTAKE RENDER OK", len(written))
