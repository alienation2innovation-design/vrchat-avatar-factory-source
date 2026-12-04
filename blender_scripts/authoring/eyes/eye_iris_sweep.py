"""READ-ONLY: renders each eyeball ALONE (body hidden) from a fan of azimuths so the direction the painted
iris/pupil actually faces can be read against the bone. blender -b --python eye_iris_sweep.py -- --blend X --out DIR --tag T"""
import sys, math
from pathlib import Path
import bpy
from mathutils import Vector
argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
bpy.ops.wm.open_mainfile(filepath=A["blend"], load_ui=False)
out = Path(A["out"]).resolve(); out.mkdir(parents=True, exist_ok=True)
tag = A.get("tag", "x")
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = sc.render.resolution_y = 500
sc.display.shading.light = "FLAT"; sc.display.shading.type = "SOLID"; sc.display.shading.color_type = "TEXTURE"
sc.view_settings.view_transform = "Standard"
w = sc.world or bpy.data.worlds.new("w"); sc.world = w; w.color = (0.2, 0.2, 0.22)
cd = bpy.data.cameras.new("c"); cd.type = "ORTHO"; cd.ortho_scale = 0.055; cd.clip_start = 0.01; cd.clip_end = 3
cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
for o in bpy.data.objects:
    if o.type == "MESH" and o.name not in ("LeftEye", "RightEye"): o.hide_render = True
for side, sign in (("Left", 1.0), ("Right", -1.0)):
    ball = bpy.data.objects[side + "Eye"]
    for o in ("LeftEye", "RightEye"): bpy.data.objects[o].hide_render = (o != side + "Eye")
    c = ball.matrix_world.translation
    for az in (-30, -15, 0, 15, 30, 45):   # + = OUTWARD for this eye
        a = math.radians(az) * sign
        d = Vector((math.sin(a), -math.cos(a), 0.0))
        cam.location = c + d * 0.5
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(out / f"{tag}_{side}_az{az:+03d}.png")
        bpy.ops.render.render(write_still=True)
print("IRIS-SWEEP-OK")
