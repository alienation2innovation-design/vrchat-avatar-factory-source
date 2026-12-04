"""READ-ONLY: render a BASE-v1 candidate (nothing is saved back).

    blender -b <candidate.blend> --python base_v1_render.py -- <out_dir> [shade=clay|base]
Whole-body front/back/side/three-quarter views and close crops at the join planes.  `clay` = one neutral colour, `base` = per-object colours with the template region tinted.
"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
out = Path(a[0])
mode = a[1] if len(a) > 1 else "clay"
out.mkdir(parents=True, exist_ok=True)
body = bpy.data.objects["Beeruz_Body"]
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = sc.render.resolution_y = 1000
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "MATERIAL" if mode == "base" else "OBJECT"
for o in bpy.data.objects:
    if o.type == "MESH":
        o.color = (0.72, 0.72, 0.76, 1)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
sc.collection.objects.link(cam)
sc.camera = cam


def shot(name, center, scale, az_deg):
    """az 0 = front (camera at -Y looking +Y), 90 = left side of the avatar (camera at +X)"""
    cam.data.ortho_scale = scale
    az = math.radians(az_deg)
    d = Vector((math.sin(az), -math.cos(az), 0.0))
    cam.location = Vector(center) + d * 5.0
    cam.rotation_euler = (math.pi / 2, 0, az)
    sc.render.filepath = str(out / f"{name}.png")
    bpy.ops.render.render(write_still=True)


c0 = (0, 0.05, 0.95)
for name, az in (("front", 0), ("back", 180), ("side_left", 90), ("threequarter_front", 40), ("threequarter_back", 145)):
    shot(name, c0, 2.1, az)
shot("neck_front", (0, 0.03, 1.45), 0.6, 0)
shot("neck_side", (0, 0.03, 1.45), 0.6, 90)
shot("shoulder_front", (0.28, 0.04, 1.25), 0.6, 0)
shot("shoulder_back", (0.28, 0.04, 1.25), 0.6, 180)
shot("ankle_front", (0.165, 0.04, 0.12), 0.45, 0)
shot("ankle_side", (0.165, 0.04, 0.12), 0.45, 90)
shot("tail_side", (0, 0.15, 0.88), 0.6, 90)
shot("tail_back", (0, 0.15, 0.88), 0.6, 180)
shot("torso_front", (0, 0.0, 1.22), 1.0, 0)
shot("legs_front", (0, 0.0, 0.55), 1.2, 0)
print("RENDER_DONE")
