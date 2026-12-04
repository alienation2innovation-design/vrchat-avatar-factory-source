"""Blender (read-only): textured whole-garment views of a blend at rest, before any export.  Workbench with the materials' own image textures; never saves the blend.

    blender -b blend --python tools/phase/garment_review_render.py -- out_prefix [--views front,side,threeq,back]

Shape keys stay at 0, so this is the rest form only.  It is a review image, not Unity and not a verdict."""
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = argv[0]
VIEWS = argv[argv.index("--views") + 1].split(",") if "--views" in argv else ["front", "side", "threeq", "back"]
AZ = {"front": 0.0, "threeq": 40.0, "side": 90.0, "back": 180.0}
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
shade = scene.display.shading
shade.light, shade.color_type, shade.show_cavity, shade.show_backface_culling = "STUDIO", "TEXTURE", False, False
scene.render.resolution_x, scene.render.resolution_y = 700, 1100
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = False
cam_data = bpy.data.cameras.new("review")
cam_data.type, cam_data.ortho_scale = "ORTHO", 1.25
cam = bpy.data.objects.new("review", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
target = Vector((0.0, 0.0, 0.58))
for view in VIEWS:
    a = math.radians(AZ[view])
    direction = Vector((-math.sin(a), -math.cos(a), 0.0))
    cam.location = target + direction * 4.0
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = "%s_%s.png" % (OUT, view)
    bpy.ops.render.render(write_still=True)
print("RENDERED", OUT, VIEWS)
