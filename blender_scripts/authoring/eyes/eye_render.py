"""Matched eye close-up renders (Workbench). READ-ONLY (no save).
blender -b --python eye_render.py -- --blend X --out DIR --tag before
Views: front, tq (3/4 from character-left), top_balls (eyeballs alone, from above), front_balls.
Clay = flat single colour with cavity/ shading; textured = image colour. Same cameras for every tag."""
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
sc.render.image_settings.file_format = "PNG"
sc.display.shading.light = "STUDIO"
sc.display.shading.show_cavity = False
sc.view_settings.view_transform = "Standard"
sc.render.film_transparent = False
world = sc.world or bpy.data.worlds.new("w")
sc.world = world
world.color = (0.18, 0.18, 0.2)
cam_data = bpy.data.cameras.new("EyeCam"); cam_data.type = "ORTHO"
cam = bpy.data.objects.new("EyeCam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
target = Vector((0.0, -0.083, 1.612))
body = bpy.data.objects["Beeruz_Body"]
balls = [bpy.data.objects["LeftEye"], bpy.data.objects["RightEye"]]
others = [o for o in bpy.data.objects if o.type == "MESH" and o not in balls and o is not body]

def setup(kind, az, el, scale, w, h, centre=target, balls_only=False):
    sc.render.resolution_x, sc.render.resolution_y = w, h
    cam_data.ortho_scale = scale
    d = Vector((math.sin(math.radians(az)) * math.cos(math.radians(el)),
                -math.cos(math.radians(az)) * math.cos(math.radians(el)),
                math.sin(math.radians(el))))
    cam.location = centre + d * 0.8
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    cam_data.clip_start, cam_data.clip_end = 0.01, 3.0
    body.hide_render = balls_only
    for o in others: o.hide_render = True
    sc.display.shading.type = "SOLID"
    if kind == "clay":
        sc.display.shading.color_type = "SINGLE"
        sc.display.shading.single_color = (0.75, 0.75, 0.75)
    else:
        sc.display.shading.color_type = "TEXTURE"

views = {
  "front": dict(az=0, el=0, scale=0.20, w=1400, h=700),
  "tq": dict(az=38, el=6, scale=0.20, w=1400, h=700),
  "closeL": dict(az=0, el=0, scale=0.075, w=900, h=900, centre=Vector((0.056, -0.083, 1.612))),
  "closeL_tq": dict(az=35, el=5, scale=0.075, w=900, h=900, centre=Vector((0.056, -0.083, 1.612))),
  "balls_front": dict(az=0, el=0, scale=0.20, w=1400, h=700, balls_only=True),
  "balls_top": dict(az=0, el=89.9, scale=0.20, w=1400, h=700, balls_only=True),
}
for name, kw in views.items():
    for kind in ("clay", "tex"):
        setup(kind, **kw)
        sc.render.filepath = str(out / f"{tag}_{name}_{kind}.png")
        bpy.ops.render.render(write_still=True)
print("RENDER-OK")
