"""Render the matched stills of a baseline-vs-candidate-A review checkpoint. READ ONLY: saves no .blend.

    launch.py review_pair_contact_sheet.py --blend <review.blend> --out <dir>

Per set, one PNG per (model, side, pose) from the SAME camera for both models:
  hinge_tex   textured, hinge side-profile;   crease_tex  textured, inner-elbow crease
  hinge_clay  clay + red new-crossing overlay (surface + in-front)
  front       whole-body front, both models, BOTH arms flexed
"""
import sys
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
out = Path(A["out"]).resolve()
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=A["blend"], load_ui=False)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = scene.render.resolution_y = 600
scene.render.image_settings.file_format = "PNG"
sh = scene.display.shading
sh.light = "STUDIO"
sh.show_xray = False
scene.view_settings.view_transform = "Standard"
w = scene.world or bpy.data.worlds.new("w")
scene.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.36, 0.36, 0.38, 1)
FR = {("Left", 0): 1, ("Right", 0): 1}
for i, s in enumerate(("Left", "Right")):
    for j, d in enumerate((30, 60, 90, 120)):
        FR[(s, d)] = 2 + 4 * i + j
BOTH = {d: 10 + j for j, d in enumerate((30, 60, 90, 120))}
for o in bpy.data.objects:
    if o.type == "ARMATURE":
        o.hide_render = True
    if o.type == "MESH" and o.name.startswith(("BASE_", "CANDA_")):
        o.color = (0.72, 0.72, 0.72, 1)
ov = [c for c in bpy.data.collections if c.name.startswith("OVERLAY_")]


def shoot(name, cam, frame, color_type, overlays):
    scene.camera = bpy.data.objects[cam]
    scene.frame_set(frame)
    sh.color_type = color_type
    for c in ov:
        c.hide_render = not overlays
    scene.render.filepath = str(out / (name + ".png"))
    bpy.ops.render.render(write_still=True)


n = 0
for model in ("BASE", "CANDA"):
    for s in ("Left", "Right"):
        for d in (0, 60, 90, 120):
            fr = FR[(s, d)]
            tag = "%s_%s_%03d" % (model, s, d)
            shoot("hinge_tex_" + tag, "CAM_hinge_side_%s_%s" % (model, s), fr, "TEXTURE", False)
            shoot("crease_tex_" + tag, "CAM_elbow_crease_%s_%s" % (model, s), fr, "TEXTURE", False)
            shoot("hinge_clay_ovl_" + tag, "CAM_hinge_side_%s_%s" % (model, s), fr, "OBJECT", True)
            shoot("crease_clay_ovl_" + tag, "CAM_elbow_crease_%s_%s" % (model, s), fr, "OBJECT", True)
            n += 4
scene.render.resolution_x, scene.render.resolution_y = 1600, 900
for d in (0, 60, 90, 120):
    shoot("front_both_%03d" % d, "CAM_front_both", 1 if d == 0 else BOTH[d], "TEXTURE", False)
    n += 1
print("CONTACT_RENDERS", n, out)
