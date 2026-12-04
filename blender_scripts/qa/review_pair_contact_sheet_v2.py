"""Render the matched stills of a baseline-vs-candidate-A review checkpoint. READ ONLY: saves no .blend.

    launch.py review_pair_contact_sheet.py --blend <review.blend> --out <dir>

Per set, one PNG per (model, side, pose) from the SAME camera for both models:
  v2: clay + ALL defect overlays (DEFECT_* collections), authored and Unity families; hinge and crease cameras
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
import json
FRM = {(f["pose"]): f["frame"] for f in json.loads(scene["AF_frames"])}
FAM = {"authored": {}, "unity": {}}
for s_ in ("Left", "Right"):
    for d in (60, 90, 120):
        FAM["authored"][(s_, d)] = FRM["%s%d" % (s_[0], d)]
        FAM["unity"][(s_, d)] = FRM["UNITY%d" % d]
    FAM["authored"][(s_, 0)] = 1
    FAM["unity"][(s_, 0)] = FRM["UNITYrest"]
for o in bpy.data.objects:
    if o.type == "ARMATURE":
        o.hide_render = True
    if o.type == "MESH" and o.name.startswith(("BASE_", "CANDA_")):
        o.color = (0.72, 0.72, 0.72, 1)
ov = [c for c in bpy.data.collections if c.name.startswith("DEFECT_")]


def shoot(name, cam, frame, color_type, overlays):
    scene.camera = bpy.data.objects[cam]
    scene.frame_set(frame)
    sh.color_type = color_type
    for c in ov:
        c.hide_render = not overlays
    scene.render.filepath = str(out / (name + ".png"))
    bpy.ops.render.render(write_still=True)


n = 0
for fam in ("authored", "unity"):
    for model in ("BASE", "CANDA"):
        for s in ("Left", "Right"):
            for d in (0, 60, 90, 120):
                fr = FAM[fam][(s, d)]
                tag = "%s_%s_%s_%03d" % (fam, model, s, d)
                shoot("hinge_defects_" + tag, "CAM_hinge_side_%s_%s" % (model, s), fr, "OBJECT", True)
                shoot("crease_defects_" + tag, "CAM_elbow_crease_%s_%s" % (model, s), fr, "OBJECT", True)
                n += 2
scene.render.resolution_x, scene.render.resolution_y = 1600, 900
shoot("front_authored_both120", "CAM_front_both", FRM["BOTH120"], "TEXTURE", True)
shoot("front_unity120", "CAM_front_both", FRM["UNITY120"], "TEXTURE", True)
shoot("front_neutral", "CAM_front_both", 1, "TEXTURE", True)
n += 3
print("CONTACT_RENDERS", n, out)
