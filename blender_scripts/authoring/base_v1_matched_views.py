"""READ-ONLY: render a BASE-v1 candidate from the EXACT cameras of the Gary-approved blueprint pack (cameras.json), so the candidate can be compared pixel-for-pixel with the approved plates.

    blender -b <candidate.blend> --python base_v1_matched_views.py -- <cameras.json> <out_dir> [textured|clay] [shorts=0|1]
Writes matched-<view>.png (2048x3072, orthographic, same scale and target as the blueprint) for front, left, back, right.  Nothing is saved back.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

a = sys.argv[sys.argv.index("--") + 1:]
cams = json.load(open(a[0]))
out = Path(a[1])
mode = a[2] if len(a) > 2 else "textured"
out.mkdir(parents=True, exist_ok=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y = cams["resolution"]
sc.render.resolution_percentage = 100
sc.render.film_transparent = False
w = bpy.data.worlds.new("w") if not sc.world else sc.world
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
if mode == "wire":
    wm = bpy.data.materials.new("WIRE_LINE")
    wm.diffuse_color = (0.02, 0.02, 0.05, 1)
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name == "Beeruz_Body":
            o.data.materials.append(wm)
            md = o.modifiers.new("WIRE", "WIREFRAME")
            md.thickness = 0.0009
            md.use_replace = False
            md.material_offset = len(o.data.materials) - 1 - 0
            md.use_boundary = True
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "FLAT"
    sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.background_type = "WORLD"
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name == "Beeruz_Body":
            o.data.materials[0].diffuse_color = (0.8, 0.76, 0.86, 1)
elif mode == "clay":
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "SINGLE"
    sc.display.shading.single_color = (0.62, 0.48, 0.7)
    sc.display.shading.background_type = "WORLD"
else:
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.2
    sun.rotation_euler = (0.9, 0.0, 0.0)
    sc.collection.objects.link(sun)
    sc.view_settings.view_transform = "Standard"
for o in bpy.data.objects:
    if o.type == "MESH" and o.name.startswith("JOIN_"):
        o.hide_render = True
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
sc.collection.objects.link(cam)
sc.camera = cam
for view, v in cams["views"].items():
    cam.matrix_world = Matrix(v["camera_matrix_world"])
    cam.data.ortho_scale = v["orthographic_scale_m"]
    cam.data.clip_end = 20
    sc.render.filepath = str(out / f"matched-{view}.png")
    bpy.ops.render.render(write_still=True)
print("MATCHED_DONE")
