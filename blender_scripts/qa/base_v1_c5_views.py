"""READ-ONLY (renders only): matched clay renders of npz meshes.   blender -b --factory-startup --python base_v1_c5_views.py -- <spec.json>

spec: {"meshes": [{"npz": path, "V": "V", "color": [r,g,b], "wire": false}], "views": [{"name": str, "eye": [x,y,z], "at": [x,y,z], "ortho": float}], "out": dir, "res": [w,h]}
Every view renders all meshes (same camera, scale, lighting); several meshes in one spec are for side-by-side comparison only when offset by the caller.
"""
import json
import os
import sys

import bpy
import mathutils
import numpy as np

any_vc = False
SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
os.makedirs(SPEC["out"], exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
for i, m in enumerate(SPEC["meshes"]):
    z = np.load(m["npz"])
    V = z[m.get("V", "V")].astype(float)
    F, FL = z["F"], z["F_len"]
    faces, k = [], 0
    for n in FL:
        faces.append(tuple(int(x) for x in F[k:k + n]))
        k += n
    me = bpy.data.meshes.new(f"m{i}")
    me.from_pydata([tuple(v) for v in V], [], faces)
    me.update()
    for p in me.polygons:
        p.use_smooth = bool(m.get("smooth", True))
    ob = bpy.data.objects.new(f"m{i}", me)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new(f"c{i}")
    mat.diffuse_color = (*m.get("color", [0.62, 0.52, 0.72]), 1.0)
    me.materials.append(mat)
    if m.get("wire"):
        ob.show_wire = True
    if m.get("display") == "WIRE":
        ob.display_type = "WIRE"
    if m.get("decimate"):                                    # a huge source (1M vertices) shown as wire is a black blob: a collapse-decimated copy shows its edge flow
        dm = ob.modifiers.new("dec", "DECIMATE")
        dm.ratio = float(m["decimate"])
    if m.get("wiremod"):                                     # the Workbench FINAL render cannot draw wireframe shading: a Wireframe modifier turns the edges into thin struts that do render
        wm = ob.modifiers.new("wire", "WIREFRAME")
        wm.thickness = float(m["wiremod"])
        wm.use_replace = True
    if m.get("vc"):                                          # textured preview: vertex colours sampled from the source base-colour texture
        c = z[m["vc"]].astype(np.float32) / 255.0
        ca = me.color_attributes.new("tex", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", np.hstack([c, np.ones((len(c), 1), np.float32)]).ravel())
        any_vc = True
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "VERTEX" if any_vc else "MATERIAL"
if SPEC.get("shading") == "WIREFRAME":                      # a real wireframe render (an object display_type alone is not drawn by the Workbench render)
    sc.display.shading.type = "WIREFRAME"
    sc.display.shading.wireframe_color_type = "SINGLE"
    sc.display.shading.single_color = (0.05, 0.05, 0.05)
    sc.display.render_aa = "FXAA"
sc.display.shading.show_cavity = True
sc.display.shading.cavity_type = "BOTH"
sc.display.shading.show_object_outline = False
sc.render.resolution_x, sc.render.resolution_y = SPEC.get("res", [1200, 1600])
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.32, 0.32, 0.34)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
bpy.context.scene.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
for v in SPEC["views"]:
    cam.data.ortho_scale = v["ortho"]
    cam.location = mathutils.Vector(v["eye"])
    d = mathutils.Vector(v["at"]) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(SPEC["out"], v["name"] + ".png")
    bpy.ops.render.render(write_still=True)
print("VIEWS_DONE", len(SPEC["views"]))
