"""READ-ONLY (renders only): one row of the torso board.   blender -b --factory-startup --python base_v1_torso_board_render.py -- <spec.json>

spec: {"mode": "source" | "cand_geo" | "cand_normal", "master_npz": path (source), "blend": path (candidate), "views": [{"name","eye","at","ortho"}], "out": dir, "res": [w, h], "samples": n}

The three rows of a board are rendered by THIS script with one scene set-up, so the camera, the lighting rig (a sun fixed relative to each camera), the world, the clay material and the transparent background are identical:
  source        the bound Meshy master (npz), clay
  cand_geo      the DELIVERED candidate .blend, geometry only (the normal map is not connected)
  cand_normal   the DELIVERED candidate .blend with its baked normal map connected
Each view also writes its camera matrix and sensor to cameras.json so the evidence records the framing.
"""
import json
import math
import os
import sys

import bpy
import mathutils
import numpy as np

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = SPEC["out"]
os.makedirs(OUT, exist_ok=True)
MODE = SPEC["mode"]
CLAY = (0.62, 0.60, 0.64, 1.0)


def clay_material(name="CLAY"):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = CLAY
    b.inputs["Roughness"].default_value = 0.9
    return m


if MODE == "source":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    z = np.load(SPEC["master_npz"])
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3)
    me = bpy.data.meshes.new("source")
    me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F])
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("source", me)
    bpy.context.scene.collection.objects.link(ob)
    me.materials.append(clay_material())
else:
    bpy.ops.wm.open_mainfile(filepath=SPEC["blend"])
    obs = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(obs) == 1, [o.name for o in obs]
    ob = obs[0]
    me = ob.data
    if MODE == "cand_geo":
        me.materials.clear()
        me.materials.append(clay_material())
    else:
        mat = me.materials[0]
        nodes = mat.node_tree.nodes
        bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        assert bsdf.inputs["Normal"].is_linked, "the delivered candidate has no normal map connected"
        bsdf.inputs["Base Color"].default_value = CLAY
        bsdf.inputs["Roughness"].default_value = 0.9
        for n in nodes:
            if n.type == "TEX_IMAGE" and n.image:
                n.image.reload()

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = int(SPEC.get("samples", 32))
sc.cycles.use_denoising = False
sc.cycles.seed = 7
sc.render.film_transparent = True
sc.render.resolution_x, sc.render.resolution_y = SPEC.get("res", [900, 1000])
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.36, 0.36, 0.38, 1.0)
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.05
sc.world = w
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.2
sun.data.angle = math.radians(8)
sun.data.use_shadow = False       # no cast shadows in ANY row: the source's garments must not shade skin the nude candidate does not have
sc.collection.objects.link(sun)
fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "SUN"))
fill.data.energy = 0.9
fill.data.angle = math.radians(20)
fill.data.use_shadow = False
sc.collection.objects.link(fill)
cams = {}
for v in SPEC["views"]:
    cam.data.ortho_scale = v["ortho"]
    cam.location = mathutils.Vector(v["eye"])
    d = mathutils.Vector(v["at"]) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    m3 = cam.matrix_world.to_3x3()
    right, up, fwd = m3 @ mathutils.Vector((1, 0, 0)), m3 @ mathutils.Vector((0, 1, 0)), m3 @ mathutils.Vector((0, 0, -1))
    ld = (fwd * 1.0 + right * 0.55 - up * 0.65).normalized()          # a sun fixed relative to THIS camera: from the upper left of the viewer, raking enough to show relief
    sun.rotation_euler = ld.to_track_quat("-Z", "Y").to_euler()
    fd = (fwd * 1.0 - right * 0.7 + up * 0.5).normalized()                  # shadowless fill from the viewer's lower right: shading is pure N.L, no occlusion from garments in any row
    fill.rotation_euler = fd.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(OUT, v["name"] + ".png")
    bpy.ops.render.render(write_still=True)
    cams[v["name"]] = {"matrix_world": [list(r) for r in cam.matrix_world], "ortho_scale": cam.data.ortho_scale, "resolution": list(SPEC.get("res", [900, 1000])), "sun_direction": list(ld)}
json.dump(cams, open(os.path.join(OUT, "cameras.json"), "w"), indent=1)
print("BOARD_ROW_DONE", MODE, len(SPEC["views"]))
