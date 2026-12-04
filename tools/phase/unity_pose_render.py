"""X1: shaded renders of Unity's SOLVED poses (tools/phase/PoseDump.cs.txt output), through the corrected humanoid.  Read-only Blender writer of images.

    blender -b --factory-startup --python tools/phase/unity_pose_render.py -- spec.json
    spec = {dump_dir, out_dir, poses: [names] | null, res: [w, h], ortho: 2.0, center_z: 1.2}

Unity world (+Y up, +Z forward, left handed) -> Blender (x, z, y), winding reversed.  Two views per pose: `front` (camera at +Y looking -Y, avatar-left on image-right) and `threeq` (front-left
three-quarter).  Workbench studio light, material colours (skin / cloth / gold / gem), same cameras for every pose so a pose is judged against `rest` from identical framing.
"""
import json
import math
import os
import sys

import bpy
import mathutils
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
D = spec["dump_dir"]
OUT = spec["out_dir"]
os.makedirs(OUT, exist_ok=True)
meta = json.load(open(os.path.join(D, "meta.json")))
W, H = spec.get("res", [1400, 1600])
COL = {"LordZ_Body": (0.545, 0.435, 0.682, 1), "LordZ_ClothGreen": (0.18, 0.5, 0.3, 1), "LordZ_ClothBlack": (0.05, 0.05, 0.06, 1), "LordZ_ClothPanel": (0.05, 0.05, 0.06, 1),
       "LordZ_Gold": (0.83, 0.66, 0.29, 1), "LordZ_Gem": (0.1, 0.62, 0.35, 1)}
TEXTURES = spec.get("textures", {})                                       # {material name: albedo png}; needs uv_<renderer>.bin in the dump

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "TEXTURE" if spec.get("textures") else "MATERIAL"
sc.display.shading.show_cavity = False
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.16, 0.17, 0.19)

# geometry: triangles once, vertices per pose
objs = []
off = 0
for r, rd in enumerate(meta["renderers"]):
    n = rd["vertices"]
    mesh = bpy.data.meshes.new(rd["name"])
    mesh.vertices.add(n)
    tris, mat_idx = [], []
    for sm, info in enumerate(rd["submeshes"]):
        t = np.fromfile(os.path.join(D, "tris_%d_%d.bin" % (r, sm)), dtype=np.int32).reshape(-1, 3)[:, ::-1]
        tris.append(t)
        mat_idx.append(np.full(len(t), sm, dtype=np.int32))
    tris = np.concatenate(tris)
    mat_idx = np.concatenate(mat_idx)
    mesh.loops.add(len(tris) * 3)
    mesh.polygons.add(len(tris))
    mesh.loops.foreach_set("vertex_index", tris.reshape(-1))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(tris) * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(tris), 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(tris), dtype=bool))
    mesh.update()
    for sm, name in enumerate(rd["materials"]):
        m = bpy.data.materials.new(name)
        m.diffuse_color = COL.get(name, (0.6, 0.6, 0.6, 1))
        m.use_nodes = True
        pb = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        if name in TEXTURES:
            tx = m.node_tree.nodes.new("ShaderNodeTexImage")
            tx.image = bpy.data.images.load(TEXTURES[name])
            m.node_tree.links.new(tx.outputs["Color"], pb.inputs["Base Color"])
        else:
            pb.inputs["Base Color"].default_value = COL.get(name, (0.6, 0.6, 0.6, 1))
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", mat_idx)
    uvp = os.path.join(D, "uv_%d.bin" % r)
    if os.path.exists(uvp):
        uvv = np.fromfile(uvp, dtype=np.float32).reshape(-1, 2)
        layer = mesh.uv_layers.new(name="UVMap")
        lv = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", lv)
        layer.data.foreach_set("uv", uvv[lv].reshape(-1))
    ob = bpy.data.objects.new(rd["name"], mesh)
    sc.collection.objects.link(ob)
    objs.append((ob, off, n))
    off += n

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
cam.data.ortho_scale = spec.get("ortho", 2.0)
cz = spec.get("center_z", 1.2)
VIEWS = {"front": (0.0, 1.0), "threeq": (math.sin(math.radians(35)), math.cos(math.radians(35))), "back": (0.0, -1.0), "side_a": (1.0, 0.0), "side_b": (-1.0, 0.0)}   # camera direction in Blender XY (x, y), looking back at the avatar


def shoot(name, view):
    dx, dy = VIEWS[view]
    t = mathutils.Vector((0, 0, cz))
    cam.location = t + mathutils.Vector((dx, dy, 0)) * 6
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.abspath(os.path.join(OUT, "%s_%s.png" % (name, view)))
    bpy.ops.render.render(write_still=True)


for p in meta["poses"]:
    if spec.get("poses") and p["name"] not in spec["poses"]:
        continue
    flat = np.fromfile(os.path.join(D, "pose_%s.bin" % p["name"]), dtype=np.float32).reshape(-1, 3)
    for ob, o, n in objs:
        v = flat[o:o + n]
        bl = np.stack([v[:, 0], v[:, 2], v[:, 1]], 1)           # Unity (x, y, z) -> Blender (x, z, y)
        ob.data.vertices.foreach_set("co", bl.astype(np.float32).reshape(-1))
        ob.data.update()
    for view in spec.get("views", ["front", "threeq"]):
        shoot(p["name"], view)
    print("RENDERED", p["name"], flush=True)
