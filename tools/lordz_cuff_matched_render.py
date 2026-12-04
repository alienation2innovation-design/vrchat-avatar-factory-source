"""Matched candidate / source close-up renders of the reconstructed cuffs (Blender Workbench; read-only).

    blender -b <blend with Garment_Cuff_Left/Right> --python tools/lordz_cuff_matched_render.py -- <out prefix> <arm-source.blend> [--shade clay|wire]

Every view shows the candidate cuff (left of frame, on the approved body) and its Meshy source sheet (right of frame, same camera, offset sideways) so the two are compared from one viewpoint: front, back, radial (outer), ulnar (inner), proximal-rim and distal-rim views.  The viewer's own captures (tools.lordz_garment_preview) are the review packet; this
is the fast iteration board used while reconstructing."""
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
OUT, SRC = argv[0], argv[1]
SHADE = argv[argv.index("--shade") + 1] if "--shade" in argv else "clay"
ONLY = argv[argv.index("--only") + 1] if "--only" in argv else ""
sc = bpy.context.scene
with bpy.data.libraries.load(SRC, link=False) as (s_, d_):
    d_.objects = [n for n in s_.objects if n.startswith("MeshyCuff_")]
for o in d_.objects:
    if o is not None:
        sc.collection.objects.link(o)
CAND = [o.name for o in bpy.data.objects if o.name.startswith(("Garment_Cuff_", "Trim_Cuff_", "Ornament_Cuff_", "Garment_Wrap_"))]
keep = {"Beeruz_Body", "MeshyCuff_Left", "MeshyCuff_Right", *CAND}
for o in bpy.data.objects:
    o.hide_render = o.name not in keep
    if o.type == "MESH":
        for p in o.data.polygons:
            p.use_smooth = True
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "OBJECT"
sc.display.shading.show_cavity = True
for o in bpy.data.objects:
    if o.name == "Beeruz_Body":
        o.color = (0.55, 0.4, 0.62, 1)
    elif o.name.startswith("MeshyCuff_"):
        o.color = (0.8, 0.8, 0.8, 1)
    elif o.name in CAND:
        o.color = {"Garment_Cuff_": (0.35, 0.35, 0.38, 1), "Trim_Cuff_": (0.9, 0.72, 0.25, 1), "Ornament_Cuff_": (0.25, 0.8, 0.45, 1), "Garment_Wrap_": (0.85, 0.78, 0.62, 1)}[next(k for k in ("Garment_Cuff_", "Trim_Cuff_", "Ornament_Cuff_", "Garment_Wrap_") if o.name.startswith(k))]
if SHADE == "wire":
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name != "Beeruz_Body" and o.name in keep:
            m = o.modifiers.new("wf", "WIREFRAME")
            m.thickness = 0.0003
sc.render.resolution_x, sc.render.resolution_y = 1500, 800
cam = bpy.data.cameras.new("c")
co = bpy.data.objects.new("c", cam)
sc.collection.objects.link(co)
sc.camera = co
cam.type = "ORTHO"
cam.ortho_scale = 0.34
for side in ("Left", "Right"):
    if ONLY and ONLY != side:
        continue
    cand = bpy.data.objects["Garment_Cuff_" + side]
    cands = [bpy.data.objects[n] for n in CAND if n.endswith("_" + side) or ("_" + side + "_") in n]
    src = bpy.data.objects["MeshyCuff_" + side]
    sg = 1 if side == "Left" else -1
    P = np.array([cand.matrix_world @ v.co for v in cand.data.vertices])
    c = Vector(P.mean(0))
    # cuff axis from the vertices (PCA of the candidate)
    u, s_, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    ax = Vector(vt[0] if vt[0][2] > 0 else -vt[0])
    views = {"front": Vector((0, 1, 0)), "back": Vector((0, -1, 0)), "radial": Vector((-sg, 0, 0)), "ulnar": Vector((sg, 0, 0)), "distal-rim": (ax * 0.75 + Vector((0, 1, 0)) * 0.45 - Vector((sg, 0, 0)) * 0.2).normalized(), "proximal-rim": (-ax * 0.75 + Vector((0, 1, 0)) * 0.45 - Vector((sg, 0, 0)) * 0.2).normalized()}
    for nm, look in views.items():
        look = look.normalized()                      # the direction the camera looks along
        up = Vector((0, 0, 1)) if abs(look.z) < 0.9 else Vector((0, 1, 0))
        right = look.cross(up).normalized()
        mid = c
        if nm in ("front", "back", "radial", "ulnar"):
            # the viewer sees the OUTSIDE: radial = from the avatar's side, ulnar = from the body side (body hides it: shown with the body hidden)
            pass
        src.location = right * 0.16
        for c_ in cands:
            c_.location = Vector((0, 0, 0))
        co.location = c + right * 0.08 - look * 0.8
        co.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
        bpy.data.objects["Beeruz_Body"].hide_render = nm in ("ulnar",)
        sc.render.filepath = f"{OUT}-{side}-{nm}-{SHADE}.png"
        bpy.ops.render.render(write_still=True)
