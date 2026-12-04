"""Blender (read-only): the approved Meshy source and the current candidate at rest, from identical cameras, clay and textured.  Opens the candidate blend and never saves it; imports the source GLB into memory.

    blender -b <candidate.blend> --python tools/phase/source_arm_compare_render.py -- <source.glb> <out_dir>

The candidate's armatures are put in REST position (the unposed mesh).  The source is unrigged and is shown only as it is.  It is scaled UNIFORMLY to the candidate's height and placed on the same floor point; the
scale factor and both native heights are written to compare_meta.json, so nothing about proportion is hidden by the registration.  Workbench, orthographic: a review image, not Unity and not a verdict."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT = argv[0], Path(argv[1]); OUT.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
for a in bpy.data.objects:
    if a.type == "ARMATURE":
        a.data.pose_position = "REST"
cand = [o for o in scene.objects if o.type == "MESH" and not o.hide_render and o.visible_get()]
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=GLB)
src = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
src_roots = [o for o in bpy.data.objects if o not in before and o.parent is None]
dg = bpy.context.evaluated_depsgraph_get()


def bounds(objs):
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    for o in objs:
        e = o.evaluated_get(dg); m = e.to_mesh()
        for v in m.vertices:
            w = o.matrix_world @ v.co
            lo = Vector(map(min, lo, w)); hi = Vector(map(max, hi, w))
        e.to_mesh_clear()
    return lo, hi


clo, chi = bounds(cand); slo, shi = bounds(src)
k = (chi.z - clo.z) / (shi.z - slo.z)
for r in src_roots:
    r.scale = r.scale * k
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
slo2, shi2 = bounds(src)
off = Vector(((clo.x + chi.x) / 2 - (slo2.x + shi2.x) / 2, (clo.y + chi.y) / 2 - (slo2.y + shi2.y) / 2, clo.z - slo2.z))
for r in src_roots:
    r.location = r.location + off
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
slo3, shi3 = bounds(src)
meta = {"candidate_objects": [o.name for o in cand], "source_objects": [o.name for o in src], "candidate_bounds_m": [list(clo), list(chi)], "source_native_bounds_m": [list(slo), list(shi)],
        "source_uniform_scale": k, "source_offset_m": list(off), "source_registered_bounds_m": [list(slo3), list(shi3)],
        "registration": "uniform scale to the candidate's height, then the bounding-box centre (x, y) and floor (min z) placed on the candidate's; no rotation, no non-uniform scale"}

r = scene.render; r.engine = "BLENDER_WORKBENCH"; r.resolution_x, r.resolution_y = 900, 1200; r.image_settings.file_format = "PNG"; r.film_transparent = False
sh = scene.display.shading; sh.light = "STUDIO"; sh.show_cavity = False; sh.show_backface_culling = False
cam_d = bpy.data.cameras.new("cmp"); cam_d.type = "ORTHO"; cam = bpy.data.objects.new("cmp", cam_d); scene.collection.objects.link(cam); scene.camera = cam
H = chi.z - clo.z; cx, cy = (clo.x + chi.x) / 2, (clo.y + chi.y) / 2
# avatar front is -Y (checked in the front images); the avatar's left side is +X
VIEWS = {"front": ((0, -1, 0), (cx, cy, clo.z + H * 0.5), H * 1.05), "left": ((1, 0, 0), (cx, cy, clo.z + H * 0.5), H * 1.05), "back": ((0, 1, 0), (cx, cy, clo.z + H * 0.5), H * 1.05),
         "upper_front": ((0, -1, 0), (cx, cy, clo.z + H * 0.70), H * 0.55), "upper_back": ((0, 1, 0), (cx, cy, clo.z + H * 0.70), H * 0.55),
         "left_arm_side": ((1, 0, 0), (cx, cy, clo.z + H * 0.66), H * 0.45), "right_arm_side": ((-1, 0, 0), (cx, cy, clo.z + H * 0.66), H * 0.45)}
meta["views"] = {}
for name, (d, c, scale) in VIEWS.items():
    d = Vector(d); c = Vector(c); cam_d.ortho_scale = scale
    cam.location = c + d * 6.0; cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    meta["views"][name] = {"direction": list(d), "centre": list(c), "ortho_scale": scale}
    for who, objs, other in (("source", src, cand), ("candidate", cand, src)):
        for o in objs: o.hide_render = False
        for o in other: o.hide_render = True
        for look in ("clay", "textured"):
            sh.color_type = "SINGLE" if look == "clay" else "TEXTURE"; sh.single_color = (0.72, 0.72, 0.74)
            r.filepath = str(OUT / ("%s_%s_%s.png" % (name, who, look)))
            bpy.ops.render.render(write_still=True)
    for o in cand: o.hide_render = False
(OUT / "compare_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print("RENDERED", OUT)
