"""Blender (read-only): how far the current candidate's arm skin lies from the approved Meshy source surface at rest, with the same registration as source_arm_compare_render.py.  Never saves.

    blender -b <candidate.blend> --python tools/phase/source_arm_distance.py -- <source.glb> <out_dir> <body object name>

Arm vertices are the body vertices whose summed weight on arm / hand bones (vertex groups matched by name) is >= 0.5, labelled by their heaviest group.  For each: the distance to the nearest point of the source
surface (BVH), in mm.  Writes arm_distance.json and heat-map renders of the candidate (Workbench vertex colour: 0 mm grey-blue to >= 10 mm red) from the same cameras as the comparison.  The source is unrigged:
nothing is posed."""
import json
import re
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT, BODY = argv[0], Path(argv[1]), argv[2]; OUT.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
for a in bpy.data.objects:
    if a.type == "ARMATURE":
        a.data.pose_position = "REST"
cand = [o for o in scene.objects if o.type == "MESH" and not o.hide_render and o.visible_get()]
body = bpy.data.objects[BODY]
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=GLB)
src = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
roots = [o for o in bpy.data.objects if o not in before and o.parent is None]
dg = bpy.context.evaluated_depsgraph_get()


def bounds(objs):
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    for o in objs:
        e = o.evaluated_get(dg); m = e.to_mesh()
        for v in m.vertices:
            w = o.matrix_world @ v.co; lo = Vector(map(min, lo, w)); hi = Vector(map(max, hi, w))
        e.to_mesh_clear()
    return lo, hi


clo, chi = bounds(cand); slo, shi = bounds(src); k = (chi.z - clo.z) / (shi.z - slo.z)
for r in roots: r.scale = r.scale * k
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); slo2, shi2 = bounds(src)
off = Vector(((clo.x + chi.x) / 2 - (slo2.x + shi2.x) / 2, (clo.y + chi.y) / 2 - (slo2.y + shi2.y) / 2, clo.z - slo2.z))
for r in roots: r.location = r.location + off
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
bm = bmesh.new()
for o in src:
    e = o.evaluated_get(dg); m = e.to_mesh(); t = bmesh.new(); t.from_mesh(m); t.transform(o.matrix_world); tm = bpy.data.meshes.new("t"); t.to_mesh(tm); bm.from_mesh(tm); t.free(); e.to_mesh_clear()
tree = BVHTree.FromBMesh(bm)

# refine the registration with a rigid TRANSLATION fitted on the torso skin (groups Hips / Spine / Chest / UpperChest), whose record says it was derived from this source; the torso residual after the fit
# is the noise floor every arm number is read against.  No rotation and no further scale.
eb0 = body.evaluated_get(dg); me0 = eb0.to_mesh(); torso_pat = re.compile(r"^(hips|spine|chest|upperchest)$", re.I)
tg = {g.index for g in body.vertex_groups if torso_pat.search(g.name)}
torso = [body.matrix_world @ v.co for v in me0.vertices if sum(g.weight for g in v.groups if g.group in tg) >= 0.9]
eb0.to_mesh_clear()
shift = Vector((0, 0, 0))
for _ in range(15):
    acc, n = Vector((0, 0, 0)), 0
    for p in torso[::3]:
        h = tree.find_nearest(p + shift)
        if h[0] is not None and h[3] < 0.05:
            acc += h[0] - (p + shift); n += 1
    if n:
        shift += acc / n
tres = sorted(tree.find_nearest(p + shift)[3] * 1000 for p in torso)
torso_fit = {"translation_applied_to_candidate_m": list(shift), "torso_vertices": len(torso), "torso_residual_median_mm": tres[len(tres) // 2], "torso_residual_p90_mm": tres[int(0.9 * (len(tres) - 1))]}

pat = re.compile(r"(shoulder|clavicle|upper_?arm|upperarm|lower_?arm|forearm|lowerarm|elbow|arm|hand|wrist|thumb|index|middle|ring|little|pinky)", re.I)
groups = {g.index: g.name for g in body.vertex_groups if pat.search(g.name)}
eb = body.evaluated_get(dg); me = eb.to_mesh(); M = body.matrix_world
rows, dist = {}, {}
for v in me.vertices:
    ws = [(g.weight, g.group) for g in v.groups if g.group in groups]
    if sum(w for w, _ in ws) < 0.5:
        continue
    gname = groups[max(ws)[1]]
    p = M @ v.co + shift; hit = tree.find_nearest(p)
    if hit[0] is None:
        continue
    d = hit[3] * 1000.0; dist[v.index] = d
    rows.setdefault(gname, []).append(d)
eb.to_mesh_clear()


def stats(xs):
    xs = sorted(xs); n = len(xs)
    return {"vertices": n, "median_mm": xs[n // 2], "p90_mm": xs[int(0.9 * (n - 1))], "max_mm": xs[-1], "over_3mm": sum(x > 3 for x in xs), "over_10mm": sum(x > 10 for x in xs)}


out = {"registration": {"source_uniform_scale": k, "offset_m": list(off), "torso_fit": torso_fit}, "arm_groups_matched": sorted(set(groups.values())), "by_group": {g: stats(x) for g, x in sorted(rows.items())},
       "all_arm": stats(list(dist.values())), "measure": "candidate body vertex -> nearest point on the source surface, at rest, mm"}
(OUT / "arm_distance.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

# heat map on the body; other candidate objects and the source hidden
ca = body.data.color_attributes.new("af_dist", "BYTE_COLOR", "POINT")
for i in range(len(body.data.vertices)):
    d = dist.get(i)
    if d is None:
        c = (0.55, 0.55, 0.55, 1)
    else:
        t = min(d / 10.0, 1.0); c = (0.45 + 0.55 * t, 0.55 * (1 - t) + 0.15 * t, 0.75 * (1 - t) + 0.1 * t, 1)
    ca.data[i].color = c
body.data.color_attributes.active_color = ca
for o in src + cand: o.hide_render = True
body.hide_render = False
r = scene.render; r.engine = "BLENDER_WORKBENCH"; r.resolution_x, r.resolution_y = 1200, 900; r.image_settings.file_format = "PNG"
sh = scene.display.shading; sh.light = "STUDIO"; sh.color_type = "VERTEX"; sh.show_backface_culling = False
cd = bpy.data.cameras.new("h"); cd.type = "ORTHO"; cam = bpy.data.objects.new("h", cd); scene.collection.objects.link(cam); scene.camera = cam
H = chi.z - clo.z; cx, cy = (clo.x + chi.x) / 2, (clo.y + chi.y) / 2
for name, d, c, sc in (("arms_front", (0, -1, 0), (cx, cy, clo.z + H * 0.66), 1.5), ("arms_back", (0, 1, 0), (cx, cy, clo.z + H * 0.66), 1.5),
                       ("left_arm_side", (1, 0, 0), (cx, cy, clo.z + H * 0.66), 0.9), ("right_arm_side", (-1, 0, 0), (cx, cy, clo.z + H * 0.66), 0.9)):
    cd.ortho_scale = sc; d = Vector(d); c = Vector(c); cam.location = c + d * 6; cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    r.filepath = str(OUT / ("heat_%s.png" % name)); bpy.ops.render.render(write_still=True)
# the same wide arm views of source and candidate, clay and textured, for the comparison sheet
for o in cand: o.hide_render = False
for name, d, c, sc in (("arms_front", (0, -1, 0), (cx, cy, clo.z + H * 0.66), 1.5), ("arms_back", (0, 1, 0), (cx, cy, clo.z + H * 0.66), 1.5)):
    cd.ortho_scale = sc; d = Vector(d); c = Vector(c); cam.location = c + d * 6; cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    for who, show, hide in (("source", src, cand), ("candidate", cand, src)):
        for o in show: o.hide_render = False
        for o in hide: o.hide_render = True
        for look in ("clay", "textured"):
            sh.color_type = "SINGLE" if look == "clay" else "TEXTURE"; sh.single_color = (0.72, 0.72, 0.74)
            r.filepath = str(OUT / ("wide_%s_%s_%s.png" % (name, who, look))); bpy.ops.render.render(write_still=True)
print("DISTANCE", json.dumps(out["all_arm"]))
