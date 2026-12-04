"""SINGLE BLENDER WRITER: a CLAY FIT ENVELOPE for the cuff - a placement checkpoint, NOT a design, NOT the cuff, no ornament, no texture.

    blender -b <fixture base .blend> --python lordz_cuff_fit_envelope.py -- <spec.json>

spec: {"out": <blend>, "side": "Left", "frame": {origin_mm, axis, h, k} (the placement export's frame), "rim_station_mm": [72 values], "length_mm": 75,
       "clearance_mm": 1.0, "wall_mm": 3.0, "remove_prefixes": [...]}

A closed, open-ended tube whose INNER surface follows the exact approved skin (ray profile about the wrist frame, 1 mm stations x 144 angles, outward-facing skin of the measured
arm, never inside the raw skin) plus clearance, whose OUTER surface is a constant wall off it (no flare, no overhang), and whose distal edge follows the given PER-SECTOR contour
(`rim_station_mm`, the farthest the cuff may reach in each of the 72 sectors, rounded rim included).  It is the envelope inside which any real cuff must live; it carries rigid
<Side>LowerArm weights and an Armature modifier so it can be posed.  The rejected wrap/gem prototype objects are removed from this NEW file only.
"""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
SIDE = SPEC["side"]
SECTORS = 72
NA = 144
FR = SPEC["frame"]
org = np.array(FR["origin_mm"])
ax = np.array(FR["axis"])
hh = np.array(FR["h"])
kk = np.array(FR["k"])
L = float(SPEC.get("length_mm", 75.0))
CL = float(SPEC.get("clearance_mm", 1.0))
WALL = float(SPEC.get("wall_mm", 3.0))
body = bpy.data.objects["Beeruz_Body"]
arm = bpy.data.objects["Beeruz_Armature"]

for o in list(bpy.data.objects):
    if o.name.startswith(tuple(SPEC.get("remove_prefixes", ("Garment_Cuff_", "Trim_Cuff_", "Ornament_Cuff_", "Garment_Wrap_", "Cuff_FitEnvelope_")))):
        bpy.data.objects.remove(o, do_unlink=True)

dg = bpy.context.evaluated_depsgraph_get()
ev = body.evaluated_get(dg)
me = ev.to_mesh()
V = [body.matrix_world @ v.co for v in me.vertices]
me.calc_loop_triangles()
T = [tuple(t.vertices) for t in me.loop_triangles]
bvh = BVHTree.FromPolygons(V, T)
ids = [g.index for g in body.vertex_groups if g.name.startswith(SIDE) and not any(b in g.name for b in ("UpperArm", "Shoulder", "Leg", "Foot", "Toe", "Breast", "Clav"))]
w_arm = np.array([sum(g.weight for g in v.groups if g.group in ids) for v in body.data.vertices])
tri_arm = np.array([w_arm[list(t)].mean() for t in T])
ev.to_mesh_clear()

# the rim contour per angle (circular linear interpolation between sector centres)
rim_sec = np.array(SPEC["rim_station_mm"], float)
ang = (np.arange(NA) + 0.5) * 2 * math.pi / NA - math.pi
sec_pos = (ang + math.pi) / (2 * math.pi) * SECTORS - 0.5
rim = np.interp(sec_pos, np.arange(SECTORS), rim_sec, period=SECTORS)
NS = int(round(L / 1.0))
# skin radius field about the frame, 1 mm x NA, from the exact approved skin
s_all = np.arange(float(rim.min()) - L - 6.0, float(rim.max()) + 6.0, 1.0)
Rf = np.full((len(s_all), NA), np.nan)
for i, s in enumerate(s_all):
    c = Vector(tuple((org + ax * s) / 1000.0))
    for j in range(NA):
        d = Vector(tuple(math.cos(ang[j]) * hh + math.sin(ang[j]) * kk))
        pos, left, hit = c, 0.13, None
        for _ in range(10):
            loc, nor, idx, dist = bvh.ray_cast(pos, d, left)
            if loc is None:
                break
            if (loc - c).length > 0.010 and tri_arm[idx] >= 0.5 and nor.dot(d) > 0.0:
                hit = (loc - c).length * 1000.0
                break
            pos = loc + d * 1e-5
            left -= dist + 1e-5
        if hit is not None:
            Rf[i, j] = hit
# fill and smooth (never below the raw skin)
for _ in range(60):
    bad = np.isnan(Rf)
    if not bad.any():
        break
    p = np.pad(Rf, ((1, 1), (0, 0)), mode="edge")
    nb = np.stack([np.roll(p, 1, 1)[1:-1], np.roll(p, -1, 1)[1:-1], p[:-2], p[2:]])
    m = np.nanmean(nb, axis=0)
    Rf = np.where(bad, m, Rf)
k1 = np.exp(-0.5 * (np.arange(-4, 5) / 1.8) ** 2)
k1 /= k1.sum()
Rs = np.stack([np.convolve(np.pad(Rf[:, j], (4, 4), mode="edge"), k1, mode="valid") for j in range(NA)], 1)
k2 = np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2)
k2 /= k2.sum()
Rs = np.stack([np.convolve(np.pad(Rs[i], (3, 3), mode="wrap"), k2, mode="valid") for i in range(len(s_all))], 0)
Rs = np.maximum(Rs, Rf)


def skin_r(s, j):
    return float(np.interp(s, s_all, Rs[:, j]))


# profile loop per angle: inner wall (proximal -> distal), distal rim half round, outer wall (distal -> proximal), proximal rim half round
RS = 6
verts, faces = [], []
prof_len = None
for j in range(NA):
    s_dist = rim[j] - WALL / 2.0                       # nominal distal edge; the rounded rim reaches rim[j]
    s_prox = s_dist - L + WALL
    pts = []
    for t in np.linspace(0.0, 1.0, NS + 1):             # inner wall, proximal -> distal
        s = s_prox + t * (s_dist - s_prox)
        pts.append((s, skin_r(s, j) + CL))
    for kidx in range(1, RS):                           # distal rim: inner -> outer, bulging distally
        a = math.pi * kidx / RS
        f = (1 - math.cos(a)) / 2
        pts.append((s_dist + math.sin(a) * WALL / 2.0, skin_r(s_dist, j) + CL + f * WALL))
    for t in np.linspace(1.0, 0.0, NS + 1):             # outer wall, distal -> proximal
        s = s_prox + t * (s_dist - s_prox)
        pts.append((s, skin_r(s, j) + CL + WALL))
    for kidx in range(1, RS):                           # proximal rim: outer -> inner
        a = math.pi * kidx / RS
        f = (1 - math.cos(a)) / 2
        pts.append((s_prox - math.sin(a) * WALL / 2.0, skin_r(s_prox, j) + CL + WALL - f * WALL))
    prof_len = len(pts)
    for s, r in pts:
        p = org + ax * s + r * (math.cos(ang[j]) * hh + math.sin(ang[j]) * kk)
        verts.append(tuple(p / 1000.0))
for j in range(NA):
    j2 = (j + 1) % NA
    for i in range(prof_len):
        i2 = (i + 1) % prof_len
        faces.append((j * prof_len + i, j2 * prof_len + i, j2 * prof_len + i2, j * prof_len + i2))
mesh = bpy.data.meshes.new(f"Cuff_FitEnvelope_{SIDE}")
mesh.from_pydata(verts, [], faces)
mesh.update()
bm = bmesh.new()
bm.from_mesh(mesh)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bm.to_mesh(mesh)
bm.free()
ob = bpy.data.objects.new(mesh.name, mesh)
bpy.context.scene.collection.objects.link(ob)
mat = bpy.data.materials.get("diag_clay") or bpy.data.materials.new("diag_clay")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.62, 0.62, 0.66, 1)
mat.diffuse_color = (0.62, 0.62, 0.66, 1)
ob.data.materials.append(mat)
for p in mesh.polygons:
    p.use_smooth = True
vg = ob.vertex_groups.new(name=f"{SIDE}LowerArm")
vg.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
md = ob.modifiers.new("Armature", "ARMATURE")
md.object = arm
ob["af_role"] = "CLAY FIT ENVELOPE (placement checkpoint, not a design, not the cuff)"
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='lordz_cuff_fit_envelope')
json.dump({"object": ob.name, "faces": len(faces), "vertices": len(verts), "rim_station_mm_min_max": [float(rim.min()), float(rim.max())], "length_mm": L, "clearance_mm": CL, "wall_mm": WALL,
           "skin_radius_mm_p5_p50_p95": [round(float(np.percentile(Rs, q)), 1) for q in (5, 50, 95)]}, open(SPEC["out"] + ".envelope.json", "w"), indent=1)
print("ENVELOPE_DONE", len(faces))
