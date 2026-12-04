"""READ-ONLY, hash-bound feature census of the approved Meshy cuff (MeshyCuff_Left / MeshyCuff_Right).

    blender -b <arm-source.blend> --python blender_scripts/qa/lordz_cuff_source_census.py -- <outdir> <master.blend>

Colour is read from the master's texture at each cuff face (nearest master face to each cuff face centre); nothing is authored,
mirrored or written back.  Per side it records geometry extents, colour-class areas (dark / gold / green / pale / purple / other)
and where each lies along the axis, and renders four azimuth views of the cuff alone from its sampled colours.
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector, kdtree

OUT, MASTER = sys.argv[sys.argv.index("--") + 1], sys.argv[sys.argv.index("--") + 2]
#: arm-source.blend is the master translated by SHIFT (found by ICP, median residual 0.00003 mm); sampling is refused unless it lines up
SHIFT = np.array([float(x) for x in sys.argv[sys.argv.index("--") + 3].split(",")])
pts = {}
for s in ("Left", "Right"):
    o = bpy.data.objects["MeshyCuff_" + s]
    me = o.data
    pts[s] = dict(centres=np.array([tuple(o.matrix_world @ p.center) for p in me.polygons]),
                  areas=np.array([p.area for p in me.polygons]),
                  V=np.array([tuple(o.matrix_world @ v.co) for v in me.vertices]),
                  F=[tuple(p.vertices) for p in me.polygons])
bpy.ops.wm.open_mainfile(filepath=MASTER)
m = bpy.data.objects["Mesh_0"]
me = m.data
mat = me.materials[0]
img = None
for nd in mat.node_tree.nodes:
    if nd.type == "BSDF_PRINCIPLED":
        lk = nd.inputs["Base Color"].links
        if lk and lk[0].from_node.type == "TEX_IMAGE":
            img = lk[0].from_node.image
assert img is not None, "no base-colour image"
W, H = img.size
px = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)[:, :, :3]
uv = me.uv_layers.active.data
n = len(me.polygons)
kd = kdtree.KDTree(n)
uvc = np.zeros((n, 2))
for i, p in enumerate(me.polygons):
    kd.insert(m.matrix_world @ p.center, i)
    uvc[i] = np.array([uv[li].uv for li in p.loop_indices]).mean(0)
kd.balance()


def classify(rgb):
    r, g, b = [float(x) for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    v, sat = mx, ((mx - mn) / mx if mx > 1e-6 else 0)
    if mx == mn:
        h = 0
    elif mx == r:
        h = (60 * ((g - b) / (mx - mn))) % 360
    elif mx == g:
        h = 60 * ((b - r) / (mx - mn)) + 120
    else:
        h = 60 * ((r - g) / (mx - mn)) + 240
    if v < 0.22:
        return "dark"
    if sat < 0.30 and v > 0.62:
        return "pale"
    if 35 <= h <= 65 and sat >= 0.40:
        return "gold"
    if 80 <= h <= 175 and sat >= 0.25:
        return "green"
    if 240 <= h <= 330 and sat >= 0.20:
        return "purple"
    return "other"


CLASSES = ("dark", "gold", "green", "pale", "purple", "other")
COL = {"dark": (0.03, 0.03, 0.03), "gold": (0.85, 0.62, 0.1), "green": (0.1, 0.7, 0.2), "pale": (0.95, 0.9, 0.78),
       "purple": (0.45, 0.2, 0.7), "other": (0.9, 0.2, 0.9)}
res = {"schema": "af-cuff-source-census/1", "master_blend": MASTER, "texture": {"name": img.name, "size": [W, H]}, "sides": {}}
rendered = {}
for s, d in pts.items():
    cen, areas, V = d["centres"], d["areas"], d["V"]
    cls, dist = [], []
    for c in cen:
        co, idx, dd = kd.find(Vector(tuple(c - SHIFT)))
        dist.append(dd)
        u, v = uvc[idx]
        x, y = int((u % 1.0) * (W - 1)), int((v % 1.0) * (H - 1))
        cls.append(classify(px[y, x]))
    cls = np.array(cls)
    if float(np.percentile(dist, 95)) > 0.001:
        raise SystemExit("REFUSED: the cuff does not sit on the master surface (p95 %.2f mm); colours would be invented" % (float(np.percentile(dist, 95)) * 1000))
    ctr = V.mean(0)
    w, vec = np.linalg.eigh(np.cov((V - ctr).T))
    axis = vec[:, -1]
    if axis[2] < 0:
        axis = -axis
    t = (cen - ctr) @ axis
    tv = (V - ctr) @ axis
    tmin, tmax = float(tv.min()), float(tv.max())
    u0 = np.cross(axis, [0, 1, 0])
    u0 /= np.linalg.norm(u0)
    u1 = np.cross(axis, u0)
    az = (np.degrees(np.arctan2((cen - ctr) @ u1, (cen - ctr) @ u0)) + 360) % 360
    side = {"vertices": len(V), "faces": len(cen), "axis_length_mm": round((tmax - tmin) * 1000, 2),
            "nearest_master_face_distance_mm_p50_p95_max": [round(float(np.percentile(dist, 50)) * 1000, 4),
                                                            round(float(np.percentile(dist, 95)) * 1000, 4), round(float(max(dist)) * 1000, 4)],
            "colour_area_mm2": {}, "colour_fraction": {}, "colour_axial_extent_mm_p2_p98": {}, "colour_azimuth_deg_hist12": {}}
    tot = float(areas.sum())
    for c in CLASSES:
        sel = cls == c
        a = float(areas[sel].sum())
        side["colour_area_mm2"][c] = round(a * 1e6, 1)
        side["colour_fraction"][c] = round(a / tot, 4)
        if sel.any():
            lo, hi = np.percentile((t[sel] - tmin) * 1000, [2, 98])
            side["colour_axial_extent_mm_p2_p98"][c] = [round(float(lo), 1), round(float(hi), 1)]
        side["colour_azimuth_deg_hist12"][c] = np.histogram(az[sel], bins=12, range=(0, 360), weights=areas[sel] * 1e6)[0].round(0).tolist()
    nb = int(math.ceil((tmax - tmin) * 1000 / 5))
    prof = []
    for b in range(nb):
        sel = ((t - tmin) * 1000 >= b * 5) & ((t - tmin) * 1000 < (b + 1) * 5)
        aa = float(areas[sel].sum()) or 1.0
        row = {"mm": [b * 5, b * 5 + 5]}
        row.update({c: round(float(areas[sel & (cls == c)].sum()) / aa, 3) for c in CLASSES})
        prof.append(row)
    side["axial_colour_profile_5mm"] = prof
    res["sides"][s] = side
    msh = bpy.data.meshes.new("cen_" + s)
    msh.from_pydata([tuple(v) for v in V], [], d["F"])
    msh.update()
    ca = msh.color_attributes.new("c", "FLOAT_COLOR", "CORNER")
    k = 0
    for i, p in enumerate(msh.polygons):
        for li in p.loop_indices:
            ca.data[li].color = (*COL[cls[i]], 1)
    ob = bpy.data.objects.new("cen_" + s, msh)
    bpy.context.scene.collection.objects.link(ob)
    rendered[s] = (ob, ctr, axis, u0, u1, tmax - tmin)
m.hide_render = True
m.hide_viewport = True
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "VERTEX"
sc.render.resolution_x = sc.render.resolution_y = 768
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.55, 0.55, 0.58)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
sc.collection.objects.link(cam)
sc.camera = cam
files = []
for s, (ob, ctr, axis, u0, u1, L) in rendered.items():
    for v in rendered.values():
        v[0].hide_render = v[0] is not ob
    cam.data.ortho_scale = max(L * 1.35, 0.16)
    for name, ang in (("az000", 0), ("az090", 90), ("az180", 180), ("az270", 270)):
        r = math.radians(ang)
        dirv = Vector(tuple(math.cos(r) * u0 + math.sin(r) * u1))
        cam.location = Vector(tuple(ctr)) + dirv * 0.5
        look = Vector(tuple(ctr)) - cam.location
        cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{OUT}/cuff-{s}-{name}.png"
        bpy.ops.render.render(write_still=True)
        files.append(sc.render.filepath)
res["renders"] = files
res["note"] = ("colour classes come from the master base-colour texture sampled at the nearest master face; views are labelled by "
               "azimuth about the principal axis only (no anatomical side assumed)")
json.dump(res, open(f"{OUT}/census.json", "w"), indent=1)
print("CENSUS_DONE")
