"""READ-ONLY feasibility views and outer-surface profile of ONE cuff region, for the source-to-target check.

    blender -b <file.blend> --python lordz_cuff_feasibility_views.py -- <mode> <side> <outdir> [<base_map.png>]

mode "source":    <file.blend> = arm-source.blend; object MeshyCuff_<side>; clay + wireframe (no appearance is read from it).
mode "candidate": <file.blend> = the exact reviewed candidate04 blend; the cuff window of Beeruz_Body about the recorded
                  axis (projection.json); textured with the candidate04 base map, plus clay + wireframe.

Writes <outdir>/<mode>-<side>-{textured,clay,wire}-az{000,090,180,270}.png and <outdir>/<mode>-<side>-profile.json
(outer-surface radius by 1 mm station from the distal rim, mean over 128 azimuths, plus detected raised rings).
Nothing is authored, saved back or mirrored.
"""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MODE, SIDE, OUT = sys.argv[sys.argv.index("--") + 1:sys.argv.index("--") + 4]
BASE = sys.argv[sys.argv.index("--") + 4] if len(sys.argv) > sys.argv.index("--") + 4 else None
# candidate04's recorded left cuff frame (projection.json cuffs[0]); the right is a separate entry, never a mirror
CAND = {"Left": dict(origin=(0.4957, 0.0178, 1.0337), axis=(0.68806, -0.13421, -0.71314), t=0.050, entry=0),
        "Right": dict(origin=(-0.4973, 0.0184, 1.0333), axis=(-0.68806, -0.13998, -0.71203), t=0.050, entry=1)}   # projection.json cuffs[entry]; never mirrored

if MODE == "source":
    ob = bpy.data.objects["MeshyCuff_" + SIDE]
    me = ob.data
    V = np.array([tuple(ob.matrix_world @ v.co) for v in me.vertices])
    F = [tuple(p.vertices) for p in me.polygons]
    ctr = V.mean(0)
    w, vec = np.linalg.eigh(np.cov((V - ctr).T))
    ax = vec[:, -1]
    if ax[2] > 0:
        ax = -ax                                   # points toward the hand (down the hanging arm)
    org = ctr
    for o in bpy.data.objects:
        if o is not ob and o.type == "MESH":
            o.hide_render = True
            o.hide_viewport = True
else:
    cfg = CAND[SIDE]
    ob0 = bpy.data.objects["Beeruz_Body"]
    me0 = ob0.data
    ax = np.array(cfg["axis"])
    ax /= np.linalg.norm(ax)
    org = np.array(cfg["origin"])
    keep = []
    for p in me0.polygons:
        c = np.array(tuple(ob0.matrix_world @ p.center)) - org
        t = float(c @ ax)
        if abs(t) <= cfg["t"] and np.linalg.norm(c - t * ax) < 0.085:
            keep.append(p.index)
    bm = bmesh.new()
    bm.from_mesh(me0)
    bm.faces.ensure_lookup_table()
    drop = [f for f in bm.faces if f.index not in set(keep)]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    sub = bpy.data.meshes.new("cuff_region")
    bm.to_mesh(sub)
    bm.free()
    ob = bpy.data.objects.new("cuff_region", sub)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = ob0.matrix_world.copy()
    me = sub
    V = np.array([tuple(ob.matrix_world @ v.co) for v in me.vertices])
    F = [tuple(p.vertices) for p in me.polygons]
    for o in bpy.data.objects:
        if o is not ob and o.type == "MESH":
            o.hide_render = True
            o.hide_viewport = True
u0 = np.cross(ax, [0, 1, 0])
u0 /= np.linalg.norm(u0)
u1 = np.cross(ax, u0)
# ---- outer-surface profile by ray casting from the axis (same method for source and candidate) ---------------------------
src_obj = ob if MODE == "source" else bpy.data.objects["Beeruz_Body"]
smesh = src_obj.data
smesh.calc_loop_triangles()
verts = [src_obj.matrix_world @ v.co for v in smesh.vertices]
bvh = BVHTree.FromPolygons(verts, [tuple(t.vertices) for t in smesh.loop_triangles])
tv = (V - org) @ ax
tlo, thi = float(tv.min()), float(tv.max())
NPHI = 128
stations = np.arange(tlo + 0.0005, thi, 0.001)
# axis centre per station = centre of the 2-98 percentile box of nearby vertices (robust to the ragged rims)
prof = []
for t in stations:
    m = np.abs(tv - t) < 0.002
    if m.sum() < 8:
        prof.append(None)
        continue
    q = (V[m] - org) - np.outer(tv[m], ax)
    c2 = np.array([np.median(q @ u0), np.median(q @ u1)])
    cen = org + ax * t + u0 * c2[0] + u1 * c2[1]
    rs = []
    for k in range(NPHI):
        ph = 2 * math.pi * (k + 0.5) / NPHI
        d = Vector(tuple(math.cos(ph) * u0 + math.sin(ph) * u1))
        cur, best = Vector(tuple(cen)), None
        for _ in range(6):
            loc, nor, idx, dist = bvh.ray_cast(cur, d, 0.12)
            if loc is None:
                break
            best = loc
            cur = loc + d * 1e-5
        if best is not None:
            rs.append((best - Vector(tuple(cen))).length)
    prof.append(float(np.mean(rs)) * 1000 if len(rs) > NPHI // 2 else None)
# distal rim = the hand end (largest projection toward the hand is thi); station mm measured from that rim, proximally
d_mm = [(thi - t) * 1000 for t in stations]
good = [(d, r) for d, r in zip(d_mm, prof) if r is not None]
D = np.array([g[0] for g in good])
R = np.array([g[1] for g in good])
order = np.argsort(D)
D, R = D[order], R[order]
base = np.convolve(np.pad(R, 12, mode="edge"), np.ones(25) / 25, mode="valid")
rel = R - base
rings = []
i = 0
while i < len(D):
    if rel[i] > 0.3:
        j = i
        while j < len(D) and rel[j] > 0.15:
            j += 1
        k = i + int(np.argmax(rel[i:j]))
        rings.append({"station_mm_from_distal_rim": round(float(D[k]), 1), "relief_mm": round(float(rel[k]), 2), "width_mm": round(float(D[j - 1] - D[i]) + 1, 1)})
        i = j
    else:
        i += 1
json.dump({"mode": MODE, "side": SIDE, "axis_toward_hand": [round(float(x), 5) for x in ax], "extent_mm": round((thi - tlo) * 1000, 1),
           "mean_radius_mm_distal_third": round(float(R[: len(R) // 3].mean()), 2), "mean_radius_mm_proximal_third": round(float(R[-len(R) // 3:].mean()), 2),
           "taper_mm_per_100mm": round(float((R[-len(R) // 3:].mean() - R[: len(R) // 3].mean()) / (D[-len(D) // 3:].mean() - D[: len(D) // 3].mean()) * 100), 2),
           "raised_rings": rings, "profile": {"station_mm": [round(float(x), 1) for x in D[::5]], "radius_mm": [round(float(x), 2) for x in R[::5]]}},
          open(f"{OUT}/{MODE}-{SIDE}-profile.json", "w"), indent=1)
# ---- views -----------------------------------------------------------------------------------------------------------
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = sc.render.resolution_y = 640
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.5, 0.5, 0.52)
sc.display.shading.light = "STUDIO"
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.ortho_scale = max((thi - tlo) * 1.4, 0.16)
sc.collection.objects.link(cam)
sc.camera = cam
ctr = org + ax * (0.5 * (tlo + thi)) if MODE == "candidate" else V.mean(0)
CLASSES = ("dark", "gold", "green", "pale", "purple", "other")
COL = {"dark": (0.03, 0.03, 0.03), "gold": (0.85, 0.62, 0.1), "green": (0.1, 0.7, 0.2), "pale": (0.95, 0.9, 0.78),
       "purple": (0.45, 0.2, 0.7), "other": (0.9, 0.2, 0.9)}


def classify(rgb):
    r, g, b = [float(x) for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    v, sat = mx, ((mx - mn) / mx if mx > 1e-6 else 0)
    h = 0 if mx == mn else ((60 * ((g - b) / (mx - mn))) % 360 if mx == r else (60 * ((b - r) / (mx - mn)) + 120 if mx == g else 60 * ((r - g) / (mx - mn)) + 240))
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


appearance = None
if MODE == "candidate" and BASE:
    img = bpy.data.images.load(BASE)
    img.scale(4096, 4096)
    W, H = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)[:, :, :3]
    uvl = me.uv_layers.active.data
    rng = np.random.default_rng(7)
    tot = {c: 0.0 for c in CLASSES}
    nfaces = 0
    # candidate04's own band limits (projection.json ring_limits, mean over azimuth): distal rim station from the origin, mm toward the hand
    import os
    proj = json.load(open(os.path.join(os.path.dirname(BASE), "projection.json")))
    rl = proj["cuffs"][cfg["entry"]]["ring_limits"]
    rim_distal_mm = float(np.mean(rl["distal_m"])) * 1000
    rim_prox_mm = float(np.mean(rl["proximal_m"])) * 1000
    samples = []                                                  # (class, station mm from the band's distal rim)
    wmat = ob.matrix_world
    for p in me.polygons:
        loops = [np.array(uvl[li].uv) for li in p.loop_indices]
        pv = [np.array(tuple(wmat @ me.vertices[me.loops[li].vertex_index].co)) for li in p.loop_indices]
        for k in range(1, len(loops) - 1):                      # fan triangles; 40 barycentric samples each, area-weighted
            a, b, c = loops[0], loops[k], loops[k + 1]
            A3, B3, C3 = pv[0], pv[k], pv[k + 1]
            area = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
            r1, r2 = rng.random(40), rng.random(40)
            f = r1 + r2 > 1
            r1[f], r2[f] = 1 - r1[f], 1 - r2[f]
            pts = a[None] + r1[:, None] * (b - a)[None] + r2[:, None] * (c - a)[None]
            for q, (u, v) in enumerate(pts):
                cl = classify(px[int((v % 1.0) * (H - 1)), int((u % 1.0) * (W - 1))])
                tot[cl] += (p.area / max(1, len(loops) - 2)) / 40
                p3 = A3 + r1[q] * (B3 - A3) + r2[q] * (C3 - A3)
                samples.append((cl, rim_distal_mm - float((p3 - org) @ ax) * 1000))
        nfaces += 1
    ta = sum(tot.values())
    frac = {c: round(tot[c] / ta, 4) for c in CLASSES}
    mat = bpy.data.materials.new("cand04_base")
    mat.use_nodes = True
    tn = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tn.image = img
    mat.node_tree.nodes.active = tn
    me.materials.clear()
    me.materials.append(mat)
    band_len = rim_distal_mm - rim_prox_mm
    inband = [(c, d) for c, d in samples if 0 <= d <= band_len]
    motif = [d for c, d in inband if c in ("green", "gold") and 9.0 <= d <= band_len - 9.0]     # excludes the 9 mm edge-line zone at each rim
    green = [d for c, d in inband if c == "green"]
    edge = [d for c, d in inband if c == "gold" and (d < 9.0 or d > band_len - 9.0)]
    pct = lambda a, q: round(float(np.percentile(a, q)), 1) if a else None
    appearance = {"band_mm": [0.0, round(band_len, 1)], "band_length_mm": round(band_len, 1),
                  "motif_zone_mm_from_distal_rim_p1_p99": [pct(motif, 1), pct(motif, 99)], "green_gem_zone_mm_p1_p99": [pct(green, 1), pct(green, 99)],
                  "gold_edge_line_samples": len(edge), "base_map": BASE, "sampled_at": [W, H], "faces": nfaces, "samples_per_triangle": 40, "colour_fraction": frac,
                  "note": "the cuff region of the candidate04 body mesh is a coarse mesh (faces above); colour is sampled inside each face's UV triangle, not at one texel"}
    json.dump(appearance, open(f"{OUT}/{MODE}-{SIDE}-appearance.json", "w"), indent=1)
variants = [("clay", "SINGLE", "SOLID")] + ([("textured", "TEXTURE", "SOLID")] if MODE == "candidate" and BASE else []) + [("wire", "SINGLE", "WIRE")]
for vname, ctype, dtype in variants:
    sc.display.shading.color_type = ctype
    sc.display.shading.single_color = (0.62, 0.62, 0.64)
    for md in list(ob.modifiers):
        ob.modifiers.remove(md)
    if dtype == "WIRE":
        wm = ob.modifiers.new("wire", "WIREFRAME")
        wm.thickness = 0.00025
        wm.use_replace = True
    for name, ang in (("az000", 0), ("az090", 90), ("az180", 180), ("az270", 270)):
        r = math.radians(ang)
        dv = Vector(tuple(math.cos(r) * u0 + math.sin(r) * u1))
        cam.location = Vector(tuple(ctr)) + dv * 0.5
        look = Vector(tuple(ctr)) - cam.location
        cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{OUT}/{MODE}-{SIDE}-{vname}-{name}.png"
        bpy.ops.render.render(write_still=True)
print("VIEWS_DONE")
