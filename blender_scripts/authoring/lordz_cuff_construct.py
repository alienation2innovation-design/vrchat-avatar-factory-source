"""SINGLE BLENDER WRITER: a CLEAN, CLOSED, CONSTRUCTED left cuff from a design reference - the Meshy cuff is the SHAPE and PLACEMENT REFERENCE only, none of its torn shell is used.

    blender -b <approved body + armature blend> --python lordz_cuff_construct.py -- <spec.json>

spec: {"out": <blend>, "check_out": <blend with one joined cuff object>, "frame": {origin_mm, axis, h, k}, "rim_station_mm": -67.3, "length_mm": 80, "clearance_mm": 1.0, "wall_mm": 3.0,
       "rings": [{"from_rim_mm": 4.0, "width_mm": 3.5, "height_mm": 0.75}, ...], "emblem": {"azimuths_deg": [...], "from_rim_mm": 40.75, "height_mm": 34.0, "raise_mm": 1.2},
       "materials": {"black_cloth": [r,g,b], "gold": [...], "emerald": [...]}, "remove_prefixes": [...]}

Objects written (each its own owned object, rigid <Side>LowerArm weights + Armature modifier, real material slots from the shared proposal - flat colours, NO texture, NO decal):
  Garment_Cuff_Left        a closed quad-grid tube: inner surface = the exact approved skin + clearance, outer = a constant wall off it, ROLLED half-round rims at both ends (continuous modeled rims),
                           gold rim zones, cylindrical UVs.  Its silhouette is the arm's own taper at a constant stand-off, which the Meshy sheet measured to BE its silhouette.
  Trim_Cuff_Left_Rings     closed lofted gold ring bands at the Meshy sheet's measured stations and widths (stations measured from the distal rim).
  Ornament_Cuff_Left_Emblem  the Astral Diamond emblem, repeated around the cuff: faceted emerald diamond, thin gold bezel, two gold crescents, two round emerald side gems, gold dots - all modeled
                           geometry, wrapped onto the outer surface and embedded 0.5 mm so it cannot float.
All distances are millimetres in the placement frame (station 0 = the foot of the wrist joint, negative = proximal).  Writes <out>, <check_out> and <out>.construct.json.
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
SIDE = "Left"
NA = int(SPEC.get("angles", 96))
STEP = float(SPEC.get("station_step_mm", 2.5))
FR = SPEC["frame"]
org, ax, hh, kk = (np.array(FR[x], float) for x in ("origin_mm", "axis", "h", "k"))
L = float(SPEC["length_mm"])
CL = float(SPEC.get("clearance_mm", 1.0))
WALL = float(SPEC.get("wall_mm", 3.0))
RIM = float(SPEC["rim_station_mm"])                      # the CAP: the farthest distal station any sector may reach (the Meshy-relative station)
RIM_SECTORS = SPEC.get("rim_sector_mm")                  # optional per-sector contour (72 values, absolute stations, each <= RIM): the contoured opening
MAT = SPEC["materials"]
body = bpy.data.objects["Beeruz_Body"]
arm = bpy.data.objects["Beeruz_Armature"]
for o in list(bpy.data.objects):
    if o.name.startswith(tuple(SPEC.get("remove_prefixes", ("Garment_Cuff_", "Trim_Cuff_", "Ornament_Cuff_", "Garment_Wrap_", "Cuff_FitEnvelope_", "Cuff_Meshy_Fit_", "NEGCTRL_", "TARGET_", "LABEL_")))):
        bpy.data.objects.remove(o, do_unlink=True)

# ---- skin radius field about the frame (exact approved skin, ray profile) -----------------------------------------------------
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
ang = (np.arange(NA) + 0.5) * 2 * math.pi / NA - math.pi
if RIM_SECTORS:
    sec_pos = (ang + math.pi) / (2 * math.pi) * 72 - 0.5
    rim_j = np.minimum(np.interp(sec_pos, np.arange(72), np.array(RIM_SECTORS, float), period=72), RIM)
else:
    rim_j = np.full(NA, RIM)
s_lo, s_hi = RIM - L - 8.0, RIM + 8.0
s_all = np.arange(s_lo, s_hi, 1.0)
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
for _ in range(60):
    bad = np.isnan(Rf)
    if not bad.any():
        break
    p = np.pad(Rf, ((1, 1), (0, 0)), mode="edge")
    nb = np.stack([np.roll(p, 1, 1)[1:-1], np.roll(p, -1, 1)[1:-1], p[:-2], p[2:]])
    Rf = np.where(bad, np.nanmean(nb, axis=0), Rf)
k1 = np.exp(-0.5 * (np.arange(-4, 5) / 1.8) ** 2)
k1 /= k1.sum()
Rs = np.stack([np.convolve(np.pad(Rf[:, j], (4, 4), mode="edge"), k1, mode="valid") for j in range(NA)], 1)
k2 = np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2)
k2 /= k2.sum()
Rs = np.stack([np.convolve(np.pad(Rs[i], (3, 3), mode="wrap"), k2, mode="valid") for i in range(len(s_all))], 0)
Rs = np.maximum(Rs, Rf)


def skin_r(s, j):
    return float(np.interp(s, s_all, Rs[:, j]))


def dirv(a):
    return math.cos(a) * hh + math.sin(a) * kk


def material(name, color, metallic=0.0, rough=0.5, emit=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = (*color, 1)
    return m


M_BLACK = material("cuff_black_cloth", MAT["black_cloth"], 0.0, 0.55)
M_GOLD = material("cuff_gold_metal", MAT["gold"], 1.0, 0.28)
M_EMER = material("cuff_emerald_gem", MAT["emerald"], 0.0, 0.08, 0.45)


def finish(ob, mats):
    for m in mats:
        ob.data.materials.append(m)
    for p in ob.data.polygons:
        p.use_smooth = True
    vg = ob.vertex_groups.new(name=f"{SIDE}LowerArm")
    vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
    md = ob.modifiers.new("Armature", "ARMATURE")
    md.object = arm


# ---- 1. the base: closed quad-grid tube with rolled rims -----------------------------------------------------------------------
RS = 6
NS = max(8, int(round(L / STEP)))
verts, faces, fmat = [], [], []
prof_len = None
GOLD_ZONE = 3.5                                          # mm of wall at each end that reads as the gold edge rim
zone_flags = None
for j in range(NA):
    s_dist = float(rim_j[j]) - WALL / 2.0                 # the distal edge follows the contour; the proximal edge is straight
    s_prox = RIM - L + WALL / 2.0
    pts = []
    flag = []
    for t in np.linspace(0.0, 1.0, NS + 1):
        s = s_prox + t * (s_dist - s_prox)
        pts.append((s, skin_r(s, j) + CL))
        flag.append(1 if (s - s_prox < GOLD_ZONE or s_dist - s < GOLD_ZONE) else 0)
    for kidx in range(1, RS):
        a = math.pi * kidx / RS
        f = (1 - math.cos(a)) / 2
        pts.append((s_dist + math.sin(a) * WALL / 2.0, skin_r(s_dist, j) + CL + f * WALL))
        flag.append(1)
    for t in np.linspace(1.0, 0.0, NS + 1):
        s = s_prox + t * (s_dist - s_prox)
        pts.append((s, skin_r(s, j) + CL + WALL))
        flag.append(1 if (s - s_prox < GOLD_ZONE or s_dist - s < GOLD_ZONE) else 0)
    for kidx in range(1, RS):
        a = math.pi * kidx / RS
        f = (1 - math.cos(a)) / 2
        pts.append((s_prox - math.sin(a) * WALL / 2.0, skin_r(s_prox, j) + CL + WALL - f * WALL))
        flag.append(1)
    prof_len = len(pts)
    zone_flags = flag
    for s, r in pts:
        verts.append(tuple((org + ax * s + r * dirv(ang[j])) / 1000.0))
for j in range(NA):
    j2 = (j + 1) % NA
    for i in range(prof_len):
        i2 = (i + 1) % prof_len
        faces.append((j * prof_len + i, j2 * prof_len + i, j2 * prof_len + i2, j * prof_len + i2))
        fmat.append(1 if (zone_flags[i] and zone_flags[i2]) else 0)
mesh = bpy.data.meshes.new(f"Garment_Cuff_{SIDE}")
mesh.from_pydata(verts, [], faces)
mesh.update()
for p, mi in zip(mesh.polygons, fmat):
    p.material_index = mi
bm = bmesh.new()
bm.from_mesh(mesh)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
uvl = bm.loops.layers.uv.new("UVMap")
span = L + WALL
for f in bm.faces:
    for lp in f.loops:
        vi = lp.vert.index
        j = vi // prof_len
        s_rel = (np.dot(np.array(lp.vert.co) * 1000.0 - org, ax) - (RIM - L)) / span
        lp[uvl].uv = ((j / NA), float(s_rel))
bm.to_mesh(mesh)
bm.free()
base = bpy.data.objects.new(mesh.name, mesh)
bpy.context.scene.collection.objects.link(base)
finish(base, [M_BLACK, M_GOLD])
base["af_role"] = "CONSTRUCTED CLEAN CUFF BASE (closed, rolled rims, wall thickness) - Meshy cuff used as shape/placement reference only"
bpy.context.view_layer.update()
dgb = bpy.context.evaluated_depsgraph_get()
bm_eval = base.evaluated_get(dgb).to_mesh()
Vb = [base.matrix_world @ v.co for v in bm_eval.vertices]
bm_eval.calc_loop_triangles()
base_bvh = BVHTree.FromPolygons(Vb, [tuple(t.vertices) for t in bm_eval.loop_triangles])
base.evaluated_get(dgb).to_mesh_clear()


def outer_hit(theta, s):
    """The outer surface point and normal of the base at angle theta, station s (ray from the axis outward)."""
    c = Vector(tuple((org + ax * s) / 1000.0))
    d = Vector(tuple(dirv(theta)))
    best = None
    pos, left = c, 0.2
    for _ in range(8):
        loc, nor, idx, dist = base_bvh.ray_cast(pos, d, left)
        if loc is None:
            break
        best = (loc, nor)                              # keep the OUTERMOST hit (the last along the ray)
        pos = loc + d * 1e-5
        left -= dist + 1e-5
    return best


def wrap_point(theta0, s0, t_mm, u_mm, z_mm, rc):
    """(t,u,z) in mm on the emblem plane -> world metres on the outer surface: t along the circumference, u toward the PROXIMAL end, z along the surface normal."""
    th = theta0 + (t_mm / rc)
    s = s0 - u_mm
    h = outer_hit(th, s)
    loc, nor = h
    return Vector(loc) + Vector(nor).normalized() * (z_mm / 1000.0)


# ---- 2. rings ------------------------------------------------------------------------------------------------------------------
def build_ring(name, sc_by_angle, width, height, mats, mat_index):
    """A closed lofted band: a half-ellipse arc (width along the arm, height proud of the outer surface) closed by an embedded chord, swept round all NA angles."""
    NP = 8
    V3, F3 = [], []
    for j in range(NA):
        for q in range(NP):
            a = math.pi * q / (NP - 1)
            s = float(sc_by_angle[j]) + math.cos(a) * width / 2.0
            r = skin_r(s, j) + CL + WALL + math.sin(a) * height - 0.25      # embedded 0.25 mm at both ends of the arc
            V3.append(tuple((org + ax * s + r * dirv(ang[j])) / 1000.0))
    for j in range(NA):
        j2 = (j + 1) % NA
        for i in range(NP):
            i2 = (i + 1) % NP
            F3.append((j * NP + i, j2 * NP + i, j2 * NP + i2, j * NP + i2))
    mesh_r = bpy.data.meshes.new(name)
    mesh_r.from_pydata(V3, [], F3)
    mesh_r.update()
    bmr = bmesh.new()
    bmr.from_mesh(mesh_r)
    bmesh.ops.recalc_face_normals(bmr, faces=bmr.faces)
    bmr.to_mesh(mesh_r)
    bmr.free()
    ob = bpy.data.objects.new(name, mesh_r)
    bpy.context.scene.collection.objects.link(ob)
    finish(ob, mats)
    for p_ in ob.data.polygons:
        p_.material_index = mat_index
    return ob


ring_objs = []
prev_sc = None
for idx, rg in enumerate(SPEC["rings"]):
    nominal = RIM - rg["from_rim_mm"]                                             # the Meshy sheet's measured station from the (cap) rim
    if idx == 0:
        sc = np.minimum(nominal, rim_j - rg["from_rim_mm"])                       # the first ring is the gold edge trim: it FOLLOWS the contoured rim
    else:
        sc = np.minimum(nominal, prev_sc - 12.0)                                  # later rings keep the Meshy order and a minimum spacing, sliding proximally under a notch
    prev_sc = sc
    ring_objs.append(build_ring(f"Trim_Cuff_{SIDE}_Ring{idx + 1}", sc, rg["width_mm"], rg["height_mm"], [M_GOLD], 0))

# ---- 3. the Astral Diamond emblem as modeled geometry ----------------------------------------------------------------------------
K = SPEC["emblem"]["height_mm"] / 285.0                  # art px -> mm (the art motif is about 285 px tall)
RAISE = float(SPEC["emblem"].get("raise_mm", 1.2))
EMBED = 0.5
s_center_nominal = RIM - float(SPEC["emblem"]["from_rim_mm"])


def circ_pts(cx, cy, r, n=14):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def resample(poly, maxseg):
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        seg = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / maxseg)))
        for q in range(seg):
            f = q / seg
            out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
    return out


def prism_bm(bm, poly2d, z0, z1, segmm=1.6):
    """A closed solid: flat top at z1 and bottom at z0 over the resampled polygon, vertical walls.  The caps are small (a crescent is about 1.4 mm wide), so flat caps follow the wrapped surface."""
    poly = resample(poly2d, segmm)
    vb = [bm.verts.new((x, y, z0)) for x, y in poly]
    vt = [bm.verts.new((x, y, z1)) for x, y in poly]
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((vb[i], vb[j], vt[j], vt[i]))
    top = bm.faces.new(vt)
    bot = bm.faces.new(list(reversed(vb)))
    bmesh.ops.triangulate(bm, faces=[top, bot], quad_method="BEAUTY", ngon_method="BEAUTY")


def dome_bm(bm, cx, cy, r, z0, z1, n=10, rings=4):
    base_ring = [bm.verts.new((cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n), z0)) for i in range(n)]
    prev = base_ring
    for q in range(1, rings):
        a = (math.pi / 2) * q / rings
        rr = r * math.cos(a)
        zz = z0 + (z1 - z0) * math.sin(a)
        cur = [bm.verts.new((cx + rr * math.cos(2 * math.pi * i / n), cy + rr * math.sin(2 * math.pi * i / n), zz)) for i in range(n)]
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((prev[i], prev[j], cur[j], cur[i]))
        prev = cur
    apex = bm.verts.new((cx, cy, z1))
    for i in range(n):
        bm.faces.new((prev[i], prev[(i + 1) % n], apex))
    bm.faces.new(list(reversed(base_ring)))


def crescent_poly(side, n=16):
    """A gold crescent '(' / ')': outer arc radius 107 px about the motif centre, tips at +-68 degrees (near the diamond's height), thickness 17 px at the middle tapering to the tips."""
    pts_o, pts_i = [], []
    lim = math.radians(70)
    for i in range(n + 1):
        a = math.radians(-68 + 136 * i / n)
        thick = 17.0 * max(0.0, 1.0 - abs(a) / lim)
        pts_o.append((side * 107 * math.cos(a) * K, 107 * math.sin(a) * K))
        pts_i.append((side * (107 * math.cos(a) - thick) * K, 107 * math.sin(a) * K))
    return pts_o + list(reversed(pts_i))


def faceted_gem_bm(bm, hw, hh_, z0, z1):
    """An elongated faceted diamond (closed): base rhombus plus edge midpoints, a short ridge on top, ten facets and a base cap."""
    c = [(0, -hh_), (hw, 0), (0, hh_), (-hw, 0)]
    ring = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        ring.append(bm.verts.new((a[0], a[1], z0)))
        ring.append(bm.verts.new(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z0 + (z1 - z0) * 0.30)))
    c0, m01, c1, m12, c2, m23, c3, m30 = ring
    rt = bm.verts.new((0, -hh_ * 0.42, z1))
    rb = bm.verts.new((0, hh_ * 0.42, z1))
    bm.faces.new((m30, c0, m01, rt))
    bm.faces.new((rt, m01, c1, m12, rb))
    bm.faces.new((m12, c2, m23, rb))
    bm.faces.new((rb, m23, c3, m30, rt))
    bm.faces.new(list(reversed(ring)))


def emblem_geometry():
    """Returns (gold_bm, gem_bm) in the emblem (t,u,z) frame, mm."""
    gold, gem = bmesh.new(), bmesh.new()
    # thin gold bezel around the diamond: a rhombus ring (outer 98x50 px half-axes, inner 86x40) as a solid wall
    ho, wo, hi, wi = 98 * K, 50 * K, 86 * K, 40 * K
    outer = [(0, -ho), (wo, 0), (0, ho), (-wo, 0)]
    inner = [(0, -hi), (wi, 0), (0, hi), (-wi, 0)]
    o = resample(outer, 1.6)
    i_ = resample(inner, 1.6)
    # ring = a closed band between inner and outer outlines: build as quads between matched-count loops
    n = min(len(o), len(i_))
    o = [o[int(q * len(o) / n)] for q in range(n)]
    i_ = [i_[int(q * len(i_) / n)] for q in range(n)]
    for z0, z1, rev in ((-EMBED, RAISE, False),):
        vo_b = [gold.verts.new((x, y, z0)) for x, y in o]
        vo_t = [gold.verts.new((x, y, z1)) for x, y in o]
        vi_b = [gold.verts.new((x, y, z0)) for x, y in i_]
        vi_t = [gold.verts.new((x, y, z1)) for x, y in i_]
        for q in range(n):
            r = (q + 1) % n
            gold.faces.new((vo_b[q], vo_b[r], vo_t[r], vo_t[q]))          # outer wall
            gold.faces.new((vi_b[r], vi_b[q], vi_t[q], vi_t[r]))          # inner wall
            gold.faces.new((vo_t[q], vo_t[r], vi_t[r], vi_t[q]))          # top
            gold.faces.new((vo_b[r], vo_b[q], vi_b[q], vi_b[r]))          # bottom
    # crescents
    for sd in (-1, 1):
        prism_bm(gold, crescent_poly(sd), -EMBED, RAISE * 0.9, 1.4)
    # gold dots above and below (large nearer the diamond, small farther), as short domes
    for (uy, rr) in ((-138, 10), (-168, 7), (138, 10), (168, 7)):
        dome_bm(gold, 0.0, uy * K, rr * K, -EMBED, RAISE * 0.9)
    # side gems (round emerald) in the crescents' hollows
    for sd in (-1, 1):
        dome_bm(gem, sd * 88 * K, 0.0, 14 * K, -EMBED, RAISE * 1.5, n=12, rings=4)
    # the faceted emerald diamond inside the bezel
    faceted_gem_bm(gem, wi * 0.92, hi * 0.94, -EMBED, RAISE * 2.0)
    return gold, gem


def place(bm_src, theta0, s0, rc, name, mat, parent_ob=None):
    bm2 = bm_src.copy()
    for v in bm2.verts:
        w = wrap_point(theta0, s0, v.co.x, v.co.y, v.co.z, rc)
        v.co = Vector(w)
    return bm2


gold_src, gem_src = emblem_geometry()
rc0 = np.mean([skin_r(s_center_nominal, j) for j in range(NA)]) + CL + WALL
gold_total, gem_total = bmesh.new(), bmesh.new()
emblem_centres = []
for az in SPEC["emblem"]["azimuths_deg"]:
    th0 = math.radians(az)
    near = [j for j in range(NA) if abs((ang[j] - th0 + math.pi) % (2 * math.pi) - math.pi) < math.radians(22)]
    s_center = min(s_center_nominal, float(min(rim_j[j] for j in near)) - 23.0)    # keep the whole emblem clear of the contoured edge
    s_center = max(s_center, RIM - L + 22.0)
    emblem_centres.append(round(s_center, 2))
    for src, tot in ((gold_src, gold_total), (gem_src, gem_total)):
        w = place(src, th0, s_center, rc0, "", None)
        tmp = bpy.data.meshes.new("tmp")
        w.to_mesh(tmp)
        w.free()
        tot.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
for tot in (gold_total, gem_total):
    bmesh.ops.recalc_face_normals(tot, faces=tot.faces)
    bmesh.ops.remove_doubles(tot, verts=tot.verts, dist=1e-6)
gold_mesh = bpy.data.meshes.new(f"Trim_Cuff_{SIDE}_Emblem_Gold")
gold_total.to_mesh(gold_mesh)
gem_mesh = bpy.data.meshes.new(f"Ornament_Cuff_{SIDE}_Emblem_Gems")
gem_total.to_mesh(gem_mesh)
gold_ob = bpy.data.objects.new(gold_mesh.name, gold_mesh)
gem_ob = bpy.data.objects.new(gem_mesh.name, gem_mesh)
for ob, mat in ((gold_ob, M_GOLD), (gem_ob, M_EMER)):
    bpy.context.scene.collection.objects.link(ob)
    finish(ob, [mat])
gold_total.free()
gem_total.free()
owned = [base] + ring_objs + [gold_ob, gem_ob]
for ob in owned:
    ob["af_owner"] = "cuff_left"
    ob["af_construction"] = "constructed from the approved design reference (Astral Diamond) and the Meshy cuff as shape/placement reference; NOT the Meshy shell"

# ---- the check copy: every owned object joined into ONE object, as the hand check wants one cuff -----------------------------
bpy.ops.object.select_all(action="DESELECT")
dups = []
for ob in owned:
    d = ob.copy()
    d.data = ob.data.copy()
    bpy.context.scene.collection.objects.link(d)
    dups.append(d)
for d in dups:
    d.select_set(True)
bpy.context.view_layer.objects.active = dups[0]
bpy.ops.object.join()
joined = bpy.context.view_layer.objects.active
joined.name = f"Garment_Cuff_{SIDE}_CHECK"
tri_counts = {ob.name: sum(len(p.vertices) - 2 for p in ob.data.polygons) for ob in owned}
report = {"objects": tri_counts, "triangles_total": sum(tri_counts.values()), "rim_station_mm": RIM, "length_mm": L, "proximal_station_mm": RIM - L, "wall_mm": WALL, "clearance_mm": CL,
          "angles": NA, "station_step_mm": STEP, "emblem_azimuths_deg": SPEC["emblem"]["azimuths_deg"], "emblem_center_stations_mm": emblem_centres, "rim_contour_min_max_mm": [round(float(rim_j.min()), 2), round(float(rim_j.max()), 2)],
          "skin_radius_mm_p5_p50_p95": [round(float(np.percentile(Rs, q)), 1) for q in (5, 50, 95)]}
# the full construction file first (the joined check copy is hidden), then a check file holding only the joined object
joined.hide_viewport = True
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='lordz_cuff_construct')
joined.hide_viewport = False
for ob in owned:
    bpy.data.objects.remove(ob, do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath=SPEC["check_out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["check_out"]), stage='lordz_cuff_construct')
json.dump(report, open(SPEC["out"] + ".construct.json", "w"), indent=1)
print("CONSTRUCT_DONE", json.dumps(report))
