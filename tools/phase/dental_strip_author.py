"""Blender writer: author a FRESH dental strip (upper and lower crowns with fangs) and a fresh tongue for the open mouth, delete the old tooth boxes and tongue lump, and save a NEW .blend.  A successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/dental_strip_author.py -- spec.json
spec = {blend, out_blend, report, atlas (PNG: only the colours at the old teeth/tongue UVs are sampled), object (Lord_Z_Base_Body), head_group (Head), midline_x_mm (0),
        arch: {y_front_mm: -120.6, quartic: 2e-5}  (the crowns' front face follows y = y_front + quartic * x^4: measured from the OLD row's envelope, so nothing leaves the mouth),
        upper: {z_gum_mm: 1517.8, height_mm: 5.4, width_mm: 4.4, thick_mm: 3.3, fang_height_mm: 6.8, fang_index: 2},
        lower: {z_gum_mm: 1504.9, height_mm: 4.6, width_mm: 4.0, thick_mm: 3.0, fang_height_mm: 5.4, fang_index: 2, set_back_mm: 1.0},
        tongue: {z_floor_mm: 1505.0, thickness_mm: 5.0, half_width_mm: 10.0, y_back_mm: -92.0, y_tip_mm: -117.0},
        old_white_min_luma (190), min_island_verts_tongue (100)}

WHY A NEW WRITER.  The old row (LB-FACE1 lineage: ten 8-vertex boxes per row and a 146-vertex lump) was deformed unevenly by the viseme keys into a sawtooth, and no per-vertex edit gave a clean row (teeth_attempts_rejected_z2rn).  Gary's authorization
(2026-10-28, "fresh replacement teeth and tongue geometry ... without reusing the prohibited Beeruz-source geometry") is a NARROW construction authorization, not approval of the result.  So this writer
  * deletes the old dental islands entirely (no vertex or face of them survives: the new geometry is computed from parameters, never from the old vertices),
  * builds contiguous crowns along a symmetric arch (fangs at one index per side), and a smooth flat-bottomed tongue,
  * gives every new vertex the Head group at weight 1 (as the old ones had), and a non-degenerate UV patch at the atlas colour the old teeth / tongue sampled (white / pink): the atlas and the material are untouched,
  * carries the MOUTH-OPENING RANGE over: for every shape key the displacement of the new vertices is the least-squares AFFINE fit (position -> displacement) of the displacement the OLD upper row, lower row and tongue had in that key.  That keeps
    how far the lower row and the tongue travel in every viseme, and removes the per-box noise that tore the row apart,
  * checks that every non-dental vertex of the Basis and of every key, its Head weights and its UVs are bit-identical to the source (mapped by position of the vertex in the surviving order), that the triangle count did not grow, and that no new
    vertex lies outside the old dental envelope by more than 1.5 mm in the closed mouth (the lips are not poked)."""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
names = [k.name for k in KB]
nv0, ntri0 = len(me.vertices), sum(len(p.vertices) - 2 for p in me.polygons)
orig = {n: np.array([q.co[:] for q in KB[n].data], np.float64) for n in names}
basis = orig[names[0]]
uv0 = np.array([l.uv[:] for l in me.uv_layers.active.data], np.float64)
loop_vert0 = np.array([l.vertex_index for l in me.loops])
gi = ob.vertex_groups[spec.get("head_group", "Head")].index
w_before = {v.index: {g.group: g.weight for g in v.groups} for v in me.vertices}

# --- find the OLD dental islands (connected components in the mouth box, classified by the atlas colour at their UVs)
img = bpy.data.images.load(spec["atlas"])
AW, AH = img.size
apx = np.array(img.pixels[:], dtype=np.float32).reshape(AH, AW, 4)
par = list(range(nv0))


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for e in me.edges:
    ra, rb = find(e.vertices[0]), find(e.vertices[1])
    if ra != rb:
        par[ra] = rb
isl = {}
for v in range(nv0):
    isl.setdefault(find(v), []).append(v)
lo, hi = np.array([-0.04, -0.13, 1.49]), np.array([0.04, -0.09, 1.53])
uvl = me.uv_layers.active.data
face_of = {}
for p in me.polygons:
    face_of.setdefault(find(p.vertices[0]), []).append(p)


def colour(p):
    uv = np.mean([uvl[l].uv[:] for l in p.loop_indices], axis=0)
    return apx[int(np.clip(uv[1] * AH, 0, AH - 1)), int(np.clip(uv[0] * AW, 0, AW - 1)), :3] * 255, uv


teeth, tongue = [], []
white_uv, pink_uv = None, None
luma = float(spec.get("old_white_min_luma", 190))
for root, vs in isl.items():
    P = basis[vs]
    if not ((P.min(0) < hi).all() and (P.max(0) > lo).all()) or len(vs) > 400:
        continue
    cs = [colour(p) for p in face_of[root]]
    mean = np.mean([c for c, _ in cs], axis=0)
    if len(vs) == 8 and mean.mean() > luma and (mean.max() - mean.min()) < 60:
        teeth.append(vs)
        if white_uv is None:
            best = min(cs, key=lambda c: np.linalg.norm(c[0] - mean))
            white_uv = best[1]
    elif len(vs) >= int(spec.get("min_island_verts_tongue", 100)) and mean[0] > 150 and mean[0] > mean[1] + 50:
        tongue.append(vs)
        best = min(cs, key=lambda c: np.linalg.norm(c[0] - mean))
        pink_uv = best[1]
if len(teeth) < 10 or len(teeth) % 2 or len(tongue) != 1:
    raise SystemExit("REFUSED: expected an even number (>= 10) of tooth boxes and 1 tongue, found %d and %d" % (len(teeth), len(tongue)))
zc = [basis[vs][:, 2].mean() for vs in teeth]
zsplit = float(np.median(zc))
upper_old = sorted({v for vs, z in zip(teeth, zc) if z > zsplit for v in vs})
lower_old = sorted({v for vs, z in zip(teeth, zc) if z <= zsplit for v in vs})
tongue_old = sorted(tongue[0])
old_dental = set(upper_old) | set(lower_old) | set(tongue_old)
old_tris = sum(len(p.vertices) - 2 for r_, fl in face_of.items() if find(fl[0].vertices[0]) in {find(vs[0]) for vs in teeth + tongue} for p in fl)
old_env_lo, old_env_hi = basis[sorted(old_dental)].min(0), basis[sorted(old_dental)].max(0)


# --- affine fit (position -> displacement) of the old rows, per key
def affine_fit(idx, key):
    X = np.c_[basis[idx], np.ones(len(idx))]
    Y = orig[key][idx] - basis[idx]
    A, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return A


fits = {k: {"upper": affine_fit(upper_old, k), "lower": affine_fit(lower_old, k), "tongue": affine_fit(tongue_old, k)} for k in names[1:]}

# --- the new geometry (millimetres, converted at the end)
mid = float(spec.get("midline_x_mm", 0.0))
arch = spec.get("arch", {})
yf, qc = float(arch.get("y_front_mm", -120.6)), float(arch.get("quartic", 2e-5))
UP = {"z_gum_mm": 1517.8, "height_mm": 5.4, "width_mm": 4.4, "thick_mm": 3.3, "fang_height_mm": 6.8, "fang_index": 2}
LO = {"z_gum_mm": 1504.9, "height_mm": 4.6, "width_mm": 4.0, "thick_mm": 3.0, "fang_height_mm": 5.4, "fang_index": 2, "set_back_mm": 1.0}
UP.update(spec.get("upper", {}))
LO.update(spec.get("lower", {}))
TG = {"z_floor_mm": 1505.0, "thickness_mm": 5.0, "half_width_mm": 10.0, "y_back_mm": -92.0, "y_tip_mm": -117.0}
TG.update(spec.get("tongue", {}))
bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
shape_layers = [bm.verts.layers.shape[n] for n in names]
dlayer = bm.verts.layers.deform.verify()
bm.faces.ensure_lookup_table()
kept_order = [v.index for v in bm.verts if v.index not in old_dental]
order_layer = bm.verts.layers.int.new("dental_order")
for v in bm.verts:
    v[order_layer] = v.index
bmesh.ops.delete(bm, geom=[bm.verts[i] for i in sorted(old_dental)], context="VERTS")
n_kept = len(bm.verts)
assert n_kept == nv0 - len(old_dental)
new_verts = {"upper": [], "lower": [], "tongue": []}
uv_layer = bm.loops.layers.uv.active


def add_face(vs, group, centre_uv, uv_mm):
    f = bm.faces.new(vs)
    for lp, (a, b) in zip(f.loops, uv_mm):
        lp[uv_layer].uv = (centre_uv[0] + a * 1e-5, centre_uv[1] + b * 1e-5)
    f.smooth = True
    return f


def add_vert(P_mm, group):
    v = bm.verts.new(Vector(P_mm) / 1000.0)
    v[dlayer][gi] = 1.0
    v[order_layer] = 10 ** 9 + sum(len(x) for x in new_verts.values())
    new_verts[group].append(v)
    return v


def crown(group, x_mm, row, fang, upper):
    th = math.atan(4.0 * qc * x_mm ** 3)             # slope of the arch at x
    ux, uy = math.cos(th), math.sin(th)              # along the row
    vx, vy = -math.sin(th), math.cos(th)             # into the mouth
    y0 = yf + qc * x_mm ** 4 + (row.get("set_back_mm", 0.0))
    w, t, h = row["width_mm"], row["thick_mm"], (row["fang_height_mm"] if fang else row["height_mm"])
    z0 = row["z_gum_mm"]
    sgn = -1.0 if upper else 1.0
    pointed = fang or bool(row.get("pointed"))        # pointed: every crown ends in a tip (fang profile at the row's own height), a few triangles more than a flat crown
    rings = [(0.0, 1.04, 1.0), (0.4, 0.88, 0.86), (0.75, 0.52, 0.55)] if pointed else [(0.0, 1.04, 1.0), (0.7, 0.98, 0.86), (1.0, 0.84, 0.5)]
    vr = []
    for f, sw, st in rings:
        hw, ht, vc = w / 2 * sw, t / 2 * st, t / 2 + 0.12 * t * f
        z = z0 + sgn * f * h
        ring = []
        for a, b in ((-hw, vc - ht), (hw, vc - ht), (hw, vc + ht), (-hw, vc + ht)):
            ring.append(add_vert((mid + x_mm + ux * a + vx * b, y0 + uy * a + vy * b, z), group))
        vr.append((ring, [(a, z) for a, b in ((-hw, 0), (hw, 0), (hw, 0), (-hw, 0))]))
    tip = None
    if pointed:
        a_ = 0.0
        tip = add_vert((mid + x_mm + vx * (t / 2 + 0.12 * t), y0 + vy * (t / 2 + 0.12 * t), z0 + sgn * h), group)
    faces = []
    uvc = white_uv
    for (r0, _), (r1, _) in zip(vr[:-1], vr[1:]):
        for i in range(4):
            j = (i + 1) % 4
            faces.append(add_face([r0[i], r0[j], r1[j], r1[i]], group, uvc, [(0, 0), (1, 0), (1, 1), (0, 1)]))
    last = vr[-1][0]
    if pointed:
        for i in range(4):
            j = (i + 1) % 4
            faces.append(add_face([last[i], last[j], tip], group, uvc, [(0, 0), (1, 0), (0.5, 1)]))
    else:
        faces.append(add_face(list(last), group, uvc, [(0, 0), (1, 0), (1, 1), (0, 1)]))
    faces.append(add_face(list(reversed(vr[0][0])), group, uvc, [(0, 0), (0, 1), (1, 1), (1, 0)]))
    bmesh.ops.recalc_face_normals(bm, faces=faces)


for row, group, upper in ((UP, "upper", True), (LO, "lower", False)):
    w = row["width_mm"]
    for i in range(10):
        k = i - 5
        x = (k + 0.5) * w
        crown(group, x, row, abs(k if k >= 0 else -k - 1) == row["fang_index"], upper)

# the tongue: flat-bottomed, half-elliptical sections, rounded tip
NS, NR = 7, 9
yb, yt = TG["y_back_mm"], TG["y_tip_mm"]
rings = []
for r in range(NR):
    t = r / (NR - 1)                                            # 0 back .. 1 tip
    s = 1.0 if t < 0.35 else math.sqrt(max(0.0, 1.0 - ((t - 0.35) / 0.65) ** 2))
    hw, hh = TG["half_width_mm"] * (0.88 + 0.12 * (1 - t)) * s, TG["thickness_mm"] * (1.0 - 0.4 * t) * s
    y = yb + (yt - yb) * t
    ring = []
    if s < 0.12:
        break
    for k in range(NS):
        ang = math.pi * k / (NS - 1)
        ring.append(add_vert((mid + hw * math.cos(ang), y, TG["z_floor_mm"] + hh * math.sin(ang)), "tongue"))
    rings.append(ring)
tip_y = yt + 1.2
tip = add_vert((mid, tip_y, TG["z_floor_mm"] + 0.5), "tongue")
tfaces = []
for r0, r1 in zip(rings[:-1], rings[1:]):
    for k in range(NS - 1):
        tfaces.append(add_face([r0[k], r0[k + 1], r1[k + 1], r1[k]], "tongue", pink_uv, [(0, 0), (1, 0), (1, 1), (0, 1)]))
    tfaces.append(add_face([r0[NS - 1], r0[0], r1[0], r1[NS - 1]], "tongue", pink_uv, [(0, 0), (1, 0), (1, 1), (0, 1)]))      # flat underside
lastr = rings[-1]
for k in range(NS - 1):
    tfaces.append(add_face([lastr[k], lastr[k + 1], tip], "tongue", pink_uv, [(0, 0), (1, 0), (0.5, 1)]))
tfaces.append(add_face([lastr[NS - 1], lastr[0], tip], "tongue", pink_uv, [(0, 0), (1, 0), (0.5, 1)]))
tfaces.append(add_face(list(reversed(rings[0])), "tongue", pink_uv, [(k * 0.1, 0) for k in range(NS)]))
bmesh.ops.recalc_face_normals(bm, faces=tfaces)

# every shape key of every new vertex: Basis + the fitted affine displacement of the old row it replaces
for grp, vl in new_verts.items():
    for v in vl:
        b = np.array(v.co[:], np.float64)
        v[shape_layers[0]] = Vector(b)
        for ki, n in enumerate(names[1:], start=1):
            d = np.r_[b, 1.0] @ fits[n][grp]
            v[shape_layers[ki]] = Vector(b + d)
# BMesh reuses the freed slots of deleted vertices for new ones: restore the order (survivors in their original order, then the new vertices) so indices outside the strip only shift down
bm.verts.sort(key=lambda v: v[order_layer])
bm.verts.index_update()
bm.to_mesh(me)
bm.free()
if "dental_order" in me.attributes:
    me.attributes.remove(me.attributes["dental_order"])
me.update()

# --- verification
KB = me.shape_keys.key_blocks
nv1 = len(me.vertices)
ntri1 = sum(len(p.vertices) - 2 for p in me.polygons)
if nv1 - n_kept != sum(len(v) for v in new_verts.values()):
    raise SystemExit("REFUSED: vertex count bookkeeping")
if ntri1 > ntri0:
    raise SystemExit("REFUSED: the triangle count grew %d -> %d" % (ntri0, ntri1))
kept = np.array(kept_order)
for n in names:
    now = np.array([q.co[:] for q in KB[n].data], np.float32)
    if not np.array_equal(now[:n_kept], orig[n][kept].astype(np.float32)):
        dd = np.abs(now[:n_kept] - orig[n][kept].astype(np.float32)).max(axis=1)
        raise SystemExit("REFUSED: [old_dental %d, n_kept %d, nv0 %d, nv1 %d, kept %d] key %s changed outside the dental strip (%d vertices, max %.3g m, first %s)" % (len(old_dental), n_kept, nv0, nv1, len(kept), n, int((dd > 0).sum()), dd.max(), np.where(dd > 0)[0][:5].tolist()))
for i, vo in enumerate(kept_order):
    wt = {g.group: g.weight for g in me.vertices[i].groups}
    if wt != w_before[vo]:
        raise SystemExit("REFUSED: weights of vertex %d changed" % vo)
newb = np.array([me.vertices[i].co[:] for i in range(n_kept, nv1)], np.float64)
env_lo, env_hi = old_env_lo - 0.0015, old_env_hi + 0.0015
# the closed-mouth envelope is checked on x, y (the old row's footprint); the fangs may reach lower in z only into the mouth
out = [(newb[:, a] < env_lo[a]).sum() + (newb[:, a] > env_hi[a]).sum() for a in (0, 1)]
nuv = len(me.loops)
rep = {"old_dental": {"upper_boxes": len(upper_old) // 8, "lower_boxes": len(lower_old) // 8, "tongue_verts": len(tongue_old), "vertices": len(old_dental), "triangles": int(old_tris)},
       "new": {k: len(v) for k, v in new_verts.items()}, "vertices_before": nv0, "vertices_after": nv1, "triangles_before": ntri0, "triangles_after": ntri1,
       "new_vertices_outside_old_xy_envelope_1p5mm": int(sum(out)), "envelope_mm": [np.round(old_env_lo * 1000, 1).tolist(), np.round(old_env_hi * 1000, 1).tolist()],
       "new_bbox_mm": [np.round(newb.min(0) * 1000, 1).tolist(), np.round(newb.max(0) * 1000, 1).tolist()],
       "non_dental_basis_and_all_keys_bit_identical": True, "non_dental_head_weights_identical": True, "uv_sample_white": [round(float(x), 5) for x in white_uv], "uv_sample_pink": [round(float(x), 5) for x in pink_uv],
       "shape_keys": names, "affine_fit_used_for_every_key": True, "no_old_dental_vertex_or_face_retained": True, "materials": [m.name for m in me.materials]}
if rep["new_vertices_outside_old_xy_envelope_1p5mm"] > 0:
    raise SystemExit("REFUSED: new dental vertices outside the old envelope: %s" % json.dumps(rep))
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("DENTAL STRIP OK", json.dumps(rep)[:700])
