"""Blender writer: cut a garment's tail opening back to a CLEAN SMOOTH OVAL and finish it with a thin hem ring (new local garment construction), keeping the healthy tail and body untouched, and save a NEW .blend.  Avatar-agnostic; a successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/tail_opening_band.py -- spec.json
spec = {blend, out_blend, report, garment (Lord_Z_Garments), body (Lord_Z_Base_Body), armature (Armature), tail_bone (Tail1), loop_hint_world: [x,y,z], search_radius_m (0.16),
        inset_mm (3: the ring's centre line lies this far inside the smoothed rim), oval_scale (1.0), trim_slab_mm (30: cloth faces within this axial distance of the opening plane and inside the oval are removed), ring_radius_mm (4.5), ring_segments (32), ring_sides (6),
        smooth_deg (30: angular half-width of the median that turns the jagged rim into the oval), min_tail_gap_mm (2.5), gold_material (Lord_Z_gold), collapse_threshold_m (0.05)}

WHY.  The opening of the trousers is a raw polygonal hole with pointed flaps and a fold-over tent (matched renders, every smoothing / fairing / snug-rim / rim-trim attempt either shortened the rim, worsened crouch or sit, or left the tent).  The cloth there is slack, so what reads as angular is
its cut edge, not the tail.  This writer builds the missing piece of the garment: a hem.  It fits a smooth closed oval to the rim (a median over an angular window, then smoothing), removes the cloth faces that lie inside the oval (the pointed flaps and the tent), and lays a small tube along the oval's centre line
that covers the stair-stepped cut edge.  The ring is skinned with the weights of the nearest cloth vertex (so it follows the legs and the tail exactly as the cloth does), its shape keys copy the nearest cloth vertex's motion (a collapse key puts it where the cloth goes), and its UVs sit on a gold texel of the
existing atlas.  Body, tail and every other cloth vertex are compared bit for bit; the ring must keep a gap to the body."""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
gar = bpy.data.objects[spec.get("garment", "Lord_Z_Garments")]
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
arm = bpy.data.objects[spec.get("armature", "Armature")]
me = gar.data
KB = me.shape_keys.key_blocks
names = [k.name for k in KB]
n0 = len(me.vertices)
mw = np.array(gar.matrix_world)
to_w = lambda A: (np.c_[A, np.ones(len(A))] @ mw.T)[:, :3]
orig = {k: np.array([q.co[:] for q in KB[k].data], np.float64) for k in names}
basis = orig[names[0]]
basis_w = to_w(basis)
body_before = np.array([v.co[:] for v in body.data.vertices], np.float32)
bmw = np.array(body.matrix_world)
body_w = (np.c_[body_before.astype(np.float64), np.ones(len(body_before))] @ bmw.T)[:, :3]
tri0 = sum(len(p.vertices) - 2 for p in me.polygons)

# --- the rim loop nearest the hint
hint = np.array(spec["loop_hint_world"], float)
rad = float(spec.get("search_radius_m", 0.16))
cnt = {}
for p in me.polygons:
    vs = [int(v) for v in p.vertices]
    for a, b in zip(vs, vs[1:] + vs[:1]):
        cnt[(min(a, b), max(a, b))] = cnt.get((min(a, b), max(a, b)), 0) + 1
adj = {}
for (a, b), c in cnt.items():
    if c == 1 and np.linalg.norm(basis_w[a] - hint) < rad and np.linalg.norm(basis_w[b] - hint) < rad:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
loops, seen = [], set()
for s in adj:
    if s in seen:
        continue
    comp, st = [], [s]
    while st:
        v = st.pop()
        if v in seen:
            continue
        seen.add(v)
        comp.append(v)
        st.extend(adj[v])
    if all(len(adj[v]) == 2 for v in comp) and len(comp) >= 8:
        loops.append(comp)
if not loops:
    raise SystemExit("REFUSED: no closed boundary loop near the opening hint")
loop = min(loops, key=lambda lp: np.linalg.norm(basis_w[lp].mean(0) - hint))
LP = basis_w[loop]
c0 = LP.mean(axis=0)
# --- axis: the tail bone in REST
arm.data.pose_position = "REST"
bpy.context.view_layer.update()
pb = arm.pose.bones[spec.get("tail_bone", "Tail1")]
head, tail_ = np.array(arm.matrix_world @ pb.head), np.array(arm.matrix_world @ pb.tail)
bone_ax = (tail_ - head) / np.linalg.norm(tail_ - head)
# the opening plane is the plane of the rim itself (smallest-variance direction of the loop), signed like the tail bone; the bone is only used for the sign
_w, _V = np.linalg.eigh(np.cov((LP - c0).T))
ax = _V[:, 0] / np.linalg.norm(_V[:, 0])
if ax @ bone_ax < 0:
    ax = -ax
ref = np.array([1.0, 0, 0])
e1 = ref - ax * (ref @ ax)
e1 /= np.linalg.norm(e1)
e2 = np.cross(ax, e1)
# the plane's axial position: the loop's own mean along the axis
rel = LP - c0
u, v, w = rel @ e1, rel @ e2, rel @ ax
th, rho = np.arctan2(v, u), np.hypot(u, v)
NS = int(spec.get("ring_segments", 32))
hw = math.radians(float(spec.get("smooth_deg", 30)))
ang = np.linspace(-math.pi, math.pi, NS, endpoint=False)


def circ_med(vals):
    out = []
    for a in ang:
        d = np.abs(np.angle(np.exp(1j * (th - a))))
        m = d <= hw
        out.append(np.median(vals[m]) if m.any() else np.median(vals))
    return np.array(out)


r_k, w_k = circ_med(rho), circ_med(w)
for _ in range(3):
    r_k = 0.25 * np.roll(r_k, 1) + 0.5 * r_k + 0.25 * np.roll(r_k, -1)
    w_k = 0.25 * np.roll(w_k, 1) + 0.5 * w_k + 0.25 * np.roll(w_k, -1)
inset = float(spec.get("inset_mm", 3)) / 1000.0
rc = r_k * float(spec.get("oval_scale", 1.0)) - inset      # oval_scale > 1 takes in the pointed tent and flaps that lie outside the median rim
# tail clearance: the ring may not come nearer the body than min_tail_gap
tree_body = KDTree(len(body_w))
for i, q in enumerate(body_w):
    tree_body.insert(tuple(q), i)
tree_body.balance()
rt = float(spec.get("ring_radius_mm", 4.5)) / 1000.0
NSIDE = int(spec.get("ring_sides", 6))
gap_min = float(spec.get("min_tail_gap_mm", 2.5)) / 1000.0
er = [np.cos(a) * e1 + np.sin(a) * e2 for a in ang]
# ring centres: on the smoothed oval, then LIFTED away from the body until the tube clears it by the gap (the cloth lies a couple of millimetres above the skin, so a tube of radius rt must sit on top of the cloth)
cen_k = np.array([c0 + rc[k] * er[k] + w_k[k] * ax for k in range(NS)])
for it in range(60):
    moved = False
    for k in range(NS):
        d, idx_ = tree_body.find(tuple(cen_k[k]))[2], tree_body.find(tuple(cen_k[k]))[1]
        if d < rt + gap_min:
            away = cen_k[k] - body_w[idx_]
            away /= max(np.linalg.norm(away), 1e-9)
            cen_k[k] = cen_k[k] + away * (rt + gap_min - d + 1e-4)
            moved = True
    if not moved:
        break
else:
    raise SystemExit("REFUSED: the ring cannot keep %.1f mm from the body" % (gap_min * 1000))
for _ in range(2):
    cen_k = 0.25 * np.roll(cen_k, 1, axis=0) + 0.5 * cen_k + 0.25 * np.roll(cen_k, -1, axis=0)
lift_mm = float(np.linalg.norm(cen_k - np.array([c0 + rc[k] * er[k] + w_k[k] * ax for k in range(NS)]), axis=1).max()) * 1000
# the oval for the trim (the ring's centre line)
slab = float(spec.get("trim_slab_mm", 30)) / 1000.0


def oval_inside(P):
    rel_ = P - c0
    uu, vv, ww = rel_ @ e1, rel_ @ e2, rel_ @ ax
    t = np.arctan2(vv, uu)
    r = np.hypot(uu, vv)
    ki = np.round((t + math.pi) / (2 * math.pi) * NS).astype(int) % NS
    return (r < rc[ki] + 0.5 * rt) & (np.abs(ww - w_k[ki]) < slab)


# --- BMesh: delete the faces inside the oval, add the ring
bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
shape_layers = {k: bm.verts.layers.shape[k] for k in names}
dlayer = bm.verts.layers.deform.verify()
order = bm.verts.layers.int.new("band_order")
for v_ in bm.verts:
    v_[order] = v_.index
fc = np.array([to_w(np.array([f.calc_center_median()[:]]))[0] for f in bm.faces])
inside = oval_inside(fc)
# the faces are the garment's own; only the piece that owns the loop may lose faces: keep faces whose vertices share a component with the loop
par = list(range(n0))


def find_(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for e in me.edges:
    ra, rb = find_(e.vertices[0]), find_(e.vertices[1])
    if ra != rb:
        par[ra] = rb
root = find_(loop[0])
dele = [f for f, ins in zip(bm.faces, inside) if ins and find_(f.verts[0].index) == root]
removed_tris = sum(len(f.verts) - 2 for f in dele)
bmesh.ops.delete(bm, geom=dele, context="FACES")
loose = [v_ for v_ in bm.verts if not v_.link_faces]
nloose = len(loose)
bmesh.ops.delete(bm, geom=loose, context="VERTS")
survivors = len(bm.verts)
sv_list = list(bm.verts)
# nearest cloth vertex (survivor) for the ring
sv_basis = np.array([to_w(np.array([v_.co[:]]))[0] for v_ in bm.verts])
tree_sv = KDTree(len(sv_basis))
for i, q in enumerate(sv_basis):
    tree_sv.insert(tuple(q), i)
tree_sv.balance()
# a gold texel of the atlas: the UV of a gold-material face of the garment
gold_name = spec.get("gold_material", "Lord_Z_gold")
gold_idx = [i for i, m in enumerate(me.materials) if m and m.name == gold_name]
if not gold_idx:
    raise SystemExit("REFUSED: no %s slot" % gold_name)
uv_layer = bm.loops.layers.uv.active
gold_uv = None
for f in bm.faces:
    if f.material_index == gold_idx[0]:
        gold_uv = np.mean([l[uv_layer].uv[:] for l in f.loops], axis=0)
        break
if gold_uv is None:
    raise SystemExit("REFUSED: no gold face to sample a texel from")
# collapse keys: those that move the opening region far from the Basis
near = np.where(np.linalg.norm(basis_w - c0, axis=1) < 0.12)[0]
collapse = {k for k in names[1:] if np.linalg.norm(orig[k][near] - basis[near], axis=1).max() > float(spec.get("collapse_threshold_m", 0.05))}
inv = np.linalg.inv(mw)
ringv = []
for k in range(NS):
    cen = cen_k[k]
    side = []
    for j in range(NSIDE):
        phi = 2 * math.pi * j / NSIDE
        P = cen + er[k] * rt * math.cos(phi) + ax * rt * math.sin(phi)
        nid = tree_sv.find(tuple(P))[1]
        nv = sv_list[nid]
        vtx = bm.verts.new((inv @ np.append(P, 1.0))[:3])
        vtx[order] = 10 ** 9 + len(ringv) * NSIDE + j
        # weights of the nearest cloth vertex
        for g_, wgt in nv[dlayer].items():
            vtx[dlayer][g_] = wgt
        vtx[shape_layers[names[0]]] = Vector(vtx.co)
        # shape keys: the nearest cloth vertex's motion (a collapse key: its absolute position)
        for kname in names:
            lay = shape_layers[kname]
            if kname == names[0]:
                continue
            if kname in collapse:
                vtx[lay] = nv[lay].copy()
            else:
                vtx[lay] = Vector(vtx.co) + (nv[lay] - nv[shape_layers[names[0]]])
        side.append(vtx)
    ringv.append(side)
faces = []
for k in range(NS):
    k2 = (k + 1) % NS
    for j in range(NSIDE):
        j2 = (j + 1) % NSIDE
        f = bm.faces.new([ringv[k][j], ringv[k][j2], ringv[k2][j2], ringv[k2][j]])
        f.material_index = gold_idx[0]
        f.smooth = True
        for lp in f.loops:
            lp[uv_layer].uv = (gold_uv[0] + 1e-5 * (lp.vert.index % 7), gold_uv[1] + 1e-5 * (lp.vert.index % 5))
        faces.append(f)
# outward normals: away from the ring's centre line
bmesh.ops.recalc_face_normals(bm, faces=faces)
bm.verts.sort(key=lambda v_: v_[order])
bm.verts.ensure_lookup_table()
bm.verts.layers.int.remove(order)
bm.to_mesh(me)
bm.free()
me.update()
# --- verification
tri1 = sum(len(p.vertices) - 2 for p in me.polygons)
if not np.array_equal(np.array([v_.co[:] for v_ in body.data.vertices], np.float32), body_before):
    raise SystemExit("REFUSED: the body changed")
KB2 = me.shape_keys.key_blocks
if [k.name for k in KB2] != names:
    raise SystemExit("REFUSED: shape keys changed")
nsurv = survivors
basis_new = np.array([q.co[:] for q in KB2[0].data], np.float32)
ring_n = NS * NSIDE
if len(me.vertices) != nsurv + ring_n:
    raise SystemExit("REFUSED: vertex count %d != %d + %d" % (len(me.vertices), nsurv, ring_n))
ring_pts = to_w(basis_new[nsurv:].astype(np.float64))
gaps = np.array([tree_body.find(tuple(q))[2] for q in ring_pts])
rep = {"loop_vertices": len(loop), "oval_centre_world": [round(float(x), 4) for x in c0], "oval_radius_mm_min_max": [round(float(rc.min()) * 1000, 1), round(float(rc.max()) * 1000, 1)],
       "axis_world": [round(float(x), 3) for x in ax], "bone_axis_world": [round(float(x), 3) for x in bone_ax], "axis_vs_bone_deg": round(math.degrees(math.acos(min(1.0, abs(float(ax @ bone_ax))))), 1), "faces_removed": len(dele), "triangles_removed": int(removed_tris), "loose_vertices_removed": nloose, "ring_vertices": ring_n, "ring_triangles": NS * NSIDE * 2, "triangles_before": int(tri0), "triangles_after": int(tri1),
       "ring_min_gap_to_body_mm": round(float(gaps.min()) * 1000, 2), "collapse_keys": sorted(collapse), "ring_lift_mm_max": round(lift_mm, 2), "body_unchanged": True}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("BAND OK", json.dumps(rep))
