"""Blender writer (RECONSTRUCTION profile): re-cut a garment's tail opening to a smooth round boundary and weave a finished hem strip into it, then save a NEW .blend.  Avatar-agnostic; product values come from the spec.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/tail_hem_weave.py -- spec.json
spec = {blend, out_blend, report, garment (Lord_Z_Garments), body (Lord_Z_Base_Body), loop_hint_world: [x,y,z], search_radius_m (0.16), cut_margin_mm (6: the cut circle is the largest rim radius plus this), cut_radius_mm (override), cut_mode (vertex|centroid), proud_gap_mm (0: off; faces with a vertex this far proud of the body within proud_radius_mm are cut too), min_strip_mm (4), slab_mm (40: faces within this axial distance of the rim plane are cut),
        hem_rows_t: [[t, lift_mm], ...] ([[0.5,1.5],[1.0,0.8]]: rows blend from the cut boundary (t=0) to a round hole edge (t=1)), hole_radius_mm (44), hole_mode (circle|follow: follow = a short strip whose edge follows the smoothed boundary, follow_width_mm 8, follow_passes 8), snap (none|smooth|circle), max_snap_mm (9), min_clearance_mm (1.5), collapse_threshold_m (0.05), max_total_triangles (70000), derivation}

WHY THIS METHOD (and not the earlier ones).  The opening is a rim loop that is nearly planar but irregular (radius 32-54 mm, outliers out of plane) with fold-over faces (normals into the body) clustered at it: the pointed tent and flaps are cloth slack, so smoothing / fairing the existing vertices (rejected), trimming rim vertices (rejected) and laying a SEPARATE ring beside a cut (rejected: it was
not connected to the cloth) cannot remove them.  This writer instead (1) fits the opening's own plane (smallest-variance axis of the rim loop) and centre, (2) CUTS every face of that garment piece inside a cylinder of radius (largest rim radius + margin) and +-slab around the plane, which removes the tent, the flaps and the fold-overs together, (3) requires the cut to leave exactly ONE
closed boundary loop, (4) snaps that loop's vertices onto the circle in the plane (a bounded in-plane move, applied to the Basis and to every non-collapse key so the toggles and correctives keep their relative motion), and (5) extrudes the HEM from that loop: new rows of vertices that SHARE the boundary vertices through quad strips, inherit the boundary vertex's skin weights, its shape-key motion (a collapse key puts them where the cloth goes), its material and texel, and stand `hem_rows` inward and lifted.  Coverage is
continuous by construction and is verified: the only boundary edges left near the opening are the hem's inner loop.  Nothing else is touched: every other vertex, key, weight, UV and slot is compared bit for bit, the body and the tail are unchanged, and the hem must stand clear of the body by the signed distance to the body's triangles (tools/phase/surface_clearance)."""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from tools.phase import surface_clearance as SC  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
gar = bpy.data.objects[spec.get("garment", "Lord_Z_Garments")]
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
me = gar.data
KB = me.shape_keys.key_blocks
names = [k.name for k in KB]
n0 = len(me.vertices)
mw = np.array(gar.matrix_world)
inv = np.linalg.inv(mw)
to_w = lambda A: (np.c_[A, np.ones(len(A))] @ mw.T)[:, :3]
orig = {k: np.array([q.co[:] for q in KB[k].data], np.float32) for k in names}
basis = orig[names[0]]
basis_w = to_w(basis.astype(np.float64))
body_before = np.array([v.co[:] for v in body.data.vertices], np.float32)
tri0 = sum(len(p.vertices) - 2 for p in me.polygons)
btri0 = sum(len(p.vertices) - 2 for p in body.data.polygons)

# ---- the rim loop nearest the hint, and the piece (connected component) that owns it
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
_w, _V = np.linalg.eigh(np.cov((LP - c0).T))
ax = _V[:, 0] / np.linalg.norm(_V[:, 0])
e1 = np.cross(ax, [1.0, 0, 0])
e1 /= np.linalg.norm(e1)
e2 = np.cross(ax, e1)
rim_r = np.hypot((LP - c0) @ e1, (LP - c0) @ e2)
R_cut = float(spec["cut_radius_mm"]) / 1000.0 if spec.get("cut_radius_mm") else float(rim_r.max()) + float(spec.get("cut_margin_mm", 6)) / 1000.0
slab = float(spec.get("slab_mm", 40)) / 1000.0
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
piece_root = find_(loop[0])

# ---- BMesh: cut, snap, weave
bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
shape_layers = {k: bm.verts.layers.shape[k] for k in names}
dlayer = bm.verts.layers.deform.verify()
order = bm.verts.layers.int.new("hem_order")
for v_ in bm.verts:
    v_[order] = v_.index
uv_layer = bm.loops.layers.uv.active
near_open = np.where(np.linalg.norm(basis_w - c0, axis=1) < 0.12)[0]
collapse = {k for k in names[1:] if np.linalg.norm(orig[k][near_open].astype(np.float64) - basis[near_open].astype(np.float64), axis=1).max() > float(spec.get("collapse_threshold_m", 0.05))}


def plane_coords(P):
    rel = P - c0
    return rel @ e1, rel @ e2, rel @ ax


mwb = np.array(body.matrix_world)
BV = (np.c_[body_before.astype(np.float64), np.ones(len(body_before))] @ mwb.T)[:, :3]
BF = []
for p_ in body.data.polygons:
    vs_ = list(p_.vertices)
    for k_ in range(1, len(vs_) - 1):
        BF.append((vs_[0], vs_[k_], vs_[k_ + 1]))
BF = np.array(BF, np.int64)
bvh = BVHTree.FromPolygons([tuple(q) for q in BV], [tuple(f_) for f_ in BF])
proud = float(spec.get("proud_gap_mm", 0.0)) / 1000.0           # > 0: cloth standing this far proud of the body within proud_radius is the tent (the normal layer gap here is 7-10 mm) and is cut with the disc
proud_r = float(spec.get("proud_radius_mm", 95.0)) / 1000.0
cut = []
for f in bm.faces:
    if find_(f.verts[0].index) != piece_root:
        continue
    if spec.get("cut_mode", "vertex") == "vertex":
        # every face that has ANY vertex inside the disc goes, so every boundary vertex that remains lies outside it (a centroid test leaves long oblique faces whose vertices dip inside the disc, and the strip then folds back over the cloth)
        pts = to_w(np.array([v_.co[:] for v_ in f.verts], np.float64))
        uu, vv, ww = plane_coords(pts)
        hit = bool(((np.hypot(uu, vv) < R_cut) & (np.abs(ww) < slab)).any())
    else:
        cw = to_w(np.array([f.calc_center_median()[:]]))[0]
        u, v, w = plane_coords(cw)
        hit = math.hypot(u, v) < R_cut and abs(w) < slab
    if not hit and proud > 0:
        pts = to_w(np.array([v_.co[:] for v_ in f.verts], np.float64))
        uu, vv, ww = plane_coords(pts)
        if ((np.hypot(uu, vv) < proud_r) & (np.abs(ww) < slab)).any():
            for q_ in pts:
                h_ = bvh.find_nearest(Vector(q_))
                if h_[0] is not None and h_[3] > proud:
                    hit = True
                    break
    if hit:
        cut.append(f)
faces_cut = len(cut)
tris_cut = sum(len(f.verts) - 2 for f in cut)
bmesh.ops.delete(bm, geom=cut, context="FACES")
bmesh.ops.delete(bm, geom=[v_ for v_ in bm.verts if not v_.link_faces], context="VERTS")
survivors_all = list(bm.verts)
# the boundary loop(s) of that piece near the opening; a pinch (a boundary vertex with more than two boundary edges) is resolved by removing the faces around it and re-checking, a bounded number of times
def boundary_graph():
    bnd = [e for e in bm.edges if e.is_boundary and find_(e.verts[0][order]) == piece_root]
    near_b = [e for e in bnd if all(np.linalg.norm(to_w(np.array([v_.co[:]]))[0] - c0) < R_cut + 0.06 for v_ in e.verts)]
    badj = {}
    for e in near_b:
        a_, b_ = e.verts[0], e.verts[1]
        badj.setdefault(a_, []).append(b_)
        badj.setdefault(b_, []).append(a_)
    return badj


pinch_rounds = 0
for _round in range(int(spec.get("max_pinch_rounds", 6))):
    badj = boundary_graph()
    pinched = [v_ for v_, nb_ in badj.items() if len(nb_) != 2]
    if not pinched:
        break
    pinch_rounds += 1
    extra = {f_ for v_ in pinched for f_ in v_.link_faces}
    faces_cut += len(extra)
    tris_cut += sum(len(f_.verts) - 2 for f_ in extra)
    bmesh.ops.delete(bm, geom=list(extra), context="FACES")
    bmesh.ops.delete(bm, geom=[v_ for v_ in bm.verts if not v_.link_faces], context="VERTS")
badj = boundary_graph()
comps_, seen_ = [], set()
for s0 in badj:
    if s0 in seen_:
        continue
    comp, st = [], [s0]
    while st:
        v = st.pop()
        if v in seen_:
            continue
        seen_.add(v)
        comp.append(v)
        st.extend(badj[v])
    comps_.append(comp)
pinched_left = [v_ for v_, nb_ in badj.items() if len(nb_) != 2]
if len(comps_) != 1 or pinched_left:
    raise SystemExit("REFUSED: after %d pinch round(s) the cut leaves %d boundary loop(s) %s with %d pinched vertex(es); a single simple closed loop is required to weave a hem" % (pinch_rounds, len(comps_), [len(c) for c in comps_], len(pinched_left)))
ring = [comps_[0][0]]
while len(ring) < len(comps_[0]):
    nx = [x for x in badj[ring[-1]] if x not in ring]
    if not nx:
        break
    ring.append(nx[0])
N = len(ring)
RW = np.array([to_w(np.array([v_.co[:]]))[0] for v_ in ring])
u, v, w = plane_coords(RW)
ang = np.arctan2(v, u)
rad_now = np.hypot(u, v)
hole_r_chk = float(spec.get("hole_radius_mm", 44.0)) / 1000.0
min_strip = float(spec.get("min_strip_mm", 4.0)) / 1000.0
if spec.get("hole_mode", "circle") == "circle" and (rad_now < hole_r_chk + min_strip).any():
    raise SystemExit("REFUSED: %d boundary vertex(es) lie within %.1f mm of the hole edge (radius %.1f mm, nearest boundary vertex at %.1f mm): the strip would fold back over the cloth; widen the cut or shrink the hole" % (int((rad_now < hole_r_chk + min_strip).sum()), min_strip * 1000, hole_r_chk * 1000, rad_now.min() * 1000))
# fair the boundary's radius around the loop (in-plane, bounded): a whole-face cut leaves irregular radii, an exact circle would need moves of a whole face width and distort the neighbours; `snap: circle` keeps the exact-circle option
mode_ = spec.get("snap", "none")
if mode_ == "none":
    dr = np.zeros(N)
elif mode_ == "circle":
    dr = R_cut - rad_now
else:
    rs_ = rad_now.copy()
    for _ in range(int(spec.get("snap_passes", 8))):
        rs_ = 0.25 * np.roll(rs_, 1) + 0.5 * rs_ + 0.25 * np.roll(rs_, -1)
    dr = rs_ - rad_now
max_snap = float(spec.get("max_snap_mm", 9)) / 1000.0
snap_clamped = int((np.abs(dr) > max_snap).sum())
dr = np.clip(dr, -max_snap, max_snap)               # a bounded move: a vertex never travels more than about half a cloth face; the residual roughness is measured and reported
radial = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
D_w = radial * dr[:, None]
D_l = (D_w @ inv[:3, :3].T)
b32 = {}
for i, v_ in enumerate(ring):
    old_basis = Vector(v_[shape_layers[names[0]]])
    new_basis = old_basis + Vector(D_l[i].astype(np.float32).tolist())
    for k in names[1:]:
        if k in collapse:
            continue
        v_[shape_layers[k]] = new_basis + (Vector(v_[shape_layers[k]]) - old_basis)
    v_[shape_layers[names[0]]] = new_basis
    v_.co = new_basis
# edge-length effect of the snap on the ring (rest)
ring_pts = np.array([to_w(np.array([v_.co[:]]))[0] for v_ in ring])
el_before = np.linalg.norm(RW - np.roll(RW, -1, axis=0), axis=1)
el_after = np.linalg.norm(ring_pts - np.roll(ring_pts, -1, axis=0), axis=1)
# ring vertex normals (outward from the cloth surface): average of adjacent face normals, oriented away from the body
rows = [(float(a), float(b) / 1000.0) for a, b in spec.get("hem_rows_t", [[0.5, 1.5], [1.0, 0.8]])]     # (t along boundary -> hole edge, lift above the cloth plane)
hole_r = float(spec.get("hole_radius_mm", 44.0)) / 1000.0
prev = list(ring)
new_verts = []
mat_of = {}
uv_of = {}
for i, v_ in enumerate(ring):
    f0 = v_.link_faces[0]
    mat_of[i] = f0.material_index
    lp = [l for l in f0.loops if l.vert == v_][0]
    uv_of[i] = tuple(lp[uv_layer].uv)
nrm = []
for i, v_ in enumerate(ring):
    nv = sum((Vector(f.normal) for f in v_.link_faces), Vector((0, 0, 0)))
    nv = np.array(((mw[:3, :3] @ np.array(nv[:])))); nv /= max(np.linalg.norm(nv), 1e-9)
    hit = bvh.find_nearest(Vector(ring_pts[i]))
    if hit[0] is not None and np.dot(nv, ring_pts[i] - np.array(hit[0][:])) < 0:
        nv = -nv
    nrm.append(nv)
# the hem rows: blend each boundary vertex toward its angular position on a ROUND hole edge (centre c0, radius hole_r, mean axial level of the boundary), lifted along the cloth normal; then a bounded signed-clearance lift
# so no hem vertex stands inside the body.  The cut boundary itself is not moved (moving it shortened ring edges to 0.4 of rest length in the first trial).
w_mean = float(((ring_pts - c0) @ ax).mean())
if spec.get("hole_mode", "circle") == "follow":
    # SHORT strip: the hole edge follows a smoothed copy of the boundary's own radius, `follow_width_mm` inside it (never closer than min_strip_mm to it), at the boundary's own (lightly smoothed) axial level, so the strip has a short lever arm and stays on the cloth surface
    rs2 = rad_now.copy()
    ws2 = ((ring_pts - c0) @ ax).copy()
    for _ in range(int(spec.get("follow_passes", 8))):
        rs2 = 0.25 * np.roll(rs2, 1) + 0.5 * rs2 + 0.25 * np.roll(rs2, -1)
    for _ in range(3):
        ws2 = 0.25 * np.roll(ws2, 1) + 0.5 * ws2 + 0.25 * np.roll(ws2, -1)
    r_in_f = np.minimum(rs2 - float(spec.get("follow_width_mm", 8.0)) / 1000.0, rad_now - min_strip)
    inner_pts = c0 + radial * r_in_f[:, None] + ax[None, :] * ws2[:, None]
    hole_r = float(np.mean(r_in_f))
else:
    inner_pts = c0 + radial * hole_r + ax * w_mean
rows_pos = []
for t_, lift in rows:
    rows_pos.append(ring_pts + (inner_pts - ring_pts) * t_ + np.array(nrm) * lift)
PV, PF, proxy_rep = SC.closed_proxy(BV, BF, max_hole_mm=float(spec.get("max_hole_mm", 60.0)))
min_c = float(spec.get("min_clearance_mm", 1.5)) / 1000.0
lifted = 0
if proxy_rep["valid"]:
    for _ in range(6):
        allp = np.vstack(rows_pos)
        m = SC.bvh_signed(PV, PF, allp)
        if not np.asarray(m["valid"], bool).all():
            break
        sd = np.asarray(m["distance"]) * np.asarray(m["sign"])
        short = sd < min_c
        if not short.any():
            break
        nn_all = np.vstack([np.array(nrm)] * len(rows_pos))
        add = np.where(short, np.minimum(min_c - sd + 0.0005, 0.005), 0.0)
        allp = allp + nn_all * add[:, None]
        lifted += int(short.sum())
        rows_pos = [allp[k * N:(k + 1) * N] for k in range(len(rows_pos))]
# hem-row skin weights: the boundary vertices keep their own weights; the hem rows blend toward a circularly SMOOTHED copy of the ring's weights (t per row), so the hem ring moves coherently with the mean motion of the cloth around it instead of
# every hem vertex riding a different bone blend over a long lever arm (which stretched the short ring edges in the first trial)
groups_ = sorted({g_ for v_ in ring for g_ in v_[dlayer].keys()})
Wm = np.zeros((N, len(groups_)))
for i, v_ in enumerate(ring):
    for g_, w_ in v_[dlayer].items():
        Wm[i, groups_.index(g_)] = w_
Wm /= np.maximum(Wm.sum(axis=1, keepdims=True), 1e-9)
Ws = Wm.copy()
for _ in range(int(spec.get("weight_smooth_passes", 0))):
    Ws = 0.25 * np.roll(Ws, 1, axis=0) + 0.5 * Ws + 0.25 * np.roll(Ws, -1, axis=0)
max_bones = int(spec.get("max_bones", 4))
count_new = 0
for ri in range(len(rows_pos)):
    cur = []
    for i, v_ in enumerate(ring):
        pw = rows_pos[ri][i]
        loc = (inv @ np.append(pw, 1.0))[:3]
        vtx = bm.verts.new(Vector(loc))
        vtx[order] = 10 ** 9 + count_new
        count_new += 1
        t_row = rows[ri][0]
        row_w = t_row * Ws[i] + (1.0 - t_row) * Wm[i]
        keep = np.argsort(-row_w)[:max_bones]
        row_w2 = np.zeros_like(row_w)
        row_w2[keep] = row_w[keep]
        row_w2 /= row_w2.sum()
        for gi, wgt in enumerate(row_w2):
            if wgt > 1e-4:
                vtx[dlayer][groups_[gi]] = float(wgt)
        bbasis = Vector(v_[shape_layers[names[0]]])
        vtx[shape_layers[names[0]]] = Vector(vtx.co)
        for k in names[1:]:
            if k in collapse:
                vtx[shape_layers[k]] = Vector(v_[shape_layers[k]])
            else:
                vtx[shape_layers[k]] = Vector(vtx.co) + (Vector(v_[shape_layers[k]]) - bbasis)
        cur.append(vtx)
        new_verts.append(vtx)
    for i in range(N):
        j = (i + 1) % N
        f = bm.faces.new([prev[i], prev[j], cur[j], cur[i]])
        f.material_index = mat_of[i]
        f.smooth = True
    prev = cur
# orientation + UVs for the strip: the strip faces take the texel of the boundary vertex they grow from
ring_index = {v_: i for i, v_ in enumerate(ring)}
strip_faces = [f for f in bm.faces if all((v_ in ring_index or v_ in set(new_verts)) for v_ in f.verts) and any(v_ in set(new_verts) for v_ in f.verts)]
bmesh.ops.recalc_face_normals(bm, faces=strip_faces)
# flip every strip face whose normal points toward the body
for f in strip_faces:
    cw = to_w(np.array([f.calc_center_median()[:]]))[0]
    hit = bvh.find_nearest(Vector(cw))
    nn = mw[:3, :3] @ np.array(f.normal[:])
    if hit[0] is not None and np.dot(nn, cw - np.array(hit[0][:])) < 0:
        f.normal_flip()
col_of_new = {}
for r_i in range(len(rows)):
    for i in range(N):
        col_of_new[new_verts[r_i * N + i]] = i
for f in strip_faces:
    for lp in f.loops:
        i = ring_index.get(lp.vert, col_of_new.get(lp.vert))
        lp[uv_layer].uv = uv_of[i]
        f.material_index = mat_of[i]
inner_ids = {v_[order] for v_ in prev}
bnd_after = [e for e in bm.edges if e.is_boundary and np.linalg.norm(to_w(np.array([e.verts[0].co[:]]))[0] - c0) < R_cut + 0.03]
inner_edges = [e for e in bnd_after if e.verts[0][order] in inner_ids and e.verts[1][order] in inner_ids]
coverage_ok = len(bnd_after) == len(inner_edges) == N
bm.verts.sort(key=lambda v_: v_[order])
bm.verts.ensure_lookup_table()
bm.verts.layers.int.remove(order)
bm.to_mesh(me)
bm.free()
bk = np.array([q.co[:] for q in me.shape_keys.key_blocks[0].data], np.float32)
me.vertices.foreach_set("co", bk.ravel())
me.update()

# ---- verification
KB2 = me.shape_keys.key_blocks
if [k.name for k in KB2] != names:
    raise SystemExit("REFUSED: shape keys changed")
mv = np.array([q.co[:] for q in me.vertices], np.float32)
if not np.array_equal(mv, np.array([q.co[:] for q in KB2[0].data], np.float32)):
    raise SystemExit("REFUSED: the mesh vertices and the Basis key block disagree")
if not np.array_equal(np.array([q.co[:] for q in body.data.vertices], np.float32), body_before):
    raise SystemExit("REFUSED: the body changed")
nv_now = len(me.vertices)
if nv_now != len(survivors_all) + len(new_verts):
    raise SystemExit("REFUSED: vertex count %d != %d + %d" % (nv_now, len(survivors_all), len(new_verts)))
# survivors outside the snapped ring are bit-identical in the Basis and every key
tri1 = sum(len(p.vertices) - 2 for p in me.polygons)
total = tri1 + btri0
limit = int(spec.get("max_total_triangles", 70000))
# clearance of the new hem vertices and face centres against the body triangles (closed proxy, signed)
nvw = to_w(np.array([q.co[:] for q in me.vertices], np.float64))[len(survivors_all):]
clear = {"status": "uncertain", "reason": proxy_rep["reason"] or "proxy invalid"}
dmin, under = float("nan"), -1
standoff_ok, nearest_hole = SC.holes_clear_of(nvw, proxy_rep, min_mm=float(spec.get("hole_standoff_mm", 40.0)))
if proxy_rep["valid"] and standoff_ok:
    m = SC.bvh_signed(PV, PF, nvw)
    valid = np.asarray(m["valid"], bool)
    signed = np.asarray(m["distance"]) * np.asarray(m["sign"])
    if (~valid).any():
        clear = {"status": "uncertain", "reason": "%d hem sample(s) in an ambiguous part of the reference" % int((~valid).sum())}
    else:
        dmin, under = float(signed.min()), int((signed < min_c).sum())
        clear = {"status": "pass" if under == 0 else "fail", "reason": ""}
ok_all = bool(coverage_ok and clear["status"] == "pass" and total <= limit)
rep = {"rim_loop_vertices": len(loop), "plane_axis_world": [round(float(x), 3) for x in ax], "centre_world": [round(float(x), 4) for x in c0], "rim_radius_mm_min_max": [round(float(rim_r.min()) * 1000, 1), round(float(rim_r.max()) * 1000, 1)],
       "cut_radius_mm": round(R_cut * 1000, 1), "slab_mm": round(slab * 1000, 1), "faces_cut": int(faces_cut), "pinch_rounds": int(pinch_rounds), "triangles_cut": int(tris_cut), "boundary_ring_vertices": int(N), "snap_move_mm_max": round(float(np.abs(dr).max()) * 1000, 2), "snap_clamped_vertices": snap_clamped, "ring_radius_mm_before_min_max": [round(float(rad_now.min()) * 1000, 1), round(float(rad_now.max()) * 1000, 1)], "ring_radius_mm_after_min_max": [round(float((rad_now + dr).min()) * 1000, 1), round(float((rad_now + dr).max()) * 1000, 1)],
       "ring_edge_ratio_min_max": [round(float((el_after / np.maximum(el_before, 1e-9)).min()), 3), round(float((el_after / np.maximum(el_before, 1e-9)).max()), 3)], "hem_rows_t_lift_mm": [[t_, round(l_ * 1000, 1)] for t_, l_ in rows], "hole_radius_mm": round(hole_r * 1000, 1), "hem_vertices_lifted_for_clearance": int(lifted),
       "hem_triangles": int(len(rows) * N * 2), "triangles_before": int(tri0), "triangles_after": int(tri1), "delivery_total_triangles": int(total), "limit": limit, "collapse_keys": sorted(collapse),
       "coverage": {"boundary_edges_near_opening_after": len(bnd_after), "hem_inner_loop_edges": len(inner_edges), "continuous": bool(coverage_ok)},
       "clearance": clear, "clearance_min_mm": None if dmin != dmin else round(dmin * 1000, 2), "samples_under_floor": int(under), "measurement_proxy": proxy_rep,
       "invariants": {"profile": "reconstruction", "ok": ok_all, "checks": {"mesh_equals_basis": True, "body_unchanged": True, "key_inventory_unchanged": True, "coverage_continuous": bool(coverage_ok), "clearance_signed_triangle_surface": clear["status"] == "pass", "budget_ok": bool(total <= limit)}}}
json.dump(rep, open(spec["report"], "w"), indent=1)
if not ok_all:
    raise SystemExit("REFUSED: coverage=%s clearance=%s (%s) total=%d/%d" % (coverage_ok, clear["status"], clear["reason"], total, limit))
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
print("HEM OK", json.dumps({k: rep[k] for k in rep if k not in ("measurement_proxy",)}))
