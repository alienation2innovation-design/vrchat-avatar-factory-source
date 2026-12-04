"""Blender writer: reshape a garment's TAIL OPENING (the hole a tail passes through) into a smooth hem that follows the tail's own cross-section, and save a NEW .blend.  Avatar-agnostic; a successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/tail_opening_hem.py -- spec.json
spec = {blend, out_blend, report, garment (default Lord_Z_Garments), body (default Lord_Z_Base_Body), armature (default Armature), tail_prefix (default Tail),
        loop_hint_world: [x,y,z] (a point at the opening: the boundary loop whose centroid is nearest it is the opening), search_radius_m (0.16),
        max_inward_mm (optional: no loop vertex may move more than this toward the tail axis, so the opening is smoothed, not tightened), keep_size (true: smooth the outline only, keep the opening's size; min_clearance_mm (6) is the floor to the tail), clearance_mm (8: the hem stands this far off the tail's surface in the opening's plane), slab_mm (6: the tail cross-section is read from tail vertices this close to the plane),
        smooth_iterations (4), falloff_rows (4), collapse_keys: [names] (keys that put the piece at an absolute collapsed position: left exactly as they are),
        max_move_mm (45: no vertex may move farther), min_body_gap_mm (1.5: no moved vertex may end nearer the body surface than this)}

WHY THE TAIL ITSELF IS NOT TOUCHED.  Without the garment the tail grows smoothly from the lower back; the angular flat-topped shape seen with the trousers on is the outline of the cloth hole and the folds of cloth around it, so the repair is the HEM.
Two earlier attempts (edit the aperture without a target shape; enlarge it) left the hole angular or exposed the root socket.  This one derives the target from the model: the plane of the opening, the tail's cross-section in that slab,
and the hem at a fixed clearance from it, in smooth (Taubin) loop order, with the correction carried into the neighbouring rows by a falling weight.  The same displacement is added to the Basis and to every key except the collapse keys, so no key
snaps a vertex back to its old position.  The body is not touched; garment vertices outside the falloff rows are bit-identical; the script refuses if a vertex moves too far or ends inside the body."""
import json
import os
import sys

import bmesh
import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
gar = bpy.data.objects[spec.get("garment", "Lord_Z_Garments")]
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
arm = bpy.data.objects[spec.get("armature", "Armature")]
pose_pos0 = arm.data.pose_position
arm.data.pose_position = "REST"
bpy.context.view_layer.update()
me = gar.data
KB = me.shape_keys.key_blocks
mw = np.array(gar.matrix_world)
mwi = np.linalg.inv(mw)
to_w = lambda P: (np.c_[P, np.ones(len(P))] @ mw.T)[:, :3]
to_l = lambda P: (np.c_[P, np.ones(len(P))] @ mwi.T)[:, :3]
orig = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
basis_l = orig[KB[0].name]
basis_w = to_w(basis_l)
collapse = set(spec.get("collapse_keys") or [])

# --- the opening: the boundary loop nearest the hint
bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
bm.edges.ensure_lookup_table()
hint = np.array(spec["loop_hint_world"], float)
rad = float(spec.get("search_radius_m", 0.16))
adj = {}
for e in bm.edges:
    if e.is_boundary and np.linalg.norm(basis_w[e.verts[0].index] - hint) < rad:
        a, b = e.verts[0].index, e.verts[1].index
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
        order, prev = [comp[0]], None
        while True:
            nxt = [w for w in adj[order[-1]] if w != prev]
            prev = order[-1]
            if nxt[0] == order[0] or len(order) > len(comp):
                break
            order.append(nxt[0])
        if len(order) == len(comp):
            loops.append(order)
if not loops:
    raise SystemExit("REFUSED: no closed boundary loop near the opening hint")
loop = min(loops, key=lambda lp: np.linalg.norm(basis_w[lp].mean(0) - hint))
P0 = basis_w[loop]

# --- the opening's plane (SVD) and the tail's cross-section in it
c0 = P0.mean(0)
n = np.linalg.svd(P0 - c0)[2][-1]
n /= np.linalg.norm(n)
e1 = np.cross(n, [0, 0, 1.0])
e1 /= np.linalg.norm(e1)
e2 = np.cross(n, e1)
pref = spec.get("tail_prefix", "Tail")
# tail cross-section in a slab around the plane (body vertices weighted to the tail)
vg = {g.index: g.name for g in body.vertex_groups}
bv = np.array([body.matrix_world @ v.co for v in body.data.vertices])
tw = np.array([sum(g.weight for g in v.groups if vg[g.group].startswith(pref)) for v in body.data.vertices])
slab = float(spec.get("slab_mm", 6)) / 1000.0
sel = np.where((tw > 0.5) & (np.abs((bv - c0) @ n) < slab))[0]
while len(sel) < 24 and slab < 0.03:
    slab *= 1.5
    sel = np.where((tw > 0.5) & (np.abs((bv - c0) @ n) < slab))[0]
if len(sel) < 12:
    raise SystemExit("REFUSED: only %d tail vertices in the slab around the opening's plane" % len(sel))
# the cross-section's centre: the midpoint of its extent in the plane (the tail is a tube: the slab of its own surface needs no bone axis, whose chain here starts behind the opening)
q0 = bv[sel] - c0
cx, cy = q0 @ e1, q0 @ e2
cp = c0 + e1 * float((cx.max() + cx.min()) / 2) + e2 * float((cy.max() + cy.min()) / 2)
rel = bv[sel] - cp
x, y = rel @ e1, rel @ e2
ang = np.arctan2(y, x)
rr = np.hypot(x, y)
bins = 48
edges = np.linspace(-np.pi, np.pi, bins + 1)
R = np.full(bins, np.nan)
for i in range(bins):
    m = (ang >= edges[i]) & (ang < edges[i + 1])
    if m.any():
        R[i] = rr[m].max()
idx = np.arange(bins)
good = ~np.isnan(R)
R = np.interp(idx, idx[good], R[good], period=bins)
for _ in range(3):
    R = 0.25 * np.roll(R, 1) + 0.5 * R + 0.25 * np.roll(R, -1)
clear = float(spec.get("clearance_mm", 8)) / 1000.0
Rt = R + clear

# --- target positions of the loop: radial retarget about the tail axis in the plane, out-of-plane part kept
rel0 = P0 - cp
x0, y0 = rel0 @ e1, rel0 @ e2
a0 = np.arctan2(y0, x0)
rt = np.interp(a0, 0.5 * (edges[:-1] + edges[1:]), Rt, period=2 * np.pi)
shrink = spec.get("max_inward_mm")
if shrink is not None:
    # the hole may not get much SMALLER than it was: in the hip band the cloth around the opening stretches when the hip flexes, and a tighter opening raised the number of edges stretched over 2x
    r_old = np.hypot(x0, y0)
    rt = np.maximum(rt, r_old - float(shrink) / 1000.0)
# the loop's vertices are placed on the target outline by ARC LENGTH, in proportion to their original spacing (keeping each vertex's own angle bunched and stretched the edges along the loop: min edge ratio 0.26)
nl = len(P0)
seg = np.linalg.norm(np.roll(P0, -1, axis=0) - P0, axis=0 if False else 1)
cum = np.concatenate([[0.0], np.cumsum(seg)])[:nl]
frac = cum / seg.sum()
dang = np.angle(np.exp(1j * (np.roll(a0, -1) - a0)))
direction = 1.0 if dang.sum() >= 0 else -1.0
G = 1440
tg = np.linspace(0, 2 * np.pi, G, endpoint=False)
rg = np.interp(tg, 0.5 * (edges[:-1] + edges[1:]), Rt, period=2 * np.pi)
curve = np.outer(rg * np.cos(tg), e1) + np.outer(rg * np.sin(tg), e2)
cl = np.linalg.norm(np.roll(curve, -1, axis=0) - curve, axis=1)
carc = np.concatenate([[0.0], np.cumsum(cl)])[:G]
Lt = float(cl.sum())
s_start = float(np.interp(a0[0] % (2 * np.pi), tg, carc))
si = (s_start + direction * frac * Lt) % Lt
ti = np.interp(si, np.concatenate([carc, [Lt]]), np.concatenate([tg, [2 * np.pi]]))
rti = np.interp(ti, tg, rg, period=2 * np.pi)
T = cp + np.outer(rti * np.cos(ti), e1) + np.outer(rti * np.sin(ti), e2) + np.outer(rel0 @ n, n)
if spec.get("keep_size"):
    # SIZE-PRESERVING: only the outline is smoothed.  The radial profile and the out-of-plane offsets of the loop (about the tail's cross-section centre) are low-passed along the loop with a Taubin filter (no net shrink),
    # each vertex keeps its own angle (so the spacing along the loop is unchanged), and no vertex may end nearer the tail than the tail radius plus min_clearance_mm.  The opening stays about as large as it was,
    # so the cloth around it is not gathered (a snug hem shortened the rest edges and raised the edges stretched over 2x in sit and crouch).
    r_old = np.hypot(x0, y0)
    z_old = rel0 @ n
    r_s, z_s = r_old.copy(), z_old.copy()
    for _ in range(int(spec.get("smooth_iterations", 8))):
        for f in (0.5, -0.53):
            r_s = r_s + f * (0.5 * (np.roll(r_s, 1) + np.roll(r_s, -1)) - r_s)
            z_s = z_s + f * (0.5 * (np.roll(z_s, 1) + np.roll(z_s, -1)) - z_s)
    floor = np.interp(a0, 0.5 * (edges[:-1] + edges[1:]), R + float(spec.get("min_clearance_mm", 6)) / 1000.0, period=2 * np.pi)
    r_s = np.maximum(r_s, floor)
    T = cp + np.outer(r_s * np.cos(a0), e1) + np.outer(r_s * np.sin(a0), e2) + np.outer(z_s, n)
else:
    for _ in range(int(spec.get("smooth_iterations", 4))):
        for f in (0.5, -0.53):
            T = T + f * (0.5 * (np.roll(T, 1, 0) + np.roll(T, -1, 0)) - T)
D = T - P0
maxmove = float(np.max(np.linalg.norm(D, axis=1)))
if maxmove > float(spec.get("max_move_mm", 45)) / 1000.0:
    raise SystemExit("REFUSED: a hem vertex would move %.1f mm (limit %s)" % (maxmove * 1000, spec.get("max_move_mm", 45)))
# body gap of the moved loop (nearest body vertex)
gap = []
for q in T:
    gap.append(float(np.min(np.linalg.norm(bv - q, axis=1))) * 1000)
if min(gap) < float(spec.get("min_body_gap_mm", 1.5)):
    raise SystemExit("REFUSED: the new hem comes within %.2f mm of the body surface (limit %s)" % (min(gap), spec.get("min_body_gap_mm", 1.5)))

# --- the displacement field: the hem's displacement is carried outward as a HARMONIC extension over falloff_rows rows (the outermost row is held at zero), so adjacent edges are not stretched or crushed
rows = int(spec.get("falloff_rows", 10))
nbrs = {}
for e in bm.edges:
    a_, b_ = e.verts[0].index, e.verts[1].index
    nbrs.setdefault(a_, []).append(b_)
    nbrs.setdefault(b_, []).append(a_)
dist = {v: 0 for v in loop}
fr = list(loop)
for d in range(1, rows + 1):
    nxt = []
    for v in fr:
        for w in nbrs.get(v, []):
            if w not in dist:
                dist[w] = d
                nxt.append(w)
    fr = nxt
bm.free()
members = sorted(dist)
pos = {v: i for i, v in enumerate(members)}
loop_set = set(loop)
Dl = {v: D[i] for i, v in enumerate(loop)}
field0 = np.zeros((len(members), 3))
for v in loop:
    field0[pos[v]] = Dl[v]
free = [v for v in members if v not in loop_set and dist[v] < rows]
adj_idx = {v: [pos[w] for w in nbrs[v] if w in pos] for v in free}
for _ in range(400):
    for v in free:
        ids = adj_idx[v]
        field0[pos[v]] = field0[ids].mean(axis=0) if ids else 0.0
# the edge guard: scale the whole field until no edge of the garment is crushed or stretched beyond the limits
elist = np.array([[e.vertices[0], e.vertices[1]] for e in me.edges])
la = np.linalg.norm(basis_w[elist[:, 0]] - basis_w[elist[:, 1]], axis=1)
lo, hi = float(spec.get("min_edge_ratio", 0.7)), float(spec.get("max_edge_ratio", 1.45))
chosen = None
tried = []
for strength in (1.0, 0.8, 0.6, 0.45, 0.3, 0.2):
    dw = np.zeros((len(me.vertices), 3))
    for v in members:
        dw[v] = field0[pos[v]] * strength
    nb = basis_w + dw
    lb = np.linalg.norm(nb[elist[:, 0]] - nb[elist[:, 1]], axis=1)
    rr = lb[la > 0.005] / la[la > 0.005]
    tried.append({"strength": strength, "min_ratio": round(float(rr.min()), 3), "max_ratio": round(float(rr.max()), 3)})
    if rr.min() >= lo and rr.max() <= hi:
        chosen = strength
        delta_w = dw
        break
if chosen is None:
    raise SystemExit("REFUSED: no strength keeps every edge within %.2f-%.2f of its length: %s" % (lo, hi, tried))
D = D * chosen
delta_l = (np.c_[delta_w, np.zeros(len(delta_w))] @ mwi.T)[:, :3]          # a direction: the rotation/scale part only
moved = np.where(np.linalg.norm(delta_w, axis=1) > 0)[0]
for k in KB:
    arr = orig[k.name].copy()
    if k.name not in collapse:
        arr[moved] += delta_l[moved]
    k.data.foreach_set("co", arr.ravel().astype(np.float32))
me.update()
# --- bit-identical elsewhere
after = {k.name: np.array([q.co[:] for q in k.data], np.float32) for k in KB}
still = np.setdiff1d(np.arange(len(me.vertices)), moved)
for name, a in after.items():
    if not np.array_equal(a[still], orig[name][still].astype(np.float32)):
        raise SystemExit("REFUSED: key %s changed outside the falloff rows" % name)
for name in collapse:
    if name in after and not np.array_equal(after[name], orig[name].astype(np.float32)):
        raise SystemExit("REFUSED: collapse key %s changed" % name)
rep = {"loop_vertices": len(loop), "moved_vertices": int(len(moved)), "plane_normal": n.tolist(), "cross_section_centre": cp.tolist(), "tail_cross_section_vertices": int(len(sel)), "slab_mm": round(slab * 1000, 2),
       "tail_radius_mm_min_max": [round(float(R.min()) * 1000, 2), round(float(R.max()) * 1000, 2)], "clearance_mm": clear * 1000, "hem_radius_mm_min_max": [round(float(Rt.min()) * 1000, 2), round(float(Rt.max()) * 1000, 2)],
       "max_loop_move_mm": round(float(np.max(np.linalg.norm(D, axis=1))) * 1000, 2), "min_hem_to_body_gap_mm": round(min(gap), 2), "gap_before_mm_min_mean_max": None, "collapse_keys_untouched": sorted(collapse), "max_inward_mm": shrink, "edge_guard": {"min": lo, "max": hi, "strength_chosen": chosen, "tried": tried}, "falloff_rows": rows,
       "keys_shifted": [k.name for k in KB if k.name not in collapse]}
gb = [float(np.min(np.linalg.norm(bv[sel] - q, axis=1))) * 1000 for q in P0]
ga = [float(np.min(np.linalg.norm(bv[sel] - q, axis=1))) * 1000 for q in T]
rep["hem_to_tail_surface_gap_mm_before_min_mean_max"] = [round(min(gb), 2), round(float(np.mean(gb)), 2), round(max(gb), 2)]
rep["hem_to_tail_surface_gap_mm_after_min_mean_max"] = [round(min(ga), 2), round(float(np.mean(ga)), 2), round(max(ga), 2)]
rep.pop("gap_before_mm_min_mean_max")
arm.data.pose_position = pose_pos0
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("TAIL OPENING HEM OK", json.dumps(rep)[:700])
