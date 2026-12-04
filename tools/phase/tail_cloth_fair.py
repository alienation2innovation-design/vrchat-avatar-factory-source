"""Blender writer: FAIR the cloth around a garment's tail opening (fold ridges and pointed flaps) without closing or resizing the opening, and save a NEW .blend.  Avatar-agnostic; a successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/tail_cloth_fair.py -- spec.json
spec = {blend, out_blend, report, rim_iterations (0: Taubin passes along the closed rim loop itself, rounding the pointed flaps), rim_strength (1), rim_free (false: the rim edges are not projected back to rest length; they are held to rim_min_edge_ratio (0.8) .. rim_max_edge_ratio (1.1) instead), subdivide_rows (0: local one-cut subdivision of the faces within N graph rows of the opening, before fairing; new vertices carry interpolated keys/weights/UVs/materials), garment (Lord_Z_Garments), body (Lord_Z_Base_Body), loop_hint_world: [x,y,z] (a point at the opening), search_radius_m (0.16),
        rows (6: graph rows from the opening that may move; the outermost row is held), iterations (12), lam (0.5), mu (-0.53), normal_only (true), length_keep (false: project the region's edges to rest length after each fairing pass), length_passes (12),
        min_edge_ratio (0.92) / max_edge_ratio (1.08): the near-isometric edge guard (strength is backed off until every garment edge stays inside), min_body_gap_mm (2.5), max_move_mm (8),
        collapse_keys: [names] (keys that put the piece at an absolute collapsed position: left exactly as they are)}

WHY THIS METHOD.  Without the garment the tail grows smoothly from the lower back (the tail is healthy and is never touched); the angular look is the cloth: ridges and pointed flaps around the opening.
Closing the opening to the tail (tail_opening_hem.py, snug hem) SHORTENED the rim edges, and an edge shortened to 0.6 of its length is stretched past 2x by a flexed hip (crouch 82 -> 153 edges over 2x).  So this writer keeps every
edge within a few percent of its rest length: the displacement is the NORMAL part of a Taubin (lambda|mu) fairing of the region, which changes edge lengths only to second order, and the strength is reduced until the guard holds.  With length_keep every pass is followed by a projection of the region's edges back to their rest lengths: the folds are rounded, not flattened, so their cloth stays.
The same displacement is added to the Basis and to every key except the collapse keys; garment vertices outside the rows and the whole body are compared bit for bit."""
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
me = gar.data
KB = me.shape_keys.key_blocks
mw = np.array(gar.matrix_world)
n_old = len(me.vertices)
orig_pre = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
if int(spec.get("subdivide_rows", 0)) > 0:
    # LOCAL SUBDIVISION of the band of faces within N graph rows of the opening: one cut per edge, new vertices interpolate every shape key, weight, UV and material of the cloth; old vertices keep their indices
    _bm = bmesh.new()
    _bm.from_mesh(me)
    _bm.verts.ensure_lookup_table()
    _bm.edges.ensure_lookup_table()
    _basis_w = (np.c_[orig_pre[KB[0].name], np.ones(n_old)] @ mw.T)[:, :3]
    _hint = np.array(spec["loop_hint_world"], float)
    _adj = {}
    for _e in _bm.edges:
        if _e.is_boundary and np.linalg.norm(_basis_w[_e.verts[0].index] - _hint) < float(spec.get("search_radius_m", 0.16)):
            _adj.setdefault(_e.verts[0].index, []).append(_e.verts[1].index)
            _adj.setdefault(_e.verts[1].index, []).append(_e.verts[0].index)
    _loops, _seen = [], set()
    for _s in _adj:
        if _s in _seen:
            continue
        _comp, _st = [], [_s]
        while _st:
            _v = _st.pop()
            if _v in _seen:
                continue
            _seen.add(_v)
            _comp.append(_v)
            _st.extend(_adj[_v])
        if all(len(_adj[_v]) == 2 for _v in _comp) and len(_comp) >= 8:
            _loops.append(_comp)
    if not _loops:
        raise SystemExit("REFUSED: no closed boundary loop near the opening hint")
    _loop = min(_loops, key=lambda lp: np.linalg.norm(_basis_w[lp].mean(0) - _hint))
    _d = {v: 0 for v in _loop}
    _fr = list(_loop)
    _N = int(spec["subdivide_rows"])
    for _k in range(1, _N + 1):
        _nx = []
        for _v in _fr:
            for _e in _bm.verts[_v].link_edges:
                _w = _e.other_vert(_bm.verts[_v]).index
                if _w not in _d:
                    _d[_w] = _k
                    _nx.append(_w)
        _fr = _nx
    _edges = [_e for _e in _bm.edges if _e.verts[0].index in _d and _e.verts[1].index in _d]
    _t0 = sum(len(f.verts) - 2 for f in _bm.faces)
    bmesh.ops.subdivide_edges(_bm, edges=_edges, cuts=1, use_grid_fill=True, use_only_quads=False)
    _t1 = sum(len(f.verts) - 2 for f in _bm.faces)
    # the shape keys of the new vertices: BMesh interpolates them; the garment's own vertex order for old vertices is untouched
    _bm.to_mesh(me)
    _bm.free()
    me.update()
    KB = me.shape_keys.key_blocks
    spec["_subdivision"] = {"rows": _N, "edges_cut": len(_edges), "new_vertices": len(me.vertices) - n_old, "triangles_added": _t1 - _t0}
mw = np.array(gar.matrix_world)
mwi = np.linalg.inv(mw)
to_w = lambda P: (np.c_[P, np.ones(len(P))] @ mw.T)[:, :3]
orig = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
basis_w = to_w(orig[KB[0].name])
collapse = set(spec.get("collapse_keys") or [])
body_before = np.array([v.co[:] for v in body.data.vertices], np.float32)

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
        loops.append(comp)
if not loops:
    raise SystemExit("REFUSED: no closed boundary loop near the opening hint")
loop = min(loops, key=lambda lp: np.linalg.norm(basis_w[lp].mean(0) - hint))

# --- the region: graph rows from the opening
rows = int(spec.get("rows", 6))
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
members = np.array(sorted(dist))
pos = {v: i for i, v in enumerate(members)}
free = np.array([dist[v] < rows for v in members])          # the outermost row is held
nrm = np.array([bm.verts[v].normal[:] for v in members], float)
nrm = (np.c_[nrm, np.zeros(len(nrm))] @ mw.T)[:, :3]
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
nb_idx = [[pos[w] for w in nbrs[v] if w in pos] for v in members]

# --- Taubin fairing of the region, displacement kept along the normal
P = basis_w[members].copy()
P0 = P.copy()
lam, mu = float(spec.get("lam", 0.5)), float(spec.get("mu", -0.53))
normal_only = bool(spec.get("normal_only", True))
length_keep = bool(spec.get("length_keep", False))
rim_free = bool(spec.get("rim_free", False))
length_passes = int(spec.get("length_passes", 12))
reg_edges = [(pos[e.vertices[0]], pos[e.vertices[1]]) for e in me.edges if e.vertices[0] in pos and e.vertices[1] in pos]
reg_len = [float(np.linalg.norm(basis_w[members[a]] - basis_w[members[b]])) for a, b in reg_edges]
rim_it = int(spec.get("rim_iterations", 0))
loop_pos = [pos[v] for v in loop]
rim_nb = {pos[v]: [pos[w] for w in adj[v]] for v in loop}
loop_mask = np.zeros(len(members), bool)
loop_mask[loop_pos] = True
for _ in range(rim_it):
    # the pointed flaps are rim vertices standing out of the outline: round the OUTLINE itself (a Taubin filter along the closed rim loop, tangential, the shrinkage-free lambda|mu pair)
    for f in (lam, mu):
        Lr = np.array([P[rim_nb[i]].mean(axis=0) - P[i] for i in loop_pos])
        P[loop_pos] = P[loop_pos] + f * Lr * float(spec.get("rim_strength", 1.0))
for _ in range(int(spec.get("iterations", 12))):
    for f in (lam, mu):
        Lv = np.array([P[ids].mean(axis=0) - P[i] if ids else np.zeros(3) for i, ids in enumerate(nb_idx)])
        step = (Lv * nrm).sum(axis=1, keepdims=True) * nrm if normal_only else Lv
        P = P + f * step * free[:, None]
    if length_keep:
        # project every edge of the region back to its rest length (position-based), the outer row held: the fold becomes rounder but keeps its cloth, so the slack that lets the hip flex is not removed
        for _ in range(length_passes):
            for (ia, ib), r0 in zip(reg_edges, reg_len):
                if rim_free and loop_mask[ia] and loop_mask[ib]:
                    continue
                dvec = P[ib] - P[ia]
                ln = np.linalg.norm(dvec)
                if ln < 1e-9:
                    continue
                corr = 0.5 * (ln - r0) / ln * dvec
                wa, wb = float(free[ia]), float(free[ib])
                tot = wa + wb
                if tot == 0:
                    continue
                P[ia] += corr * 2 * wa / tot
                P[ib] -= corr * 2 * wb / tot
D = P - P0

# --- the edge guard and the body-gap guard: back the strength off until both hold
elist = np.array([[e.vertices[0], e.vertices[1]] for e in me.edges])
la = np.linalg.norm(basis_w[elist[:, 0]] - basis_w[elist[:, 1]], axis=1)
lo, hi = float(spec.get("min_edge_ratio", 0.92)), float(spec.get("max_edge_ratio", 1.08))
bv = np.array([body.matrix_world @ v.co for v in body.data.vertices])
gap_min = float(spec.get("min_body_gap_mm", 2.5)) / 1000.0
max_move = float(spec.get("max_move_mm", 8)) / 1000.0


def body_gap(Q):
    out = []
    for c in range(0, len(Q), 64):
        out.append(np.linalg.norm(bv[None, :, :] - Q[c:c + 64, None, :], axis=2).min(axis=1))
    return np.concatenate(out)


gap0 = body_gap(P0)
chosen, tried = None, []
for strength in (1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.1):
    dw = np.zeros((len(me.vertices), 3))
    dw[members] = D * strength
    nb = basis_w + dw
    lb = np.linalg.norm(nb[elist[:, 0]] - nb[elist[:, 1]], axis=1)
    ratio_all = np.where(la > 0.003, lb / np.maximum(la, 1e-12), 1.0)
    on_rim = np.isin(elist[:, 0], members[loop_pos]) & np.isin(elist[:, 1], members[loop_pos])
    rr = ratio_all[~on_rim] if rim_free else ratio_all[la > 0.003]
    rim_rr = ratio_all[on_rim]
    g1 = body_gap(P0 + D * strength)
    # a vertex may not end nearer the body than the floor unless it already was (then it may not get nearer)
    gap_ok = bool(np.all((g1 >= gap_min) | (g1 >= gap0 - 1e-6)))
    mv = float(np.max(np.linalg.norm(D * strength, axis=1)))
    tried.append({"strength": strength, "min_ratio": round(float(rr.min()), 4), "max_ratio": round(float(rr.max()), 4), "gap_ok": gap_ok, "max_move_mm": round(mv * 1000, 2)})
    rim_ok = (not rim_free) or (rim_rr.min() >= float(spec.get("rim_min_edge_ratio", 0.8)) and rim_rr.max() <= float(spec.get("rim_max_edge_ratio", 1.1)))
    tried[-1]["rim_min_ratio"] = round(float(rim_rr.min()), 4)
    if rr.min() >= lo and rr.max() <= hi and gap_ok and mv <= max_move and rim_ok:
        chosen, delta_w = strength, dw
        break
if chosen is None:
    raise SystemExit("REFUSED: no strength keeps every edge within %.2f-%.2f, the body gap and the move limit: %s" % (lo, hi, tried))
bm.free()

delta_l = (np.c_[delta_w, np.zeros(len(delta_w))] @ mwi.T)[:, :3]
moved = np.where(np.linalg.norm(delta_w, axis=1) > 0)[0]
for k in KB:
    arr = orig[k.name].copy()
    if k.name not in collapse:
        arr[moved] += delta_l[moved]
    k.data.foreach_set("co", arr.ravel().astype(np.float32))
me.update()
after = {k.name: np.array([q.co[:] for q in k.data], np.float32) for k in KB}
still = np.setdiff1d(np.arange(len(me.vertices)), moved)
for name, a in after.items():
    if not np.array_equal(a[still], orig[name][still].astype(np.float32)):
        raise SystemExit("REFUSED: key %s changed outside the rows" % name)
    st_old = still[still < n_old]
    if not np.array_equal(a[st_old], orig_pre[name][st_old].astype(np.float32)):
        raise SystemExit("REFUSED: key %s of an original vertex outside the rows differs from the pre-subdivision cloth" % name)
for name in collapse:
    if name in after and not np.array_equal(after[name], orig[name].astype(np.float32)):
        raise SystemExit("REFUSED: collapse key %s changed" % name)
if not np.array_equal(np.array([v.co[:] for v in body.data.vertices], np.float32), body_before):
    raise SystemExit("REFUSED: the body changed")
nd = np.linalg.norm(D * chosen, axis=1)
rep = {"loop_vertices": len(loop), "region_vertices": int(len(members)), "moved_vertices": int(len(moved)), "rows": rows, "strength_chosen": chosen, "tried": tried,
       "max_move_mm": round(float(nd.max()) * 1000, 2), "mean_move_mm": round(float(nd.mean()) * 1000, 2),
       "normal_part_fraction": round(float(np.abs((D * nrm).sum(axis=1)).sum() / max(np.linalg.norm(D, axis=1).sum(), 1e-12)), 3),
       "edge_ratio_window": [lo, hi], "min_body_gap_mm_after": round(float(body_gap(P0 + D * chosen).min()) * 1000, 2), "collapse_keys_untouched": sorted(collapse),
       "keys_shifted": [k.name for k in KB if k.name not in collapse], "tail_and_body_vertices_changed": 0, "subdivision": spec.get("_subdivision"), "garment_triangles_after": int(sum(len(p.vertices) - 2 for p in me.polygons))}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("TAIL CLOTH FAIR OK", json.dumps(rep)[:600])
