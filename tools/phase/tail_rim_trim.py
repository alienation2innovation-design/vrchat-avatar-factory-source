"""Blender writer: TRIM the pointed flaps of cloth that protrude into a garment's tail opening, so the opening's outline is smooth, and save a NEW .blend.  Avatar-agnostic; a successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/tail_rim_trim.py -- spec.json
spec = {blend, out_blend, report, garment (Lord_Z_Garments), body (Lord_Z_Base_Body), loop_hint_world: [x,y,z] (a point at the opening), search_radius_m (0.16),
        protrusion_mm (2.0: a rim vertex that stands this far INSIDE the smoothed outline is a flap), smooth_iterations (8), lam (0.5), mu (-0.53), max_passes (24), max_removed_vertices (24)}

WHY CUTTING, NOT MOVING.  Closing or rounding the rim (tail_opening_hem.py, tail_cloth_fair.py rim modes) SHORTENS rim edges (to 0.48-0.6 of rest length) and the cloth around the opening is already the slack the hip needs, so every moving
method made crouch and sit worse (measured).  Deleting a flap changes NO remaining edge: every surviving edge keeps its rest length and its shape-key rows, and the faces that carried the over-stretched, folded-over triangles at the flap
tip simply no longer exist.  The outline becomes smoother because its spikes are gone, the opening only grows by the flaps, and the triangle count falls.

Each pass: order the closed rim loop, smooth it (Taubin, shrinkage-free), and for every rim vertex measure how far it stands inside the smoothed outline along its direction from the loop centre (its protrusion).  The single worst vertex
above `protrusion_mm` is deleted with its faces, unless that would pinch the outline (the loop must stay ONE closed manifold loop).  Refuses to run if the loop is not found.  The body, every other garment vertex and every shape-key row of the survivors
are compared bit for bit; the report lists every removed vertex (index, protrusion, position) and the outline roughness before and after."""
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
n0 = len(me.vertices)
tri0 = sum(len(p.vertices) - 2 for p in me.polygons)
orig = {k.name: np.array([q.co[:] for q in k.data], np.float32) for k in KB}
basis_w = (np.c_[orig[KB[0].name].astype(np.float64), np.ones(n0)] @ mw.T)[:, :3]
body_before = np.array([v.co[:] for v in body.data.vertices], np.float32)
hint = np.array(spec["loop_hint_world"], float)
rad = float(spec.get("search_radius_m", 0.16))
thr = float(spec.get("protrusion_mm", 2.0)) / 1000.0
lam, mu = float(spec.get("lam", 0.5)), float(spec.get("mu", -0.53))
bm = bmesh.new()
bm.from_mesh(me)
order_layer = bm.verts.layers.int.new("rim_order")
for v in bm.verts:
    v[order_layer] = v.index
bm.verts.ensure_lookup_table()
by_orig = {v[order_layer]: v for v in bm.verts}


def find_loop():
    adj = {}
    for e in bm.edges:
        if e.is_boundary and np.linalg.norm(basis_w[e.verts[0][order_layer]] - hint) < rad:
            a, b = e.verts[0][order_layer], e.verts[1][order_layer]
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
            order = [comp[0]]
            prev = None
            while True:
                nxt = [w for w in adj[order[-1]] if w != prev]
                prev = order[-1]
                if nxt[0] == order[0] or len(order) > len(comp):
                    break
                order.append(nxt[0])
            if len(order) == len(comp):
                loops.append(order)
    if not loops:
        return None
    return min(loops, key=lambda lp: np.linalg.norm(basis_w[lp].mean(0) - hint))


def protrusions(loop):
    P = basis_w[loop].copy()
    S = P.copy()
    for _ in range(int(spec.get("smooth_iterations", 8))):
        for f in (lam, mu):
            S = S + f * (0.5 * (np.roll(S, 1, 0) + np.roll(S, -1, 0)) - S)
    c = P.mean(0)
    u = P - c
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return ((S - P) * u).sum(axis=1), P, S


def rough(P):
    return float(np.mean(np.linalg.norm(P - 0.5 * (np.roll(P, 1, 0) + np.roll(P, -1, 0)), axis=1)))


loop = find_loop()
if loop is None:
    raise SystemExit("REFUSED: no closed boundary loop near the opening hint")
m0, P0, _ = protrusions(loop)
rough0, len0 = rough(P0), len(loop)
removed, banned = [], set()
for _ in range(int(spec.get("max_passes", 24))):
    if len(removed) >= int(spec.get("max_removed_vertices", 24)):
        break
    m, P, S = protrusions(loop)
    cand = [i for i in np.argsort(-m) if m[i] > thr and loop[i] not in banned]
    if not cand:
        break
    done = False
    for i in cand:
        vi = loop[i]
        snapshot = bm.copy()
        bmesh.ops.delete(bm, geom=[by_orig[vi]], context="VERTS")
        bm.verts.ensure_lookup_table()
        by2 = {v[order_layer]: v for v in bm.verts}
        old_by, by_orig = by_orig, by2
        nl = find_loop()
        if nl is not None and len(nl) >= 8 and not any(len(e.link_faces) > 2 for e in bm.edges):
            removed.append({"orig_index": int(vi), "protrusion_mm": round(float(m[i]) * 1000, 2), "position_world_m": [round(float(x), 4) for x in basis_w[vi]]})
            loop = nl
            snapshot.free()
            done = True
            break
        # a pinch (the outline stopped being one closed loop): put the vertex back and try the next one
        bm.free()
        bm = snapshot
        bm.verts.ensure_lookup_table()
        order_layer = bm.verts.layers.int["rim_order"]
        by_orig = {v[order_layer]: v for v in bm.verts}
        banned.add(vi)
    if not done:
        break
m1, P1, _ = protrusions(loop)
bm.to_mesh(me)
bm.free()
if "rim_order" in me.attributes:
    me.attributes.remove(me.attributes["rim_order"])
me.update()

# --- verification: survivors keep their order, positions in every key, and the body is untouched
removed_set = {r["orig_index"] for r in removed}
kept = np.array([i for i in range(n0) if i not in removed_set])
if len(me.vertices) != len(kept):
    raise SystemExit("REFUSED: vertex bookkeeping %d vs %d" % (len(me.vertices), len(kept)))
KB = me.shape_keys.key_blocks
for k in KB:
    now = np.array([q.co[:] for q in k.data], np.float32)
    if not np.array_equal(now, orig[k.name][kept]):
        raise SystemExit("REFUSED: key %s of a surviving vertex changed" % k.name)
if not np.array_equal(np.array([v.co[:] for v in body.data.vertices], np.float32), body_before):
    raise SystemExit("REFUSED: the body changed")
tri1 = sum(len(p.vertices) - 2 for p in me.polygons)
rep = {"loop_vertices_before": len0, "loop_vertices_after": len(loop), "removed_vertices": removed, "triangles_before": tri0, "triangles_after": tri1,
       "max_protrusion_mm_before": round(float(m0.max()) * 1000, 2), "max_protrusion_mm_after": round(float(m1.max()) * 1000, 2),
       "outline_roughness_mm_before": round(rough0 * 1000, 3), "outline_roughness_mm_after": round(rough(P1) * 1000, 3),
       "surviving_vertices_and_all_key_rows_bit_identical": True, "body_bit_identical": True, "no_vertex_added": True}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("TAIL RIM TRIM OK", json.dumps(rep)[:600])
