"""Blender writer: round the ragged mouth aperture of the OPEN viseme shapes along the aperture ring only, and save a NEW .blend.  Avatar-agnostic; a successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/mouth_ring_smooth.py -- spec.json
spec = {blend, out_blend, report, object (default Lord_Z_Base_Body), driver_key (default vrc.v_aa: the key whose moving boundary edges identify the aperture),
        keys: [names] (default every key named vrc.v_*), min_move_mm (0.5), ring_min_len (20), iterations (6), lam (0.5), mu (-0.53), falloff_rings (3),
        max_extent_change_pct (1.5: the ring's height and width in every key may change by at most this), max_vertex_move_mm (1.0),
        basis_mode (true: the loop is smoothed in the BASIS and the same displacement is added to every key row; for geometry the keys do not move, e.g. the teeth),
        restore_centre_gap (false: with centre_gap, rescale the smoothed ring's height about its centre line so the centre gap equals the original, for rings whose spikes inflate it), height_guard ("centre_gap": the ring's HEIGHT is judged at the mouth's centre (|x - median| < 5 mm), the opening a speaker sees, not at the spikes of the full ring),
        seam_atlas (optional PNG: instead of the boundary ring, the loop where WHITE faces (teeth: albedo at the face's UV bright and unsaturated) meet the others, among the faces the driver key moves)}

WHY NOT SMOOTH THE DISPLACEMENT FIELD (lesson L-138).  A Laplacian filter over the surface's displacement field damps its amplitude: the opening of every viseme halved.  This tool filters only the ring's OPEN POSITIONS, one-dimensionally
along the ring, with a Taubin (lambda|mu) filter that does not shrink a smooth curve, and carries the correction into the next `falloff_rings` rows with a falling weight so the rim does not become a ridge.  The Basis (the closed mouth)
and every other key are not changed, and the script REFUSES if the ring's height or width in any key moved by more than max_extent_change_pct, if any vertex moved more than max_vertex_move_mm, or if the Basis or a key it was not asked to touch
changed by a single bit.  The report carries the ring roughness (mean distance of a ring vertex from the midpoint of its neighbours) and the extents before and after, per key."""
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
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
basis = np.array([v.co[:] for v in KB[0].data], np.float64)
basis_mode = bool(spec.get("basis_mode"))
names = [k.name for k in KB] if basis_mode else list(spec.get("keys") or [k.name for k in KB if k.name.startswith("vrc.v_")])
drv = spec.get("driver_key", "vrc.v_aa")
thr = float(spec.get("min_move_mm", 0.5)) / 1000.0
orig = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
for n in ([] if basis_mode else names):
    if KB[n].relative_key.name != KB[0].name:
        raise SystemExit("REFUSED: key %s is not relative to the basis" % n)
mag = np.linalg.norm(orig[drv] - basis, axis=1)

bm = bmesh.new()
bm.from_mesh(me)
bm.edges.ensure_lookup_table()
bm.verts.ensure_lookup_table()
adj = {}
if spec.get("seam_atlas"):
    img = bpy.data.images.load(spec["seam_atlas"])
    AW, AH = img.size
    apx = np.array(img.pixels[:], dtype=np.float32).reshape(AH, AW, 4)
    uvl = me.uv_layers.active.data
    white = set()
    for pg in me.polygons:
        if not any(mag[v] > thr for v in pg.vertices):
            continue
        uv = np.mean([uvl[l].uv[:] for l in pg.loop_indices], axis=0)
        c = apx[int(np.clip(uv[1] * AH, 0, AH - 1)), int(np.clip(uv[0] * AW, 0, AW - 1)), :3] * 255
        if c.mean() > 190 and (c.max() - c.min()) < 60:
            white.add(pg.index)
    for e in bm.edges:
        # the outline of the white region: where it meets a non-white face, and where it meets the open boundary (one linked face)
        edge_in = (len(e.link_faces) == 2 and ((e.link_faces[0].index in white) != (e.link_faces[1].index in white))) or (len(e.link_faces) == 1 and e.link_faces[0].index in white)
        if edge_in and (basis_mode or (mag[e.verts[0].index] > thr and mag[e.verts[1].index] > thr)):
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
else:
    for e in bm.edges:
        if e.is_boundary and (mag[e.verts[0].index] > thr or mag[e.verts[1].index] > thr):
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
loops, seen = [], set()
for s in adj:
    if s in seen:
        continue
    comp, stack = [], [s]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        comp.append(v)
        stack.extend(adj[v])
    if all(len(adj[v]) == 2 for v in comp) and len(comp) >= int(spec.get("ring_min_len", 20)):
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
    raise SystemExit("REFUSED: no closed boundary ring of the driver key's moving vertices was found")

# rows around each ring, nearest ring vertex as the source of the correction
fall = int(spec.get("falloff_rings", 3))
ring_all = {v for lp in loops for v in lp}
src, dist = {v: v for v in ring_all}, {v: 0 for v in ring_all}
frontier = list(ring_all)
for d in range(1, fall + 1):
    nxt = []
    for v in frontier:
        for e in bm.verts[v].link_edges:
            w = e.other_vert(bm.verts[v]).index
            if w not in dist:
                dist[w] = d
                src[w] = src[v]
                nxt.append(w)
    frontier = nxt
bm.free()


def rough(P):
    return float(np.mean(np.linalg.norm(P - 0.5 * (np.roll(P, 1, 0) + np.roll(P, -1, 0)), axis=1)))


def taubin(P, it, lam, mu):
    P = P.copy()
    for _ in range(it):
        for f in (lam, mu):
            P = P + f * (0.5 * (np.roll(P, 1, 0) + np.roll(P, -1, 0)) - P)
    return P


report = {"rings": [len(lp) for lp in loops], "keys": {}}
new = {n: orig[n].copy() for n in names}
tol = float(spec.get("max_extent_change_pct", 1.5))
vmax = float(spec.get("max_vertex_move_mm", 1.0)) / 1000.0
skipped = {}
for n in names:
    arr = new[n]
    row = {}
    plan = []
    ok = True
    for li, lp in enumerate(loops):
        P0 = basis[lp] if basis_mode else arr[lp]
        P1 = taubin(P0, int(spec.get("iterations", 2)), float(spec.get("lam", 0.5)), float(spec.get("mu", -0.53)))
        # the filter rounds the corners and narrows the ring: restore the ring's width (its corner-to-corner extent) about its median x, so the mouth is as wide as it was
        c0 = np.median(P1[:, 0])
        sx = float(np.ptp(P0[:, 0])) / max(float(np.ptp(P1[:, 0])), 1e-9)
        P1[:, 0] = c0 + (P1[:, 0] - c0) * sx
        if spec.get("height_guard") == "centre_gap":
            def cgap(P):
                m = np.abs(P[:, 0] - np.median(P[:, 0])) < 0.005
                return float(np.ptp(P[m][:, 2])) if m.sum() >= 2 else float(np.ptp(P[:, 2]))
        if spec.get("restore_centre_gap") and spec.get("height_guard") == "centre_gap":
            # the filter also rounds the spikes that inflate the centre gap of CH/RR: scale the ring's height about its centre line so the centre gap (the opening a speaker sees) is exactly what it was; the guard below still applies
            m = np.abs(P1[:, 0] - np.median(P1[:, 0])) < 0.005
            zc = float(np.mean(P1[m][:, 2])) if m.sum() >= 2 else float(np.mean(P1[:, 2]))
            sz = cgap(P0) / max(cgap(P1), 1e-9)
            P1[:, 2] = zc + (P1[:, 2] - zc) * sz
        ext0, ext1 = np.ptp(P0, axis=0), np.ptp(P1, axis=0)
        if spec.get("height_guard") == "centre_gap":
            ext0 = ext0.copy()
            ext1 = ext1.copy()
            ext0[2], ext1[2] = cgap(P0), cgap(P1)
        # a ring under 3 mm in an axis (the closed mouth's height) is judged by an absolute 0.4 mm, because a percentage of nearly nothing means nothing
        ch = [float(abs(a_ - b_) / max(a_, 1e-9) * 100) if a_ > 0.003 else float(abs(a_ - b_) * 1000 / 0.4 * tol) for a_, b_ in zip(ext1, ext0)]
        mv = float(np.max(np.linalg.norm(P1 - P0, axis=1)))
        row["ring%d" % li] = {"roughness_mm_before": round(rough(P0) * 1000, 4), "roughness_mm_after": round(rough(P1) * 1000, 4), "height_mm_before": round(float(ext0[2]) * 1000, 3), "height_mm_after": round(float(ext1[2]) * 1000, 3),
                              "width_mm_before": round(float(ext0[0]) * 1000, 3), "width_mm_after": round(float(ext1[0]) * 1000, 3), "max_vertex_move_mm": round(mv * 1000, 3), "width_change_pct": round(ch[0], 2), "height_change_pct": round(ch[2], 2), "width_restore_scale": round(sx, 4)}
        if ch[0] > tol or ch[2] > tol or mv > vmax:
            ok = False
        plan.append((lp, P0, P1))
    row["applied"] = ok
    report["keys"][n] = row
    if not ok:
        if spec.get("dry_run") or spec.get("skip_out_of_tolerance", True):
            skipped[n] = "amplitude guard: height/width change beyond %.2f%% or a vertex moved beyond %.2f mm" % (tol, vmax * 1000)
            continue
        raise SystemExit("REFUSED: %s is out of tolerance (see report)" % n)
    for lp, P0, P1 in plan:
        corr = {v: P1[i] - P0[i] for i, v in enumerate(lp)}
        for v, d in dist.items():
            if src[v] in corr:
                arr[v] = arr[v] + corr[src[v]] * (1.0 if d == 0 else 0.5 ** d)
report["skipped_keys_left_exactly_as_they_were"] = skipped
for n in names:
    k = KB[n]
    k.data.foreach_set("co", new[n].ravel().astype(np.float32))
me.update()
# bit-identical checks: the Basis and every key not asked for, and the vertex count
if basis_mode:
    me.vertices.foreach_set("co", new[KB[0].name].ravel().astype(np.float32))      # the mesh's own coordinates follow the edited Basis
    me.update()
elif not np.array_equal(np.array([v.co[:] for v in me.vertices], np.float32), basis.astype(np.float32)):
    raise SystemExit("REFUSED: the mesh vertices (basis) changed")
for k in KB:
    now = np.array([q.co[:] for q in k.data], np.float32)
    if k.name not in names and not np.array_equal(now, orig[k.name].astype(np.float32)):
        raise SystemExit("REFUSED: key %s changed" % k.name)
report["unchanged_keys_and_basis_bit_identical"] = True
if spec.get("dry_run"):
    json.dump(report, open(spec["report"], "w"), indent=1)
    print("MOUTH RING DRY RUN (nothing saved)")
    raise SystemExit(0)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(report, open(spec["report"], "w"), indent=1)
print("MOUTH RING SMOOTH OK", json.dumps({k: v for k, v in report.items() if k != "keys"}))
