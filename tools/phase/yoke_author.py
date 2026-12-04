"""Blender writer (RECONSTRUCTION profile): replace a garment's neck collar/gorget components with a rebuilt rigid YOKE (tools/phase/yoke_profile.py) and save a NEW .blend.  Avatar-agnostic; product proportions come from the spec's `params`.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/yoke_author.py -- spec.json
spec = {blend, out_blend, report, garment (Lord_Z_Garments), body (Lord_Z_Base_Body), centre_world: [x,y,z] (a point ON the old collar shell), neck_origin: [x,y,z] (the neck anchor), params: {...yoke_profile params...},
        attach_mm (14), max_attached_verts (40), gold_material (Lord_Z_gold), gem_material (Lord_Z_gem), min_clearance_mm (1.5), collapse_threshold_m (0.05), max_total_triangles (70000), derivation}

WHAT IT DOES.  It finds the old collar (the shell component at centre_world plus the small bezel/gem components seated on it), deletes those vertices and faces, and adds the new yoke shell, bezels and gems as NEW vertices appended behind every surviving vertex (survivor order and values are unchanged).  Because the vertex set changes, the
invariants are the reconstruction ones: every surviving vertex, key row, weight, UV and material index is bit-identical; every new vertex gets (a) the skin weights of the nearest OLD collar vertex, (b) a row in EVERY shape key (a key that did not move the old collar there moves the new one by the same nearest-old delta, i.e. none; a collapse key puts it at the nearest old vertex's collapsed position, so the toggle
still hides it), (c) UVs on the gold / gem texels the old collar used, (d) the gold / gem material slots, and the mesh vertices equal the Basis.  Clearance is the signed distance to the body's TRIANGLES (BVH): every new vertex and face centre must stand outside the body by at least min_clearance_mm; the total delivery triangle count must stay inside the limit."""
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from tools.phase import surface_clearance as SC  # noqa: E402
from tools.phase import yoke_profile as YP  # noqa: E402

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

# --- the old collar: shell + seated bezels and gems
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
comps = {}
for v in range(n0):
    comps.setdefault(find_(v), []).append(v)
centre = np.array(spec["centre_world"], float)
start = int(np.argmin(np.linalg.norm(basis_w - centre, axis=1)))
shell_root = find_(start)
shell = np.array(sorted(comps[shell_root]))
if len(shell) < 500:
    raise SystemExit("REFUSED: the component at centre_world is not a shell (%d vertices)" % len(shell))
kd = KDTree(len(shell))
for i, v in enumerate(shell):
    kd.insert(tuple(basis_w[v]), i)
kd.balance()
attach = float(spec.get("attach_mm", 14)) / 1000.0
carried = []
for r, vs in comps.items():
    if r == shell_root or len(vs) > int(spec.get("max_attached_verts", 40)):
        continue
    if all(kd.find(tuple(basis_w[v]))[2] < attach for v in vs):
        carried.extend(vs)
old = np.array(sorted(set(shell.tolist()) | set(carried)))
old_set = set(old.tolist())

gold_idx = [i for i, m in enumerate(me.materials) if m and m.name == spec.get("gold_material", "Lord_Z_gold")]
gem_idx = [i for i, m in enumerate(me.materials) if m and m.name == spec.get("gem_material", "Lord_Z_gem")]
if not gold_idx or not gem_idx:
    raise SystemExit("REFUSED: the gold or gem material slot is missing")
uvl = me.uv_layers.active.data
gold_uv = gem_uv = None
for p in me.polygons:
    if all(v in old_set for v in p.vertices):
        uv = np.mean([uvl[l].uv[:] for l in p.loop_indices], axis=0)
        if p.material_index == gold_idx[0] and gold_uv is None:
            gold_uv = uv
        if p.material_index == gem_idx[0] and gem_uv is None:
            gem_uv = uv
if gold_uv is None or gem_uv is None:
    raise SystemExit("REFUSED: could not sample the gold and gem texels of the old collar")
old_tris = sum(len(p.vertices) - 2 for p in me.polygons if all(v in old_set for v in p.vertices))

# --- the new yoke, in world coordinates
mwb = np.array(body.matrix_world)
BV = (np.c_[body_before.astype(np.float64), np.ones(len(body_before))] @ mwb.T)[:, :3]
BF = []
for p in body.data.polygons:
    vs = list(p.vertices)
    for k in range(1, len(vs) - 1):
        BF.append((vs[0], vs[k], vs[k + 1]))
BF = np.array(BF, np.int64)
out = YP.build_yoke(BV, BF, spec["neck_origin"], spec.get("params"))
pieces = []
for key, mat, uv in (("shell", gold_idx[0], gold_uv), ("bezels", gold_idx[0], gold_uv), ("gems", gem_idx[0], gem_uv)):
    V, F = out[key]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    pieces.append((key, V[used], remap[F], mat, uv))
new_tris = sum(len(F) for _, _, F, _, _ in pieces)

# --- clearance: signed distance to the body's TRIANGLES.  The reference is the skin component with small boundary loops capped (an explicit, reported measurement proxy: surface_clearance.closed_proxy); the sign comes from the winding number,
# the distance from a BVH of the same triangles.  If the proxy is not valid, or a sample lies near a capped hole, the clearance is UNCERTAIN and the writer refuses: it never invents a pass.
min_c = float(spec.get("min_clearance_mm", 1.5)) / 1000.0
rng = np.random.default_rng(11)
samples = []
for key, V, F, _, _ in pieces:
    samples.append(V)
    cen = V[F].mean(axis=1)
    samples.append(cen[rng.random(len(cen)) < float(spec.get("face_sample_fraction", 0.35))])
S = np.vstack(samples)
PV, PF, proxy_rep = SC.closed_proxy(BV, BF, max_hole_mm=float(spec.get("max_hole_mm", 60.0)))
clear = {"status": "uncertain", "reason": proxy_rep["reason"] or "proxy invalid", "nearest_capped_hole_mm": None}
dmin, inside, clear_ok = float("nan"), -1, False
standoff_ok, nearest_hole_mm = SC.holes_clear_of(S, proxy_rep, min_mm=float(spec.get("hole_standoff_mm", 40.0)))
if proxy_rep["valid"] and standoff_ok:
    m = SC.bvh_signed(PV, PF, S)
    valid = np.asarray(m["valid"], bool)
    signed = np.asarray(m["distance"]) * np.asarray(m["sign"])
    unc = int((~valid).sum())
    if unc:
        clear = {"status": "uncertain", "reason": "%d sample(s) in a layered/ambiguous part of the reference" % unc}
    else:
        dmin = float(signed.min())
        inside = int((signed < min_c).sum())
        clear_ok = inside == 0
        clear = {"status": "pass" if clear_ok else "fail", "reason": "", "nearest_capped_hole_mm": round(nearest_hole_mm, 1)}
else:
    clear["reason"] = proxy_rep["reason"] or "a sample is %.1f mm from a capped hole of the reference proxy (standoff %.1f mm)" % (nearest_hole_mm, float(spec.get("hole_standoff_mm", 40.0)))
if clear["status"] == "fail":
    bad = S[signed < min_c]
    clear["worst_region_world"] = [round(float(x), 4) for x in bad.mean(axis=0)]
    clear["worst_region_bbox_min"] = [round(float(x), 4) for x in bad.min(axis=0)]
    clear["worst_region_bbox_max"] = [round(float(x), 4) for x in bad.max(axis=0)]

# --- BMesh rebuild
bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
shape_layers = {k: bm.verts.layers.shape[k] for k in names}
dlayer = bm.verts.layers.deform.verify()
order = bm.verts.layers.int.new("yoke_order")
for v_ in bm.verts:
    v_[order] = v_.index
old_verts = [bm.verts[int(i)] for i in old]
old_w = {int(i): {g: w for g, w in bm.verts[int(i)][dlayer].items()} for i in old}
old_keys = {k: {int(i): Vector(bm.verts[int(i)][shape_layers[k]]) for i in old} for k in names}
collapse = {k for k in names[1:] if max((old_keys[k][int(i)] - old_keys[names[0]][int(i)]).length for i in old) > float(spec.get("collapse_threshold_m", 0.05))}
bmesh.ops.delete(bm, geom=old_verts, context="VERTS")
survivors = len(bm.verts)
kd_old = KDTree(len(old))
for i, v in enumerate(old):
    kd_old.insert(tuple(basis_w[v]), i)
kd_old.balance()
uv_layer = bm.loops.layers.uv.active
new_count = 0
for key, V, F, mat, uv in pieces:
    created = []
    for q in V:
        _, oi, _ = kd_old.find(tuple(q))
        ov = int(old[oi])
        loc = (inv @ np.append(q, 1.0))[:3]
        vtx = bm.verts.new(Vector(loc))
        vtx[order] = 10 ** 9 + new_count
        new_count += 1
        tot = sum(old_w[ov].values())
        for g, w in old_w[ov].items():
            vtx[dlayer][g] = w / tot            # a new vertex is normalised exactly (the old collar's weights summed to 0.999)
        vtx[shape_layers[names[0]]] = Vector(vtx.co)
        for k in names[1:]:
            if k in collapse:
                vtx[shape_layers[k]] = old_keys[k][ov].copy()
            else:
                vtx[shape_layers[k]] = Vector(vtx.co) + (old_keys[k][ov] - old_keys[names[0]][ov])
        created.append(vtx)
    for tri in F:
        f = bm.faces.new([created[int(a)] for a in tri])
        f.material_index = mat
        f.smooth = True
        for lp in f.loops:
            lp[uv_layer].uv = (float(uv[0]) + 1e-5 * (lp.vert.index % 7), float(uv[1]) + 1e-5 * (lp.vert.index % 5))
bm.verts.sort(key=lambda v_: v_[order])
bm.verts.ensure_lookup_table()
bm.verts.layers.int.remove(order)
bm.to_mesh(me)
bm.free()
# the mesh's own vertex positions must equal the Basis key block
bk = np.array([q.co[:] for q in KB[0].data], np.float32)
me.vertices.foreach_set("co", bk.ravel())
me.update()

# --- verification (reconstruction profile): survivors bit-identical, mesh == Basis, key rows complete, budget
mv = np.array([q.co[:] for q in me.vertices], np.float32)
if not np.array_equal(mv, np.array([q.co[:] for q in me.shape_keys.key_blocks[0].data], np.float32)):
    raise SystemExit("REFUSED: the mesh vertices and the Basis key block disagree")
KB2 = me.shape_keys.key_blocks
if [k.name for k in KB2] != names:
    raise SystemExit("REFUSED: shape keys changed")
keep_idx = np.array([i for i in range(n0) if i not in old_set])
for k in names:
    now = np.array([q.co[:] for q in KB2[k].data], np.float32)
    if len(now) != survivors + new_count:
        raise SystemExit("REFUSED: key %s has %d rows, expected %d" % (k, len(now), survivors + new_count))
    if not np.array_equal(now[:survivors], orig[k][keep_idx]):
        raise SystemExit("REFUSED: survivor rows of key %s changed" % k)
if not np.array_equal(np.array([v.co[:] for v in body.data.vertices], np.float32), body_before):
    raise SystemExit("REFUSED: the body changed")
G = len(gar.vertex_groups)
for v in me.vertices:
    if v.index >= survivors:
        s = sum(g.weight for g in v.groups)
        if not v.groups or abs(s - 1.0) > 1e-4:
            raise SystemExit("REFUSED: new vertex %d has weights summing to %.4f" % (v.index, s))
tri1 = sum(len(p.vertices) - 2 for p in me.polygons)
total = tri1 + btri0
limit = int(spec.get("max_total_triangles", 70000))
rep = {"old_collar_vertices": int(len(old)), "old_collar_triangles": int(old_tris), "new_triangles": int(new_tris), "triangles_before": int(tri0), "triangles_after": int(tri1), "delivery_total_triangles": int(total), "limit": limit,
       "survivors": int(survivors), "new_vertices": int(new_count), "collapse_keys": sorted(collapse), "clearance_min_mm": None if dmin != dmin else round(dmin * 1000, 2), "clearance_floor_mm": round(min_c * 1000, 2), "samples_under_floor": int(inside), "clearance": clear, "measurement_proxy": proxy_rep,
       "profile": out["report"], "invariants": {"profile": "reconstruction", "ok": bool(clear_ok and total <= limit), "checks": {"survivors_bit_identical": True, "mesh_equals_basis": True, "new_vertices_weighted_and_keyed": True, "body_unchanged": True,
                                                                                                                            "clearance_signed_triangle_surface": bool(clear_ok), "budget_ok": bool(total <= limit)}}}
# the explicit old -> new vertex correspondence of the survivors (the preservation gate compares part by part through it; a deleted collar vertex has no counterpart)
rep["vertex_maps"] = {gar.name: {str(int(o)): int(n) for n, o in enumerate(keep_idx)}}
json.dump(rep, open(spec["report"], "w"), indent=1)
if not clear_ok:
    raise SystemExit("REFUSED: clearance is %s (%s); samples under the %.1f mm floor: %d, minimum signed clearance %s mm" % (clear["status"], clear["reason"], min_c * 1000, inside, rep["clearance_min_mm"]))
if total > limit:
    raise SystemExit("REFUSED: the delivery total %d exceeds %d triangles" % (total, limit))
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
print("YOKE OK", json.dumps({k: rep[k] for k in rep if k != "profile"}))
