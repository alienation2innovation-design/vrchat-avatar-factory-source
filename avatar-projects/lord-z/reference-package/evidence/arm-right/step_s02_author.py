"""FOREARM AS AN AUTHORED SURFACE on the separate candidate body only (ARM_A_Body).  1. The faces of both forearms between the elbow blend and the hand boundary are
subdivided once (candidate only; original vertices keep their indices, new ones are appended; UVs, weights and shape keys are interpolated by the application; no new
vertex lies beyond the transition zone's end, where the protected hand begins).  2. Every vertex in that span is placed ON the authored surface computed offline
(a09_author.py): its radius about the forearm's centreline is REPLACED by the authored radius (weighted only inside the two short blends at the elbow and at the hand
boundary).  Every shape key carries the same displacement.  The original objects, the garments, the hand and everything outside the two forearms are not touched.
ARGS: author=<npz in ../diagnosis>"""
import bmesh
import hashlib
import numpy as np
NS = globals()
OUT = D / "candidate"
src = D.parent / "diagnosis" / str(ARGS["author"])
R = np.load(src, allow_pickle=True)
ob = bpy.data.objects["ARM_A_Body"]; me = ob.data
n0 = len(me.vertices)
NSEC = R["Left_R"].shape[1]


def coords(X, side):
    c, fd, e1, e2, cfit = R["%s_centre" % side], R["%s_fd" % side], R["%s_e1" % side], R["%s_e2" % side], R["%s_cfit" % side]
    s = (X - c) @ fd
    cl = np.stack([np.polyval(cfit[k], s) for k in range(3)], -1)
    q = X - cl; q = q - np.outer(q @ fd, fd)
    return s, q, np.linalg.norm(q, axis=1), np.arctan2(q @ e2, q @ e1)


def basis_co():
    b = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", b); return b.reshape(-1, 3).astype(float)


X0 = basis_co()
zone = np.zeros(n0, bool)
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    ST, w = R["%s_ST" % side], R["%s_w" % side]
    live = np.where(w > 1e-6)[0]
    s, q, r, th = coords(X0, side)
    zone |= (s > ST[live[0]] - 0.010) & (s < float(R["%s_s_end" % side])) & (r < 0.12) & (sg * X0[:, 0] > 0.15)
bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
faces = [f for f in bm.faces if all(zone[v.index] for v in f.verts)]
edges = list({e for f in faces for e in f.edges})
bmesh.ops.subdivide_edges(bm, edges=edges, cuts=int(float(ARGS.get("cuts", 1))), use_grid_fill=True, smooth=0.0)
bm.to_mesh(me); bm.free(); me.update()
X1 = basis_co()
kept = float(np.abs(X1[:n0] - X0).max())
delta = np.zeros_like(X1)
wv_all = np.zeros(len(X1))
moved_side = {}
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    ST, w, Rt = R["%s_ST" % side], R["%s_w" % side], R["%s_R" % side]
    s_end = float(R["%s_s_end" % side])
    s, q, r, th = coords(X1, side)
    okv = (s > ST[0]) & (s < s_end) & (r < 0.12) & (sg * X1[:, 0] > 0.15)
    fi = np.interp(s[okv], ST, np.arange(len(ST))); i0 = np.clip(np.floor(fi).astype(int), 0, len(ST) - 2); t = fi - i0
    tb = (th[okv] + np.pi) / (2 * np.pi) * NSEC - 0.5; j0 = np.floor(tb).astype(int); wq = tb - j0
    g = lambda i, j: Rt[i, j % NSEC]
    target = (1 - t) * ((1 - wq) * g(i0, j0) + wq * g(i0, j0 + 1)) + t * ((1 - wq) * g(i0 + 1, j0) + wq * g(i0 + 1, j0 + 1))
    d = np.interp(s[okv], ST, w) * (target - r[okv])
    wv_all[okv] = np.maximum(wv_all[okv], np.interp(s[okv], ST, w))
    delta[okv] = q[okv] / np.maximum(r[okv, None], 1e-9) * d[:, None]
    new_beyond = int(((s[n0:] >= s_end) & (r[n0:] < 0.12) & (sg * X1[n0:, 0] > 0.15)).sum())
    moved_side[side] = {"vertices_moved": int((np.abs(d) > 1e-7).sum()), "max_out_mm": round(float(d.max()) * 1000, 2), "max_in_mm": round(float(d.min()) * 1000, 2), "new_vertices_beyond_the_zone_end": new_beyond,
                        "moved_s_range_mm": [round(float(s[okv][np.abs(d) > 1e-7].min()) * 1000, 1), round(float(s[okv][np.abs(d) > 1e-7].max()) * 1000, 1)], "zone_end_mm": round(s_end * 1000, 1)}
    assert new_beyond == 0, "a new vertex lies in the protected hand"
d32 = delta.astype(np.float32)
mv = np.where(np.linalg.norm(delta, axis=1) > 1e-9)[0]
for kb in me.shape_keys.key_blocks:
    b = np.empty(len(me.vertices) * 3, np.float32); kb.data.foreach_get("co", b); b = b.reshape(-1, 3); b[mv] += d32[mv]; kb.data.foreach_set("co", b.ravel())
b = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", b); b = b.reshape(-1, 3); b[mv] += d32[mv]; me.vertices.foreach_set("co", b.ravel())
me.update()
for p_ in me.polygons:
    p_.use_smooth = True
# 3. SHADING NORMALS.  The body carries custom split normals (the generated model's own shading, cords included): they are stored per face corner and do not follow a
# change of shape, so a reshaped surface would still be SHADED as the old one.  In the authored span each corner's normal becomes the new surface's own smooth normal
# (weighted like the shape inside the two blends); every corner outside the span keeps its stored normal exactly.
nl = len(me.loops)
lv = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
cn = np.empty(nl * 3, np.float32); me.corner_normals.foreach_get("vector", cn); cn = cn.reshape(-1, 3).astype(float)
vn = np.empty(len(me.vertices) * 3, np.float32); me.vertex_normals.foreach_get("vector", vn); vn = vn.reshape(-1, 3).astype(float)
wl = wv_all[lv][:, None]
nn = cn * (1 - wl) + vn[lv] * wl
nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
had = bool(me.has_custom_normals)
_a = wv_all[lv] > 0.99
stale = float(np.median(np.degrees(np.arccos(np.clip((cn[_a] * vn[lv][_a]).sum(1), -1, 1))))) if _a.any() else 0.0
if had and stale > 0.5:                                             # only when the stored normals really disagree with the new surface; otherwise nothing is rewritten
    me.normals_split_custom_set([tuple(x) for x in nn.tolist()])
    me.update()
    cn2 = np.empty(nl * 3, np.float32); me.corner_normals.foreach_get("vector", cn2); cn2 = cn2.reshape(-1, 3).astype(float)
    outside = wv_all[lv] <= 0
    normals_rep = {"corners": nl, "corners_given_the_new_surface_normal": int((~outside).sum()), "corners_kept": int(outside.sum()),
                   "kept_corners_max_change_deg": round(float(np.degrees(np.arccos(np.clip((cn2[outside] * cn[outside]).sum(1), -1, 1))).max()), 4),
                   "authored_corners_stored_vs_geometric_before_deg (median, max)": [round(float(x), 2) for x in np.percentile(np.degrees(np.arccos(np.clip((cn[wv_all[lv] > 0.99] * vn[lv][wv_all[lv] > 0.99]).sum(1), -1, 1))), [50, 100])]}
else:
    normals_rep = {"custom_normals": had, "rewritten": False, "stored_vs_new_surface_median_deg_in_the_authored_span": round(stale, 3), "note": "the stored corner normals already follow the surface (they are kept relative to it); none was rewritten"}
tag = str(ARGS.get("tag", "x"))
(OUT / ("authored_applied_%s.json" % tag)).write_text(json.dumps({"schema": "lead-arm-candidate-authored-applied/1", "author": src.name, "author_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                                                               "vertices_before": n0, "vertices_after": len(me.vertices), "faces_subdivided": len(faces), "polygons_after": len(me.polygons),
                                                               "original_vertices_moved_by_the_subdivision_itself_mm": round(kept * 1000, 6), "body_had_custom_split_normals": had, "normals": normals_rep, "sides": moved_side,
                                                               "shape_keys_carrying_the_displacement": len(me.shape_keys.key_blocks)}, indent=1))
NS["ARM_A_N0"] = n0
