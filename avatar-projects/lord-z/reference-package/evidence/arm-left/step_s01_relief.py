"""FOREARM BROAD RELIEF on the separate candidate body only (ARM_A_Body).  1. The forearm faces of both arms are subdivided once (candidate only: the coarse mesh cannot
carry broad forms); original vertices keep their indices, new ones are appended, UVs, weights and shape keys are interpolated by the application.  2. Every vertex of the
subdivided forearms is moved along its own radius by the relief field computed offline (a07_relief.py) on this candidate's own surface; every shape key carries the same
displacement.  The original objects, the garments and everything outside the two forearms are not touched.
ARGS: relief=<npz in ../diagnosis>  smooth=<0..1 subdivision smoothness, default 0.6>"""
import bmesh
import hashlib
import numpy as np
NS = globals()
OUT = D / "candidate"
R = np.load(D.parent / "diagnosis" / str(ARGS.get("relief", "relief_b2.npz")), allow_pickle=True)
ob = bpy.data.objects["ARM_A_Body"]; me = ob.data
n0 = len(me.vertices)
NSEC = R["Left_relief_D"].shape[1]


def coords(X, side):
    c, fd, e1, e2, cfit = R["%s_relief_centre" % side], R["%s_relief_fd" % side], R["%s_relief_e1" % side], R["%s_relief_e2" % side], R["%s_relief_cfit" % side]
    s = (X - c) @ fd
    cl = np.stack([np.polyval(cfit[k], s) for k in range(3)], -1)
    q = X - cl; q = q - np.outer(q @ fd, fd)
    return s, q, np.linalg.norm(q, axis=1), np.arctan2(q @ e2, q @ e1)


def basis_co():
    b = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", b); return b.reshape(-1, 3).astype(float)


X0 = basis_co()
zone = np.zeros(n0, bool)
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    ST = R["%s_relief_ST" % side]; Dg = R["%s_relief_D" % side]
    live = np.where(np.abs(Dg).max(1) > 1e-6)[0]
    s, q, r, th = coords(X0, side)
    zone |= (s > ST[live[0]] - 0.012) & (s < ST[live[-1]] + 0.012) & (r < 0.12) & (sg * X0[:, 0] > 0.2)
bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
faces = [f for f in bm.faces if all(zone[v.index] for v in f.verts)]
edges = list({e for f in faces for e in f.edges})
bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True, smooth=float(ARGS.get("smooth", 0.6)))
bm.to_mesh(me); bm.free(); me.update()
X1 = basis_co()
kept = float(np.abs(X1[:n0] - X0).max())
delta = np.zeros_like(X1)
moved_side = {}
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    ST = R["%s_relief_ST" % side]; Dg = R["%s_relief_D" % side]
    s, q, r, th = coords(X1, side)
    okv = (s > ST[0]) & (s < ST[-1]) & (r < 0.12) & (sg * X1[:, 0] > 0.2)
    fi = np.interp(s[okv], ST, np.arange(len(ST))); i0 = np.clip(np.floor(fi).astype(int), 0, len(ST) - 2); t = fi - i0
    tb = (th[okv] + np.pi) / (2 * np.pi) * NSEC - 0.5; j0 = np.floor(tb).astype(int); wq = tb - j0
    g = lambda i, j: Dg[i, j % NSEC]
    d = (1 - t) * ((1 - wq) * g(i0, j0) + wq * g(i0, j0 + 1)) + t * ((1 - wq) * g(i0 + 1, j0) + wq * g(i0 + 1, j0 + 1))
    delta[okv] = q[okv] / np.maximum(r[okv, None], 1e-9) * d[:, None]
    moved_side[side] = {"vertices_moved": int((np.abs(d) > 1e-7).sum()), "max_out_mm": round(float(d.max()) * 1000, 2), "max_in_mm": round(float(d.min()) * 1000, 2)}
d32 = delta.astype(np.float32)
mv = np.where(np.linalg.norm(delta, axis=1) > 1e-9)[0]
for kb in me.shape_keys.key_blocks:
    b = np.empty(len(me.vertices) * 3, np.float32); kb.data.foreach_get("co", b); b = b.reshape(-1, 3); b[mv] += d32[mv]; kb.data.foreach_set("co", b.ravel())
b = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", b); b = b.reshape(-1, 3); b[mv] += d32[mv]; me.vertices.foreach_set("co", b.ravel())
me.update()
for p_ in me.polygons:
    p_.use_smooth = True
(OUT / "relief_applied.json").write_text(json.dumps({"schema": "lead-arm-candidate-relief-applied/1", "relief": str(ARGS.get("relief", "relief_b2.npz")),
                                                     "relief_sha256": hashlib.sha256((D.parent / "diagnosis" / str(ARGS.get("relief", "relief_b2.npz"))).read_bytes()).hexdigest(),
                                                     "vertices_before": n0, "vertices_after": len(me.vertices), "faces_subdivided": len(faces), "polygons_after": len(me.polygons),
                                                     "original_vertices_moved_by_the_subdivision_itself_mm": round(kept * 1000, 6), "sides": moved_side,
                                                     "shape_keys_carrying_the_displacement": len(me.shape_keys.key_blocks)}, indent=1))
NS["ARM_A_N0"] = n0
