"""Blender writer: remove spikes that a shape key INTRODUCES in a declared vertex range (a ragged rim in an open mouth shape, a pinched row in a pose key), leave the Basis and every other key exactly as they were, and save a NEW .blend.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/key_spike_smooth.py -- spec.json
spec = {blend, out_blend, report, object, region [first, last] (vertex index range, inclusive), keys [names], spike_mm (0.6: a vertex is a spike in a key when its distance from the mean of its neighbours exceeds the same distance in the Basis by more than this),
        basis_mode (false: find spikes in the Basis itself and apply the same displacement to the Basis and every key; `keys` is ignored), grow_rings (1: the spike set is grown by this many mesh rings so the repair blends), iterations (20), lam (0.5), mu (-0.53) (Taubin, so a smooth curve does not shrink), max_move_mm (3.0), derivation}

WHY.  A viseme key moves the mouth cavity's rim with a per-vertex rule and can leave a few vertices out of line with their neighbours, which reads as a saw-tooth edge (here: a W at the lower centre of the open vowels) although the Basis is smooth.  The Laplacian residual of a vertex
in the key, minus its residual in the Basis, isolates what the key introduced.  Only those vertices (and `grow_rings` rings around them) are filtered, and only in the named keys, with a Taubin pass on their own positions that holds every other vertex still; the move is capped by max_move_mm.
The Basis and every key not named are bit-identical; the set of vertices each named key moves from the Basis is unchanged (profile topology_preserving)."""
import json
import os
import sys

import bpy
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
n = len(me.vertices)
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
lo, hi = spec["region"]
in_region = np.zeros(n, bool)
in_region[lo:hi + 1] = True
nbr = [[] for _ in range(n)]
for e in me.edges:
    a, b = e.vertices
    if in_region[a] and in_region[b]:
        nbr[a].append(b)
        nbr[b].append(a)
orig = {k.name: np.array([q.co[:] for q in k.data], np.float32).astype(np.float64) for k in KB}
basis = orig[KB[0].name]
spike_thr = float(spec.get("spike_mm", 0.6)) / 1000.0
grow = int(spec.get("grow_rings", 1))
iters, lam, mu = int(spec.get("iterations", 20)), float(spec.get("lam", 0.5)), float(spec.get("mu", -0.53))
cap = float(spec.get("max_move_mm", 3.0)) / 1000.0


def residual(P):
    r = np.zeros(n)
    for v in np.flatnonzero(in_region):
        if len(nbr[v]) >= 3:
            r[v] = np.linalg.norm(P[v] - P[nbr[v]].mean(axis=0))
    return r


r_base = residual(basis)
rep = {"keys": {}}
new = {}
if spec.get("basis_mode"):
    # spikes already in the BASIS (here a saw of alternate vertices 1-2 mm below their row neighbours, hidden at rest and exposed when a key opens the mouth): found on the Basis residual alone, filtered on the Basis, and the same displacement is added to every key
    # row that differs from the Basis (a row a key leaves exactly on the Basis stays exactly on the new Basis)
    sp = r_base > spike_thr
    S = set(np.flatnonzero(sp).tolist())
    for _ in range(grow):
        S |= {w for v in list(S) for w in nbr[v]}
    idx = np.array(sorted(S), int)
    Q = basis.copy()

    def lap_b(X):
        out = np.zeros_like(X)
        for v in idx:
            if nbr[v]:
                out[v] = X[nbr[v]].mean(axis=0) - X[v]
        return out
    for _ in range(iters):
        Q = Q + lam * lap_b(Q)
        Q = Q + mu * lap_b(Q)
    mv = np.linalg.norm(Q - basis, axis=1)
    f = np.where(mv > cap, cap / np.maximum(mv, 1e-12), 1.0)
    Q = basis + (Q - basis) * f[:, None]
    D = Q - basis
    b32 = basis.astype(np.float32)
    nb32 = (basis + D).astype(np.float32)
    for k in KB:
        o32 = orig[k.name].astype(np.float32)
        if k.name == KB[0].name:
            arr = nb32.copy()
        else:
            arr = o32.copy()
            same = (o32 == b32).all(axis=1)
            mvmask = np.zeros(n, bool)
            mvmask[idx] = True
            arr[mvmask & same] = nb32[mvmask & same]
            arr[mvmask & ~same] = (orig[k.name][mvmask & ~same] + D[mvmask & ~same]).astype(np.float32)
        new[k.name] = arr.astype(np.float64)
    rep["basis_mode"] = {"spike_vertices": int(sp.sum()), "filtered_vertices": int(len(idx)), "max_basis_residual_mm_before": round(float(r_base.max()) * 1000, 3),
                         "max_basis_residual_mm_after": round(float(residual(Q).max()) * 1000, 3), "max_move_mm": round(float(np.linalg.norm(D, axis=1).max()) * 1000, 3)}
for name in ([] if spec.get("basis_mode") else spec["keys"]):
    if name not in KB:
        raise SystemExit("REFUSED: no shape key %s" % name)
    P = orig[name].copy()
    r_key = residual(P)
    spikes = (r_key - r_base) > spike_thr
    S = set(np.flatnonzero(spikes).tolist())
    for _ in range(grow):
        S |= {w for v in list(S) for w in nbr[v]}
    idx = np.array(sorted(S), int)
    Q = P.copy()
    if len(idx):
        mask = np.zeros(n, bool)
        mask[idx] = True

        def lap(X):
            out = np.zeros_like(X)
            for v in idx:
                if nbr[v]:
                    out[v] = X[nbr[v]].mean(axis=0) - X[v]
            return out
        for _ in range(iters):
            Q = Q + lam * lap(Q)
            Q = Q + mu * lap(Q)
        mv = np.linalg.norm(Q - P, axis=1)
        over = mv > cap
        if over.any():                                   # a hard cap: scale the move of the offending vertices back
            f = np.where(over, cap / np.maximum(mv, 1e-12), 1.0)
            Q = P + (Q - P) * f[:, None]
    after_res = residual(Q)
    rep["keys"][name] = {"spike_vertices": int(spikes.sum()), "filtered_vertices": int(len(idx)), "max_residual_excess_mm_before": round(float((r_key - r_base).max()) * 1000, 3),
                         "max_residual_excess_mm_after": round(float((after_res - r_base).max()) * 1000, 3), "max_move_mm": round(float(np.linalg.norm(Q - P, axis=1).max()) * 1000, 3)}
    new[name] = Q
for name, Q in new.items():
    KB[name].data.foreach_set("co", Q.astype(np.float32).ravel())
if spec.get("basis_mode"):
    me.vertices.foreach_set("co", new[KB[0].name].astype(np.float32).ravel())
me.update()
after = WI.extract_from_bpy(*order)
changed = sorted({int(v) for name in new for v in np.flatnonzero((new[name].astype(np.float32) != orig[name].astype(np.float32)).any(axis=1))})
res = WI.verify("topology_preserving", before, after, region=changed, expected_blocks=len(KB))
WI.require(res)
rep["changed_vertices"] = len(changed)
rep["invariants"] = WI.report_block(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("KEY SPIKE SMOOTH OK", json.dumps(rep.get("basis_mode") or rep["keys"]))
