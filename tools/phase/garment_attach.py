"""Make one garment piece RIDE another piece's surface: transfer the host's skin weights and its zero-at-rest corrective displacement to the piece (Blender writer, rest-geometry-preserving), save a NEW .blend.

    blender -b --python-exit-code 1 --python tools/phase/garment_attach.py -- spec.json
spec = {blend, out_blend, report, object (default Lord_Z_Garments), piece_toggle (the shape key that moves exactly the piece, e.g. Toggle_banner_off), host_toggle (the same for the host, e.g. Toggle_trousers_off),
        prefix (default Corr_), k (default 12), soft_mm (default 4.0), max_influences (default 4),
        rigid_bone (optional: skin the piece rigidly to this bone, the one it hangs from, instead of the host's blended weights),
        piece_disp_npz (optional: {key name: (N, 3) rows} from tools/phase/piece_drape_keys.py, used for the piece's corrective rows instead of the host's displacement)}

WHY.  A front banner hangs over the trousers.  Skinned on its own it takes noisy bone weights and no corrective, so when the legs bend the thighs rotate through it and the trouser correctives swell the trousers in
front of it: edges stretch several times over, faces flip and most of it ends up behind the trousers.  A piece that rides its host has the host's local skin and the host's local corrective displacement, so it
moves as the surface under it moves and cannot be buried by it.

PIECE OWNERSHIP is read from the mesh: a piece is the set of vertices its own Toggle_<name>_off key moves.  No vertex number appears here.  Nothing is touched but the piece's own weights and the piece's own entries
in the host's corrective keys; the Basis, every other vertex in every key and every Toggle key are compared before and after and the script refuses if one changed."""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.phase import garment_pieces as GP  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Garments")]
me = ob.data
sk = me.shape_keys
kb = sk.key_blocks
n = len(me.vertices)
prefix, K, soft, maxinf = spec.get("prefix", "Corr_"), int(spec.get("k", 12)), spec.get("soft_mm", 4.0) / 1000.0, int(spec.get("max_influences", 4))


def co(block):
    return np.array([p.co[:] for p in block.data], np.float64)


basis = co(kb[0])
before = {b.name: co(b) for b in kb}
wbefore = np.zeros((n, len(ob.vertex_groups)), np.float64)
for v in me.vertices:
    for g in v.groups:
        wbefore[v.index, g.group] = g.weight


def owned(toggle):
    if toggle not in kb:
        raise SystemExit("REFUSED: no shape key " + toggle)
    return GP.piece_mask(basis, before[toggle])


piece, host = owned(spec["piece_toggle"]), owned(spec["host_toggle"])
if (piece & host).any():
    raise SystemExit("REFUSED: the piece and the host share vertices")
P, H = np.flatnonzero(piece), np.flatnonzero(host)
keys = [b.name for b in kb if b.name.startswith(prefix)]
for name in keys:                                       # the piece must not already move in a host corrective, or this would add to something nobody asked for
    if np.linalg.norm(before[name][P] - basis[P], axis=1).max() > 1e-9:
        raise SystemExit("REFUSED: %s already moves the piece" % name)

idx, wt, W, disp = GP.ride_host(basis, piece, host, wbefore, {name: before[name] - basis for name in keys}, k=K, soft=soft, max_influences=maxinf)
if spec.get("rigid_bone"):
    if spec["rigid_bone"] not in ob.vertex_groups:
        raise SystemExit("REFUSED: no vertex group " + spec["rigid_bone"])
    W = np.zeros_like(W); W[:, ob.vertex_groups[spec["rigid_bone"]].index] = 1.0
if spec.get("piece_disp_npz"):
    rows = np.load(spec["piece_disp_npz"])
    # rows for keys the mesh does not have become NEW keys (zero everywhere but on the piece): the piece's motion then lives in its own keys, so its own toggle can gate them.
    # rows for existing keys replace the ridden displacement; existing keys without rows give the piece nothing.
    new_keys = [k for k in rows.files if k not in keys]
    disp = {name: (rows[name][P].astype(np.float64) if name in rows.files else np.zeros((len(P), 3))) for name in keys}
for vg in ob.vertex_groups:
    vg.remove([int(i) for i in P])
for r, vi in enumerate(P):
    for g in np.flatnonzero(W[r] > 1e-6):
        ob.vertex_groups[int(g)].add([int(vi)], float(W[r, g]), "REPLACE")
rep_keys = {}
for name in keys:
    dp = disp[name]
    blk = kb[name]
    for r, vi in enumerate(P):
        blk.data[int(vi)].co = (basis[vi] + dp[r]).tolist()
    rep_keys[name] = {"piece_moved": int((np.linalg.norm(dp, axis=1) > 1e-7).sum()), "piece_max_mm": round(float(np.linalg.norm(dp, axis=1).max() * 1000), 2)}

for name in (new_keys if spec.get("piece_disp_npz") else []):
    blk = ob.shape_key_add(name=name, from_mix=False)
    pos = basis.copy(); pos[P] += rows[name][P].astype(np.float64)
    blk.data.foreach_set("co", pos.ravel().astype(np.float32))
    rep_keys[name] = {"new_key": True, "piece_moved": int((np.linalg.norm(rows[name][P], axis=1) > 1e-7).sum()), "piece_max_mm": round(float(np.linalg.norm(rows[name][P], axis=1).max() * 1000), 2)}
kb = me.shape_keys.key_blocks
# the guarantees
after = {b.name: co(b) for b in kb if b.name in before}
problems = []
if not np.array_equal(before[kb[0].name].astype(np.float32), after[kb[0].name].astype(np.float32)):
    problems.append("the Basis changed")
for name in before:
    other = np.ones(n, bool); other[P] = False
    if np.abs(before[name][other] - after[name][other]).max() > 1e-9:
        problems.append("%s changed outside the piece" % name)
    if name not in keys and np.abs(before[name][P] - after[name][P]).max() > 1e-9:
        problems.append("%s (not a corrective) changed on the piece" % name)
cur = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", cur)
if problems:
    raise SystemExit("REFUSED: " + "; ".join(problems))
wafter = np.zeros_like(wbefore)
for v in me.vertices:
    for g in v.groups:
        wafter[v.index, g.group] = g.weight
if np.abs(wafter[~piece] - wbefore[~piece]).max() > 1e-9:
    raise SystemExit("REFUSED: weights outside the piece changed")
names = [vg.name for vg in ob.vertex_groups]
top = np.argsort(-wafter[P].mean(0))[:6]
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump({"piece_toggle": spec["piece_toggle"], "host_toggle": spec["host_toggle"], "piece_vertices": int(len(P)), "host_vertices": int(len(H)), "k": K, "soft_mm": soft * 1000,
           "piece_weights_before": {names[g]: round(float(wbefore[P].mean(0)[g]), 3) for g in np.argsort(-wbefore[P].mean(0))[:6]},
           "piece_weights_after": {names[g]: round(float(wafter[P].mean(0)[g]), 3) for g in top},
           "max_influences_after": int((wafter[P] > 1e-6).sum(1).max()), "corrective_keys": rep_keys, "basis_unchanged": True, "other_vertices_unchanged": True}, open(spec["report"], "w"), indent=1)
print("ATTACH OK", json.dumps(rep_keys)[:300], flush=True)
