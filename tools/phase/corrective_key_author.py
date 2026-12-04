"""Blender writer: CREATE new corrective shape keys on a garment from a corrective fit, scoped to one declared piece, and save a NEW .blend.  Avatar-agnostic; every name and index comes from the spec.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/corrective_key_author.py -- spec.json
spec = {blend, out_blend, report, object (garment), fit (npz from corrective_fit --new-keys), bindings (npz from garment_bindings_export), piece (toggle-piece name: ownership), new_keys [names], max_delta_mm (40), derivation}

WHY.  key_delta_apply deliberately never grows a key's moved set, so a piece whose vertices sit in NO existing corrective key's support (measured: the five side strips carry zero Corr_/CorrB_ influence) is unreachable by it.  This writer is
the narrowly scoped support extension: it adds EXACTLY the declared new keys (fitted by corrective_fit --new-keys), each relative to the Basis, with nonzero rows ONLY on the declared piece's vertices (`piece_<name>` rows of the bindings
npz).  The Basis, the mesh, every pre-existing key, weights, UVs and materials stay bit-identical, and a new key at value 0 changes nothing at rest — rest appearance is untouched by construction and the key only acts once the FX layer
drives it (wired and gated separately; authoring here grants no driver).  A seam-twin row (`twin_of` >= 0) is applied only when its primary shares the exact Basis row and both sit inside the piece; a failed correspondence is counted,
never applied.  REFUSES when: a declared key already exists, a fitted nonzero row falls outside the piece, any row exceeds max_delta_mm, a declared key ends up moving nothing, or the `key_addition` invariants fail."""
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
ob = bpy.data.objects[spec["object"]]
me = ob.data
KB = me.shape_keys.key_blocks
n = len(me.vertices)
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
fit = np.load(spec["fit"])
bnd = np.load(spec["bindings"])
piece_name = spec["piece"]
if ("piece_" + piece_name) not in bnd.files:
    raise SystemExit("REFUSED: bindings npz has no piece rows for %r" % piece_name)
piece = np.asarray(bnd["piece_" + piece_name], bool)
if len(piece) != n:
    raise SystemExit("REFUSED: bindings piece rows cover %d vertices, mesh has %d (stale bindings?)" % (len(piece), n))
bidx = fit["blender_index"]
twin_of = fit["twin_of"] if "twin_of" in fit.files else np.full(len(bidx), -1, np.int64)
cap = float(spec.get("max_delta_mm", 40.0)) / 1000.0
new_keys = list(spec["new_keys"])
basis = np.array([q.co[:] for q in KB[0].data], np.float32)
for name in new_keys:
    if name in KB:
        raise SystemExit("REFUSED: shape key %s already exists (growing an existing key is key_delta_apply's refused ground, not this writer's job)" % name)
    if ("delta_" + name) not in fit.files:
        raise SystemExit("REFUSED: the fit carries no delta_%s" % name)
rep, changed_idx, twin_rejected = {}, set(), 0
for name in new_keys:
    D = fit["delta_" + name]
    rows = np.zeros((n, 3), np.float64)
    moved = 0
    mx = 0.0
    for i, v in enumerate(bidx):
        d = D[i]
        if float(np.linalg.norm(d)) < 1e-7:
            continue                                                                            # ridge-solution dust is not a correction: a key carrying only dust must hit the no-op refusal, never ship as rows
        v = int(v)
        if not piece[v]:
            raise SystemExit("REFUSED: key %s has a fitted delta on vertex %d outside piece %r" % (name, v, piece_name))
        if twin_of[i] >= 0:
            p = int(twin_of[i])
            if not (piece[p] and np.array_equal(basis[v], basis[p])):
                twin_rejected += 1
                continue
        step = float(np.linalg.norm(d))
        if step > cap:
            raise SystemExit("REFUSED: key %s vertex %d delta %.1f mm (cap %.1f)" % (name, v, step * 1000, cap * 1000))
        rows[v] = d
        mx = max(mx, step)
        moved += 1
        changed_idx.add(v)
    if not moved:
        raise SystemExit("REFUSED: declared key %s would move none of its intended vertices: this is not a support extension" % name)
    kb = ob.shape_key_add(name=name, from_mix=False)                                             # created equal to the Basis, relative to it, value 0: rest appearance untouched by construction
    kb.relative_key = KB[0]
    kb.value = 0.0
    arr = (basis.astype(np.float64) + rows).astype(np.float32)
    kb.data.foreach_set("co", arr.ravel())
    rep[name] = {"vertices_changed": moved, "max_delta_mm": round(mx * 1000, 3)}
me.update()
after = WI.extract_from_bpy(*order)
res = WI.verify("key_addition", before, after, region=np.flatnonzero(piece).tolist(), new_keys=new_keys, expected_blocks=len(before["key_names"]) + len(new_keys))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
out = {"keys": rep, "changed_vertices": len(changed_idx), "twin_rejected": twin_rejected, "piece": piece_name, "piece_vertices": int(piece.sum()), "invariants": WI.report_block(res)}
json.dump(out, open(spec["report"], "w"), indent=1)
print("CORRECTIVE KEY AUTHOR OK", json.dumps(rep))
