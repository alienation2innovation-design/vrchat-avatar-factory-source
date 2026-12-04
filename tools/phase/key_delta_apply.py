"""Blender writer: add fitted rest-space deltas (tools/phase/corrective_fit.py) to a garment's EXISTING corrective shape keys, only where each key already moves the vertex, and save a NEW .blend.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/key_delta_apply.py -- spec.json
spec = {blend, out_blend, report, object (garment), fit (npz from corrective_fit), max_delta_mm (40: no vertex of a key may move farther than this from its previous position), derivation}

The fit's deltas are already in the blend's local frame (corrective_fit found the axis conversion from the dump's bind vertices) and the fit file carries the Blender vertex index of each welded vertex it solved.  A fit row whose vertex is
outside a key's existing support is SKIPPED and counted per key (`skipped_out_of_support`): this writer never grows a key's moved set.  A seam-twin row (`twin_of` >= 0, added by corrective_fit for UV-seam duplicates) is applied only after
its correspondence is validated against the primary (identical Basis row and identical rows in every fitted key); a failed correspondence is counted (`twin_rejected`), never applied.  The writer REFUSES when: the whole run changes no
vertex at all (a repair that changes none of its intended vertices is not a repair), a fit key is missing from the mesh, any change exceeds max_delta_mm, or the invariants fail (Basis, mesh vertices and every key it was not asked to
change bit-identical; weights/UVs/materials untouched; per-key moved sets unchanged; profile topology_preserving)."""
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
bidx = fit["blender_index"]
twin_of = fit["twin_of"] if "twin_of" in fit.files else np.full(len(bidx), -1, np.int64)
cap = float(spec.get("max_delta_mm", 40.0)) / 1000.0
orig = {k.name: np.array([q.co[:] for q in k.data], np.float32) for k in KB}
basis = orig[KB[0].name]
fit_keys = [name[len("delta_"):] for name in fit.files if name.startswith("delta_")]


def twin_ok(v, p):
    """A genuine seam twin carries its primary's exact rows: the Basis and every fitted key agree bit-for-bit.  A coincident vertex of another layer or binding does not, and keeps its identity."""
    if not np.array_equal(basis[v], basis[p]):
        return False
    return all(np.array_equal(orig[k][v], orig[k][p]) for k in fit_keys if k in KB)


changed_keys, changed_idx, rep = [], set(), {}
twin_rejected = 0
for name in fit.files:
    if not name.startswith("delta_"):
        continue
    key = name[len("delta_"):]
    D_u = fit[name]
    if not np.linalg.norm(D_u, axis=1).max() > 0:
        continue
    if key not in KB:
        raise SystemExit("REFUSED: no shape key %s" % key)
    D_b = D_u                                                   # corrective_fit already wrote the deltas in the blend's local frame
    arr = orig[key].copy()
    support = (orig[key] != basis).any(axis=1)
    moved = 0
    mx = 0.0
    skipped = 0
    for i, v in enumerate(bidx):
        d = D_b[i]
        if not d.any():
            continue
        if twin_of[i] >= 0 and not twin_ok(int(v), int(twin_of[i])):
            twin_rejected += 1
            continue
        if not support[v]:
            skipped += 1                                              # a key may only change where it already moves the vertex; the skip is counted, never silent
            continue
        new = (arr[v].astype(np.float64) + d).astype(np.float32)
        if np.array_equal(new, basis[v]):                                  # the exact Basis row would turn a moved vertex into a never-moved one (the importer keys its masks on exact zeros): keep it one float32 step off
            new = new.copy()
            new[0] = np.nextafter(new[0], np.float32(np.inf))
        step = float(np.linalg.norm(new.astype(np.float64) - arr[v].astype(np.float64)))
        if step > cap:
            raise SystemExit("REFUSED: key %s vertex %d would move %.1f mm (cap %.1f)" % (key, v, step * 1000, cap * 1000))
        mx = max(mx, step)
        arr[v] = new
        moved += 1
        changed_idx.add(int(v))
    KB[key].data.foreach_set("co", arr.ravel())
    changed_keys.append(key)
    rep[key] = {"vertices_changed": moved, "max_step_mm": round(mx * 1000, 3), "skipped_out_of_support": skipped}
if not changed_idx:
    raise SystemExit("REFUSED: the fit changed none of its intended vertices (every nonzero row was out of support or a rejected twin): this is not a repair")
me.update()
after = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after, region=sorted(changed_idx), expected_blocks=len(KB))
for k in KB:
    if k.name in changed_keys:
        continue
    if not np.array_equal(np.array([q.co[:] for q in k.data], np.float32), orig[k.name]):
        raise SystemExit("REFUSED: key %s changed but was not asked to" % k.name)
WI.require(res)
out = {"keys": rep, "changed_vertices": len(changed_idx), "twin_rejected": twin_rejected, "invariants": WI.report_block(res)}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(out, open(spec["report"], "w"), indent=1)
print("KEY DELTA APPLY OK", json.dumps(rep))
