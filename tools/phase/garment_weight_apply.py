"""Blender writer: apply a planned weight relaxation (tools/phase/garment_weight_relax.py) to the garment mesh of an assembled .blend and save a NEW .blend.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/garment_weight_apply.py -- spec.json
spec = {blend, out_blend, report, plan_npz (garment_weight_relax out_npz), object (default Lord_Z_Garments)}

Only the vertices the plan changed get new vertex-group weights (every other row is left alone) and only the Corr_ keys the plan re-lifted get new coordinates (Basis + displacement).  The Basis and every vertex position are
compared bit for bit before and after and the script refuses if either moved: weights and corrective keys do not change the rest form, so the standing appearance is exact by construction and checked."""
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Garments")]
me = ob.data
n = len(me.vertices)
plan = np.load(spec["plan_npz"])
W = plan["W"]
names = [str(x) for x in plan["bone_names"]]
if W.shape[0] != n:
    raise SystemExit("REFUSED: the plan has %d vertices, the mesh has %d" % (W.shape[0], n))
before = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", before)
basis_before = np.array([k.co[:] for k in me.shape_keys.key_blocks[0].data], np.float32).ravel()
groups = {g.name: g for g in ob.vertex_groups}
old = np.zeros((n, len(names)), np.float32)
for v in me.vertices:
    for g in v.groups:
        nm = ob.vertex_groups[g.group].name
        if nm in names:
            old[v.index, names.index(nm)] = g.weight
changed = np.where((np.abs(W - old).sum(1) > 1e-6) & plan["zone"].astype(bool))[0]          # only the planned zone is ever written
for vi in changed:
    for bi, nm in enumerate(names):
        w = float(W[vi, bi])
        if nm not in groups:
            continue
        if w > 1e-5:
            groups[nm].add([int(vi)], w, "REPLACE")
        elif old[vi, bi] > 0:
            groups[nm].remove([int(vi)])
rep = {"vertices_reweighted": int(len(changed)), "keys_updated": []}
kb = me.shape_keys.key_blocks
base = np.array([k.co[:] for k in kb[0].data], np.float32)
for k in plan.files:
    if not k.startswith("key:"):
        continue
    key = k[4:]
    if key not in kb:
        raise SystemExit("REFUSED: plan carries a key %s the mesh does not have" % key)
    disp = plan[k].astype(np.float32)
    cur = np.array([q.co[:] for q in kb[key].data], np.float32)
    host = plan["host"].astype(bool)
    new = cur.copy()
    new[host] = (base + disp)[host]                           # only the HOST rows: a piece riding the host (the banner) keeps the rows it has
    kb[key].data.foreach_set("co", new.ravel())
    rep["keys_updated"].append(key)
after = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", after)
basis_after = np.array([k.co[:] for k in me.shape_keys.key_blocks[0].data], np.float32).ravel()
if not (np.array_equal(before, after) and np.array_equal(basis_before, basis_after)):
    raise SystemExit("REFUSED: the rest form moved")
rep["rest_form_bit_identical"] = True
me.update()
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("WEIGHT APPLY OK", rep)
