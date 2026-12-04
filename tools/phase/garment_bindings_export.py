"""Read-only Blender exporter (never saves the blend): the CURRENT candidate's deformation bindings and piece ownership for one mesh object, as the npz the corrective fit needs to validate seam-twin identity and to scope new
corrective keys.  Avatar-agnostic.

    blender -b <blend> --python tools/phase/garment_bindings_export.py -- spec.json
spec = {object, out (npz path), report (json path)}
npz: basis (n,3 float32), weights (n,G float32 dense vertex-group weights), group_names (G strings), piece_<name> (n bool: the rows the Toggle_<name>_off key moves), key_<name> support masks? no — supports stay the fit's own
input; this file answers WHO a vertex is (position, binding, piece), not what moves it."""
import json
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
ob = bpy.data.objects[spec["object"]]
me = ob.data
KB = me.shape_keys.key_blocks
n = len(me.vertices)
groups = [g.name for g in ob.vertex_groups]
W = np.zeros((n, len(groups)), np.float32)
for v in me.vertices:
    for g in v.groups:
        W[v.index, g.group] = g.weight
basis = np.array([q.co[:] for q in KB[0].data], np.float32)
arrs = {"basis": basis, "weights": W, "group_names": np.array(groups)}
pieces = {}
for k in KB:
    if k.name.startswith("Toggle_") and k.name.endswith("_off"):
        rows = (np.abs(np.array([q.co[:] for q in k.data], np.float32) - basis) > 1e-9).any(axis=1)
        name = k.name[len("Toggle_"):-len("_off")]
        arrs["piece_" + name] = rows
        pieces[name] = int(rows.sum())
np.savez(spec["out"], **arrs)
rep = {"object": spec["object"], "vertices": n, "groups": len(groups), "pieces": pieces}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("BINDINGS OK", json.dumps(rep))
