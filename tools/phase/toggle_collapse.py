"""Re-aim every Toggle_*_off key of a merged garment mesh so a hidden piece collapses INTO the body, to the joint of each vertex's dominant bone (Blender writer, rest-geometry-preserving), and save a NEW .blend.

    blender -b --python-exit-code 1 --python tools/phase/toggle_collapse.py -- spec.json
spec = {blend, out_blend, report, object (default Lord_Z_Garments), armature (default Armature), suffix (default _off), prefix (default Toggle_)}

WHY.  A toggle hides a piece by collapsing its vertices to ONE point (tools/phase/garment_pieces.collapse_targets).  Measured (docs/r14/evidence/ship-unity/banner-motion-analysis.json): once the legs bend the
collapsed vertices, skinned to different bones, spread to 0.5-0.6 m and the hidden trousers reappear as stretched cloth.  Collapsing each vertex to the head of the bone that carries it (garment_pieces.joint_collapse)
leaves it where that bone's own rotation does not move it, inside the body.

Piece ownership is read from the mesh: a piece is what its own toggle key moves.  The Basis, every other key and every vertex a toggle does not own are compared before and after and the script refuses if one changed."""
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
arm = bpy.data.objects[spec.get("armature", "Armature")]
me = ob.data
kb = me.shape_keys.key_blocks
n = len(me.vertices)
names = [vg.name for vg in ob.vertex_groups]
W = np.zeros((n, len(names)))
for v in me.vertices:
    for g in v.groups:
        W[v.index, g.group] = g.weight
inv = ob.matrix_world.inverted()
heads = np.zeros((len(names), 3))
for i, nm in enumerate(names):
    b = arm.data.bones.get(nm)
    if b is None:
        raise SystemExit("REFUSED: vertex group %s has no bone" % nm)
    heads[i] = np.array(inv @ (arm.matrix_world @ b.head_local))


def co(block):
    return np.array([p.co[:] for p in block.data], np.float64)


before = {b.name: co(b) for b in kb}
basis = before[kb[0].name]
rep = {}
for blk in kb:
    if not (blk.name.startswith(spec.get("prefix", "Toggle_")) and blk.name.endswith(spec.get("suffix", "_off"))):
        continue
    mask = GP.piece_mask(basis, before[blk.name])
    if not mask.any():
        continue
    target = GP.joint_collapse(basis, W, mask, heads)
    blk.data.foreach_set("co", target.ravel().astype(np.float32))
    used = np.bincount(np.argmax(W[mask], axis=1), minlength=len(names))
    rep[blk.name] = {"vertices": int(mask.sum()), "bones_used": {names[i]: int(c) for i, c in enumerate(used) if c}}
after = {b.name: co(b) for b in kb}
bad = []
for name in before:
    if name in rep:
        moved = GP.piece_mask(basis, before[name])
        if np.abs(after[name][~moved] - before[name][~moved]).max() > 1e-9:
            bad.append("%s changed outside its own piece" % name)
    elif np.abs(after[name] - before[name]).max() > 1e-9:
        bad.append("%s changed" % name)
if bad:
    raise SystemExit("REFUSED: " + "; ".join(bad))
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump({"toggles": rep, "basis_unchanged": True, "other_keys_unchanged": True}, open(spec["report"], "w"), indent=1)
print("COLLAPSE OK", list(rep), flush=True)
