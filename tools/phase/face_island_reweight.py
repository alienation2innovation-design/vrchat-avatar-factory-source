"""Blender writer: move a mesh island's skin weights onto the bone it belongs to (avatar-agnostic) and save a NEW .blend.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/face_island_reweight.py -- spec.json
spec = {blend, out_blend, report, object (default Lord_Z_Base_Body),
        islands: [{shape_keys: [keys whose moved vertices ARE the island, e.g. Blink_L], bone: Head, bleed_bones_expected: [bones the island is wrongly weighted to, reported before]}]}

WHY (measured on the exact candidate): the two eyelid sheets (the vertices Blink_L / Blink_R move) were weighted ~74% to LeftEar1 / RightEar1 by an automatic weighting, so any ear movement (the ears carry PhysBones) drags the lids.
The island is set to 100% on its bone.  Rest positions are not touched (skinning is the identity at rest) and no shape key changes; the script compares every vertex position and every key bit for bit and refuses otherwise."""
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
kb = me.shape_keys.key_blocks
n = len(me.vertices)
before = np.array([v.co[:] for v in me.vertices], np.float32)
keys_before = {k.name: np.array([q.co[:] for q in k.data], np.float32) for k in kb}
names = {g.index: g.name for g in ob.vertex_groups}
report = {"islands": []}
for isl in spec["islands"]:
    moved = np.zeros(n, bool)
    for key in isl["shape_keys"]:
        moved |= np.linalg.norm(keys_before[key] - keys_before[kb[0].name], axis=1) > 1e-6
    idx = np.where(moved)[0]
    if len(idx) == 0:
        raise SystemExit("REFUSED: the shape keys %s move no vertex" % isl["shape_keys"])
    before_w = {}
    for v in idx:
        for g in me.vertices[int(v)].groups:
            before_w[names[g.group]] = before_w.get(names[g.group], 0.0) + g.weight
    bone = isl["bone"]
    if bone not in ob.vertex_groups:
        raise SystemExit("REFUSED: no vertex group %s" % bone)
    for g in list(ob.vertex_groups):
        if g.name != bone:
            g.remove([int(v) for v in idx])
    ob.vertex_groups[bone].add([int(v) for v in idx], 1.0, "REPLACE")
    top = sorted(before_w.items(), key=lambda kv: -kv[1])[:4]
    report["islands"].append({"keys": isl["shape_keys"], "vertices": int(len(idx)), "bone": bone, "mean_weight_before": {k: round(v / len(idx), 3) for k, v in top}})
me.update()
after = np.array([v.co[:] for v in me.vertices], np.float32)
if not np.array_equal(before, after):
    raise SystemExit("REFUSED: a vertex moved")
for k in kb:
    if not np.array_equal(keys_before[k.name], np.array([q.co[:] for q in k.data], np.float32)):
        raise SystemExit("REFUSED: shape key %s changed" % k.name)
report["rest_and_keys_bit_identical"] = True
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(report, open(spec["report"], "w"), indent=1)
print("ISLAND REWEIGHT OK", json.dumps(report))
