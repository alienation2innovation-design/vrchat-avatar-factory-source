"""Blender writer: slim and taper a tongue (a closed vertex range) in the Basis, carrying every shape key's own displacement unchanged, and save a NEW .blend.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/tongue_reshape.py -- spec.json
spec = {blend, out_blend, report, object, tongue [v0, v1], width_axis [1,0,0], length_axis [0,1,0] (positive = toward the throat; the tip is the NEGATIVE end), tip_width_scale (0.55), root_width_scale (0.9),
        thickness_scale (1.0, along `up`), length_scale (1.0: shortens the tongue from the tip toward the root, 0.6-1.0), up [0,0,1], derivation}

WHY.  A tongue modelled as one broad slab (here 57 vertices, a single texel of colour) reads as an oversized block in the open visemes.  The repair narrows it across `width_axis` about its own centreline with a taper that is
narrowest at the tip and nearly full at the root, and optionally thins it: each vertex's Basis position is rescaled about the tongue centroid, and every key keeps the SAME displacement it had (key' = Basis' + (key - Basis)), so the
motion (jaw drop, rise, TH protrusion) is untouched and a vertex that a key never moved stays unmoved.  Shrinking toward the centroid cannot move a vertex toward a lip or tooth row, so clearances only grow.  Profile topology_preserving
over the tongue vertex range only; the report records the width, thickness and tip/root extents before and after."""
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
v0, v1 = (int(x) for x in spec["tongue"])
idx = np.arange(v0, v1 + 1)
wax = np.array(spec.get("width_axis", [1, 0, 0]), float)
wax /= np.linalg.norm(wax)
lax = np.array(spec.get("length_axis", [0, 1, 0]), float)
lax /= np.linalg.norm(lax)
up = np.array(spec.get("up", [0, 0, 1]), float)
up /= np.linalg.norm(up)
tip_s = float(spec.get("tip_width_scale", 0.55))
root_s = float(spec.get("root_width_scale", 0.9))
thick_s = float(spec.get("thickness_scale", 1.0))
len_s = float(spec.get("length_scale", 1.0))
if not (0.2 <= tip_s <= 1.0 and 0.2 <= root_s <= 1.0 and 0.4 <= thick_s <= 1.0 and 0.6 <= len_s <= 1.0):
    raise SystemExit("REFUSED: scales must shrink (tip/root 0.2-1.0, thickness 0.4-1.0): a repair here never enlarges the tongue")
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
keys = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
B = keys[KB[0].name]
P = B[idx]
c = P.mean(axis=0)
d = P - c
along = d @ lax
t = (along - along.min()) / max(1e-9, along.max() - along.min())                          # 0 at the tip (negative end) .. 1 at the root
s_w = tip_s + (root_s - tip_s) * t
w = d @ wax
h = d @ up
newd = d + np.outer(w * (s_w - 1.0), wax) + np.outer(h * (thick_s - 1.0), up) + np.outer((along.max() - along) * (1.0 - len_s), lax)      # shorten toward the ROOT (the positive end stays)
Bn = B.copy()
Bn[idx] = c + newd
ext = lambda X: {"width_mm": round(float(np.ptp((X - X.mean(axis=0)) @ wax)) * 1000, 2), "thickness_mm": round(float(np.ptp((X - X.mean(axis=0)) @ up)) * 1000, 2), "length_mm": round(float(np.ptp((X - X.mean(axis=0)) @ lax)) * 1000, 2)}
rep = {"tongue": [v0, v1], "before": ext(P), "after": ext(Bn[idx]), "tip_width_scale": tip_s, "root_width_scale": root_s, "thickness_scale": thick_s, "length_scale": len_s}
for k in KB:
    new = Bn + (keys[k.name] - B) if k.name != KB[0].name else Bn
    keep = np.ones(len(new), bool)
    keep[idx] = False
    new[keep] = keys[k.name][keep]                                                         # outside the tongue: bit-identical
    k.data.foreach_set("co", new.astype(np.float32).ravel())
me.vertices.foreach_set("co", Bn.astype(np.float32).ravel())
me.update()
after = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after, region=list(range(v0, v1 + 1)), expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep["invariants"] = WI.report_block(res)
json.dump(rep, open(spec["report"], "w"), indent=1)
print("TONGUE RESHAPED", json.dumps({k: v for k, v in rep.items() if k != "invariants"}))
