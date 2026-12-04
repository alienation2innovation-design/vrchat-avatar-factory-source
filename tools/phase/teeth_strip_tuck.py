"""Blender writer: tuck a teeth strip's end columns inboard so the strip stops just past the lip ring's corners, and save a NEW .blend.  Avatar-agnostic; every index and size is a spec parameter.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/teeth_strip_tuck.py -- spec.json
spec = {blend, out_blend, report, object, strips: [[v0, v1], ...] (the teeth vertex ranges), ring [r0, r1], margin_mm (2.0: how far past the ring corner a strip may still reach), taper_mm (6.0: how far inboard of the trim line
        the pull blends to zero), max_move_mm (12), derivation}

WHY.  The teeth strips extend ~8-11 mm past the lip ring's corners on both sides (measured on z3i in every key including sil): whenever the commissure faces separate in an open viseme, the strip ends show through as white slivers
interleaved with the dark rim — the 'detached tooth fragments' and 'white stripes through the far corner' findings.  The repair compresses each strip's overhang in X in the BASIS: columns beyond (ring corner x-extent - taper) are
remapped so the strip ends `margin_mm` past the corner, tapering to zero inboard; Y and Z are untouched, and every shape key keeps its own displacement (teeth carry none), so nothing about the visemes changes — the strips simply
stop where the mouth does.  Profile topology_preserving over the strip vertices; the report records each strip's overhang before/after per side and REFUSES unless every overhang lands at or under margin_mm + 0.5 and no vertex moves
farther than max_move_mm."""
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
r0, r1 = (int(x) for x in spec["ring"])
margin = float(spec.get("margin_mm", 2.0)) / 1000.0
taper = float(spec.get("taper_mm", 6.0)) / 1000.0
cap = float(spec.get("max_move_mm", 12.0)) / 1000.0
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
arr = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
B = arr[KB[0].name]
ringB = B[list(range(r0, r1 + 1))]
x_lo, x_hi = float(ringB[:, 0].min()), float(ringB[:, 0].max())
rows, changed = [], set()


for v0, v1 in spec["strips"]:
    idx = np.arange(int(v0), int(v1) + 1)
    for side, sgn, edge in (("left", -1.0, x_lo), ("right", 1.0, x_hi)):
        xs = B[idx][:, 0]
        over = (xs - edge) * sgn
        worst = float(over.max())
        if worst <= margin:
            rows.append({"strip": [int(v0), int(v1)], "side": side, "overhang_mm_before": round(worst * 1000, 2), "overhang_mm_after": round(worst * 1000, 2), "moved": 0})
            continue
        start = -taper
        scale = (margin - start) / (worst - start)
        moved = 0
        for v in idx:
            s = (B[v][0] - edge) * sgn
            if s <= start:
                continue
            new_x = edge + sgn * (start + (s - start) * scale)
            d = new_x - B[v][0]
            if abs(d) > cap:
                raise SystemExit("REFUSED: strip vertex %d would move %.1f mm (cap %.1f)" % (v, abs(d) * 1000, cap * 1000))
            if abs(d) > 1e-9:
                for k in KB:
                    arr[k.name][v][0] += d                                                     # the Basis moves and every key carries its own (zero) delta with it: the visemes are untouched
                changed.add(int(v))
                moved += 1
        xs2 = arr[KB[0].name][idx][:, 0]
        after = float(((xs2 - edge) * sgn).max())
        rows.append({"strip": [int(v0), int(v1)], "side": side, "overhang_mm_before": round(worst * 1000, 2), "overhang_mm_after": round(after * 1000, 2), "moved": moved})
        if after > margin + 0.0005:
            json.dump({"refused": rows}, open(spec["report"], "w"), indent=1)
            raise SystemExit("REFUSED: strip [%d,%d] %s overhang %.2f mm stays above %.2f" % (v0, v1, side, after * 1000, margin * 1000 + 0.5))
if not changed:
    raise SystemExit("REFUSED: the tuck changed none of its intended vertices")
B2 = arr[KB[0].name]
for k in KB:
    KB[k.name].data.foreach_set("co", arr[k.name].astype(np.float32).ravel())
me.vertices.foreach_set("co", B2.astype(np.float32).ravel())
me.update()
after_snap = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after_snap, region=sorted(changed), expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = {"rows": rows, "changed_vertices": len(changed), "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("TEETH STRIP TUCK OK", json.dumps(rows))
