"""Blender writer: close commissure CRACKS in KEY space by pairwise edge attraction, and save a NEW .blend.  Avatar-agnostic; every index and size is a spec parameter.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/lip_crack_relax.py -- spec.json
spec = {blend, out_blend, report, object, ring [v0, v1], corner_radius_mm (14), pair_max_mm (6), keys (open keys; ABSENT = every vrc.v_* key), strength (0.8), gap_tolerance_mm (1.0), max_move_mm (6),
        exclude_ranges [[a,b],...], derivation}

WHY.  In the open visemes the upper and lower corner-band plates separate (z3k: right-corner min gap 1.35 mm at rest -> 5+ mm in aa) and the crack shows the WORLD through culled backfaces (12,983 exact-background pixels
measured inside the z3l aa_threeq mouth box).  Ring-conformity was VISUALLY REFUTED (s1-s6: adopting the ring's deltas dragged outer-lip vertices into the opening).  This method is materially different: it pairs each upper
corner-band vertex with its nearest lower corner-band vertex in the BASIS (a crack edge pair, at most pair_max_mm apart at rest), and in each key where the pair's separation exceeds its REST separation + tolerance it moves
BOTH vertices toward their pair midpoint ALONG THE PAIR AXIS ONLY — the crack narrows toward its own rest width, nothing is adopted from the ring and no vertex moves tangentially.  The Basis is untouched; a vertex a key
never moves stays static (the moved-set invariant holds).  Profile topology_preserving; REFUSES if any pair's separation worsens, if no intended vertex changes, or if a step exceeds max_move_mm.  The numbers gate the
writer; whether the closed cracks LOOK right stays the matched-render judgment's call."""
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
RING = list(range(r0, r1 + 1))
ring_set = set(RING)
rad = float(spec.get("corner_radius_mm", 14.0)) / 1000.0
pair_max = float(spec.get("pair_max_mm", 6.0)) / 1000.0
strength = float(spec.get("strength", 0.8))
tol = float(spec.get("gap_tolerance_mm", 1.0)) / 1000.0
cap = float(spec.get("max_move_mm", 6.0)) / 1000.0
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
arr = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
B = arr[KB[0].name]
keys = spec["keys"] if "keys" in spec else [k.name for k in KB if k.name.startswith("vrc.v_")]
excl = ring_set | {int(spec.get("hub", -1))}
for rng in spec.get("exclude_ranges", []):
    excl |= set(range(int(rng[0]), int(rng[1]) + 1))
band = sorted({v for p in me.polygons for v in p.vertices if ring_set & set(p.vertices)} - excl)
ringB = B[RING]
x_lo, x_hi = float(ringB[:, 0].min()), float(ringB[:, 0].max())
z_med = float(np.median(ringB[:, 2]))
pairs = []
for side_x in (x_lo, x_hi):
    cb = [v for v in band if abs(B[v][0] - side_x) < rad]
    cu = [v for v in cb if B[v][2] >= z_med]
    cl = [v for v in cb if B[v][2] < z_med]
    for u in cu:
        if not cl:
            continue
        d = np.linalg.norm(B[cl] - B[u], axis=1)
        j = int(np.argmin(d))
        if d[j] <= pair_max:
            pairs.append((u, cl[j], float(d[j])))
if not pairs:
    raise SystemExit("REFUSED: no crack pairs found (corner_radius / pair_max select nothing)")
rows, changed = [], set()
for kn in keys:
    if kn not in KB:
        raise SystemExit("REFUSED: no key %s" % kn)
    P = arr[kn]
    moved = 0
    worst_before = 0.0
    worst_after = 0.0
    for u, l, s0 in pairs:
        du = P[u] - B[u]
        dl = P[l] - B[l]
        static_u = float(np.linalg.norm(du)) < 1e-7                                            # a vertex this key never moves stays static: the profile keeps every key's moved set
        static_l = float(np.linalg.norm(dl)) < 1e-7
        v = P[u] - P[l]
        s = float(np.linalg.norm(v))
        worst_before = max(worst_before, s - s0)
        if s <= s0 + tol or s < 1e-9:
            worst_after = max(worst_after, s - s0)
            continue
        close = (s - (s0 + tol)) * strength
        axis = v / s
        step_u = 0.0 if static_u else close / (1.0 if static_l else 2.0)
        step_l = 0.0 if static_l else close / (1.0 if static_u else 2.0)
        if max(step_u, step_l) > cap:
            raise SystemExit("REFUSED: key %s pair (%d,%d) step %.1f mm over cap %.1f" % (kn, u, l, max(step_u, step_l) * 1000, cap * 1000))
        if step_u > 1e-9:
            P[u] = P[u] - axis * step_u
            changed.add(int(u))
            moved += 1
        if step_l > 1e-9:
            P[l] = P[l] + axis * step_l
            changed.add(int(l))
            moved += 1
        worst_after = max(worst_after, float(np.linalg.norm(P[u] - P[l])) - s0)
    rows.append({"key": kn, "pairs": len(pairs), "moved": moved, "worst_excess_mm_before": round(worst_before * 1000, 2), "worst_excess_mm_after": round(worst_after * 1000, 2)})
    if worst_after > worst_before + 1e-6:
        json.dump({"refused": rows}, open(spec["report"], "w"), indent=1)
        raise SystemExit("REFUSED: key %s crack excess worsened" % kn)
if not changed:
    raise SystemExit("REFUSED: the relax changed none of its intended vertices")
for kn in keys:
    KB[kn].data.foreach_set("co", arr[kn].astype(np.float32).ravel())
me.update()
after = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after, region=sorted(changed), expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = {"pairs": len(pairs), "changed_vertices": len(changed), "rows": rows, "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("LIP CRACK RELAX OK", json.dumps(rows)[:400])
