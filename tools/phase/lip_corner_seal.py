"""Blender writer: seal a mouth's commissures in KEY space and close an over-open closed-viseme slit, and save a NEW .blend.  Avatar-agnostic; every index and size is a spec parameter.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/lip_corner_seal.py -- spec.json
spec = {blend, out_blend, report, object, ring [v0, v1] (the lip ring vertex range), corner_radius_mm (12), keys (the open keys to conform; ABSENT = every vrc.v_* key, an explicit [] = SS-only, no conformity),
        conform_strength (0.85), ss_key ("" = skip), ss_centre_gap_mm (2.0), ss_centre_halfwidth_mm (5), max_move_mm (8), gap_tolerance_mm (0.75), derivation}

WHY.  At the mouth corners the one-ring band of lip vertices around the ring carries its own viseme deltas: in the open keys the upper and lower corner plates separate (measured here: right-corner min gap 1.35 mm at rest ->
5.26 mm in aa), skin shows through the cracks, and the teeth strips (which extend ~10 mm past the ring corners) appear as white slivers between the separated faces.  The repair CONFORMS each corner band vertex's key delta to its
nearest ring vertices' deltas (weighted by Basis distance, blended by `conform_strength` with a falloff over `corner_radius_mm`), so the corner plates travel WITH the ring and the cracks close; the Basis is untouched, so the rest
appearance cannot change.  Optionally the named closed-viseme key's centre slit is reduced to `ss_centre_gap_mm` by moving the upper and lower ring/band rows toward each other in that key only (tapered by |x| from the centre).
Profile topology_preserving over the affected vertices; the writer measures the corner gaps per key before and after and REFUSES if any corner worsens, if a corner that exceeded its rest gap by `gap_tolerance_mm` improves by less than `min_improvement` (0.30) of the excess, if any
vertex moves more than `max_move_mm`, or if the closed-viseme centre gap misses its target.  The numbers gate the writer; whether the sealed corners LOOK right stays the inspection criterion's call."""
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
rad = float(spec.get("corner_radius_mm", 12.0)) / 1000.0
strength = float(spec.get("conform_strength", 0.85))
cap = float(spec.get("max_move_mm", 8.0)) / 1000.0
gap_tol = float(spec.get("gap_tolerance_mm", 0.75)) / 1000.0
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
arr = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
B = arr[KB[0].name]
keys = spec["keys"] if "keys" in spec else [k.name for k in KB if k.name.startswith("vrc.v_") and k.name != spec.get("ss_key")]   # an explicit [] means SS-ONLY: no conformity keys (the conformity half is visually refuted; see the capability audit)
# the band: vertices sharing a face with the ring, excluding every other named functional range (they belong to their own repairs)
excl = ring_set | set(np.arange(*spec.get("exclude_range", [0, 0])))
for rng in spec.get("exclude_ranges", []):
    excl |= set(range(int(rng[0]), int(rng[1]) + 1))
band = sorted({v for p in me.polygons for v in p.vertices if ring_set & set(p.vertices)} - excl)
ringB = B[RING]
x_lo, x_hi = float(ringB[:, 0].min()), float(ringB[:, 0].max())
z_med = float(np.median(ringB[:, 2]))


def corner_sets(side_x):
    cb = [v for v in band if abs(B[v][0] - side_x) < rad]
    cu = [v for v in cb if B[v][2] >= z_med]
    cl = [v for v in cb if B[v][2] < z_med]
    return cb, cu, cl


def gap(P, cu, cl):
    if not cu or not cl:
        return None
    d = P[cu][:, None, :] - P[cl][None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).min())


corners = {"left": corner_sets(x_lo), "right": corner_sets(x_hi)}
# nearest ring vertices per band vertex (Basis distance), for the conformity interpolation
near_ring = {}
for v in band:
    d = np.linalg.norm(ringB - B[v], axis=1)
    idx = np.argsort(d)[:3]
    w = 1.0 / np.maximum(d[idx], 1e-6)
    near_ring[v] = ([RING[i] for i in idx], w / w.sum())
rows, changed = [], set()
for kn in keys:
    if kn not in KB:
        raise SystemExit("REFUSED: no key %s" % kn)
    P = arr[kn]
    rest_gaps = {s: gap(arr[KB[0].name], cu, cl) for s, (cb, cu, cl) in corners.items()}
    before_gaps = {s: gap(P, cu, cl) for s, (cb, cu, cl) in corners.items()}
    for side, (cb, cu, cl) in corners.items():
        side_x = x_lo if side == "left" else x_hi
        for v in cb:
            fall = max(0.0, 1.0 - abs(B[v][0] - side_x) / rad)
            w = strength * fall
            if w <= 0:
                continue
            rv, rw = near_ring[v]
            ring_delta = sum(wj * (P[j] - B[j]) for j, wj in zip(rv, rw))
            own = P[v] - B[v]
            if float(np.linalg.norm(own)) < 1e-7:
                continue                                                                      # a vertex this key never moves stays static (the profile keeps every key's moved set); its plate's coherence rides on the verts that do move
            new = B[v] + (1.0 - w) * own + w * ring_delta
            step = float(np.linalg.norm(new - P[v]))
            if step > cap:
                raise SystemExit("REFUSED: key %s vertex %d would move %.1f mm (cap %.1f)" % (kn, v, step * 1000, cap * 1000))
            if step > 1e-9:
                P[v] = new
                changed.add(int(v))
    after_gaps = {s: gap(P, cu, cl) for s, (cb, cu, cl) in corners.items()}
    rows.append({"key": kn, "corner_gap_mm": {s: {"rest": round((rest_gaps[s] or 0) * 1000, 2), "before": round((before_gaps[s] or 0) * 1000, 2), "after": round((after_gaps[s] or 0) * 1000, 2)} for s in corners}})
    for s in corners:
        a, b0, r_ = after_gaps[s], before_gaps[s], rest_gaps[s]
        if a is None or b0 is None or r_ is None:
            continue
        if a > b0 + 1e-6:
            json.dump({"refused": rows}, open(spec["report"], "w"), indent=1)
            raise SystemExit("REFUSED: %s %s corner gap worsened %.2f -> %.2f mm" % (kn, s, b0 * 1000, a * 1000))
        if b0 > r_ + gap_tol and (b0 - a) < float(spec.get("min_improvement", 0.30)) * (b0 - r_):
            # the numeric gate demands a real improvement toward the rest gap; whether the sealed corner LOOKS right is the inspection criterion's call, not a threshold's
            json.dump({"refused": rows}, open(spec["report"], "w"), indent=1)
            raise SystemExit("REFUSED: %s %s corner gap %.2f -> %.2f mm improves less than %d%% of the excess over rest %.2f" % (kn, s, b0 * 1000, a * 1000, int(float(spec.get("min_improvement", 0.30)) * 100), r_ * 1000))
ss = spec.get("ss_key")
if ss:
    P = arr[ss]
    target = float(spec.get("ss_centre_gap_mm", 2.0)) / 1000.0
    half = float(spec.get("ss_centre_halfwidth_mm", 5.0)) / 1000.0
    cu = [v for v in RING + band if abs(B[v][0]) < half and B[v][2] >= z_med]
    cl = [v for v in RING + band if abs(B[v][0]) < half and B[v][2] < z_med]
    g0 = gap(P, cu, cl)
    g1 = g0
    for _ in range(4):                                                                       # the min-gap pair moves as columns close (falloff): iterate boundedly toward the target
        if g1 is None or g1 <= target:
            break
        close = (g1 - target) / 2.0
        moved_any = False
        for v in cu + cl:
            fall = max(0.0, 1.0 - abs(B[v][0]) / half) ** 0.5
            d = -close * fall if B[v][2] >= z_med else close * fall
            if abs(d) > cap:
                raise SystemExit("REFUSED: ss closure step %.1f mm over cap" % (abs(d) * 1000))
            if abs(d) > 1e-9:
                P[v][2] += d
                changed.add(int(v))
                moved_any = True
        if not moved_any:
            break
        g1 = gap(P, cu, cl)
    rows.append({"key": ss, "ss_centre_gap_mm": {"before": round((g0 or 0) * 1000, 2), "after": round((g1 or 0) * 1000, 2), "target": target * 1000}})
    if g1 is not None and g1 > target + gap_tol:
        json.dump({"refused": rows}, open(spec["report"], "w"), indent=1)
        raise SystemExit("REFUSED: %s centre gap %.2f mm misses the %.2f target" % (ss, g1 * 1000, target * 1000))
if not changed:
    raise SystemExit("REFUSED: the seal changed none of its intended vertices")
for kn in set(keys) | ({ss} if ss else set()):
    KB[kn].data.foreach_set("co", arr[kn].astype(np.float32).ravel())
me.update()
after = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after, region=sorted(changed), expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = {"band": len(band), "changed_vertices": len(changed), "rows": rows, "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("LIP CORNER SEAL OK", json.dumps(rows)[:400])
