"""Blender writer: bring a tongue that sits level with the lower teeth into view in the open visemes, without touching a tooth, and save a NEW .blend.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/tongue_present.py -- spec.json
spec = {blend, out_blend, report, object, tongue [first, last] (vertex index range, inclusive), lower_teeth [first, last], upper_teeth [first, last] (the crowns: closed solids),
        up [0,0,1], back [0,1,0] (unit vectors: the up axis and the direction from the lips toward the throat), back_mm (2.5: the tongue is moved this far back in the Basis and every key),
        lift_ratio (0.5: in a key the tongue rises by lift_ratio x the key's jaw drop, measured as the mean lower-tooth displacement against `up`), taper_from_mm / taper_to_mm (the lift falls
        linearly from full to `taper_floor` between these distances behind the tongue tip), taper_floor (0.4), lift_profile ("over_lower_crowns": rest the tongue on the lower row, faded in over gate_from_mm..gate_to_mm of jaw drop, margin_mm; "rise_back": lift is front_fraction (0.5) at the tip and rises to full over rise_mm (12) behind it, so the upper surface faces the viewer), min_clear_mm (0.3: signed clearance every tongue sample must keep to every crown, in EVERY key at weight 1), derivation}

WHY.  The tongue's top is at the lower crowns' tip height and starts inside them, so in every open mouth shape it hides behind the lower row.  The repair moves the tongue a little back (clear of the crowns' back faces) and, in each key, lifts it in proportion to how far the
jaw dropped, so it shows as a band between the rows.  A signed clearance to the crowns (closed solids; Blender BVH distance, sign from the winding number) must stay at least `min_clear_mm` for every tongue vertex and edge midpoint in every key; otherwise the writer
refuses and writes nothing.  Lip clearance is NOT measured here: the mouth opening is the boundary of the body skin, so a signed distance to the lip surface has no defined domain (the report says so); lip contact is judged on the Unity capture of each viseme.
Every vertex outside the tongue, the Basis outside the tongue and every key outside the tongue are bit-identical (profile topology_preserving)."""
import json
import os
import sys

import bpy
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import surface_clearance as SC  # noqa: E402
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
n = len(me.vertices)
rng = lambda k: np.arange(spec[k][0], spec[k][1] + 1)
T, LO, UP = rng("tongue"), rng("lower_teeth"), rng("upper_teeth")
up = np.array(spec.get("up", [0, 0, 1]), float)
back = np.array(spec.get("back", [0, 1, 0]), float)
back_m = float(spec.get("back_mm", 2.5)) / 1000.0
ratio = float(spec.get("lift_ratio", 0.5))
t0, t1 = float(spec.get("taper_from_mm", 15)) / 1000.0, float(spec.get("taper_to_mm", 40)) / 1000.0
floor = float(spec.get("taper_floor", 0.4))
min_clear = float(spec.get("min_clear_mm", 0.3)) / 1000.0
order = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order)
orig = {k.name: np.array([q.co[:] for q in k.data], np.float32).astype(np.float64) for k in KB}
basis = orig[KB[0].name]
s = basis[T] @ back
s = s - s.min()
if spec.get("lift_profile") == "rise_back":
    # a tongue seen from the front shows its upper surface only if that surface faces forward: the lift is `front_fraction` at the tip and rises (smoothstep) to full over `rise_mm` behind it, and stays full beyond
    u = np.clip(s / (float(spec.get("rise_mm", 12)) / 1000.0), 0, 1)
    taper = float(spec.get("front_fraction", 0.5)) + (1.0 - float(spec.get("front_fraction", 0.5))) * (u * u * (3 - 2 * u))
else:
    taper = np.where(s <= t0, 1.0, np.where(s >= t1, floor, 1.0 - (1.0 - floor) * (s - t0) / max(t1 - t0, 1e-9)))
tset = set(T.tolist())
tf = [tuple(int(v) for v in p.vertices) for p in me.polygons if all(int(v) in tset for v in p.vertices)]
toothset = set(LO.tolist()) | set(UP.tolist())
tooth_faces = [tuple(int(v) for v in p.vertices) for p in me.polygons if all(int(v) in toothset for v in p.vertices)]
used = np.array(sorted({v for f in tooth_faces for v in f}))
remap = {int(v): i for i, v in enumerate(used)}
TFt = np.array([[remap[f[0]], remap[f[i]], remap[f[i + 1]]] for f in tooth_faces for i in range(1, len(f) - 1)], np.int64)
# crowns are separate shells that are open at the root: each is capped into a closed MEASUREMENT PROXY (small loops only, declared in the report) so a signed distance is defined
par = list(range(len(used)))


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for t in TFt:
    for a, b in ((t[0], t[1]), (t[1], t[2])):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
crown_ids = {}
for i in range(len(used)):
    crown_ids.setdefault(find(i), []).append(i)
crowns = list(crown_ids.values())
proxy_note = {"crowns": len(crowns)}


def tooth_proxy(P):
    """(V, F) of the union of the capped crowns in the pose P (object-space metres)."""
    Vs, Fs, off = [], [], 0
    for members in crowns:
        loc = {v: i for i, v in enumerate(members)}
        Fc = np.array([[loc[a], loc[b], loc[c]] for a, b, c in TFt if a in loc], np.int64)
        V2, F2, rep_ = SC.closed_proxy(P[used][members], Fc, max_hole_mm=float(spec.get("max_cap_mm", 8.0)))
        if not rep_["valid"]:
            raise SystemExit("REFUSED: a crown cannot be closed for measurement: %s" % rep_["reason"])
        Vs.append(V2)
        Fs.append(F2 + off)
        off += len(V2)
    return np.vstack(Vs), np.vstack(Fs)


edges = sorted({tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in tf for i in range(len(f))})
new, rows = {}, []
for k in KB:
    P = orig[k.name].copy()
    drop = 0.0
    lift_used = 0.0
    if k.name != KB[0].name:
        drop = max(float(-((orig[k.name][LO] - basis[LO]) @ up).mean()), 0.0)
    P[T] = P[T] + back * back_m
    if drop > 0 and spec.get("lift_profile") == "over_lower_crowns":
        # rest the tongue ON the lower row: lift = (top of the lower crowns - bottom of the tongue + margin), faded in over [gate_from_mm, gate_to_mm] of jaw drop so a small opening (where the rows are nearly together) is left alone
        tips = float((P[LO] @ up).max())
        bottom = float((P[T] @ up).min())
        g = np.clip((drop * 1000 - float(spec.get("gate_from_mm", 4.0))) / max(float(spec.get("gate_to_mm", 6.0)) - float(spec.get("gate_from_mm", 4.0)), 1e-9), 0, 1)
        lift_v = max(tips - bottom + float(spec.get("margin_mm", 0.4)) / 1000.0, 0.0) * (g * g * (3 - 2 * g))
        P[T] = P[T] + up * lift_v
        lift_used = lift_v
    elif drop > 0:
        P[T] = P[T] + np.outer(ratio * drop * taper, up)
        lift_used = ratio * drop
    else:
        lift_used = 0.0
    new[k.name] = P
    Tp = P[T]
    base_idx = int(T[0])
    mids = np.array([(P[a] + P[b]) / 2 for a, b in edges]) if edges else np.zeros((0, 3))
    samples = np.vstack([Tp, mids])
    PV, PF = tooth_proxy(P)
    r = SC.bvh_signed(PV, PF, samples)
    d = np.where(r["valid"], r["sign"] * r["distance"], np.nan)
    rows.append({"key": k.name, "jaw_drop_mm": round(drop * 1000, 2), "tongue_lift_mm": round(lift_used * 1000, 2), "min_signed_clear_mm": None if np.isnan(d).all() else round(float(np.nanmin(d)) * 1000, 3),
                 "invalid_samples": int((~r["valid"]).sum()), "domain": r["domain"]})
bad = [r for r in rows if r["invalid_samples"] or r["min_signed_clear_mm"] is None or r["min_signed_clear_mm"] < min_clear * 1000]
if bad:
    json.dump({"refused": bad, "rows": rows}, open(spec["report"], "w"), indent=1)
    raise SystemExit("REFUSED: tongue clearance to the crowns below %.2f mm (or undefined) in %s" % (min_clear * 1000, [(r["key"], r["min_signed_clear_mm"], r["invalid_samples"]) for r in bad][:6]))
for k in KB:
    k.data.foreach_set("co", new[k.name].astype(np.float32).ravel())
me.vertices.foreach_set("co", new[KB[0].name].astype(np.float32).ravel())
me.update()
after = WI.extract_from_bpy(*order)
res = WI.verify("topology_preserving", before, after, region=T.tolist(), expected_blocks=len(KB))
WI.require(res)
rep = {"tongue_vertices": int(len(T)), "back_mm": back_m * 1000, "lift_ratio": ratio, "clearance_to_crowns": rows,
       "lip_clearance": "UNCERTAIN: the mouth opening is the boundary of the body skin component (no defined signed-distance domain); judged on the Unity capture of each viseme", "invariants": WI.report_block(res)}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("TONGUE OK", json.dumps({"min_clear_mm_over_keys": min(r["min_signed_clear_mm"] for r in rows), "max_lift_mm": max(r["tongue_lift_mm"] for r in rows)}))
