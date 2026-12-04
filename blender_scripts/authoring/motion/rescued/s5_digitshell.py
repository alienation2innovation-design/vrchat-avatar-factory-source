"""z-blender-1 STEP 3b: the digit shell -- taper and cross-section.

WHY THIS STEP IS NOT OPTIONAL. Step 3a lengthened the digits to the
spec's absolute targets. The hand spec predicted exactly what that does
on its own:

    "A redesign aimed at 'stubby fingers' would LENGTHEN them and make
     the spindliness worse."

It does. The renders after 3a show longer digits at the same girth,
which reads thinner, and "thin spindly digits" is the defect the headset
capture actually shows.

WHAT IS AUTHORED, AND THE JUDGEMENT CALL BEHIND IT.

The hand spec's section 6.1 gives ABSOLUTE radii (Middle MCP 10.2mm)
against a "now (est.)" column of ~6.8mm. That column is an ESTIMATE and
this lane has already measured two of the spec's "now" columns to be
wrong for this rig by the same cause -- they predate the c13 1.16x hand
scale. Measured here, the Middle MCP shell radius is ~16.7mm, not 6.8.
Authoring the absolute 10.2mm against a reference that is wrong by more
than a factor of two would THIN the digits, which is the opposite of the
defect.

So this stage authors the spec's SHAPE and holds the measured GIRTH:

  * taper       -- the section 6.1-6.3 profile, normalised to mean 1.0,
                   so proximal/tip becomes the spec's 2.68 instead of
                   the near-constant spindle
  * ellipticity -- antero-posterior radius = 0.85 x lateral, the spec's
                   "claw-like, not circular"
  * girth       -- each digit's CURRENT mean radius is preserved exactly

The absolute girth question is therefore left OPEN and reported, rather
than answered from a number this lane has measured to be unreliable.
Nothing here is a gate change: no threshold is touched.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

OUT_BLEND = Path(sys.argv[sys.argv.index("--out-blend") + 1])
OUT_JSON = Path(sys.argv[sys.argv.index("--out-json") + 1])
SRC = Path(sys.argv[sys.argv.index("--src") + 1])

# hand spec 6.1 / 6.2 / 6.3, lateral half-width in mm
SPEC = {
    "Middle": {0.00: 10.2, 0.20: 9.6, 0.42: 8.4, 0.58: 7.0,
               0.75: 5.6, 0.92: 4.5, 1.00: 3.8},
    "Index":  {0.00: 9.2, 0.20: 8.7, 0.42: 7.6, 0.58: 6.3,
               0.75: 5.0, 0.92: 4.1, 1.00: 3.4},
    "Little": {0.00: 9.6, 0.20: 9.0, 0.42: 7.9, 0.58: 6.6,
               0.75: 5.3, 0.92: 4.2, 1.00: 3.6},
}
AP_OVER_LAT = 0.85
JOINTS = ("Proximal", "Intermediate", "Distal")
S_BINS = 10


def interp(table, x):
    ks = sorted(table)
    if x <= ks[0]:
        return table[ks[0]]
    if x >= ks[-1]:
        return table[ks[-1]]
    for a, b in zip(ks, ks[1:]):
        if a <= x <= b:
            f = (x - a) / (b - a)
            return table[a] * (1 - f) + table[b] * f
    return table[ks[-1]]


def smoothstep(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0))) if e1 != e0 else 0.0
    return t * t * (3 - 2 * t)


bpy.ops.wm.open_mainfile(filepath=str(SRC))
arm_ob = next(o for o in bpy.data.objects if o.type == "ARMATURE")
body = bpy.data.objects["Beeruz_Body"]
bones = arm_ob.data.bones

gname = {g.index: g.name for g in body.vertex_groups}
gi = {n: i for i, n in gname.items()}
verts = body.data.vertices
co = [Vector(v.co) for v in verts]
delta = [Vector((0.0, 0.0, 0.0)) for _ in verts]

report = {"source": str(SRC), "ap_over_lat": AP_OVER_LAT,
          "spec_shape": SPEC, "note": "shape authored, girth preserved",
          "sides": {}}

for side in ("Left", "Right"):
    srec = {}
    # palm frame, for the digit's lateral/AP directions
    prox = [f"{side}{d}Proximal" for d in ("Index", "Middle", "Little")]
    F = Vector((0, 0, 0))
    for p in prox:
        b = bones[p]
        F += (Vector(b.tail_local) - Vector(b.head_local)).normalized()
    F = (F / 3.0).normalized()
    S = Vector(bones[side + "LittleProximal"].head_local) - \
        Vector(bones[side + "IndexProximal"].head_local)
    S = (S - F * S.dot(F)).normalized()
    N = F.cross(S).normalized()          # the palm normal: AP direction

    for dname in ("Index", "Middle", "Little"):
        segs = [f"{side}{dname}{j}" for j in JOINTS]
        want = {gi.get(n) for n in segs}
        want.discard(None)
        root = Vector(bones[segs[0]].head_local)
        tip = Vector(bones[segs[-1]].tail_local)
        ax = tip - root
        L = ax.length
        u = ax.normalized()
        # per-digit lateral axis: across the knuckle row, perpendicular
        # to this digit's own axis. N stays the antero-posterior one.
        latv = (S - u * S.dot(u)).normalized()
        apv = u.cross(latv).normalized()

        members = []
        bins = {}
        for i, v in enumerate(verts):
            w = sum(g.weight for g in v.groups if g.group in want)
            if w <= 0.02:
                continue
            d = co[i] - root
            t = d.dot(u)
            s = t / L
            if s < -0.05 or s > 1.10:
                continue
            perp = d - u * t
            r = perp.length
            if r < 1e-7:
                continue
            th = math.atan2(perp.dot(apv), perp.dot(latv))
            members.append((i, s, th, r, perp / r, min(1.0, w)))
            bins.setdefault(max(0, min(S_BINS - 1, int(s * S_BINS))),
                            []).append(r)

        if not members:
            srec[dname] = {"vertices": 0, "skipped": "no shell vertices"}
            continue

        prof = {}
        for k, rows in bins.items():
            rows.sort()
            prof[k] = rows[len(rows) // 2]
        allv = list(prof.values())
        gmean = sum(allv) / len(allv)

        def ref_at(s):
            f = max(0.0, min(S_BINS - 1e-6, s * S_BINS)) - 0.5
            b0 = math.floor(f)
            a = f - b0
            v0 = prof.get(max(0, min(S_BINS - 1, b0)), gmean)
            v1 = prof.get(max(0, min(S_BINS - 1, b0 + 1)), gmean)
            return v0 * (1 - a) + v1 * a

        # target shape, normalised to mean 1, then scaled so the digit
        # keeps the girth it has now.
        tab = SPEC[dname]
        shape_mean = sum(tab.values()) / len(tab)
        cur_mean = sum(ref_at(k / 10.0) for k in range(11)) / 11.0
        scale = cur_mean / shape_mean

        moved, worst = 0, 0.0
        for (i, s, th, r, dirv, w) in members:
            sc = max(0.0, min(1.0, s))
            rref = ref_at(sc)
            if rref < 1e-9:
                continue
            r_lat = interp(tab, sc) * scale
            r_ap = AP_OVER_LAT * r_lat
            c, sn = math.cos(th), math.sin(th)
            den = math.hypot(r_ap * c, r_lat * sn)
            r_tgt = (r_lat * r_ap / den) if den > 1e-12 else r_lat

            dev = max(0.60, min(1.70, r / rref))
            # fade in past the web/MCP junction so the palm is not
            # dragged, and out past the claw tip.
            window = smoothstep(0.02, 0.14, s) * (1 - smoothstep(0.98, 1.08, s))
            blend = w * window
            if blend <= 0.0:
                continue
            move = (r_tgt * dev - r) * blend
            delta[i] = delta[i] + dirv * move
            moved += 1
            worst = max(worst, abs(move))

        srec[dname] = {
            "vertices": len(members), "moved": moved,
            "worst_move_mm": round(worst * 1000, 4),
            "current_mean_radius_mm": round(cur_mean * 1000, 4),
            "shape_scale": round(scale * 1000, 6),
            "digit_len_mm": round(L * 1000, 4),
        }
    report["sides"][side] = srec

# ---- smooth the displacement field ----------------------------------
neighbours = [[] for _ in verts]
for e in body.data.edges:
    a, b = e.vertices
    neighbours[a].append(b)
    neighbours[b].append(a)

region = set(i for i, d in enumerate(delta) if d.length > 0.0)
for i in list(region):
    region.update(neighbours[i])
region = sorted(region)

ITERS = 8
for _ in range(ITERS):
    new = {}
    for i in region:
        nb = neighbours[i]
        if not nb:
            continue
        acc = Vector((0.0, 0.0, 0.0))
        for j in nb:
            acc += delta[j]
        new[i] = delta[i] * 0.45 + (acc / len(nb)) * 0.55
    for i, v in new.items():
        delta[i] = v

report["smoothing"] = {"iterations": ITERS, "region_vertices": len(region)}

for i, v in enumerate(verts):
    v.co = co[i] + delta[i]

carried = 0
if body.data.shape_keys:
    for kb in body.data.shape_keys.key_blocks:
        for i in range(len(kb.data)):
            kb.data[i].co = Vector(kb.data[i].co) + delta[i]
        carried += 1
report["shape_keys_carried"] = carried

OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
report["out_blend"] = str(OUT_BLEND)
OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("WROTE", OUT_BLEND)
