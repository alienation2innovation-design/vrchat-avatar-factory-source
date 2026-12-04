"""z-blender-1 STEP 2 (volume): author the arm shell to the spec's
21-station table, by RADIAL REDISTRIBUTION.

WHY THIS IS NOT THE FORBIDDEN REPAIR. The rejected build stretched the
arm longitudinally (1.327154x about the shoulder). Every displacement
here is PERPENDICULAR to the arm axis: a vertex's projection `s` onto
the axis is invariant, so no bone length, no chain length and no
longitudinal proportion changes. The arm is not stretched; its cross
sections are re-sized.

THE MAP. For each arm vertex, in the axis frame:

    r_new(s, th) = R_target(s, th) * ( r_old / R_ref(s, th) )

`R_ref` is the CURRENT surface, binned in (s, th) and smoothed. Dividing
by it and multiplying by the target maps the measured surface onto the
target surface while preserving each vertex's own deviation as a RATIO
-- so the armband, which sits proud of the skin, stays proud of it
instead of being flattened into the profile.

`R_target` is an ELLIPSE, not a circle, because the spec is explicit
that "cross-sections are not circles":

    R_lat(s) = the spec's 21-station table (its "lateral half-width")
    R_ap(s)  = depth_ratio(s) * R_lat(s)

and a two-lobed term `1 + A(s)*cos(2*th)` puts a BICEPS belly at
th = 0 (anterior) and a TRICEPS belly at th = pi (posterior) with a
groove on the lateral faces between them -- the spec warns that "a
single axisymmetric bulge at s = 0.20 will satisfy this table and still
look wrong".

BLENDING. The displacement is scaled by the vertex's own summed weight
on UpperArm/LowerArm/Hand and by a smooth window in `s`. Both go to
zero at the torso and past the palm, so there is no seam: continuity
comes from the skin weights themselves rather than from a hand-placed
falloff.

SHAPE KEYS ARE CARRIED. 62 of them. A basis-only edit would be undone
the moment any expression fired.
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

# ---- the spec table: docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md section 5.3 --
R_TABLE = {
    0.00: 88.4, 0.05: 82.1, 0.10: 73.0, 0.15: 71.0, 0.20: 73.0,
    0.25: 68.5, 0.30: 61.0, 0.35: 54.3, 0.40: 50.5, 0.45: 54.4,
    0.50: 66.1, 0.55: 67.5, 0.60: 61.1, 0.65: 57.3, 0.70: 51.0,
    0.75: 47.5, 0.80: 44.2, 0.85: 41.2, 0.90: 38.7, 0.95: 37.2,
    1.00: 36.5,
}

#: antero-posterior radius / lateral radius. From the spec's shape
#: prose: "broader than deep at the deltoid and rounder at mid-humerus;
#: the forearm is markedly elliptical, broad medio-laterally at s=0.55
#: and flattening toward the wrist".
DEPTH_RATIO = {0.00: 0.80, 0.10: 0.88, 0.25: 1.00, 0.40: 0.95,
               0.55: 0.78, 0.75: 0.82, 1.00: 0.72}

#: two-lobed amplitude: biceps (anterior) and triceps (posterior)
#: bellies with a lateral groove between them.
LOBE = {0.00: 0.00, 0.10: 0.03, 0.15: 0.08, 0.20: 0.10, 0.25: 0.08,
        0.32: 0.03, 0.40: 0.00, 1.00: 0.00}

S_BINS, T_BINS = 16, 8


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
    if e1 == e0:
        return 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


bpy.ops.wm.open_mainfile(filepath=str(SRC))
arm_ob = next(o for o in bpy.data.objects if o.type == "ARMATURE")
body = bpy.data.objects["Beeruz_Body"]
bones = arm_ob.data.bones

gname = {g.index: g.name for g in body.vertex_groups}
verts = body.data.vertices
co = [Vector(v.co) for v in verts]
delta = [Vector((0.0, 0.0, 0.0)) for _ in verts]

report = {"source": str(SRC), "stations": R_TABLE,
          "depth_ratio": DEPTH_RATIO, "lobe": LOBE, "sides": {}}

for side in ("Left", "Right"):
    root = Vector(bones[side + "UpperArm"].head_local)
    tipb = Vector(bones[side + "Hand"].head_local)
    axis = tipb - root
    clen = axis.length
    u = axis.normalized()

    # anterior = -Y (the eye and jaw bones point that way), made
    # perpendicular to the arm axis.
    ant = Vector((0.0, -1.0, 0.0))
    ant = (ant - u * ant.dot(u)).normalized()
    lat = u.cross(ant).normalized()          # the spec's "lateral"
    if lat.z < 0:
        lat = -lat
        ant = lat.cross(u).normalized()

    gi = {n: i for i, n in gname.items()}
    want = {gi.get(side + "UpperArm"), gi.get(side + "LowerArm"),
            gi.get(side + "Hand")}
    want.discard(None)

    # ---- pass 1: measure R_ref(s, th) on the CURRENT surface --------
    cells = {}
    members = []
    for i, v in enumerate(verts):
        w = sum(g.weight for g in v.groups if g.group in want)
        if w <= 0.02:
            continue
        d = co[i] - root
        t = d.dot(u)
        s = t / clen
        if s < -0.10 or s > 1.12:
            continue
        perp = d - u * t
        r = perp.length
        if r < 1e-6:
            continue
        th = math.atan2(perp.dot(lat), perp.dot(ant))   # 0 = anterior
        members.append((i, s, th, r, perp / r, min(1.0, w)))
        sb = max(0, min(S_BINS - 1, int(s * S_BINS)))
        tb = int(((th + math.pi) / (2 * math.pi)) * T_BINS) % T_BINS
        cells.setdefault((sb, tb), []).append(r)

    ref = {}
    for key, rows in cells.items():
        rows.sort()
        ref[key] = rows[len(rows) // 2]              # median radius

    # box-smooth the bin grid ONCE, then read it BILINEARLY. The
    # first version took the nearest bin, which makes the scale factor
    # piecewise constant: adjacent vertices on either side of a bin
    # boundary got different scales and the surface facetted into
    # shards. Interpolating removes that discontinuity by construction.
    allv = list(ref.values())
    gmean = sum(allv) / len(allv) if allv else None

    def raw(sb, tb):
        return ref.get((max(0, min(S_BINS - 1, sb)), tb % T_BINS))

    grid = {}
    for sb in range(S_BINS):
        for tb in range(T_BINS):
            acc, wsum = 0.0, 0.0
            for ds in (-1, 0, 1):
                for dt in (-1, 0, 1):
                    v = raw(sb + ds, tb + dt)
                    if v is not None:
                        w = 1.0 if (ds == 0 and dt == 0) else 0.5
                        acc += v * w
                        wsum += w
            if wsum:
                grid[(sb, tb)] = acc / wsum
            else:
                ring = [ref[k] for k in ref if k[0] == sb]
                grid[(sb, tb)] = (sum(ring) / len(ring)) if ring else gmean

    def ref_at(s, th):
        """Bilinear read of the smoothed grid. `th` wraps."""
        fs = max(0.0, min(S_BINS - 1e-6, s * S_BINS)) - 0.5
        ft = ((th + math.pi) / (2 * math.pi)) * T_BINS - 0.5
        s0 = math.floor(fs)
        t0 = math.floor(ft)
        as_, at = fs - s0, ft - t0
        out = 0.0
        for ds, ws in ((0, 1 - as_), (1, as_)):
            for dt, wt in ((0, 1 - at), (1, at)):
                sb = max(0, min(S_BINS - 1, s0 + ds))
                out += grid[(sb, (t0 + dt) % T_BINS)] * ws * wt
        return out

    moved, worst = 0, 0.0
    for (i, s, th, r, dirv, w) in members:
        rref = ref_at(max(0.0, min(1.0, s)), th)
        if not rref or rref < 1e-9:
            continue

        sc = max(0.0, min(1.0, s))
        r_lat = interp(R_TABLE, sc) / 1000.0
        r_ap = interp(DEPTH_RATIO, sc) * r_lat
        # ellipse radius at th, measured from the anterior axis
        c, sn = math.cos(th), math.sin(th)
        denom = math.hypot(r_ap * c, r_lat * sn)
        r_tgt = (r_lat * r_ap / denom) if denom > 1e-12 else r_lat
        r_tgt *= (1.0 + interp(LOBE, sc) * math.cos(2.0 * th))

        window = (smoothstep(-0.08, 0.02, s)
                  * (1.0 - smoothstep(1.00, 1.10, s)))
        blend = w * window
        if blend <= 0.0:
            continue

        # A vest panel or a stray shard sits at many times the skin
        # radius; multiplying that ratio by the target FLINGS it. The
        # deviation a vertex is allowed to carry is clamped, so detail
        # is preserved and outliers are not amplified.
        dev = max(0.55, min(1.75, r / rref))
        r_new = r_tgt * dev
        move = (r_new - r) * blend
        delta[i] = delta[i] + dirv * move
        moved += 1
        worst = max(worst, abs(move))

    report["sides"][side] = {
        "arm_vertices_considered": len(members),
        "vertices_moved": moved,
        "worst_radial_move_mm": round(worst * 1000, 4),
        "reference_cells": len(ref),
        "axis_mm": round(clen * 1000, 4),
    }

# ---- smooth the DISPLACEMENT FIELD ---------------------------------
# The first attempt applied the raw per-vertex displacement and the
# render showed shards at the shoulder and a lumpy forearm. Smoothing
# the DELTA (not the surface) keeps the low-frequency volume change --
# which is the whole point of the step -- while removing the
# high-frequency component that comes from a finite vertex sample of a
# statistical reference. Vertices outside the affected set hold delta 0,
# so the field decays to zero at the boundary and there is no seam.
SMOOTH_ITERS = 12
neighbours = [[] for _ in verts]
for e in body.data.edges:
    a, b = e.vertices
    neighbours[a].append(b)
    neighbours[b].append(a)

touched = [i for i, d in enumerate(delta) if d.length > 0.0]
touched_set = set(touched)
# one ring beyond the touched set, so the boundary is smoothed too
for i in list(touched):
    for j in neighbours[i]:
        touched_set.add(j)
region = sorted(touched_set)

for _ in range(SMOOTH_ITERS):
    new = {}
    for i in region:
        nb = neighbours[i]
        if not nb:
            continue
        acc = Vector((0.0, 0.0, 0.0))
        for j in nb:
            acc += delta[j]
        acc /= len(nb)
        new[i] = delta[i] * 0.35 + acc * 0.65
    for i, v in new.items():
        delta[i] = v

report["smoothing"] = {
    "iterations": SMOOTH_ITERS,
    "region_vertices": len(region),
    "worst_delta_after_mm": round(
        max((d.length for d in delta), default=0.0) * 1000, 4),
}

# ---- apply, carrying every shape key -------------------------------
for i, v in enumerate(verts):
    v.co = co[i] + delta[i]

keys_carried = 0
if body.data.shape_keys:
    for kb in body.data.shape_keys.key_blocks:
        for i in range(len(kb.data)):
            kb.data[i].co = Vector(kb.data[i].co) + delta[i]
        keys_carried += 1
report["shape_keys_carried"] = keys_carried
report["mesh_vertices"] = len(verts)

OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
report["out_blend"] = str(OUT_BLEND)
OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("WROTE", OUT_BLEND, OUT_JSON)
