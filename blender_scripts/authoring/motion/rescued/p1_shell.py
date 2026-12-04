"""z-blender-1 step 0b: measure the arm+hand SHELL of a blend.

This is the instrument the arm spec says the repository has never had:
"nothing in the instrument set can see a missing muscle". Every gate
shipped so far measures BONES. This measures the surface.

Read-only. Writes JSON; never saves a blend.

Method, stated so it can be argued with:
  * axis A = UpperArm.head -> Hand.head (the spec's `s` parameter).
  * a vertex belongs to the arm if its dominant vertex-group weight is
    one of Shoulder/UpperArm/LowerArm/Hand for that side. Dominant, not
    "any weight", so torso vertices that merely feather onto Shoulder do
    not inflate the proximal stations.
  * at station s, take vertices whose projection onto A lies in a slab
    of +/- HALF_SLAB, and report the perpendicular distance from A:
    max, mean, p90. Ratios in the spec are the SAME measure at two
    stations, so they are invariant to which of these is chosen.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

OUT = Path(sys.argv[sys.argv.index("--out") + 1])
SRC = Path(sys.argv[sys.argv.index("--src") + 1])

HALF_SLAB = 0.006          # 6 mm each side of the station plane
STATIONS = [round(i * 0.05, 2) for i in range(21)]

bpy.ops.wm.open_mainfile(filepath=str(SRC))

arm_ob = next(o for o in bpy.data.objects if o.type == "ARMATURE")
body = bpy.data.objects["Beeruz_Body"]
bones = arm_ob.data.bones


def bvec(name, which="head"):
    b = bones[name]
    return Vector(b.head_local if which == "head" else b.tail_local)


def dominant_group(v, names_by_index):
    best, bestw = None, 0.0
    for g in v.groups:
        if g.weight > bestw:
            bestw, best = g.weight, names_by_index.get(g.group)
    return best


gidx = {g.index: g.name for g in body.vertex_groups}
dom = [dominant_group(v, gidx) for v in body.data.vertices]
co = [Vector(v.co) for v in body.data.vertices]

rec = {"source": str(SRC), "half_slab_mm": HALF_SLAB * 1000.0, "sides": {}}

for side in ("Left", "Right"):
    # Shoulder is DELIBERATELY excluded: its dominant-weight set
    # includes trapezius/chest vertices, which put the s=0.00 station at
    # a 172mm "arm radius". The deltoid mass proper is weighted to
    # UpperArm. Hand is excluded from the arm profile for the same
    # reason at the distal end (it is the palm, not the wrist).
    chain = {f"{side}UpperArm", f"{side}LowerArm"}
    digits = {n for n in gidx.values()
              if n.startswith(side) and any(
                  d in n for d in ("Thumb", "Index", "Middle", "Little"))}

    root = bvec(f"{side}UpperArm")
    tip = bvec(f"{side}Hand")
    axis = tip - root
    chain_len = axis.length
    u = axis.normalized()

    # anatomical frame: anterior is -Y (eye and jaw bones point
    # there); "lateral" is the spec's half-width direction, which for a
    # T-posed arm is the superior axis.
    ant = Vector((0.0, -1.0, 0.0))
    ant = (ant - u * ant.dot(u)).normalized()
    lat = u.cross(ant).normalized()
    if lat.z < 0:
        lat = -lat
        ant = lat.cross(u).normalized()

    # arm shell = dominant weight on the arm chain (digits excluded)
    idxs = [i for i, d in enumerate(dom) if d in chain]

    prof = []
    for s in STATIONS:
        plane = root + u * (chain_len * s)
        rows = []
        lats, aps = [], []
        for i in idxs:
            d = co[i] - plane
            t = d.dot(u)
            if abs(t) > HALF_SLAB:
                continue
            pv = d - u * t
            rows.append(pv.length)
            lats.append(abs(pv.dot(lat)))
            aps.append(abs(pv.dot(ant)))
        rows.sort()
        if rows:
            n = len(rows)
            prof.append({
                "s": s, "n": n,
                "max_mm": round(rows[-1] * 1000, 4),
                "p90_mm": round(rows[min(n - 1, int(0.90 * n))] * 1000, 4),
                "p50_mm": round(rows[min(n - 1, int(0.50 * n))] * 1000, 4),
                "mean_mm": round(sum(rows) / n * 1000, 4),
                "lat_mm": round(max(lats) * 1000, 4),
                "ap_mm": round(max(aps) * 1000, 4),
            })
        else:
            prof.append({"s": s, "n": 0, "max_mm": None, "p90_mm": None,
                         "p50_mm": None, "mean_mm": None,
                         "lat_mm": None, "ap_mm": None})

    def at(s, key="p90_mm"):
        for r in prof:
            if abs(r["s"] - s) < 1e-9:
                return r[key]
        return None

    ratios = {}
    for key in ("max_mm", "p90_mm", "p50_mm", "mean_mm", "lat_mm"):
        crest, supra = at(0.00, key), at(0.40, key)
        bicep, wrist = at(0.20, key), at(1.00, key)
        belly = at(0.55, key)
        ratios[key] = {
            "deltoid_crest_over_supracondylar":
                round(crest / supra, 4) if crest and supra else None,
            "biceps_belly_over_supracondylar":
                round(bicep / supra, 4) if bicep and supra else None,
            "forearm_belly_over_wrist":
                round(belly / wrist, 4) if belly and wrist else None,
        }

    # ---- hand: palm frame, per the hand spec's F/S/N definition -------
    prox = [f"{side}{d}Proximal" for d in ("Index", "Middle", "Little")]
    F = Vector((0, 0, 0))
    for p in prox:
        F += (bvec(p, "tail") - bvec(p, "head")).normalized()
    F = (F / 3.0).normalized()
    idx_mcp, lit_mcp = bvec(f"{side}IndexProximal"), bvec(f"{side}LittleProximal")
    S = (lit_mcp - idx_mcp)
    S = (S - F * S.dot(F)).normalized()
    N = F.cross(S)
    knuckles = [bvec(p) for p in prox]
    centroid = sum(knuckles, Vector((0, 0, 0))) / 3.0
    wrist_pt = bvec(f"{side}Hand")
    if (wrist_pt - centroid).dot(N) < 0:
        N = -N

    palm_idx = [i for i, d in enumerate(dom) if d == f"{side}Hand"]
    mcp_rows = []
    for i in palm_idx:
        d = co[i] - centroid
        if abs(d.dot(F)) <= 0.008:
            mcp_rows.append((d.dot(S), d.dot(N)))
    mcp_width = ((max(r[0] for r in mcp_rows) - min(r[0] for r in mcp_rows))
                 * 1000) if mcp_rows else None
    mcp_depth = ((max(r[1] for r in mcp_rows) - min(r[1] for r in mcp_rows))
                 * 1000) if mcp_rows else None

    digit_prof = {}
    for dname in ("Index", "Middle", "Little", "Thumb"):
        segs = [f"{side}{dname}{j}"
                for j in ("Proximal", "Intermediate", "Distal")]
        droot = bvec(segs[0])
        dtip = bvec(segs[-1], "tail")
        dax = dtip - droot
        dlen = dax.length
        du = dax.normalized()
        didx = [i for i, d in enumerate(dom) if d in set(segs)]
        rows = []
        for ds in (0.0, 0.2, 0.42, 0.58, 0.75, 0.92, 1.0):
            plane = droot + du * (dlen * ds)
            vals = []
            for i in didx:
                dd = co[i] - plane
                t = dd.dot(du)
                if abs(t) > 0.0035:
                    continue
                vals.append((dd - du * t).length)
            vals.sort()
            rows.append({"s": ds, "n": len(vals),
                         "p90_mm": round(vals[min(len(vals) - 1,
                                                  int(0.9 * len(vals)))]
                                         * 1000, 4) if vals else None,
                         "max_mm": round(vals[-1] * 1000, 4) if vals else None})
        tot = sum(bones[b].length for b in segs) * 1000
        taper = None
        if rows[0]["p90_mm"] and rows[-1]["p90_mm"]:
            taper = round(rows[0]["p90_mm"] / rows[-1]["p90_mm"], 4)
        digit_prof[dname] = {"bone_total_mm": round(tot, 4),
                             "axis_len_mm": round(dlen * 1000, 4),
                             "stations": rows,
                             "proximal_over_tip": taper,
                             "shell_verts": len(didx)}

    rec["sides"][side] = {
        "chain_mm": round(chain_len * 1000, 4),
        "arm_shell_verts": len(idxs),
        "stations": prof,
        "ratios": ratios,
        "hand": {
            "hand_bone_mm": round(bones[f"{side}Hand"].length * 1000, 4),
            "mcp_outer_width_mm": round(mcp_width, 4) if mcp_width else None,
            "mcp_outer_depth_mm": round(mcp_depth, 4) if mcp_depth else None,
            "mcp_depth_over_width": (round(mcp_depth / mcp_width, 4)
                                     if mcp_width and mcp_depth else None),
            "index_little_mcp_spread_mm":
                round((idx_mcp - lit_mcp).length * 1000, 4),
            "digits": digit_prof,
        },
    }

rec["joint_separation_mm"] = round(
    (bvec("LeftUpperArm") - bvec("RightUpperArm")).length * 1000, 4)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
print("WROTE", OUT)
