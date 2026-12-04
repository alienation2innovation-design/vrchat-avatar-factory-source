"""READ-ONLY regression check on a UNITY PoseDump-format dump (the runtime prefab's own skinning): for every dumped pose, which interior components of the body
renderer (position-welded connectivity; the skin shell is the largest) have vertices outside the skin shell, by how much, and how far each departs from the
Head bone's rigid motion.  The Unity half of tools/phase/mouth_motion_check.py.  Two dump kinds are read, and the output says which it was:
  * PoseDump (tools/phase/PoseDump.cs.txt) with tools/phase/pose_spec.head_and_ear_poses(): head/neck poses, every speech shape, DETERMINISTIC ear-bone rotations
    ("bones") and the combinations; meta.driving = deterministic_bone_rotation_after_humanoid_solve.  With AF_POSE_WEIGHTS=1 the IMPORTED skin weights are read
    back from the renderer (bones_<r>.json + weights_<r>.bin) and summarised here (ear weight on the chin, ear weight far from the ear chain).
  * AFEarSim (unity/review/AFCapture/AFEarSim.cs): the SDK's own PhysBones simulated in Play mode under a root sway; meta.physbone_simulation = true.
Blender's python is used only for its BVH; no file is opened or saved.

    blender -b --factory-startup --python tools/phase/unity_mouth_motion_check.py -- <dump_dir> <out.json> [body_renderer_name]

Verdict: `motion_only_ok` is True when, over the poses whose shapes are all zero (names without a `vis_` / `_aa` / `_oh` / `_E` / `_ou` / `_ih` suffix: head poses,
ear poses, combined, simulation frames), no interior component has SIGNIFICANTLY more vertices outside the shell than it has at rest.  The delta against rest
neutralises the eyeballs' corneal bulge and any rest-state artefact; "significantly" is a stated measurement tolerance (TOL_COUNT / TOL_DEPTH_MM below): on the
Unity renderer the tooth tips at the lip line already sit 2-4 mm outside the position-welded shell at rest and 2-6 vertices of a 32-vertex tooth part flicker across
the 0.05 mm surface threshold under ANY pose (measured on z4b: every head/neck row), while the dr-0439 defect is 1,199 vertices of the cavity at 12-25 mm.  The raw
deltas are reported beside the verdict (`motion_only_increases_raw`) so the tolerance hides nothing; the Blender-side check keeps its strict zero because its shell
has no vertex outside at rest.  `covers_ear_motion` is True only when some motion row actually moved an ear bone (local angle from rest >= 5 deg): a verdict
without it says nothing about dr-0439.  Shape rows are listed as informational: an opened mouth puts the tongue and teeth 'outside' the closed-mouth shell by
construction.  With the weights read back, `weights_readback.skin_around_protrusion` traces the imported weights of the skin the geometry comes through in the
worst ear row (the skin vertices nearest each interior vertex more than 1 mm outside)."""
TOL_COUNT, TOL_DEPTH_MM = 10, 3.0
import json
import os
import re
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
D, OUT = argv[0], argv[1]
BODY = argv[2] if len(argv) > 2 else "Lord_Z_Base_Body"
meta = json.load(open(D + "/meta.json"))
R = meta["renderers"]
ri = next(i for i, r in enumerate(R) if r["name"] == BODY)
off = sum(r["vertices"] for r in R[:ri]); n0 = R[ri]["vertices"]
tri = np.concatenate([np.fromfile(D + "/tris_%d_%d.bin" % (ri, sm), dtype=np.int32).reshape(-1, 3) for sm in range(len(R[ri]["submeshes"]))])
poses = {p["name"]: p for p in meta["poses"]}
AXES = {k: np.array(v, float) for k, v in (meta.get("axes") or {}).items()}


def load(name):
    return np.fromfile(D + "/pose_%s.bin" % name, dtype=np.float32).reshape(-1, 3).astype(np.float64)[off:off + n0]


B0 = load("rest")
key = np.round(B0 / 1e-5).astype(np.int64)
_, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.ravel()
par = np.arange(int(wid.max()) + 1)


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]; a = par[a]
    return a


for a, b, c in tri:
    ra, rb, rc = find(wid[a]), find(wid[b]), find(wid[c])
    if ra != rb: par[ra] = rb
    if find(rc) != find(rb): par[find(rc)] = rb
root = np.array([find(wid[i]) for i in range(n0)])
comps = {}
for i, r in enumerate(root): comps.setdefault(int(r), []).append(i)
comps = sorted(comps.values(), key=len, reverse=True)
skin = np.array(comps[0]); inskin = np.zeros(n0, bool); inskin[skin] = True
skin_tri = tri[inskin[tri].all(axis=1)]
a, b, c = B0[skin_tri[:, 0]], B0[skin_tri[:, 1]], B0[skin_tri[:, 2]]
if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0: skin_tri = skin_tri[:, ::-1].copy()
interior = [(ci, np.array(c)) for ci, c in enumerate(comps[1:], 1) if len(c) > 1]


def quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tips(driven):
    """per driven root: (root pos, tip pos, local deg) -- the tip is the childless descendant farthest from the root"""
    out = {}
    for name, d in driven.items():
        if d["root"] != name: continue
        rp = np.array(d["pos"])
        ends = [np.array(e["pos"]) for e in driven.values() if e["root"] == name and e.get("children", 0) == 0]
        tip = max(ends, key=lambda p: np.linalg.norm(p - rp)) if ends else rp
        out[name] = (rp, tip, float(d["local_deg_from_rest"]))
    return out


H0p, H0r = np.array(poses["rest"]["bones"]["Head"]), quat_mat(poses["rest"]["rot"]["Head"])
rest_tips = tips(poses["rest"].get("driven") or {})
rows, ear_rows = {}, {}
worst_prot = (0, None, None, None)          # (count, pose, interior vertex indices > 1 mm outside, posed positions) of the worst motion-only ear row
for name in [p["name"] for p in meta["poses"]]:
    B = load(name)
    bvh = BVHTree.FromPolygons([Vector(v) for v in B], [tuple(int(i) for i in f) for f in skin_tri], all_triangles=True)
    Hp, Hr = np.array(poses[name]["bones"]["Head"]), quat_mat(poses[name]["rot"]["Head"])
    per = {}
    prot = []
    for ci, c in interior:
        P = B[c]
        sd = np.array([float((Vector(p) - loc).dot(nrm)) * 1000 if loc is not None else np.nan for p in P for loc, nrm, idx, dist in [bvh.find_nearest(Vector(p))]])
        pred = (Hr @ H0r.T @ (B0[c] - H0p).T).T + Hp
        per[ci] = {"vertices": int(len(c)), "outside": int((sd > 0.05).sum()), "outside_1mm": int((sd > 1.0).sum()), "max_outside_mm": round(float(np.nanmax(sd)), 2), "dev_from_head_rigid_max_mm": round(float(np.linalg.norm(P - pred, axis=1).max() * 1000), 2)}
        prot.append(c[sd > 1.0])
    rows[name] = per
    if poses[name].get("driven") and not (re.search(r"(^vis_|_aa$|_oh$|_E$|_ou$|_ih$)", name) or name == "rest_cuffs_off"):   # motion-only rows: an opened mouth is not a protrusion
        pr = np.concatenate(prot) if prot else np.array([], int)
        if len(pr) > worst_prot[0]:
            worst_prot = (len(pr), name, pr, B)
    dv = poses[name].get("driven")
    if dv:
        er = {}
        for rn, (rp, tip, deg) in tips(dv).items():
            r0p, r0t, _ = rest_tips.get(rn, (rp, tip, 0.0))
            # the tip's motion relative to the Head (the head carrying the ear is removed; what remains is the swing)
            rel = (Hr @ H0r.T @ (r0t - H0p)) + Hp
            delta = (tip - rel) * 1000
            er[rn] = {"local_deg_from_rest": round(deg, 2), "tip_delta_mm": [round(float(x), 1) for x in delta], "tip_swing_mm": round(float(np.linalg.norm(delta)), 1),
                      **({"tip_delta_right_mm": round(float(delta @ AXES["right"]), 1), "tip_delta_forward_mm": round(float(delta @ AXES["forward"]), 1), "tip_delta_up_mm": round(float(delta @ AXES["up"]), 1)} if AXES else {})}
        ear_rows[name] = {"ears": er, "interior_vertices_outside": sum(r["outside"] for r in per.values()), "max_outside_mm": max(r["max_outside_mm"] for r in per.values()), "frame": poses[name].get("frame"), "t": poses[name].get("t")}
    print("%-34s outside %5d (max %6.2f mm)%s" % (name, sum(r["outside"] for r in per.values()), max(r["max_outside_mm"] for r in per.values()),
                                                   ("  ears " + ", ".join("%s %.1f deg / %.0f mm" % (k, v["local_deg_from_rest"], v["tip_swing_mm"]) for k, v in ear_rows[name]["ears"].items())) if name in ear_rows else ""), flush=True)
rest = rows["rest"]
is_shape = lambda k: bool(re.search(r"(^vis_|_aa$|_oh$|_E$|_ou$|_ih$)", k)) or k == "rest_cuffs_off"
deltas = {k: {ci: r["outside"] - rest[ci]["outside"] for ci, r in per.items() if r["outside"] > rest[ci]["outside"]} for k, per in rows.items() if not is_shape(k)}
raw_bad = {k: v for k, v in deltas.items() if v}
significant = {k: {ci: {"outside_delta": r["outside"] - rest[ci]["outside"], "depth_delta_mm": round(r["max_outside_mm"] - rest[ci]["max_outside_mm"], 2)} for ci, r in per.items()
                   if r["outside"] - rest[ci]["outside"] >= TOL_COUNT or r["max_outside_mm"] - rest[ci]["max_outside_mm"] >= TOL_DEPTH_MM} for k, per in rows.items() if not is_shape(k)}
bad = {k: v for k, v in significant.items() if v}
moved = {k: max(e["local_deg_from_rest"] for e in v["ears"].values()) for k, v in ear_rows.items() if not is_shape(k) and v["ears"]}
covers = any(d >= 5.0 for d in moved.values())

# the IMPORTED skin weights, when the dump read them back (AF_POSE_WEIGHTS=1): what Unity skins the chin with
weights = None
if os.path.isfile(D + "/bones_%d.json" % ri) and os.path.isfile(D + "/weights_%d.bin" % ri):
    bj = json.load(open(D + "/bones_%d.json" % ri))
    names = bj["bones"]
    raw = np.fromfile(D + "/weights_%d.bin" % ri, dtype=np.uint8).reshape(-1, 32)
    idx = raw[:, :16].copy().view(np.int32).reshape(-1, 4); w = raw[:, 16:].copy().view(np.float32).reshape(-1, 4)
    ear_ix = {i for i, n in enumerate(names) if "Ear" in n}
    head_ix = {i for i, n in enumerate(names) if n == "Head"}
    ear_w = np.where(np.isin(idx, list(ear_ix)), w, 0).sum(1); head_w = np.where(np.isin(idx, list(head_ix)), w, 0).sum(1)
    # distance of every vertex to the ear chains (segments root -> ... -> tip, from the rest pose's driven record; the bone positions in bones json as a fallback)
    segs = []
    for rn, (rp, tip, _) in rest_tips.items():
        chain = [np.array(e["pos"]) for e in sorted((e for e in (poses["rest"].get("driven") or {}).values() if e["root"] == rn), key=lambda e: np.linalg.norm(np.array(e["pos"]) - rp))]
        segs += list(zip(chain[:-1], chain[1:])) if len(chain) > 1 else [(rp, tip)]
    if segs:
        dmin = np.full(n0, np.inf)
        for p, q in segs:
            d = q - p; L2 = float(d @ d) or 1e-12
            t = np.clip(((B0 - p) @ d) / L2, 0, 1)[:, None]
            dmin = np.minimum(dmin, np.linalg.norm(B0 - (p + t * d), axis=1))
    else:
        dmin = np.full(n0, np.nan)
    chin = H0p + 0.02 * (AXES["up"] if AXES else np.array([0, 1, 0.0])) + 0.04 * (AXES["forward"] if AXES else np.array([0, 0, 1.0]))
    near_chin = inskin & (np.linalg.norm(B0 - chin, axis=1) < 0.03)
    far = inskin & (dmin > 0.06)
    weights = {"renderer": bj["renderer"], "ear_bones": sorted(names[i] for i in ear_ix), "skin_vertices": int(inskin.sum()),
               "skin_vertices_with_ear_weight_gt_0.01": int((inskin & (ear_w > 0.01)).sum()),
               "skin_vertices_beyond_60mm_of_ear_chain_with_ear_weight_gt_0.01": int((far & (ear_w > 0.01)).sum()), "mean_ear_weight_there": round(float(ear_w[far & (ear_w > 0.01)].mean()), 3) if (far & (ear_w > 0.01)).any() else 0.0,
               "chin_probe_vertices_30mm": int(near_chin.sum()), "chin_mean_head_weight": round(float(head_w[near_chin].mean()), 3) if near_chin.any() else None, "chin_mean_ear_weight": round(float(ear_w[near_chin].mean()), 3) if near_chin.any() else None,
               "chin_max_ear_weight": round(float(ear_w[near_chin].max()), 3) if near_chin.any() else None}
    if worst_prot[1] is not None:
        # the skin the geometry comes THROUGH: the skin vertex nearest each interior vertex > 1 mm outside in the worst ear row, and the weights Unity imported for it
        cnt, pname, pr, Bp = worst_prot
        S = np.flatnonzero(inskin); SP = Bp[S]
        near = np.empty(len(pr), int)
        for s0 in range(0, len(pr), 400):
            q = Bp[pr[s0:s0 + 400]]
            near[s0:s0 + 400] = S[np.argmin(((q[:, None, :] - SP[None, :, :]) ** 2).sum(2), axis=1)]
        near = np.unique(near)
        weights["skin_around_protrusion"] = {"pose": pname, "interior_vertices_beyond_1mm": int(cnt), "skin_vertices": int(len(near)), "mean_head_weight": round(float(head_w[near].mean()), 3), "mean_ear_weight": round(float(ear_w[near].mean()), 3),
                                             "max_ear_weight": round(float(ear_w[near].max()), 3), "share_with_ear_weight_gt_0.1": round(float((ear_w[near] > 0.1).mean()), 3)}
    print("WEIGHTS readback: chin Head %.3f / ears %.3f (max %.3f); %d skin vertices beyond 60 mm of the ear chain carry ear weight (mean %.3f)%s" % (weights["chin_mean_head_weight"] or 0, weights["chin_mean_ear_weight"] or 0, weights["chin_max_ear_weight"] or 0, weights["skin_vertices_beyond_60mm_of_ear_chain_with_ear_weight_gt_0.01"], weights["mean_ear_weight_there"],
          ("; skin around the protrusion (%s): Head %.3f / ears %.3f" % (weights["skin_around_protrusion"]["pose"], weights["skin_around_protrusion"]["mean_head_weight"], weights["skin_around_protrusion"]["mean_ear_weight"])) if "skin_around_protrusion" in weights else ""), flush=True)

verdict = {"motion_only_ok": not bad, "motion_only_increases": bad, "motion_only_increases_raw": raw_bad, "tolerance": {"count": TOL_COUNT, "depth_mm": TOL_DEPTH_MM}, "covers_ear_motion": covers, "ear_motion_rows": moved,
           "ear_rows_worst": max(((v["interior_vertices_outside"], k) for k, v in ear_rows.items() if not is_shape(k)), default=(0, None)),
           "speech_rows_informational": {k: sum(r["outside"] for r in per.values()) for k, per in rows.items() if is_shape(k)}}
json.dump({"schema": "af-unity-mouth-motion-check/2", "dump": D, "prefab": meta.get("prefab"), "body": BODY, "driving": meta.get("driving"), "physbone_simulation": bool(meta.get("physbone_simulation")),
           "physbone_manager": meta.get("physbone_manager"), "driven_bones": meta.get("driven_bones"), "interior_components": len(interior), "rows": rows, "ear_rows": ear_rows, "weights_readback": weights, "verdict": verdict}, open(OUT, "w"), indent=1)
print("VERDICT motion_only_ok =", verdict["motion_only_ok"], "covers_ear_motion =", covers, bad); print("WROTE", OUT)
