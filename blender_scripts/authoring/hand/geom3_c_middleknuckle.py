"""geom3 candidate C: MIDDLE-KNUCKLE CROSSING (writes a candidate blend COPY).

Stage args (after --): --blend <src.blend> --regions <regions-v2.json> --out-blend <new.blend>
    --report <json> [--iters 60 --margin 0.6 --cap 3.0 --ring 0.4]

WHAT IT DOES. The skin triangles around the Middle finger's MCP knuckle cross each other
when the Middle proximal joint flexes (>= ~64 deg): patches on the finger side whose
weights blend Hand / Proximal / Intermediate overtake one another.  The crossing pairs are
found by BVH in a fixed pose set (Middle proximal 30..105 alone, and the custom Fist recipe,
both hands), each pair is separated IN POSED SPACE along the line between the two triangle
centres, and that posed push is mapped back to REST space with the inverse of the vertex's
own skinning matrix.  Iterated with backtracking (a step is kept only if the total crossing cost drops) until no crossing
involving a Middle-owned triangle remains in any pose of the set or no step helps; a final guard
halves any displacement that creates a crossing the source does not have (rest, custom Fist, each
finger alone).  Each vertex's total rest displacement is capped (--cap mm); the
1-ring of a crossing vertex follows with fraction --ring so no spike is created.

NOT CHANGED: bones (head/tail/roll/matrix), weights, UVs, topology, materials, every vertex
outside the touched set (proved per vertex in the report; nothing saved if the proof fails).
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--blend", required=True)
ap.add_argument("--regions", required=True)
ap.add_argument("--out-blend", required=True)
ap.add_argument("--report", required=True)
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--margin", type=float, default=0.6)
ap.add_argument("--cap", type=float, default=2.5)
ap.add_argument("--lo", type=float, default=0.85)
ap.add_argument("--hi", type=float, default=1.15)
ap.add_argument("--abs-tol", type=float, default=0.0, help="edges whose length changes by <= this many mm always pass the ratio bound (sliver edges)")
ap.add_argument("--area-tol", type=float, default=0.95, help="posed min triangle-area ratio must stay >= tol * source value in the Middle poses")
ap.add_argument("--ring", type=float, default=0.3)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

c = G.Ctx(a.blend, a.regions)
nbr = G.hand_adjacency(c)
w, why = G.smoothing_weights(c, nbr, joint_mm=0.0)          # joint bands NOT pinned here; wrist + tips are
old = c.co.copy()
# touched set restricted to the Middle PROXIMAL segment skin (FINGER:<side>:Middle, nearest rest bone = Proximal)
allowed = {v for v in w if c.labels.get(v, "").startswith("FINGER") and c.labels[v].endswith(":Middle") and c.segment.get(v) == "Proximal"}
w = {v: (w[v] if v in allowed else 0.0) for v in w}
before = G.measure_summary(c)
POSES = []
for side in G.SIDES:
    for ang in (64, 90, 105):
        POSES.append((f"{side}:mid{ang}", None, {(side, "Middle"): (ang, 0, 0)}, side))
    POSES.append((f"{side}:fist", G.CUSTOM_FIST, None, side))
    POSES.append((f"{side}:fist_mid64", dict(G.CUSTOM_FIST, Middle=(64, 85, 70)), None, side))


def lbs_linear(cc):
    """Per hand vertex: 3x3 linear part of its skinning matrix in the CURRENT pose."""
    mats = deform_mod._skin_matrices(cc.arm, cc.mesh)
    M = np.stack([np.array(mats[b])[:3, :3] for b in cc.bone_names])
    idx = {b: i for i, b in enumerate(cc.bone_names)}
    J = {}
    for v in cc.hv:
        v = int(v)
        acc = np.zeros((3, 3))
        tot = 0.0
        for bone, wt in cc.skin.influences[v]:
            if bone in idx:
                acc += wt * M[idx[bone]]
                tot += wt
        J[v] = acc / tot if tot > 0 else np.eye(3)
    return J


REGION = np.array([any(int(v) in allowed for v in t) for t in c.tris])


def area_ok(co, base_min):
    """min posed/rest triangle-area ratio over the triangles touching the Middle proximal skin."""
    c.co = co.copy()
    worst = {}
    for name, rec, ov, side in POSES:
        c.pose(rec, overrides=ov)
        r = G.tri_area(c, c.posed()) / np.maximum(G.tri_area(c, old), 1e-12)
        worst[name] = float(r[REGION].min())
    return all(worst[k] >= a.area_tol * base_min[k] for k in worst), worst


def evaluate(co):
    """cost = sum over Middle-involved crossing pairs of (1 + penetration mm), per-pose data for pushing."""
    c.co = co.copy()
    data, cost, total = [], 0.0, 0
    for name, rec, ov, side in POSES:
        c.pose(rec, overrides=ov)
        P = c.posed()
        cx = c.crossings(P, side=side)
        rows = [r for r in cx["rows"] if "Middle" in r["key"]]
        cost += sum(1.0 + r["pen_mm"] for r in rows)
        total += len(rows)
        data.append((name, P, rows, lbs_linear(c) if rows else None))
    return cost, total, data


def compute_push(data, amp_mm, ring):
    push = {}
    for name, P, rows, J in data:
        for r in rows:
            tA, tB = c.tris[r["a"]], c.tris[r["b"]]
            u = P[tA].mean(axis=0) - P[tB].mean(axis=0)
            L = np.linalg.norm(u)
            u = u / L if L > 1e-9 else c.tri_normals(P)[r["b"]]
            amt = min(amp_mm, r["pen_mm"] / 2.0 + a.margin) / 1000.0
            for tri, sgn in ((tA, +1.0), (tB, -1.0)):
                for v in tri:
                    v = int(v)
                    if w.get(v, 0.0) <= 0.0:
                        continue
                    dr = np.linalg.solve(J[v], sgn * u * amt)
                    push.setdefault(v, []).append((dr, 1.0))
                    for n in nbr[v]:
                        if w.get(n, 0.0) > 0.0 and n not in tri:
                            push.setdefault(n, []).append((np.linalg.solve(J[n], sgn * u * amt), ring))
    return {v: sum(d * f for d, f in lst) / sum(f for _d, f in lst) for v, lst in push.items()}


def apply_push(base, step, scale):
    new = base.copy()
    for v, dr in step.items():
        disp = (base[v] - old[v]) + dr * scale * w[v]
        L = np.linalg.norm(disp)
        if L > cap:
            disp = disp * (cap / L)
        new[v] = old[v] + disp
    return new


cap = a.cap / 1000.0
progress = Path(a.report).with_suffix(".progress.txt")
hist = []
cur = old.copy()
cost, n0, ev = evaluate(cur)
_ok, base_min = area_ok(cur, {p[0]: 0.0 for p in POSES})
hist.append({"iter": 0, "middle_pairs": n0, "cost": round(cost, 3), "per_pose": {d[0]: len(d[2]) for d in ev}})
per0 = hist[0]["per_pose"]
best_cost = cost
for it in range(1, a.iters + 1):
    if ev is None or hist[-1]["middle_pairs"] == 0:
        break
    step = compute_push(ev, 0.8, a.ring)
    accepted, scale = False, 1.0
    for attempt in range(4):
        trial = G.limit_edge_change(c, nbr, old, apply_push(cur, step, scale), w, a.lo, a.hi, abs_tol_mm=a.abs_tol)
        cost2, n2, ev2 = evaluate(trial)
        ok_area, _worst = area_ok(trial, base_min)
        with open(progress, "a", newline="\n") as f:
            bad_area = {k: (round(_worst[k], 4), round(base_min[k], 4)) for k in _worst if _worst[k] < a.area_tol * base_min[k]}
            f.write("  attempt scale=%s cost %.2f (best %.2f) pairs %d area_ok=%s %s\n" % (scale, cost2, best_cost, n2, ok_area, bad_area))
        if cost2 < best_cost - 1e-6 and ok_area:
            cur, cost, best_cost, ev, accepted = trial, cost2, cost2, ev2, True
            hist.append({"iter": it, "scale": scale, "middle_pairs": n2, "cost": round(cost2, 3),
                         "per_pose": {d[0]: len(d[2]) for d in ev2}})
            break
        scale *= 0.5
    with open(progress, "a", newline="\n") as f:
        f.write(f"iter {it} accepted={accepted} pairs={hist[-1]['middle_pairs']} cost={best_cost:.2f}\n")
    if not accepted:
        break
n0 = hist[0]["middle_pairs"]
cur, guard_hist = G.crossing_guard(c, nbr, old, cur, w)
cur = G.limit_edge_change(c, nbr, old, cur, w, a.lo, a.hi, abs_tol_mm=a.abs_tol)
cost_f, final_pairs, ev_f = evaluate(cur)
hist.append({"iter": "final(after guard)", "middle_pairs": final_pairs, "cost": round(cost_f, 3),
             "per_pose": {d[0]: len(d[2]) for d in ev_f}})
touched = {v for v in w if w[v] > 0 and np.abs(cur[v] - old[v]).max() > 0}
touched_l = sorted(touched)
new_co = old.copy()
new_co[touched_l] = cur[touched_l]
c.co = old.copy()
dev = G.surface_deviation(c, new_co, touched_l)
_ok, area_after = area_ok(cur, {p[0]: 0.0 for p in POSES})
params = {"edge_bound": [a.lo, a.hi], "abs_tol_mm": a.abs_tol, "area_tol": a.area_tol, "min_area_ratio_source": base_min, "min_area_ratio_after": area_after,
          "edge_ratio_range_touched": G.edge_ratio_range(c, nbr, old, cur, touched_l),
          "enclosed_volume_change_mm3": round((G.signed_volume(c, cur) - G.signed_volume(c, old)) * 1e9, 1),
          "touched_by_segment": {g: sum(1 for v in touched_l if c.segment.get(v) == g) for g in G.JOINTS},
          "algorithm": "posed-space pair separation mapped to rest by the inverse skinning matrix, accepted only when the total Middle crossing cost (pairs + penetration mm) drops (backtracking), then a no-new-crossing guard over rest/fist/each-finger poses",
          "iters_run": len(hist) - 1, "margin_mm": a.margin, "cap_mm": a.cap, "ring_fraction": a.ring,
          "pose_set": [p[0] for p in POSES], "history": hist,
          "crossing_guard_history": guard_hist,
          "middle_pairs_before": n0, "middle_pairs_after": final_pairs,
          "surface_deviation_mm": dev, "pinned": {k: len(v) for k, v in why.items()},
          "residual_note": "pairs counted over the fixed pose set only; other poses are in `after`"}


def after(cc):
    m = G.measure_summary(cc)
    _cost, tot, evd = evaluate(cc.co)
    m["middle_pairs_pose_set"] = {"total": tot, "per_pose": {d[0]: len(d[2]) for d in evd}}
    m["triangle_quality"] = G.tri_quality(cc, cc.co)
    m["battery"] = G.battery(cc)
    return m


c.co = old.copy()
before["middle_pairs_pose_set"] = {"total": n0, "per_pose": per0}
before["triangle_quality"] = G.tri_quality(c, old)
before["battery"] = G.battery(c)
rep, bad = G.commit_candidate(
    c, new_co, touched_l, a.out_blend, a.report, "hand geom3_c_middleknuckle", params, before, after,
    a.blend, "blender_scripts/authoring/hand/geom3_c_middleknuckle.py",
    "Middle knuckle skin crossing removal; freeze proof = per-vertex diff outside the touched set",
    c.regions["content_sha256"])
print("G3C " + str({"violations": bad, "touched": len(touched_l), "max_disp_mm": rep["max_vertex_displacement_mm"],
                    "pairs": [n0, rep["after"]["middle_pairs_pose_set"]["total"]]}))
if bad:
    sys.exit(3)
