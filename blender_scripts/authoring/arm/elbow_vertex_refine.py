"""Per-vertex refinement of the elbow weights on top of the fitted law -- ONLY where crossings remain. READ ONLY.

Starting from ramp_weights(fit) the vertices of faces that still cross (at the hard poses) are nudged, one at a time,
along their UpperArm<->LowerArm split (pair mass preserved) by +-0.10/0.20/0.35, keeping a change only if the local
objective drops on the hard poses AND the guard poses do not get worse, AND the vertex stays within GUARD_SMOOTH of the
mean of its edge neighbours (no spikes). Writes a delta table {side: {vertex: lower share}} for elbow_fix_build.py.

    blender -b --factory-startup --python elbow_vertex_refine.py -- --blend X --fit fit.json --out DIR --tag T
        [--passes 3] [--budget-s 420]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import elbow_common as C

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
blend = Path(A["blend"]).resolve()
fit = json.loads(Path(A["fit"]).read_text(encoding="utf-8"))
out = Path(A["out"]).resolve(); out.mkdir(parents=True, exist_ok=True)
TAG = A.get("tag", "refine")
PASSES = int(A.get("passes", 3))
BUDGET = float(A.get("budget-s", 420))
OUTER_FREE = 6.0
GUARD_SMOOTH = 0.35
DELTAS = (0.10, -0.10, 0.20, -0.20, 0.35, -0.35)
rig = C.init(blend)
HARD = ("flex105", "flex120", "angle.elbow_120")
GUARD = ("flex60", "flex90", "angle.elbow_90", "angle.elbow_60")


def plist(side, labels):
    res = []
    for fam, label, subj, mats in C.POSES:
        if subj is not None and subj != side:
            continue
        if label.split(".")[0] in labels or label in labels:
            res.append((label, mats))
    return res


def J(rows):
    t = 0.0
    for m in rows:
        t += m["seam"] + 0.5 * m["mixed"] + 0.15 * m["contact"] + 0.04 * m["length_mm"] + 1.5 * m["folded"] \
            + 0.4 * max(0.0, m["dev_outer_mm"] - OUTER_FREE) + 30.0 * max(0.0, 0.12 - m["min_area_ratio"])
    return t


def evaluate(side, W, pl, bases):
    vs = C.ROI[side]["vset"]
    rows = []
    for (label, mats), Pb in zip(pl, bases):
        P = rig.rest.copy(); P[vs] = rig.skin(W, mats, vs)
        rows.append(C.metrics(side, P, Pb, want_pairs=True))
    return rows


t0 = time.time()
Wall = rig.W0.copy()
for side in ("Left", "Right"):
    f = fit["sides"][side]
    Wall, _ = C.ramp_weights(side, f["hw_knots"], f["sh_knots"], base=Wall)
delta = {"schema": "af-elbow-vertex-delta/1", "tag": TAG, "sides": {}}
log = {}
for side in ("Left", "Right"):
    S = rig.sides[side]; r = C.ROI[side]
    ui, li = rig.gidx[S["names"]["upper"]], rig.gidx[S["names"]["lower"]]
    hard, guard = plist(side, HARD), plist(side, GUARD)
    hb = []; gb = []
    for _, mats in hard:
        Pb = rig.rest.copy(); Pb[r["vset"]] = rig.skin(rig.W0, mats, r["vset"]); hb.append(Pb)
    for _, mats in guard:
        Pb = rig.rest.copy(); Pb[r["vset"]] = rig.skin(rig.W0, mats, r["vset"]); gb.append(Pb)
    mask, _, _, pair = C.band_mask(side)
    # vertex neighbours on the whole mesh
    nbr = {}
    for p in rig.polys:
        for a in p:
            for b in p:
                if a != b:
                    nbr.setdefault(a, set()).add(b)
    W = Wall.copy()
    base_hard = J(evaluate(side, W, hard, hb)); base_guard_rows = evaluate(side, W, guard, gb)
    guard_J0 = J(base_guard_rows)
    print(side, "start hard J %.1f guard J %.1f" % (base_hard, guard_J0), flush=True)
    changed = {}
    cur = base_hard
    for ps in range(PASSES):
        rows = evaluate(side, W, hard, hb)
        cand = set()
        for m in rows:
            for (fa, fb) in m["_pairs"]:
                for f_ in (fa, fb):
                    for v in rig.polys[f_]:
                        if mask[v] and pair[v] > 0.2:
                            cand.add(v)
        cand = sorted(cand)
        print(side, "pass", ps, "candidates", len(cand), "J %.2f" % cur, "t=%.0fs" % (time.time() - t0), flush=True)
        acc = 0
        for v in cand:
            lo0 = W[v, li]; pm = pair[v]
            best = None
            for dl in DELTAS:
                lo = min(max(lo0 + dl * pm, 0.0), pm)
                if abs(lo - lo0) < 1e-4:
                    continue
                nb = [n for n in nbr.get(v, ()) if mask[n]]
                if nb:
                    nb_mean = float(np.mean([W[n, li] / max(pair[n], 1e-6) for n in nb]))
                    if abs(lo / max(pm, 1e-6) - nb_mean) > GUARD_SMOOTH:
                        continue
                W[v, li] = lo; W[v, ui] = pm - lo
                j = J(evaluate(side, W, hard, hb))
                W[v, li] = lo0; W[v, ui] = pm - lo0
                if j < cur - 1e-6 and (best is None or j < best[0]):
                    best = (j, lo)
            if best:
                j, lo = best
                W[v, li] = lo; W[v, ui] = pm - lo
                gj = J(evaluate(side, W, guard, gb))
                if gj > guard_J0 + 3.0:              # guard poses got materially worse: revert
                    W[v, li] = lo0; W[v, ui] = pm - lo0
                else:
                    cur = j; changed[int(v)] = float(lo); acc += 1
            if time.time() - t0 > BUDGET * (1 if side == "Left" else 2):
                break
        print(side, "pass", ps, "accepted", acc, "J %.2f" % cur, "t=%.0fs" % (time.time() - t0), flush=True)
        if acc == 0 or time.time() - t0 > BUDGET * (1 if side == "Left" else 2):
            break
    Wall[:, li] = W[:, li]; Wall[:, ui] = W[:, ui]
    delta["sides"][side] = {str(k): v for k, v in changed.items()}
    fin_h = evaluate(side, W, hard, hb); fin_g = evaluate(side, W, guard, gb)
    log[side] = {"changed_vertices": len(changed),
                 "hard": [{"pose": l, **{k: v for k, v in m.items() if k != "_pairs"}} for (l, _), m in zip(hard, fin_h)],
                 "guard": [{"pose": l, **{k: v for k, v in m.items() if k != "_pairs"}} for (l, _), m in zip(guard, fin_g)]}
    for (l, _), m in zip(hard + guard, fin_h + fin_g):
        print("  %-18s seam/mixed/contact %2d/%2d/%2d len %6.1f fold %d minA %.3f dev_outer %.1f dev_all %.1f" %
              (l, m["seam"], m["mixed"], m["contact"], m["length_mm"], m["folded"], m["min_area_ratio"], m["dev_outer_mm"], m["dev_all_mm"]), flush=True)
delta["log"] = log
(out / ("vertex_delta_%s.json" % TAG)).write_text(json.dumps(delta, indent=1), encoding="utf-8")
print("<<<REFINE_OK>>>")
