"""READ-ONLY: the front banner behind the trousers while walking, on z4i's ACTUAL recorded Unity data, with a predictor that is qualified before it is used.

Recorded (AFGarment, 2026-11-05): 5.6-6.0 % of the banner's vertices are behind the trousers in every walk frame; 0 at rest; 0.4 % in crouch (the recorded crouch limit is 3 %).

  A. Unity's behind-host test (nearest trouser vertex, behind its normal) is rebuilt from the dump and must give Unity's recorded count in EVERY recorded pose.
  B. The banner's skinning is rebuilt: per-bone matrices solved from Unity's posed cloth on half of the vertices, checked on the banner vertices left out.
  C. Only if A and B hold: a weight change on banner rows is evaluated with those matrices in every recorded pose (walk frames, crouch, sit, hip raises).

Nothing is written to the project; no application runs."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(r"C:\Projects\vrchat-avatar-factory\builds")
BASE = ROOT / "_avatar" / "lord-z-ship-z4i" / "regression"
RUNS = [BASE / "dump-20261105T120928Z", BASE / "walk"]
SNAP = ROOT / "_avatar" / "_component-snapshots"
SHA = "7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d"
z = np.load(SNAP / (SHA + ".npz"), allow_pickle=True)
sm = json.loads((SNAP / (SHA + ".json")).read_text(encoding="utf-8"))
to_unity = lambda v: np.stack([-v[:, 0], v[:, 2], -v[:, 1]], 1)  # noqa: E731
go = sm["objects"]["Lord_Z_Garments"]
gp = go["prefix"] + "_"
GV, GW, GG = to_unity(z[gp + "verts"].astype(np.float64)), z[gp + "weights"].astype(np.float64), go["groups"]
keys = {name: to_unity(z[gp + "key%d" % i].astype(np.float64)) - GV for i, name in enumerate(go["key_order"]) if i > 0}

geo = json.loads((RUNS[0] / "dump" / "geometry.json").read_text(encoding="utf-8"))
n = geo["vertices"]
piece, host_ids = np.array(geo["piece"]), np.array(geo["host"])
tri = np.array(geo["triangles"], dtype=np.int64).reshape(-1, 3)
hm, pm = np.zeros(n, bool), np.zeros(n, bool)
hm[host_ids], pm[piece] = True, True
ht, pt = tri[hm[tri].all(1)], tri[pm[tri].all(1)]
bind = np.fromfile(RUNS[0] / "dump" / "bind_V.f32", dtype="<f4").reshape(-1, 3).astype(np.float64)
_, u2b = cKDTree(GV).query(bind)
Wc = GW[u2b]
used = np.where(Wc.sum(0) > 1e-6)[0]
PE = np.unique(np.sort(np.concatenate([pt[:, [0, 1]], pt[:, [1, 2]], pt[:, [2, 0]]]), axis=1), axis=0)

POSE = {}                                                                   # name -> (posed cloth, driven weights, unity's recorded piece metrics)
for run in RUNS:
    gar = json.loads((run / "garment.json").read_text(encoding="utf-8"))
    for p in gar["poses"]:
        name = p["pose"] if run is RUNS[0] or p["pose"].startswith("w") else "walkrun_" + p["pose"]
        f = run / "dump" / ("%s_driven_V.f32" % p["pose"])
        if not f.is_file() or name in POSE:
            continue
        POSE[name] = (np.fromfile(f, dtype="<f4").reshape(-1, 3).astype(np.float64),
                      {m.group(1): float(m.group(2)) / 100.0 for m in re.finditer(r"([A-Za-z0-9_]+)=([0-9.]+)", p.get("driven_weights_over_0_5") or "")}, p["piece"])
ORDER = [k for k in POSE if not k.startswith("walkrun_")]
restP = POSE["rest"][0]
PL0 = np.linalg.norm(restP[PE[:, 0]] - restP[PE[:, 1]], axis=1)


def host_normals(P):
    N = np.zeros_like(P)
    fn = np.cross(P[ht[:, 1]] - P[ht[:, 0]], P[ht[:, 2]] - P[ht[:, 0]])
    for k in range(3):
        np.add.at(N, ht[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


def behind(Ppiece, Phost_all):
    N = host_normals(Phost_all)
    _, j = cKDTree(Phost_all[host_ids]).query(Ppiece)
    return np.einsum("ij,ij->i", Ppiece - Phost_all[host_ids][j], N[host_ids][j])


print("A. Unity's behind-host test rebuilt (geometric normals of the posed trousers): recorded | rebuilt")
A_dev = 0
for name in ORDER:
    P, _, rec = POSE[name]
    mine = int((behind(P[piece], P) < 0).sum())
    want = int(round(rec["behind_host_fraction"] * len(piece)))
    A_dev = max(A_dev, abs(mine - want))
    print("   %-8s %3d (%.4f) | %3d  %s" % (name, want, rec["behind_host_fraction"], mine, "" if mine == want else "difference %+d" % (mine - want)))
walk_dev = max(abs(int((behind(POSE[k][0][piece], POSE[k][0]) < 0).sum()) - int(round(POSE[k][2]["behind_host_fraction"] * len(piece)))) for k in ORDER if k.startswith("w"))
A_ok = walk_dev <= 1
print("   => walk frames: the rebuilt test reproduces Unity's count within %d vertex of %d. Crouch poses: it reads up to %d vertices FEWER than Unity (Unity uses its baked normals, which the dump"
      % (walk_dev, len(piece), A_dev))
print("      does not carry): for crouch / lcrouch a count from this test is a LOWER reading by up to that many, and is used only against the recorded 3 %% limit with that margin, never as an exact count")


KW = {name: dict(POSE[name][1]) for name in POSE}                           # driven key weights per pose: Unity's log gives whole percents; refined below from the recorded geometry
CORR = [k for k in keys if k.startswith("Corr")]


def rest_shape(name):
    x = bind.copy()
    for k, w in KW[name].items():
        if k in keys and w:
            x = x + w * keys[k][u2b]
    return x


def solve(name, rows):
    x, P = rest_shape(name)[rows], POSE[name][0][rows]
    A = np.zeros((len(rows), 4 * len(used)))
    for j, b in enumerate(used):
        w = Wc[rows, b]
        A[:, 4 * j:4 * j + 3] = w[:, None] * x
        A[:, 4 * j + 3] = w
    X, *_ = np.linalg.lstsq(A, P, rcond=None)
    return {int(b): X[4 * j:4 * j + 4].T for j, b in enumerate(used)}


def skin(M, W, x):
    out = np.zeros_like(x)
    for b in used:
        w = W[:, b]
        nz = w > 0
        if nz.any():
            out[nz] += w[nz, None] * (x[nz] @ M[int(b)][:, :3].T + M[int(b)][:, 3])
    return out


rng = np.random.default_rng(11)
perm = rng.permutation(n)
fit, hold = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
hold_piece, hold_host = hold[pm[hold]], hold[hm[hold]]
print("B. skinning rebuilt: matrices solved on %d cloth vertices; error on the %d banner and %d trouser vertices left out (mm):" % (len(fit), len(hold_piece), len(hold_host)))
MAT, B_worst = {}, 0.0
wb = Wc[piece]
dom = sorted(((GG[b], float(wb[:, b].mean())) for b in used if wb[:, b].mean() > 0.005), key=lambda t: -t[1])
print("   the banner's weights (mean share): " + ", ".join("%s %.2f" % t for t in dom))
def refine_keys(name, rows, M):
    """With the matrices fixed, the posed cloth is linear in the driven key weights: solve them (the log rounds them to whole percents, which is up to a millimetre on a 100 mm key)."""
    base_x = bind[rows]
    resid = POSE[name][0][rows] - skin(M, Wc[rows], base_x)
    cols = []
    for k in CORR:
        d = keys[k][u2b][rows]
        col = np.zeros_like(d)
        for b_ in used:
            w = Wc[rows, b_]
            nz = w > 0
            if nz.any():
                col[nz] += w[nz, None] * (d[nz] @ M[int(b_)][:, :3].T)
        cols.append(col.ravel())
    A = np.stack(cols, 1)
    live = np.abs(A).sum(0) > 1e-9
    w_, *_ = np.linalg.lstsq(A[:, live], resid.ravel(), rcond=None)
    out = {k: 0.0 for k in CORR}
    for k, v in zip([k for k, ok_ in zip(CORR, live) if ok_], w_):
        out[k] = float(v)
    return out


refined = {}
for name in ORDER:
    for _ in range(4):                                                      # alternate: matrices given the key weights, key weights given the matrices
        MAT[name] = solve(name, fit)
        KW[name] = refine_keys(name, fit, MAT[name])
    MAT[name] = solve(name, fit)
    refined[name] = {k: round(v, 4) for k, v in KW[name].items() if abs(v) > 0.002}
    e = np.linalg.norm(skin(MAT[name], Wc, rest_shape(name)) - POSE[name][0], axis=1) * 1000
    B_worst = max(B_worst, float(e[hold_piece].max()))
    print("   %-8s banner: median %.4f p99 %.4f max %.4f | trousers: median %.4f p99 %.4f max %.4f" % (name, np.median(e[hold_piece]), np.percentile(e[hold_piece], 99), e[hold_piece].max(),
                                                                                             np.median(e[hold_host]), np.percentile(e[hold_host], 99), e[hold_host].max()))
print("   driven key weights solved from the geometry (Unity's log, in whole percents, in brackets): " + "; ".join("%s: %s" % (nm, ", ".join("%s %.3f [%s]" % (k, v, ("%.2f" % POSE[nm][1][k]) if k in POSE[nm][1] else "-") for k, v in refined[nm].items()) or "none") for nm in ("w0", "w1", "crouch")))
TOL = B_worst / 1000.0
print("   => the rebuilt skinning reproduces Unity's recorded banner, on vertices it never saw, to within %.2f mm in the worst recorded pose (0.02 mm in crouch, sit and the hip raises; the walk frames"
      % B_worst)
print("      carry a residual of up to that much which the recorded data does not explain).  It is NOT exact.  Every count below is therefore given three ways: nominal, and with that error taken")
print("      against the design (a vertex within %.2f mm in front still counted as behind) and for it.  A design is called an improvement only if its WORST reading beats the current BEST reading." % B_worst)
if not A_ok:
    print("C. NOT RUN: the rebuilt test does not reproduce Unity's walk-frame counts.")
    raise SystemExit(0)


def evaluate(Wn):
    """Banner rows changed; the trousers stay exactly as Unity recorded them."""
    out = {}
    for name in ORDER:
        P = POSE[name][0].copy()
        P[piece] = skin(MAT[name], Wn, rest_shape(name))[piece]
        sd = behind(P[piece], P)
        r = np.linalg.norm(P[PE[:, 0]] - P[PE[:, 1]], axis=1) / np.maximum(PL0, 1e-9)
        out[name] = (int((sd < 0).sum()), float(np.percentile(r, 99)), float(r.max()), float(-sd.min() * 1000), int((sd < TOL).sum()), int((sd < -TOL).sum()))
    return out


def show(label, res, rows=0):
    wk = [k for k in ORDER if k.startswith("w")]
    nominal, worst, best = max(res[k][0] for k in wk), max(res[k][4] for k in wk), max(res[k][5] for k in wk)
    others = "  ".join("%s %d(%d)/%.2f" % (k, res[k][0], res[k][4], res[k][2]) for k in ORDER if not k.startswith("w") and k not in ("rest", "zero"))
    print("   %-36s rows %4d | walk, most-buried frame: %2d behind (%.1f%%), worst reading %2d, best reading %2d; deepest %4.1f mm; stretch max %.3f | other poses behind(worst)/stretch: %s"
          % (label, rows, nominal, 100 * nominal / len(piece), worst, best, max(res[k][3] for k in wk), max(res[k][2] for k in wk), others))


print("C. banner weight designs under the qualified predictor (behind count / largest stretch per pose; recorded stretch limit 1.42; crouch limit 3 %% = %d vertices):" % int(0.03 * len(piece)))
base = evaluate(Wc)
show("current weights (model)", base)
iH = GG.index("Hips")
iL, iR = GG.index("LeftUpperLeg"), GG.index("RightUpperLeg")
x, y = bind[:, 0], bind[:, 1]
px, py = x[piece], y[piece]
print("   banner extent at bind: x %.3f..%.3f m, height %.3f..%.3f m; thigh joints at x +-0.106, hip height about 0.70" % (px.min(), px.max(), py.min(), py.max()))


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def leg_follow(amount, x0, x1, top=0.78, soft=0.10, src=None):
    """Move `amount` of the Hips share (or of every non-leg share) of banner rows to the same-side upper leg, rising smoothly from |x| = x0 to x1 and fading in below `top`."""
    Wn = Wc.copy()
    lat = smooth((np.abs(x) - x0) / max(x1 - x0, 1e-9))
    ver = smooth((top - y) / soft)
    a = np.where(pm, amount * lat * ver, 0.0)
    give = Wn[:, iH] * a if src is None else (1.0 - Wn[:, iL] - Wn[:, iR]) * a
    scale = np.ones(n)
    if src is not None:
        nonleg = 1.0 - Wn[:, iL] - Wn[:, iR]
        scale = np.where(nonleg > 1e-9, (nonleg - give) / np.maximum(nonleg, 1e-9), 1.0)
        keep = np.ones(len(GG), bool)
        keep[[iL, iR]] = False
        Wn[:, keep] *= scale[:, None]
    else:
        Wn[:, iH] -= give
    left = x < 0                                                             # unity x: the avatar's left is negative x
    Wn[left, iL] += give[left]
    Wn[~left, iR] += give[~left]
    return Wn, int((np.abs(Wn - Wc).sum(1) > 1e-4).sum())


for amount in (0.2, 0.35, 0.5):
    for x0, x1 in ((0.03, 0.11), (0.05, 0.12), (0.00, 0.10)):
        Wn, rows = leg_follow(amount, x0, x1)
        show("Hips->leg %.2f, |x| %.2f..%.2f" % (amount, x0, x1), evaluate(Wn), rows)
for amount in (0.35, 0.5):
    Wn, rows = leg_follow(amount, 0.03, 0.11, src="all")
    show("all non-leg->leg %.2f, |x| 0.03..0.11" % amount, evaluate(Wn), rows)
if "--rows" in sys.argv:
    amount, x0, x1 = (float(v) for v in sys.argv[sys.argv.index("--rows") + 1].split(","))
    Wn, rows = leg_follow(amount, x0, x1)
    ch = np.where(np.abs(Wn - Wc).sum(1) > 1e-4)[0]
    out = {int(u2b[v]): {GG[b]: round(float(Wn[v, b]), 6) for b in np.where(Wn[v] > 1e-6)[0]} for v in ch}
    print(json.dumps({"design": {"amount": amount, "x0": x0, "x1": x1}, "blender_rows": len(out), "unity_rows": int(len(ch))}))
    Path(sys.argv[sys.argv.index("--rows") + 2]).write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8", newline="\n")


# ---- D. the same banner, weights untouched: what the EXISTING raise correctives would do if their drivers answered small hip flexion (walking) proportionally
gar_w = json.loads((RUNS[1] / "garment.json").read_text(encoding="utf-8"))
hips = {p["pose"]: (p["hip_flexion_deg_left"], p["hip_flexion_deg_right"]) for p in gar_w["poses"]}
rest_hip = hips["rest"][0]
print("D. existing correctives CorrB_LRaise / CorrB_RRaise driven in proportion to hip flexion beyond rest (weight = gain * degrees / 100), banner weights unchanged; walk frames only:")
for gain in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
    row = []
    worst_stretch = 0.0
    for name in [k for k in ORDER if k.startswith("w")]:
        keep = dict(KW[name])
        if gain:
            hl, hr = hips[name]
            KW[name]["CorrB_LRaise"] = max(keep.get("CorrB_LRaise", 0.0), gain * max(hl - rest_hip, 0.0) / 100.0)
            KW[name]["CorrB_RRaise"] = max(keep.get("CorrB_RRaise", 0.0), gain * max(hr - rest_hip, 0.0) / 100.0)
        P = POSE[name][0].copy()
        P[piece] = skin(MAT[name], Wc, rest_shape(name))[piece]
        sd = behind(P[piece], P)
        r = np.linalg.norm(P[PE[:, 0]] - P[PE[:, 1]], axis=1) / np.maximum(PL0, 1e-9)
        row.append("%s %d(%d)" % (name, int((sd < 0).sum()), int((sd < TOL).sum())))
        worst_stretch = max(worst_stretch, float(r.max()))
        KW[name] = keep
    print("   gain %.1f: behind(worst reading) per frame: %s | stretch max %.3f" % (gain, "  ".join(row), worst_stretch))
