"""Where are the T8/T10b over-limit samples (outer layer 19-23 mm off the body at z 0.96-1.0, front right)?  Per stage (shaping output shell, fitted source, prefit, final) the over-limit body samples with their hits.
Diagnostic only.  python -B t8_patch_locate.py CAPTURE.pkl ARTIFACTS.pkl OUT.json"""
import io, json, pickle, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6_hybrid as HY, s6t_run as T      # noqa: E402

cap = pickle.loads(Path(sys.argv[1]).read_bytes())
art = pickle.loads(Path(sys.argv[2]).read_bytes())
BV, BF = cap["BV"], cap["BF"]
ROOT = (7.671434307537441e-05, 0.18132266093577656)


def over(GV, GF, tag):
    bo = HY.BodyOffset(BV, BF, per_face=10, seed=17)
    m = (bo.S[:, 2] >= 0.95) & (bo.S[:, 2] <= 1.1) & (np.abs(bo.S[:, 0]) < 0.25)
    S, N = bo.S[m], bo.N[m]
    S, N = S[HY.outer_surface(S, nsec=72, bin_m=0.01, depth_m=0.006)], N[HY.outer_surface(S, nsec=72, bin_m=0.01, depth_m=0.006)]
    k2 = np.linalg.norm(S[:, :2] - np.asarray(ROOT)[None, :], axis=1) >= 0.12
    S, N = S[k2], N[k2]
    gv = GV[np.unique(GF.reshape(-1))]
    gv = gv[(gv[:, 2] > 0.95) & (np.hypot(gv[:, 0], gv[:, 1]) < 0.25)]
    sec_g = ((np.arctan2(gv[:, 1], gv[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    top = np.full(36, np.inf)
    for k in range(36):
        mm = sec_g == k
        if mm.any():
            top[k] = np.percentile(gv[mm, 2], 99.0)
    sec_s = ((np.arctan2(S[:, 1], S[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    k3 = S[:, 2] <= top[sec_s] - 0.015
    S, N = S[k3], N[k3]
    rng = np.random.default_rng(17)
    if len(S) > 3000:
        p = rng.choice(len(S), 3000, replace=False)
        S, N = S[p], N[p]
    G, fi = HY.surface_cloud(GV, GF, rng)
    hits = HY.ray_hits(S, N, G, fi, HY.face_normals(GV, GF), reach_m=0.09, tube_m=0.004, grazing_cos=0.5)
    outer, inner = HY.hit_values(hits, G, S, N, BV, BF, "body_distance")
    bad = np.flatnonzero((outer > 14.0) | (outer - inner > 8.0))
    rows = [{"at": [round(float(v), 3) for v in S[i]], "outer_mm": round(float(outer[i]), 1), "inner_mm": round(float(inner[i]), 1)} for i in bad]
    print(tag, "over:", len(bad), "of", len(S), "outer max %.1f" % np.nanmax(outer), flush=True)
    if len(bad):
        P = S[bad]
        print("   centroid", P.mean(0).round(3), "z range", P[:, 2].min().round(3), P[:, 2].max().round(3), "x range", P[:, 0].min().round(3), P[:, 0].max().round(3), "y range", P[:, 1].min().round(3), P[:, 1].max().round(3), flush=True)
    return {"n_samples": int(len(S)), "n_over": int(len(bad)), "rows": rows[:40]}


out = {}
for tag, key in (("fitted_source", "trousers.fitted_source.npz"), ("prefit", "trousers.prefit.npz"), ("final", "trousers.npz")):
    z = np.load(io.BytesIO(art[key]))
    out[tag] = over(z["V"].astype(float), z["F"].astype(np.int64), tag)
Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
