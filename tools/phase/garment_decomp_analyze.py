"""Decompose the trousers' deformation in Unity-dumped data: skinning alone ('none'), driven by the real controller ('driven'), host correctives only ('host_only').
Edge stretch = pose edge length / rest edge length of the SAME edge.  Location is binned in REST space (height above the crotch, distance from the midline)."""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
geo = json.loads((D / "geometry.json").read_text())
T = np.array(geo["triangles"], dtype=np.int64).reshape(-1, 3)
host = np.array(geo["host"], dtype=np.int64)
piece = np.array(geo["piece"], dtype=np.int64)
n = geo["vertices"]


def load(name):
    p = D / name
    return np.fromfile(p, dtype="<f4").reshape(-1, 3).astype(np.float64) if p.exists() else None


R = load("rest_V.f32")
hostset = np.zeros(n, bool)
hostset[host] = True
pieceset = np.zeros(n, bool)
pieceset[piece] = True
E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
E = np.unique(np.sort(E, axis=1), axis=0)
Eh = E[hostset[E[:, 0]] & hostset[E[:, 1]]]
Ep = E[pieceset[E[:, 0]] & pieceset[E[:, 1]]]
rl_h = np.linalg.norm(R[Eh[:, 0]] - R[Eh[:, 1]], axis=1)
ok_h = rl_h > 1e-6
mid_x = float(np.mean(R[host, 0]))
# the crotch: the lowest point on the midline band of the trousers' upper half (host vertices within 2 cm of the midline, highest 60% of the host)
band = host[np.abs(R[host, 0] - mid_x) < 0.02]
ymax, ymin = R[host, 1].max(), R[host, 1].min()
upper = band[R[band, 1] > ymin + 0.4 * (ymax - ymin)]
crotch_y = float(R[upper, 1].min())
print("host verts", len(host), "piece verts", len(piece), "midline x %.3f" % mid_x, "crotch y %.3f" % crotch_y, "host y range %.3f..%.3f" % (ymin, ymax))


def region(i):
    y = R[i, 1] - crotch_y
    r = abs(R[i, 0] - mid_x)
    return ("crotch_band(|dy|<4cm,|dx|<6cm)" if abs(y) < 0.04 and r < 0.06 else "upper_thigh(0..-20cm)" if -0.20 < y <= 0.04 else "above_crotch(>4cm)" if y > 0.04 else "lower_leg(<-20cm)")


def stretch(V):
    pl = np.linalg.norm(V[Eh[:, 0]] - V[Eh[:, 1]], axis=1)
    return np.where(ok_h, pl / np.maximum(rl_h, 1e-9), 1.0)


res = {}
poses = sorted({f.name.rsplit("_", 1)[0].rsplit("_", 1)[0] for f in D.glob("*_V.f32") if not f.name.startswith("rest")})
for pose in ["rest", "zero", "crouch", "sit", "lsit", "lcrouch"]:
    row = {}
    for mode in ("none", "driven", "host_only"):
        V = load("%s_%s_V.f32" % (pose, mode))
        if V is None:
            continue
        s = stretch(V)
        big = s > 2.0
        where = {}
        for k in np.where(big)[0]:
            r = region(Eh[k, 0])
            where[r] = where.get(r, 0) + 1
        row[mode] = {"max": round(float(s.max()), 2), "over_1p5": int((s > 1.5).sum()), "over_2": int(big.sum()), "over_2_where": where}
    if "none" in row and "driven" in row:
        Vn, Vd = load("%s_none_V.f32" % pose), load("%s_driven_V.f32" % pose)
        d = np.linalg.norm(Vd[host] - Vn[host], axis=1)
        row["corrective_displacement_host_m"] = {"max": round(float(d.max()), 4), "p95": round(float(np.percentile(d, 95)), 4), "moved_over_1cm": int((d > 0.01).sum())}
        hi = host[d > 0.01]
        reg = {}
        for i in hi:
            r = region(i)
            reg[r] = reg.get(r, 0) + 1
        row["corrective_displacement_over_1cm_where"] = reg
        sn, sd = stretch(Vn), stretch(Vd)
        row["edges_over_2x_only_with_correctives"] = int(((sd > 2.0) & (sn <= 2.0)).sum())
        row["edges_over_2x_only_in_skinning"] = int(((sn > 2.0) & (sd <= 2.0)).sum())
        row["edges_over_2x_in_both"] = int(((sn > 2.0) & (sd > 2.0)).sum())
    res[pose] = row

# the banner against the trousers surface: distance of banner vertices to the nearest TRIANGLE-sampled host surface point (dense sample), signed by the host vertex normal of the nearest sample
from scipy.spatial import cKDTree  # noqa: E402


def host_samples(V):
    tri = T[hostset[T[:, 0]] & hostset[T[:, 1]] & hostset[T[:, 2]]]
    rng = np.random.default_rng(3)
    a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    cnt = np.maximum(1, np.ceil(area / 1e-5).astype(int))
    idx = np.repeat(np.arange(len(tri)), cnt)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
    N = np.cross(b - a, c - a)[idx]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return P, N


for pose in ["zero", "crouch", "sit", "lsit", "lcrouch"]:
    for mode in ("none", "host_only", "driven"):
        V = load("%s_%s_V.f32" % (pose, mode))
        if V is None:
            continue
        # for the banner's own clearance the HOST must be as the avatar shows it (host correctives on) in host_only/driven; none = both off
        P, N = host_samples(V)
        tree = cKDTree(P)
        d, j = tree.query(V[piece])
        sd = np.einsum("ij,ij->i", V[piece] - P[j], N[j])
        res[pose].setdefault("banner_vs_host", {})[mode] = {"nearest_p05_cm": round(float(np.percentile(d, 5)) * 100, 2), "median_cm": round(float(np.median(d)) * 100, 2), "p95_cm": round(float(np.percentile(d, 95)) * 100, 2)}
json.dump(res, open(D / "decomp_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
