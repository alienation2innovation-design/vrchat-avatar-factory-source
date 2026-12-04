"""Offline: lift the crotch NOTCH (the narrow dip of the seam where the two legs first meet) to the join floor with a smooth local displacement field, on the dense fitted source.  No face deleted, no vertex added.

The earlier seam lift (crotch_seam_lift.py) set every vertex with |x| < 12 mm and z in 0.74 .. target to the target height: it lifted the leg walls 88 mm and flattened the whole seam.  The seam is not low everywhere: along most of its length it already
sits at the body crotch height (0.832-0.836); only a ~20 mm stretch near y = 0 dips to 0.8085 (the apex).  Here the field is a bump centred on the dip: lift(y, z) = need(y) * ramp_below(z) * ramp_above(z) * w_x(x), with need(y) = how far the seam crest at that y is under the target (smoothed along y),
ramp_below rising over L_BELOW under the crest, ramp_above falling over L_ABOVE above it.  Measured on the result: the join height, the leg-gap rule, edge stretch/compression, collapsed faces, exact clearance to the body.

python -B crotch_apex_lift.py ARTIFACTS.pkl OUT.json [TARGET_Z]"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import crotch_junction as CJ, surface_distance as SD, s2_garment_derive as D     # noqa: E402

TARGET = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8285
L_BELOW, L_ABOVE, SIG_Y, SIG_X = 0.045, 0.040, 0.010, 0.020
BIN = 0.002

arts = pickle.loads(Path(sys.argv[1]).read_bytes())


def load(name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def seam_crest(V, F):
    """z of the lowest seam vertex per 2 mm bin of y (the lowest height at which the legs are connected at that y)."""
    t = V[F]
    cross = np.flatnonzero((t[:, :, 0].min(1) < 0) & (t[:, :, 0].max(1) > 0) & (t[:, :, 2].min(1) < 0.90))
    ids = np.unique(F[cross].reshape(-1))
    ids = ids[np.abs(V[ids, 0]) < 0.012]
    y, z = V[ids, 1], V[ids, 2]
    edges = np.arange(y.min() - BIN, y.max() + 2 * BIN, BIN)
    b = np.digitize(y, edges)
    yc, zc = [], []
    for k in np.unique(b):
        m = b == k
        yc.append(float(y[m].mean()))
        zc.append(float(z[m].min()))
    return np.array(yc), np.array(zc)


def lift_field(V, F, target=TARGET):
    yc, zc = seam_crest(V, F)
    yg = np.arange(yc.min(), yc.max() + BIN, BIN)
    crest = np.interp(yg, yc, zc)
    need = np.maximum(0.0, target - crest)
    need_s = np.maximum(ndi.gaussian_filter1d(need, SIG_Y / BIN, mode="nearest"), need * 0.0)
    need_s = np.maximum(need_s, ndi.maximum_filter1d(need, 3) * 0.0)
    # the smoothing must not lower the lift where it is needed: take the larger of the smoothed and a lightly smoothed need
    need_s = np.maximum(need_s, ndi.gaussian_filter1d(need, 0.4 * SIG_Y / BIN, mode="nearest"))
    d = np.zeros(len(V))
    sel = np.flatnonzero((np.abs(V[:, 0]) < 3 * SIG_X) & (V[:, 2] > 0.60) & (V[:, 2] < 1.0))
    ys, zs, xs = V[sel, 1], V[sel, 2], V[sel, 0]
    nd = np.interp(ys, yg, need_s, left=0.0, right=0.0)
    cr = np.interp(ys, yg, crest, left=target, right=target)
    below = smooth((zs - (cr - L_BELOW)) / L_BELOW)
    above = 1.0 - smooth((zs - cr) / L_ABOVE)
    wx = np.exp(-(xs / SIG_X) ** 2)
    d[sel] = nd * below * above * wx
    return d, yg, crest, need


def integrity(P, Q, F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    l0 = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    l1 = np.linalg.norm(Q[e[:, 0]] - Q[e[:, 1]], axis=1)
    keep = l0 > 5e-4                                                         # edges shorter than half a millimetre have no meaningful ratio
    r = l1[keep] / l0[keep]
    a0 = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    a1 = np.linalg.norm(np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]), axis=1)
    ar = a1[a0 > 1e-10] / a0[a0 > 1e-10]
    return {"max_edge_stretch": float(r.max()), "edges_over_4x": int((r > 4).sum()), "min_edge_ratio": float(r.min()), "edges_under_0.25x": int((r < 0.25).sum()), "min_area_ratio": float(ar.min()), "faces_under_0.05_area_ratio": int((ar < 0.05).sum()), "max_move_mm": float(np.linalg.norm(Q - P, axis=1).max() * 1000)}


def report(tag, P, Q, F, MD):
    m = CJ.measure(Q, F, 0.30)
    mv = np.flatnonzero(np.linalg.norm(Q - P, axis=1) > 1e-6)
    sd = np.full(len(mv), np.inf)
    if len(mv):
        d = MD.distance(Q[mv]) * 1000.0
        ins = D.ColumnInside(MD.V, MD.F).inside(Q[mv])
        sd = np.where(ins, -d, d)
    out = {"tag": tag, "join_z": m["join_z_contour_connectivity"], "first_crossing_z": m["first_centre_plane_crossing_z"], "leg_gap": {k: m["leg_gap"].get(k) for k in ("status", "min_gap_over_required", "min_gap_mm", "region_z", "single_contour_heights")},
           "integrity": integrity(P, Q, F), "moved_vertices": int(len(mv)), "clearance_of_moved_vertices_mm": {"min": float(sd.min()) if len(sd) else None, "under_2.4": int((sd < 2.4).sum()) if len(sd) else 0}}
    print(json.dumps(out, default=float), flush=True)
    return out


b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
MD = SD.MeshDistance(BV, BF, exact=False)
P, F = load("trousers.fitted_source.npz")
res = {"target_z": TARGET, "floor": 0.8260349719047546}
res["fitted_source"] = report("fitted source (no lift)", P, P, F, MD)
d, yg, crest, need = lift_field(P, F)
res["field"] = {"vertices_lifted": int((d > 1e-5).sum()), "max_lift_mm": float(d.max() * 1000), "need_mm_max": float(need.max() * 1000), "crest_min_z": float(crest.min())}
Q = P.copy()
Q[:, 2] += d
res["lifted"] = report("fitted source + apex lift", P, Q, F, MD)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
