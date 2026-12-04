"""HOST DIAGNOSTIC (cycle 3 preflight analysis; reads the in-memory stage snapshots the preflight cached in scratch; no writer, no candidate).  Locates, on the actual source surface, what each remaining refusal of the preflight is about:
the tail-port removal, the collapsed faces the narrow exemption does not cover (profile, envelope, lobe flatten) and the first silhouette pass's stretched edges.

python -B docs/r14/evidence/f4/support-trace/preflight_locate.py --label p4      writes preflight-locate-<label>.json beside this file."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV, garment_support as GS
from tools.phase.s6t_run import body_parts

label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "p4"
SCR = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad")
A = np.load(SCR / ("preflight-%s-arrays.npz" % label))
G, keep, keep0, port, root, band = A["G"], A["keep"], A["keep0"], A["port"], A["root"], A["band"]
snap = {k[5:]: A[k] for k in A.files if k.startswith("snap_")}
BODY = np.load("C:/s/z1/lod-z2.npz")
BV, BF = BODY["V"].astype(float), BODY["F"]
parts = body_parts()
txy = GS.tail_root_xy(BV, parts)
bo = HY.BodyOffset(BV, BF)
Z_BAND = 1.012
OFF = 0.0038
knots = [(0.5, 0.075), (0.62, 0.032), (0.74, 0.012), (0.9, 0.005)]
faces0 = G[keep0]
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "label": label, "stages": list(snap)}
dist_tail = lambda P: np.hypot(P[..., 0] - txy[0], P[..., 1] - txy[1]) * 1000      # noqa: E731

# ---- A. the tail-port removal ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
env_out = snap.get("pre-port-clearance", snap["envelope"])
Pf = G[port & keep0]
c = env_out[Pf].mean(1)
tp_rad = None
try:
    from tools.phase.s6_shell import tail_profile
    tp = tail_profile(BV, parts["tail"])
    tp_rad = [round(float(r_) * 1000, 1) for z_, x_, y_, r_ in tp if 0.8 < z_ < 1.0][:6]
except Exception as exc:                                              # noqa: BLE001
    tp_rad = str(exc)
sd = np.stack([bo.standoff(env_out[Pf][:, k]) * 1000 for k in range(3)], 1).min(1) if len(Pf) else np.zeros(0)
rep["A_tail_port"] = {"faces_removed_by_port_in_open_shell": int(len(Pf)), "of_which_root_rule": int((root & keep0).sum()), "dist_to_tail_axis_mm_p50_p95_max": [round(float(np.percentile(dist_tail(c), q)), 0) for q in (50, 95, 100)],
                      "z_range": [round(float(c[:, 2].min()), 3), round(float(c[:, 2].max()), 3)], "tail_profile_radius_mm_z0.8_1.0": tp_rad,
                      "min_vertex_standoff_mm_before_removal_p5_p50_p95": [round(float(np.percentile(sd, q)), 1) for q in (5, 50, 95)] if len(sd) else None,
                      "faces_inside_body_(standoff<0)": int((sd < 0).sum()) if len(sd) else 0}
print(json.dumps(rep["A_tail_port"]), flush=True)


def stage_faces(name):
    return faces0 if name in ("profile", "standoff-snap", "envelope") else G[keep]


def band_for(name):
    if name == "envelope":
        return lambda pts: (np.full(len(pts), OFF - 0.0005), EV.cap_height(pts[:, 2], knots) + 0.001)
    return lambda pts: (np.full(len(pts), -0.0005), np.full(len(pts), 2 * OFF + 0.0005))


def collapsed_report(name, before, after):
    F = stage_faces(name)
    F = F[after[F][:, :, 2].max(1) <= Z_BAND] if name in ("profile", "standoff-snap", "envelope") else F
    a, b = before[F], after[F]
    oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    ok = oa > 1e-12
    col = np.flatnonzero(ok & (np.divide(na, oa, out=np.ones_like(oa), where=ok) < 0.05))
    out = {"stage": name, "faces_in_scope": int(len(F)), "collapsed": int(len(col))}
    if not len(col):
        return out
    A_, B_ = a[col], b[col]
    cen = A_.mean(1)
    _, ib = bo.tree.query(cen)
    N_ = bo.N[ib][:, None, :]
    ea, eb = np.roll(A_, -1, axis=1) - A_, np.roll(B_, -1, axis=1) - B_
    ta, tb = ea - (ea * N_).sum(2, keepdims=True) * N_, eb - (eb * N_).sum(2, keepdims=True) * N_
    la, lb = np.linalg.norm(ta, axis=2), np.linalg.norm(tb, axis=2)
    tr = np.where(la > 1e-9, lb / np.maximum(la, 1e-9), 1.0).min(1)
    sdv = np.stack([bo.standoff(B_[:, k]) * 1000 for k in range(3)], 1)
    lo, hi = band_for(name)(B_.reshape(-1, 3))
    lo, hi = lo.reshape(-1, 3) * 1000, hi.reshape(-1, 3) * 1000
    on = ((sdv >= lo) & (sdv <= hi)).all(1)
    tang = tr >= 0.5
    g = coo_matrix((np.ones(3 * len(col)), (np.repeat(np.arange(len(col)), 3), F[col].ravel())), shape=(len(col), len(before))).tocsr()
    adj = (g @ g.T).tocoo()
    _, lab = connected_components(coo_matrix((np.ones(len(adj.data)), (adj.row, adj.col)), shape=(len(col), len(col))), directed=False)
    ext = np.array([np.linalg.norm(A_[lab == k].reshape(-1, 3).max(0) - A_[lab == k].reshape(-1, 3).min(0)) * 1000 for k in range(lab.max() + 1)])
    small = ext[lab] <= 30
    bad = np.flatnonzero(~(on & tang & small))
    out.update({"exempt_by_landing_tangential_extent": int((on & tang & small).sum()), "not_exempt": int(len(bad)), "not_exempt_reasons": {"off_band": int((~on[bad]).sum()), "in_plane_crush(tangential<0.5)": int((~tang[bad]).sum()), "group_extent>30mm": int((~small[bad]).sum())},
                "not_exempt_faces": [{"z": round(float(cen[i, 2]), 3), "xy_mm": [round(float(cen[i, 0]) * 1000), round(float(cen[i, 1]) * 1000)], "dist_tail_axis_mm": round(float(dist_tail(cen[i])), 0), "tangential_ratio": round(float(tr[i]), 2),
                                     "standoff_after_mm": [round(float(x), 1) for x in sdv[i]], "band_mm": [round(float(lo[i, 0]), 1), round(float(hi[i, 0]), 1)], "longest_edge_mm": round(float(np.linalg.norm(A_[i] - np.roll(A_[i], -1, axis=0), axis=1).max()) * 1000, 1)} for i in bad[:25]]})
    return out


prev = snap["_start"]
rep["B_collapsed"] = []
for name in ("profile", "standoff-snap", "envelope", "lobe-flatten"):
    if name in snap:
        r_ = collapsed_report(name, prev, snap[name])
        rep["B_collapsed"].append(r_)
        print(json.dumps({k: v for k, v in r_.items() if k != "not_exempt_faces"}), flush=True)
        for f_ in r_.get("not_exempt_faces", [])[:12]:
            print("   ", f_, flush=True)
    prev = snap[name] if name in snap else prev

# ---- C. first silhouette pass --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
F = G[keep]
e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
P0, P1 = snap["lobe-flatten"], snap["silhouette-1"]
old = np.linalg.norm(P0[e[:, 0]] - P0[e[:, 1]], axis=1); new = np.linalg.norm(P1[e[:, 0]] - P1[e[:, 1]], axis=1)
okk = old > 1e-8
ratio = np.divide(new, old, out=np.ones_like(old), where=okk)
mid = 0.5 * (P0[e[:, 0]] + P0[e[:, 1]])
st = okk & (ratio > 4)
dd = np.linalg.norm(P1 - P0, axis=1)
zb = np.round(np.arange(0.2, 1.04, 0.02), 2)
C = {"stretched_edges": int(st.sum()), "new_gt_3.6mm": int((st & (new > 0.0036)).sum()), "new_gt_12mm": int((st & (new > 0.012)).sum()), "new_mm_max": round(float(new[st].max() * 1000), 1) if st.any() else None,
     "by_z_0.02": {str(z): int((st & (mid[:, 2] >= z) & (mid[:, 2] < z + 0.02)).sum()) for z in zb if (st & (mid[:, 2] >= z) & (mid[:, 2] < z + 0.02)).any()},
     "front_back_side(y<-0.02, y>0.02, else)": [int((st & (mid[:, 1] < -0.02)).sum()), int((st & (mid[:, 1] > 0.02)).sum()), int((st & (np.abs(mid[:, 1]) <= 0.02)).sum())],
     "dist_tail_axis_mm_p5_p50_p95": [round(float(np.percentile(dist_tail(mid[st]), q)), 0) for q in (5, 50, 95)] if st.any() else None}
ee = e[st]
vs, inv = np.unique(ee.ravel(), return_inverse=True)
inv = inv.reshape(-1, 2)
_, lab = connected_components(coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(vs),) * 2), directed=False)
cl = []
for k in range(lab.max() + 1):
    m = lab[inv[:, 0]] == k
    pts = P0[vs[np.unique(inv[m].ravel())]]
    cl.append((int(m.sum()), [round(float(x) * 1000) for x in pts.mean(0)], round(float(np.linalg.norm(pts.max(0) - pts.min(0))) * 1000, 1), round(float(new[st][m].max()) * 1000, 1)))
cl.sort(reverse=True)
C["clusters"] = len(cl)
C["largest_clusters(edges, centroid_mm, extent_mm, new_mm_max)"] = cl[:10]
C["shift_mm_p50_max_by_0.02"] = {str(z): [round(float(np.median(dd[(P0[:, 2] >= z) & (P0[:, 2] < z + 0.02) & (dd > 0)])) * 1000, 1), round(float(dd[(P0[:, 2] >= z) & (P0[:, 2] < z + 0.02)].max()) * 1000, 1)] for z in zb[10:] if ((P0[:, 2] >= z) & (P0[:, 2] < z + 0.02) & (dd > 0)).any()}
rep["C_silhouette_1"] = C
print(json.dumps(C, default=float), flush=True)
Path(__file__).with_name("preflight-locate-%s.json" % label).write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
