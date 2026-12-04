"""LOCAL prediction of the proposed correction on m14's own saved inputs (diagnostic; NOT a replay, NOT a sub-candidate; no tools/ edit).  The proposal is three operations, each patched in here for the test only:

  P1  lift direction = the smooth outward body normal at the EXACT closest point (SD.closest_on_mesh), in the post-fit clearance field and in fit_smooth, instead of the direction from the nearest body SAMPLE
      (oblique: the m14 vertex that needed 4.13 mm was moved 8.2 mm for a 5.0 mm clearance gain).
  P2  tail-rim hold moves a vertex only along that normal and only by the shortfall to the band (a vertex inside the band is not re-projected); the old hold put every rim vertex at closest point + normal * target,
      which slides it in-plane by up to 4.9 mm even when its clearance is already right.
  P3  outline match after the retopology: the half-extent of the retopologised shell is brought to the fitted source's half-extent (sub-mm, in the retopology's own correction budget) so its sampling error does not enter T15.

Measured on the result: T9 zones, T5 (gate samples), clearance (exact), T3 rim band, T15 (final bytes, gate function), integrity (the writer's own ledger refuses collapses), and the movement of each operation.
python -B proposal_local_validate.py M14.pkl OUT.json [variants: base,P1,P2,P12,P3,P123]"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_run as T, s2_garment_derive as D, surface_distance as SD, clearance as CL, s6_refit as RF, visual_defects as VD, displacement as DP, s6_shell as SH, s6t_envelope as EV, trousers_instruments as TI    # noqa: E402

rep = json.loads((REPO / "docs/r14/evidence/f4/support-trace/full-replay-m14.json").read_text())
P = rep["parameters"]
arts = pickle.loads(Path(sys.argv[1]).read_bytes())
variants = sys.argv[3].split(",") if len(sys.argv) > 3 and __name__ == "__main__" else ["base", "P1", "P2", "P12", "P3", "P123"]
b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
D.install_robust_sign()
parts = T.body_parts()
MDB = SD.MeshDistance(BV, BF)
VN = CL.vertex_normals(BV, BF, smooth=1)
tail = BV[parts["tail"]]
TXY = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)[:2]


def load(name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


loV0, loF = load("trousers.prefit.npz")
hV, hF = load("trousers.fitted_source.npz")
RZ = rep["measurements"]["T6_waistband_placement"]["rim_z_min_m"]
law = P["hybrid"]["post_fit_law"]


def exact_normal(X):
    return SD.closest_on_mesh(BV, BF, VN, X, MDB)[1]


# ---- P1 ---------------------------------------------------------------------------------------------------------
_orig_field = T.clearance_repair_field
_orig_fit_smooth = D.fit_smooth


def field_exact(V, idx, BV_, BF_, law_, clear_target_mm=3.0, exclude=None):
    V = np.asarray(V, float).copy()
    idx = np.asarray(idx, np.int64)
    smp = D.surface_samples(BV_, BF_, per_face=4)
    bt = cKDTree(smp)
    gt = idx[bt.query(V[idx])[0] < 0.012]
    for _ in range(int(law_["clear_rounds"])):
        sc = CL.signed_clearance(V[gt], BV_, BF_) * 1000.0
        need = np.maximum(0.0, clear_target_mm - sc)
        if exclude is not None:
            need = np.where(exclude[gt], 0.0, need)
        v_ = np.flatnonzero(need > 0.05)
        if not len(v_):
            break
        away = exact_normal(V[gt][v_])
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        prop = np.zeros_like(V)
        prop[gt[v_]] = away * need[v_][:, None] / 1000.0 * float(law_["clear_gain"])
        V = V + EV.continuous_displacement(V, prop, float(law_["clear_cell_m"]))
        gt = idx[bt.query(V[idx])[0] < 0.012]
    left_need = np.maximum(0.0, clear_target_mm - CL.signed_clearance(V[gt], BV_, BF_) * 1000.0) if len(gt) else np.zeros(0)
    return V, int((left_need > 0.05).sum())


def fit_smooth_exact(V, F, BV_, BF_, min_mm=2.4, iters=60, smooth_rounds=40):
    D.install_robust_sign()
    A = D.vertex_adjacency(F, len(V))
    deg = np.asarray(A.sum(1)).ravel()
    X = V.copy()
    need0 = None
    for r in range(iters):
        sc = CL.signed_clearance(X, BV_, BF_) * 1000.0
        need = np.maximum(0.0, min_mm - sc)
        if need0 is None:
            need0 = need.copy()
        if need.max() < 0.05:
            break
        away = np.zeros_like(X)
        m_ = need > 0
        away[m_] = exact_normal(X[m_])
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        push = need[:, None] / 1000.0 * away
        mask = m_
        S = push.copy()
        for _ in range(smooth_rounds):
            S = 0.5 * S + 0.5 * (A @ S) / np.maximum(deg, 1)[:, None]
            S[mask] = np.where((S[mask] * away[mask]).sum(1)[:, None] >= (need[mask][:, None] / 1000.0), S[mask], S[mask] + (need[mask][:, None] / 1000.0 - (S[mask] * away[mask]).sum(1)[:, None]) * away[mask])
        X = X + S
    return X, need0


def field_harmonic(V, idx, BV_, BF_, law_, clear_target_mm=3.0, exclude=None, radius_m=0.012):
    """P4: the post-fit clearance lift is applied to the violating vertices along the exact normal and spread over the surface harmonically over `radius_m` (strain <= lift / radius), not splatted over the 30 mm cell grid that
    also moves the neighbours that already clear by 4-6 mm."""
    V = np.asarray(V, float).copy()
    idx = np.asarray(idx, np.int64)
    smp = D.surface_samples(BV_, BF_, per_face=4)
    bt = cKDTree(smp)
    gt = idx[bt.query(V[idx])[0] < 0.012]
    for _ in range(int(law_["clear_rounds"])):
        sc = CL.signed_clearance(V[gt], BV_, BF_) * 1000.0
        need = np.maximum(0.0, clear_target_mm - sc)
        v_ = np.flatnonzero(need > 0.05)
        if not len(v_):
            break
        seeds = gt[v_]
        n_ = exact_normal(V[seeds])
        n_ /= np.maximum(np.linalg.norm(n_, axis=1), 1e-9)[:, None]
        V = V + T.harmonic_spread(V, loF, seeds, n_ * need[v_][:, None] / 1000.0, radius_m)
        gt = idx[bt.query(V[idx])[0] < 0.012]
    left_need = np.maximum(0.0, clear_target_mm - CL.signed_clearance(V[gt], BV_, BF_) * 1000.0) if len(gt) else np.zeros(0)
    return V, int((left_need > 0.05).sum())


# ---- P2 ---------------------------------------------------------------------------------------------------------
_orig_offset = T.offset_to_body


def offset_minimal(X, idx, BV_, BF_, md, vn, target_mm, rounds=4):
    """Move each vertex along the smooth body normal at its exact closest point by the shortfall to its target clearance only (a vertex already at its target does not move)."""
    X = X.copy()
    t = np.broadcast_to(np.asarray(target_mm, float), (len(idx),)) / 1000.0
    for _ in range(rounds):
        Q, N = SD.closest_on_mesh(BV_, BF_, vn, X[idx], md)
        N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        c = ((X[idx] - Q) * N).sum(1)
        X[idx] = X[idx] + N * (t - c)[:, None]
    return X


_orig_rim_smooth = T.tail_rim_smooth


_orig_cuff = T.cuff_rims


def cuff_minimal(*a, **k):
    T.offset_to_body = offset_minimal
    try:
        return _orig_cuff(*a, **k)
    finally:
        T.offset_to_body = _orig_offset


def rim_smooth_minimal(*a, **k):
    T.offset_to_body = offset_minimal
    try:
        return _orig_rim_smooth(*a, **k)
    finally:
        T.offset_to_body = _orig_offset


# ---- P3 ---------------------------------------------------------------------------------------------------------
AX = {"L": (0, 1.0), "R": (0, -1.0), "F": (1, -1.0), "B": (1, 1.0)}


def outline_match_once(V, F, z_lo=0.74, z_hi=0.82, taper=0.02, max_mm=0.7, damp=0.8):
    zs, Ws = VD.outline_profile(hV, hF[np.hypot(hV[hF][:, :, 0].mean(1) - TXY[0], hV[hF][:, :, 1].mean(1) - TXY[1]) > VD.EXCLUDE_R_M], RZ - 0.005, VD.Z_LO)
    keep = np.hypot(V[F][:, :, 0].mean(1) - TXY[0], V[F][:, :, 1].mean(1) - TXY[1]) > VD.EXCLUDE_R_M
    zc, Wc = VD.outline_profile(V, F[keep], RZ - 0.005, VD.Z_LO)
    X = V.copy()
    zv = V[:, 2]
    tap = np.clip(np.minimum(zv - z_lo, z_hi - zv) / taper, 0.0, 1.0)
    tap = tap * tap * (3 - 2 * tap)
    away_tail = np.clip((np.hypot(V[:, 0] - TXY[0], V[:, 1] - TXY[1]) - 0.09) / 0.03, 0.0, 1.0)
    for d, (ax, sg) in AX.items():
        e = np.clip(np.nan_to_num(Ws[d] - Wc[d]), -max_mm / 1000.0, max_mm / 1000.0)
        ev = np.interp(zv, zs, e)
        extv = np.interp(zv, zs, Wc[d])
        w = np.clip(sg * V[:, ax] / np.maximum(extv, 1e-6), 0.0, 1.0) ** 4
        X[:, ax] += damp * sg * ev * w * tap * away_tail
    return X


def outline_match(V, F, rounds=8, cap_mm=1.0):
    """Iterate (the slice extent of a coarse mesh is set by triangles spanning several heights, so one pass under-corrects), each round damped, the TOTAL move of any vertex capped at `cap_mm`."""
    V0 = V.copy()
    for _ in range(rounds):
        V = outline_match_once(V, F)
        d = V - V0
        n = np.linalg.norm(d, axis=1)
        over = n > cap_mm / 1000.0
        if over.any():
            V[over] = V0[over] + d[over] * (cap_mm / 1000.0 / n[over])[:, None]
    return V


# ---- run --------------------------------------------------------------------------------------------------------
def run(tag):
    use = {"WIRED": (), "base": (), "P1": ("P1",), "P2": ("P2",), "P12": ("P1", "P2"), "P3": ("P3",), "P123": ("P1", "P2", "P3"), "P124": ("P1", "P2", "P4"), "P1234": ("P1", "P2", "P3", "P4"), "P24": ("P2", "P4"), "P234": ("P2", "P3", "P4")}[tag]
    if "P1" in use:
        T.clearance_repair_field = field_harmonic if "P4" in use else field_exact
        D.fit_smooth = fit_smooth_exact
    elif "P4" in use:
        T.clearance_repair_field = field_harmonic
    if "P2" in use:
        T.tail_rim_smooth = rim_smooth_minimal
        T.cuff_rims = cuff_minimal
    try:
        hyb = P["hybrid"]
        if tag == "WIRED":                       # the writer's own wiring (tools/phase), nothing patched in here
            from tools.phase import intent_plan as IP
            zb = P["intent"]["zones"]["B"]
            hyb = {**P["hybrid"], "post_fit_law": dict(IP.POST_FIT_LAW), "outline_match": {**IP.OUTLINE_MATCH, "z_lo": round(zb["z_lo"] - IP.OUTLINE_MATCH["margin_below_zone_m"], 6), "z_hi": zb["z_hi"]}}
            start, om = T.apply_outline_match(loV0, loF, hV, hF, hyb["outline_match"], BV, parts)
        else:
            start = outline_match(loV0, loF) if "P3" in use else loV0
        out = {"variant": tag, "retopo_outline_match_max_move_mm": float(np.linalg.norm(start - loV0, axis=1).max() * 1000)}
        try:
            V2, led, need0, rim, cuff_rim, waist_rim, ffr, ffl = T.post_fit(start, loF, BV, BF, parts, hyb, P["lobes"], notch_hold=True, midline=False)
        except Exception as ex:
            out["post_fit_refused"] = str(ex)[:200]
            return out
    finally:
        T.clearance_repair_field = _orig_field
        D.fit_smooth = _orig_fit_smooth
        T.tail_rim_smooth = _orig_rim_smooth
        T.cuff_rims = _orig_cuff
        T.offset_to_body = _orig_offset
    loops = SH.boundary_loops(loF)
    zn = DP.zones_for(V2, loops, 0.95)
    net = np.linalg.norm(V2 - start, axis=1) * 1000
    # net displacement from the retopologised shell (the T9 baseline is the retopologised shell BEFORE any outline match: that operation belongs to the retopology)
    net = np.linalg.norm(V2 - loV0, axis=1) * 1000
    zone = np.array(["rest"] * len(V2), dtype=object)
    for k in ("rim", "fitted"):
        if k in zn:
            zone[np.asarray(zn[k], bool)] = k
    out["T9_net_max_mm"] = {k: round(float(net[zone == k].max()), 2) for k in ("rim", "fitted", "rest")}
    sc0 = D.robust_signed_clearance(loV0, BV, BF) * 1000
    out["T4_required_push_mm"] = round(float(np.maximum(0, 2.4 - sc0).max()), 2)
    mdf = SD.MeshDistance(hV, hF, per_face=2, exact=True)
    meas, pts, dist = RF.fidelity(V2, loF, mdf)
    out["T5"] = {"p95_mm": round(meas["p95_mm"], 2), "max_mm": round(meas["max_mm"], 2), "samples_over_4mm": int((np.asarray(dist) > 4).sum())}
    from tools.phase import clearance as CLm
    scf = D.robust_signed_clearance(V2, BV, BF) * 1000
    out["clearance_min_mm_vertices"] = round(float(scf.min()), 2)
    loop = np.asarray(rim["notch_index_vertices"], np.int64)
    cr = MDB.distance(V2[loop]) * 1000
    out["T3_rim_clearance_mm"] = [round(float(cr.min()), 2), round(float(cr.max()), 2)]
    out["rim_move_from_retopo_mm"] = {"max": round(float(net[loop].max()), 2), "p95": round(float(np.percentile(net[loop], 95)), 2)}
    keep = np.hypot(V2[loF][:, :, 0].mean(1) - TXY[0], V2[loF][:, :, 1].mean(1) - TXY[1]) > VD.EXCLUDE_R_M
    r15 = VD.transition_defects(V2, loF, RZ, exclude_xy=TXY)
    out["T15"] = {"max_abs_slope": round(r15["max_abs_slope"], 3), "worst": [r15["worst_direction"], r15["worst_z"]], "per_direction": {k: round(v["max_abs_slope"], 3) for k, v in r15["per_direction"].items()}}
    dist = np.asarray(dist, float); pts = np.asarray(pts, float)
    rimv = np.unique(np.concatenate([np.asarray(l) for l in loops]))
    rt_ = cKDTree(V2[rimv])
    fcl = D.robust_signed_clearance(hV, BV, BF) * 1000.0
    ft_ = cKDTree(hV)
    wi = np.argsort(-dist)[:8]
    out["T5_worst_samples"] = [{"xyz_m": [round(float(x), 4) for x in pts[i]], "dist_mm": round(float(dist[i]), 2), "to_boundary_vertex_mm": round(float(rt_.query(pts[i])[0] * 1000), 1), "fitted_clearance_there_mm": round(float(fcl[ft_.query(pts[i])[1]]), 2)} for i in wi]
    out["T5_over_4mm_by_region"] = {"within_8mm_of_a_boundary_vertex": int((rt_.query(pts[dist > 4])[0] < 0.008).sum()), "elsewhere": int((rt_.query(pts[dist > 4])[0] >= 0.008).sum())}
    zc_, Wc_ = VD.outline_profile(V2, loF[keep], RZ - 0.005, VD.Z_LO)
    zs_, Ws_ = VD.outline_profile(hV, hF[np.hypot(hV[hF][:, :, 0].mean(1) - TXY[0], hV[hF][:, :, 1].mean(1) - TXY[1]) > VD.EXCLUDE_R_M], RZ - 0.005, VD.Z_LO)
    out["B_outline_error_mm_final_minus_source"] = {str(z): round(float((np.interp(z, zc_, Wc_["B"]) - np.interp(z, zs_, Ws_["B"])) * 1000), 2) for z in np.arange(0.735, 0.806, 0.01)}
    out["ledger_steps_max_mm"] = {s["stage"]: round(s["max_mm"], 2) for s in led.steps}
    out["integrity_max_edge_stretch"] = round(max(s["integrity"]["max_edge_stretch"] for s in led.steps), 2)
    out["integrity_min_area_ratio"] = round(min(s["integrity"]["min_area_ratio"] for s in led.steps), 3)
    return out


if __name__ == "__main__":
    res = {}
    for v in variants:
        res[v] = run(v)
        print(json.dumps(res[v]), flush=True)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
