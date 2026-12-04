"""T12 re-derived from the approved references and the verified registration, without using any replay's join as the target.

What each source can and cannot say about the crotch, measured on one footing (the FRONTAL see-through slit between the legs, i.e. what the B2 sheet shows, and the 3D facts the sheet cannot show):

  SHEET (B2_trousers.jpg, two frontal views)   slit width vs height, and the height at which the slit closes (re-measured at chroma thresholds 4/6/10, front and back views separately);
                                               heights are mapped with the registration (z = z_cuff + R * leg; R = 0 cuff bottom, R = 1 the BODY crotch by definition, R = 1.5 the sash top).
  BODY (lod-z2)                                the gap between the body's own legs vs height, frontal and true 3D (min distance between the two leg contours): what any clearance-respecting garment can open.
  REGISTERED RAW SOURCE / FITTED / RETOPO / FINAL   the same two gaps, the first midline crossing, the join (sub-level connectivity), and the crotch CURVE (the seam where the legs meet, z along y).

Feasibility of the floor.  A garment that wraps each leg stands >= c off the body on each side, so two separate garment legs need body_gap(z) >= 2c + garment_gap(z).  The highest z at which that holds is the highest join any clearance-respecting garment can have;
if it is below the floor, the floor is unreachable for every algorithm and the requirements conflict; if it is above, the floor is a construction problem, not an incompatibility.

python -B t12_rederive.py ARTIFACTS.pkl OUT.json [FIG.png]
"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import b2_sheet_profile as SH, crotch_junction as CJ, s6t_run as T     # noqa: E402

arts = pickle.loads(Path(sys.argv[1]).read_bytes())
rep = json.loads((REPO / "docs/r14/evidence/f4/support-trace/full-replay-m9.json").read_text())
LM = rep["measurements"]["landmarks"]
Z_CUFF, Z_CROTCH = float(LM["z_cuff"]), float(LM["z_crotch"])
LEG = Z_CROTCH - Z_CUFF
FLOOR = float(rep["measurements"]["T12_crotch_profile"]["join_floor_m"])
PX_MM = None


def load(name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


def segments_x(V, F, z):
    """x-extent [lo, hi] of the plane section of every face crossing height z."""
    t = V[F]
    above = t[:, :, 2] > z
    c = above.any(1) & ~above.all(1)
    t, ab = t[c], above[c]
    xs = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        m = ab[:, a] != ab[:, b]
        pa, pb = t[:, a], t[:, b]
        s = np.where(m, (z - pa[:, 2]) / np.where(m, pb[:, 2] - pa[:, 2], 1.0), np.nan)
        xs.append(pa[:, 0] + s * (pb[:, 0] - pa[:, 0]))
    X = np.stack(xs, 1)
    return np.nanmin(X, 1), np.nanmax(X, 1)


def see_through_mm(V, F, z):
    lo, hi = segments_x(V, F, z)
    if not len(lo):
        return None
    if ((lo < 0) & (hi > 0)).any():
        return 0.0
    L, R = hi[hi <= 0], lo[lo >= 0]
    if not len(L) or not len(R):
        return None
    return float((R.min() - L.max()) * 1000.0)


def sheet_block():
    ch = SH._chroma(REPO / SH.SHEET)
    fid = {}
    for v, (x0, x1) in SH.VIEWS.items():
        rows = np.where((ch[:, x0:x1] > SH.FID_THR).sum(1) >= SH.FID_MIN_PX)[0]
        fid[v] = (int(rows.min()), int(rows.max()))
    y_top, y_cuff = fid["front"]
    per_unit = (y_cuff - y_top) / SH.SASH_TOP_R
    centre = {}
    for v, (x0, x1) in SH.VIEWS.items():
        cs = []
        for y in range(int(y_cuff - 0.15 * per_unit), int(y_cuff - 1.0 * per_unit), -6):
            e = SH._row_edges(ch, y, SH.PRIMARY, x0, x1)
            if e:
                cs.append(0.5 * (e[0] + e[1]))
        centre[v] = float(np.median(cs))
    mm_per_px = LEG * 1000.0 / per_unit
    out = {"px_per_leg_unit": per_unit, "mm_per_px_in_registered_frame": mm_per_px, "row_uncertainty_px": 5, "z_uncertainty_from_rows_m": 5 * LEG / per_unit}
    prof = {}
    for thr in SH.THRESHOLDS:
        for v, (x0, x1) in SH.VIEWS.items():
            rows, widths = [], []
            for y in range(int(y_cuff - 0.30 * per_unit), int(y_cuff - 1.40 * per_unit), -2):
                w = float(np.median([SH._slit(ch, yy, thr, x0, x1, centre[v]) for yy in range(y - 2, y + 3)]))
                rows.append(y)
                widths.append(w)
            rows, widths = np.array(rows), np.array(widths)
            R = (y_cuff - rows) / per_unit
            last = None
            for y, w in zip(rows, widths):
                if w >= 3:
                    last = y
                elif last is not None and y < last - 12:
                    break
            prof["%s_thr%d" % (v, thr)] = {"closure_R": None if last is None else float((y_cuff - last) / per_unit), "closure_z_m": None if last is None else float(Z_CUFF + (y_cuff - last) / per_unit * LEG),
                                          "R": R.tolist(), "slit_mm": (widths * mm_per_px).tolist()}
    out["by_view_and_threshold"] = {k: {"closure_R": v["closure_R"], "closure_z_m": v["closure_z_m"]} for k, v in prof.items()}
    cz = [v["closure_z_m"] for v in prof.values() if v["closure_z_m"] is not None]
    out["closure_z_range_m"] = [float(min(cz)), float(max(cz))]
    out["slit_at"] = {}
    for tag, zq in (("z0.70", 0.70), ("z0.75", 0.75), ("z0.78", 0.78), ("z0.80", 0.80), ("z0.826_floor", FLOOR), ("z0.8318_body_crotch", Z_CROTCH), ("z0.85", 0.85), ("z0.87", 0.87)):
        Rq = (zq - Z_CUFF) / LEG
        vals = []
        for k in ("front_thr6", "back_thr6"):
            vals.append(float(np.interp(Rq, prof[k]["R"], prof[k]["slit_mm"])))
        out["slit_at"][tag] = {"R": round(Rq, 3), "front_mm": round(vals[0], 1), "back_mm": round(vals[1], 1)}
    out["_profile_thr6"] = {"front": prof["front_thr6"], "back": prof["back_thr6"]}
    return out


def mesh_block(V, F, name, z_grid, with_3d=True):
    Vw, Fw = CJ.welded(V, F)
    gaps = [see_through_mm(V, F, float(z)) for z in z_grid]
    g = np.array([np.nan if x is None else x for x in gaps])
    closed = np.flatnonzero((g < 3.2) & (z_grid > 0.70))
    closure = float(z_grid[closed[0]]) if len(closed) else None
    d3 = []
    if with_3d:
        for z in z_grid[::4]:
            cs = CJ.contours(Vw, Fw, float(z), min_points=10)
            if any(CJ.spans_both(c) for c in cs):
                d3.append(0.0)
                continue
            Lc, Rc = CJ._split_legs(cs)
            if not Lc or not Rc:
                d3.append(np.nan)
                continue
            pl = np.vstack([c["points"][:, :2] for c in Lc])
            pr = np.vstack([c["points"][:, :2] for c in Rc])
            d3.append(float(cKDTree(pr).query(pl)[0].min() * 1000.0))
    t = V[F]
    cross = np.flatnonzero((t[:, :, 0].min(1) < 0) & (t[:, :, 0].max(1) > 0) & (t[:, :, 2].min(1) < 0.90))
    cz = t[cross][:, :, 2].min(1) if len(cross) else np.array([])
    return {"name": name, "z_grid": z_grid.tolist(), "see_through_mm": [None if np.isnan(x) else round(float(x), 2) for x in g], "visible_slit_closure_z_m": closure, "first_centre_plane_crossing_z": CJ.first_crossing_z(V, F), "join_z": CJ.join_z(Vw, Fw),
            "gap3d_z": z_grid[::4].tolist() if with_3d else None, "gap3d_mm": [None if np.isnan(x) else round(float(x), 2) for x in d3], "crossing_faces_below_0.90": int(len(cross))}


def crotch_curve(V, F, name):
    """The seam where the legs meet: vertices of faces that cross x = 0 below z 0.90, ordered by y.  Apex = the lowest; spike = how far it hangs under the seam's own neighbours (median z of the seam vertices within 15 mm in y)."""
    t = V[F]
    cross = np.flatnonzero((t[:, :, 0].min(1) < 0) & (t[:, :, 0].max(1) > 0) & (t[:, :, 2].min(1) < 0.90))
    ids = np.unique(F[cross].reshape(-1))
    ids = ids[np.abs(V[ids, 0]) < 0.012]
    if not len(ids):
        return {"name": name, "seam_vertices": 0}
    P = V[ids]
    o = np.argsort(P[:, 1])
    P = P[o]
    i = int(np.argmin(P[:, 2]))
    near = np.abs(P[:, 1] - P[i, 1]) < 0.015
    near[i] = False
    return {"name": name, "seam_vertices": int(len(P)), "apex_xyz_m": [round(float(x), 4) for x in P[i]], "apex_z_m": float(P[i, 2]),
            "apex_below_neighbours_mm": float((np.median(P[near, 2]) - P[i, 2]) * 1000.0) if near.any() else None,
            "curve_y_z_mm": [[round(float(y) * 1000, 1), round(float(z) * 1000, 1)] for y, z in P[::max(1, len(P) // 40), 1:3]]}


b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
parts = T.body_parts()
keep = parts["thighs"] | parts["lower-legs"] | parts["torso"]
Fb = BF[keep[BF].all(1)]
z_grid = np.round(np.arange(0.62, 0.9201, 0.0025), 4)
res = {"landmarks": {"z_cuff": Z_CUFF, "z_crotch_body": Z_CROTCH, "leg_m": LEG, "floor_m": FLOOR, "floor_R": (FLOOR - Z_CUFF) / LEG},
       "registration_provenance": {"piecewise_crotch_frac_generation": 0.667, "meaning": "the generation's crotch is ASSUMED at 0.667 of its cuff-to-top height (sheet: crotch R=1 and sash top R=1.5 by definition of R); registration lands that point on the body crotch; R=1 is a definition, not a measurement of the sheet's own crotch"},
       "sheet": sheet_block()}
print("sheet closure z range", res["sheet"]["closure_z_range_m"], flush=True)
res["body"] = mesh_block(BV, Fb, "body legs+torso (no tail/arms)", z_grid)
rV, rF = load("trousers.source.npz")
res["registered_raw_source"] = mesh_block(rV, rF, "registered raw source", z_grid, with_3d=True)
fV, fF = load("trousers.fitted_source.npz")
res["fitted_source"] = mesh_block(fV, fF, "fitted source", z_grid, with_3d=False)
pV, pF = load("trousers.prefit.npz")
res["retopologised_shell"] = mesh_block(pV, pF, "retopologised shell", z_grid, with_3d=False)
V2, F2 = load("trousers.npz")
res["final_m9"] = mesh_block(V2, F2, "final (m9)", z_grid, with_3d=True)
res["crotch_curve"] = [crotch_curve(rV, rF, "registered raw source"), crotch_curve(fV, fF, "fitted source"), crotch_curve(pV, pF, "retopologised shell"), crotch_curve(V2, F2, "final m9")]
# feasibility: the highest z at which two separate legs fit around the body with clearance c on each side
bz, b3 = np.array(res["body"]["gap3d_z"]), np.array([np.nan if x is None else x for x in res["body"]["gap3d_mm"]])
feas = {}
for c in (2.0, 2.4, 3.8):
    ok = np.flatnonzero((b3 >= 2 * c + 0.5) & (bz < Z_CROTCH + 0.02))
    feas["c=%.1f mm" % c] = {"required_body_gap_mm": 2 * c + 0.5, "highest_z_where_body_gap_allows_separate_garment_legs": float(bz[ok].max()) if len(ok) else None}
res["floor_feasibility"] = {"body_gap3d_mm_min_over_z0.70_0.83": float(np.nanmin(b3[(bz >= 0.70) & (bz <= 0.83)])), "by_clearance": feas, "floor_m": FLOOR,
                            "reading": "if the highest feasible z is >= the floor, the floor is reachable by a clearance-respecting garment (a construction problem); if below, the floor and the clearance gate conflict"}
Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({"sheet_closure_z_m": res["sheet"]["closure_z_range_m"], "sheet_slit_at": res["sheet"]["slit_at"], "feasibility": res["floor_feasibility"],
                  "closure_by_stage": {k: [res[k]["visible_slit_closure_z_m"], res[k]["first_centre_plane_crossing_z"], res[k]["join_z"]] for k in ("body", "registered_raw_source", "fitted_source", "retopologised_shell", "final_m9")},
                  "crotch_curve": [{k: v for k, v in c.items() if k != "curve_y_z_mm"} for c in res["crotch_curve"]]}, indent=1, default=float))

if len(sys.argv) > 3:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
    pf, pb = res["sheet"]["_profile_thr6"]["front"], res["sheet"]["_profile_thr6"]["back"]
    zf = Z_CUFF + np.array(pf["R"]) * LEG
    ax[0].plot(zf, pf["slit_mm"], "k-", lw=2, label="B2 sheet slit, front view")
    ax[0].plot(Z_CUFF + np.array(pb["R"]) * LEG, pb["slit_mm"], "k--", lw=1.5, label="B2 sheet slit, back view")
    for k, st, lab in (("body", "tab:green", "body legs (frontal)"), ("registered_raw_source", "tab:blue", "registered raw source"), ("fitted_source", "tab:cyan", "fitted source"), ("final_m9", "tab:red", "final m9 (rejected)")):
        g = [np.nan if x is None else x for x in res[k]["see_through_mm"]]
        ax[0].plot(res[k]["z_grid"], g, color=st, lw=1.8, label=lab)
    ax[0].axvline(FLOOR, color="orange", ls=":", label="T12 join floor %.3f" % FLOOR)
    ax[0].axvline(Z_CROTCH, color="gray", ls=":", label="body crotch %.4f" % Z_CROTCH)
    ax[0].axhspan(0, 3.2, color="0.9")
    ax[0].set_xlim(0.62, 0.93)
    ax[0].set_ylim(0, 60)
    ax[0].set_xlabel("height z (m, registered frame)")
    ax[0].set_ylabel("frontal see-through slit between the legs (mm)")
    ax[0].set_title("UNQUALIFIED DIAGNOSTIC: visible inseam slit vs height")
    ax[0].legend(fontsize=8)
    for c, st in zip(res["crotch_curve"], ("tab:blue", "tab:cyan", "tab:purple", "tab:red")):
        if c.get("curve_y_z_mm"):
            a = np.array(c["curve_y_z_mm"])
            ax[1].plot(a[:, 0], a[:, 1] / 1000.0, "-o", ms=3, color=st, label="%s (apex %.3f)" % (c["name"], c["apex_z_m"]))
    ax[1].axhline(FLOOR, color="orange", ls=":", label="floor")
    ax[1].axhline(Z_CROTCH, color="gray", ls=":", label="body crotch")
    ax[1].set_xlabel("y along the seam (mm, front negative)")
    ax[1].set_ylabel("seam height z (m)")
    ax[1].set_ylim(0.76, 0.90)
    ax[1].set_title("crotch curve (vertices of faces crossing x = 0), by stage")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(sys.argv[3], dpi=110)
