"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render): reconciliation of the Codex findings of 2026-10-25 against the figure's exact windows.

  1. source preservation: displacement of the open-shell vertices by height for the exact figure.py windows (and the chain-diagnostic variant A)
  2. the narrowing at z 0.935-0.955: half-width after each stage against the body and the approved B2 sheet profile, and the ring-model target that produces it
  3. the envelope's collapsed faces: connected regions, area, position, edge lengths

python -B docs/r14/evidence/f4/support-trace/codex_reconcile.py     writes codex-reconcile.json beside this file.  Production functions only; stage order as in the writer."""
import copy, json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV

OUT = Path(__file__).with_name("codex-reconcile.json")
h = r["hybrid"]
env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
bo = HY.BodyOffset(bv, bf)
FIG = dict(z_leg_hi=0.78, z_pel_lo=0.82, leg_fade=(0.70, 0.78), pel_fade=(0.82, 0.90))
VARA = dict(z_leg_hi=0.70, z_pel_lo=0.82, leg_fade=(0.62, 0.70), pel_fade=(0.82, 0.90))
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "figure_windows": {k: list(v) if isinstance(v, tuple) else v for k, v in FIG.items()}}


def profile(over):
    params = copy.deepcopy(base)
    params.update(over)
    model = PR.build(w[used], bv, parts, params, BF=bf)
    Ws = w.copy()
    Ws[used] = PR.apply(w[used], model)
    return Ws, model, params


# ---- 1. displacement by height -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def disp_table(Ws, edges):
    d = np.linalg.norm(Ws[used] - w[used], axis=1)
    z = w[used][:, 2]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (z >= lo) & (z < hi)
        if not m.any():
            continue
        rows.append({"z": [round(float(lo), 3), round(float(hi), 3)], "vertices": int(m.sum()), "moved_gt_1um": int((d[m] > 1e-6).sum()),
                     "p50_mm": round(float(np.percentile(d[m], 50)) * 1000, 3), "p95_mm": round(float(np.percentile(d[m], 95)) * 1000, 3), "max_mm": round(float(d[m].max()) * 1000, 3)})
    band = (z >= 0.62) & (z < 0.86)
    zero = [r["z"] for r in rows if r["moved_gt_1um"] == 0]
    return {"z_0.62_0.86": {"vertices": int(band.sum()), "moved_gt_1um": int((d[band] > 1e-6).sum()), "p95_mm": round(float(np.percentile(d[band], 95)) * 1000, 2), "max_mm": round(float(d[band].max()) * 1000, 2)},
            "bins_with_zero_displacement": zero, "bins": rows}


edges = np.round(np.arange(0.50, 1.02, 0.02), 3)
Wfig, mfig, pfig = profile(FIG)
rep["displacement_figure_windows"] = disp_table(Wfig, edges)
WA, _, _ = profile(VARA)
rep["displacement_variant_A_legs0.70_fade0.62_0.70"] = disp_table(WA, edges)
print("fig 0.62-0.86:", rep["displacement_figure_windows"]["z_0.62_0.86"], "zero bins", rep["displacement_figure_windows"]["bins_with_zero_displacement"], flush=True)
print("varA 0.62-0.86:", rep["displacement_variant_A_legs0.70_fade0.62_0.70"]["z_0.62_0.86"], "zero bins", rep["displacement_variant_A_legs0.70_fade0.62_0.70"]["bins_with_zero_displacement"], flush=True)

# ---- 3 (chain first, so item 2/3 share it): profile -> standoff -> envelope with the integrity calls captured ---------------------------------------------------------------------------------
import tools.phase.deformation_integrity as DIM
captured = []
real = DIM.require_intact


def capture(before, after, faces, *, stage, **kw):
    try:
        return real(before, after, faces, stage=stage, **kw)
    except DIM.DeformationError as exc:
        captured.append((np.array(before), np.array(after), np.array(faces), exc.report))
        return {"pass": True, "captured": True}


p2 = Wfig.copy()
zf, zz = h["z_full"], h["z_zero"]
Wso, enf = HY.enforce_standoff(p2, bv, bf, h["off_m"], zf, zz, bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
DIM.require_intact = capture
try:
    Wenv, einfo = EV.cap_outer_standoff(Wso, bo, env["knots"], layer_cap=layer, faces=gk)
    # the intent-bound silhouette stage (tools/phase/s6t_shape, 3 passes, SMOOTHSTEP_SHEET_TO_BODY_HUG), exactly the writer's call.  NOT replayed: the lobe flatten between the envelope and this stage (needs the lobe seed file).
    from tools.phase import s6t_shape as SHP
    sc = r["shape_cfg"]; lm = r["landmarks"]; ease = sc["ease"]
    SHP.Z_TOL_RAMP = tuple(sc.get("tol_ramp", SHP.Z_TOL_RAMP))
    zs_ = np.round(np.arange(0.24, float(sc["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
    Wsh = Wenv.copy(); shape_stages = []
    for _pass in range(int(ease.get("passes", 1))):
        T_ = SHP.build_targets(zs_, Wsh, bv, parts, v, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=bf, shell_F=gk)
        prior_ = Wsh.copy()
        Wsh, sinfo = SHP.shape_to_profile(Wsh, T_, r["y0"], z_in=tuple(sc.get("z_in", (0.235, 0.25))), z_in_depth=tuple(sc.get("z_in_depth", (0.45, 0.55))), z_out=tuple(sc["z_out"]), ease=ease)
        shape_stages.append((prior_, Wsh.copy(), "silhouette-%d" % (_pass + 1), sinfo["max_shift_mm"]))
finally:
    DIM.require_intact = real


# ---- 2. half-width through the transition ------------------------------------------------------------------------------------------------------------------------------------------------------------
def hw(P, lo):
    far = np.hypot(P[:, 0] - txy[0], P[:, 1] - txy[1]) > 0.09
    m = far & (P[:, 2] >= lo) & (P[:, 2] < lo + 0.01)
    return float(np.abs(P[m, 0]).max() * 1000) if m.sum() > 8 else None


lowerbody = (parts0["thighs"] | parts0["lower-legs"] | parts0["torso"]) & (np.abs(bv[:, 0]) < 0.3)
L = (0.90 - 0.86) / (1.1022217 - 1.0422369)
z_cuff = 0.86 - 1.0422369 * L
sheet = json.loads((REPO / "contracts/pipeline/b2-sheet-profile.json").read_text())["profile"]
Rs = np.array([p["R"] for p in sheet]); Hs = np.array([p["half_width_leg"] for p in sheet]) * L * 1000


def sheet_hw(z):
    return float(np.interp((z - z_cuff) / L, Rs, Hs))


rows = []
for lo in np.round(np.arange(0.90, 1.02, 0.01), 3):
    c = lo + 0.005
    rows.append({"z_bin_centre": round(float(c), 3), "body_mm": hw(bv[lowerbody], lo), "registered_source_mm": hw(w[used], lo), "after_profile_mm": hw(Wfig[used], lo),
                 "after_standoff_mm": hw(Wso[used], lo), "after_envelope_mm": hw(Wenv[used], lo), "after_shape_stage_mm": hw(Wsh[used], lo), "b2_sheet_mm": round(sheet_hw(c), 1), "pelvis_blend": None})
rep["transition_halfwidth"] = {"leg_unit_m": L, "z_cuff_m": z_cuff, "rows": rows, "params": {k: pfig[k] for k in ("clear_m", "f_min", "f_max", "z_smooth", "th_dilate", "th_smooth", "z_lo", "z_hi") if k in pfig}, "clear_ramp": pfig.get("clear_ramp")}
for r_ in rows:
    print(r_, flush=True)

# the ring-model target itself: what the pelvis family alone (weight 1) asks for at those rows, and the body radius it follows
Pm_model = mfig["models"]["P"]
inside = (w[used][:, 2] >= Pm_model["z0"]) & (w[used][:, 2] < Pm_model["z0"] + Pm_model["nz"] * PR.BIN)
tmp = w.copy(); ui = used[inside]; tmp[ui] = PR._lookup(Pm_model, w[ui])
rep["pelvis_model_only_halfwidth_mm"] = {str(round(float(lo + 0.005), 3)): hw(tmp[ui], lo) for lo in np.round(np.arange(0.86, 1.01, 0.01), 3)}

# ---- 4. envelope collapses: locate --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def regions(before, after, faces, rep_):
    a, b = before[faces], after[faces]
    old_area = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    new_area = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    ok = old_area > 1e-12
    ratio = np.divide(new_area, old_area, out=np.ones_like(old_area), where=ok)
    col = np.flatnonzero(ok & (ratio < 0.05))
    out = {"collapsed_faces": int(len(col)), "problems": rep_["problems"], "regions": []}
    if not len(col):
        return out
    vs = faces[col]
    n = len(before)
    g = coo_matrix((np.ones(3 * len(col)), (np.repeat(np.arange(len(col)), 3), vs.ravel())), shape=(len(col), n)).tocsr()
    adj = (g @ g.T).tocoo()
    _, lab = connected_components(coo_matrix((np.ones(len(adj.data)), (adj.row, adj.col)), shape=(len(col), len(col))), directed=False)
    for k in range(lab.max() + 1):
        idx = col[lab == k]
        pts = a[idx].reshape(-1, 3); ptsb = b[idx].reshape(-1, 3)
        el0 = np.linalg.norm(a[idx] - np.roll(a[idx], -1, axis=1), axis=2)
        el1 = np.linalg.norm(b[idx] - np.roll(b[idx], -1, axis=1), axis=2)
        c = pts.mean(0)
        mv = np.linalg.norm(b[idx] - a[idx], axis=2)
        out["regions"].append({"faces": int(len(idx)), "centroid_xyz_m": [round(float(x), 4) for x in c], "z_range_m": [round(float(pts[:, 2].min()), 4), round(float(pts[:, 2].max()), 4)],
                               "extent_mm": round(float(np.linalg.norm(pts.max(0) - pts.min(0))) * 1000, 1), "area_before_mm2": round(float(old_area[idx].sum() / 2) * 1e6, 2), "area_after_mm2": round(float(new_area[idx].sum() / 2) * 1e6, 2),
                               "edge_before_mm": [round(float(el0.min()) * 1000, 2), round(float(el0.max()) * 1000, 2)], "edge_after_mm": [round(float(el1.min()) * 1000, 2), round(float(el1.max()) * 1000, 2)],
                               "vertex_move_mm_max": round(float(mv.max()) * 1000, 2),
                               "dist_to_tail_axis_mm": round(float(np.hypot(c[0] - txy[0], c[1] - txy[1])) * 1000, 1), "abs_x_mm": round(abs(float(c[0])) * 1000, 1), "y_mm": round(float(c[1]) * 1000, 1),
                               "front_back_side": "front(-y)" if c[1] < -0.02 else ("back(+y)" if c[1] > 0.02 else "side")})
    out["regions"].sort(key=lambda r: -r["faces"])
    out["total_area_before_mm2"] = round(float(old_area[col].sum() / 2) * 1e6, 2)
    out["total_area_after_mm2"] = round(float(new_area[col].sum() / 2) * 1e6, 2)
    out["z_hist_m"] = {str(round(float(lo), 2)): int(((a[col].mean(1)[:, 2] >= lo) & (a[col].mean(1)[:, 2] < lo + 0.02)).sum()) for lo in np.arange(0.4, 1.2, 0.02) if ((a[col].mean(1)[:, 2] >= lo) & (a[col].mean(1)[:, 2] < lo + 0.02)).any()}
    return out


rep["silhouette_max_shift_mm"] = [m for *_, m in shape_stages]
rep["envelope_captures"] = [regions(b_, a_, f_, r_) for b_, a_, f_, r_ in captured]
for cap in rep["envelope_captures"]:
    print("envelope collapsed", cap["collapsed_faces"], "regions", len(cap["regions"]), cap["regions"][:3], flush=True)
# the same stage input, collapsed faces of the profile stage and the standoff stage (not just the envelope), for provenance
for label, a_, b_ in [("profile", w, Wfig), ("standoff", Wfig, Wso)] + [(lbl, pa, pb) for pa, pb, lbl, _ in shape_stages]:
    try:
        real(a_, b_, gk, stage=label)
        rep[label + "_stage"] = {"pass": True}
    except DIM.DeformationError as exc:
        rep[label + "_stage"] = regions(a_, b_, gk, exc.report)
        rep[label + "_stage"]["max_edge_stretch"] = exc.report.get("max_edge_stretch")
        print(label, "stage collapsed", rep[label + "_stage"]["collapsed_faces"], "max stretch", exc.report.get("max_edge_stretch"), flush=True)
CACHE = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/stages.npz")
CACHE.parent.mkdir(parents=True, exist_ok=True)
np.savez(CACHE, w=w, Wfig=Wfig, Wso=Wso, Wenv=Wenv, Wsh=Wsh, gk=gk, used=used, txy=txy)
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
