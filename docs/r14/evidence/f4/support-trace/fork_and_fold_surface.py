"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render).

  A. Where the profile stage's and the envelope's collapsed fold-wall faces END UP relative to the body: a hug fit flattens a fold onto the offset surface by design, so a collapse that is intended lands on that surface; a damaged patch does not.
  B. Where the first silhouette pass stretches the shell at z 0.74-0.82 (the cluster that does not change with the hug ramp): positions against the garment fork, cluster sizes and new lengths.

python -B docs/r14/evidence/f4/support-trace/fork_and_fold_surface.py     writes fork-and-fold-surface.json beside this file.  Stage arrays are cached by codex_reconcile.py (figure windows, hug ramp as run)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY, s6t_shape as SHP
import tools.phase.deformation_integrity as DIM

OUT = Path(__file__).with_name("fork-and-fold-surface.json")
CACHE = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/stages.npz")
S = np.load(CACHE)
Wfig, Wso, Wenv = S["Wfig"], S["Wso"], S["Wenv"]
h = r["hybrid"]
sc, lm, ease = r["shape_cfg"], r["landmarks"], r["shape_cfg"]["ease"]
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE"}


def standoff(P):
    _, i = bo.tree.query(P)
    return ((P - bo.S[i]) * bo.N[i]).sum(1)


def collapsed(P0, P1):
    a, b = P0[gk], P1[gk]
    oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    ok = oa > 1e-12
    return np.flatnonzero(ok & (np.divide(na, oa, out=np.ones_like(oa), where=ok) < 0.05) & (a.mean(1)[:, 2] <= RIM))


def groups(idx):
    vs = gk[idx]
    n = len(P_ALL)
    g = coo_matrix((np.ones(3 * len(idx)), (np.repeat(np.arange(len(idx)), 3), vs.ravel())), shape=(len(idx), n)).tocsr()
    adj = (g @ g.T).tocoo()
    _, lab = connected_components(coo_matrix((np.ones(len(adj.data)), (adj.row, adj.col)), shape=(len(idx), len(idx))), directed=False)
    return lab


P_ALL = w
sd_before_all = {}
for name, P0, P1 in (("profile (hug ramp as run)", w, Wfig), ("envelope", Wso, Wenv)):
    idx = collapsed(P0, P1)
    vs = np.unique(gk[idx].ravel())
    sd0, sd1 = standoff(P0[vs]) * 1000, standoff(P1[vs]) * 1000
    lab = groups(idx)
    ext = [round(float(np.linalg.norm(P0[gk[idx[lab == k]]].reshape(-1, 3).max(0) - P0[gk[idx[lab == k]]].reshape(-1, 3).min(0))) * 1000, 1) for k in range(lab.max() + 1)]
    n0 = np.cross(P0[gk[idx]][:, 1] - P0[gk[idx]][:, 0], P0[gk[idx]][:, 2] - P0[gk[idx]][:, 0]); n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-18)
    _, ib = bo.tree.query(P0[gk[idx]].mean(1))
    cosb = np.abs((n0 * bo.N[ib]).sum(1))
    rep[name] = {"collapsed_retained_faces": int(len(idx)), "groups": int(lab.max() + 1), "group_extent_mm_sorted": sorted(ext, reverse=True)[:12],
                 "standoff_mm_before": [round(float(np.percentile(sd0, q)), 1) for q in (0, 50, 100)], "standoff_mm_after": [round(float(np.percentile(sd1, q)), 1) for q in (0, 50, 100)],
                 "fraction_after_within_0_to_8mm": round(float(((sd1 >= -0.5) & (sd1 <= 8.0)).mean()), 3), "orientation_cos_p50_max": [round(float(np.median(cosb)), 3), round(float(cosb.max()), 3)],
                 "hug_offset_mm": h["off_m"] * 1000}
    print(name, json.dumps(rep[name]), flush=True)

# ---- B: first silhouette pass, stretched edges in z 0.74-0.82 --------------------------------------------------------------------------------------------------------------------------------------------------
SHP.Z_TOL_RAMP = tuple(sc.get("tol_ramp", SHP.Z_TOL_RAMP))
zs_ = np.round(np.arange(0.24, float(sc["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
T_ = SHP.build_targets(zs_, Wenv, bv, parts, v, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=bf, shell_F=gk)
P4, si = SHP.shape_to_profile(Wenv, T_, r["y0"], z_in=tuple(sc.get("z_in", (0.235, 0.25))), z_in_depth=tuple(sc.get("z_in_depth", (0.45, 0.55))), z_out=tuple(sc["z_out"]), ease=ease)
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)
old = np.linalg.norm(Wenv[e[:, 0]] - Wenv[e[:, 1]], axis=1); new = np.linalg.norm(P4[e[:, 0]] - P4[e[:, 1]], axis=1)
okk = old > 1e-8
ratio = np.divide(new, old, out=np.ones_like(old), where=okk)
mid = 0.5 * (Wenv[e[:, 0]] + Wenv[e[:, 1]])
st = okk & (ratio > 4) & (mid[:, 2] <= RIM)
zone = st & (mid[:, 2] >= 0.74) & (mid[:, 2] < 0.82)
B = {"stretched_total": int(st.sum()), "stretched_in_z_0.74_0.82": int(zone.sum()), "of_which_new_gt_12mm": int((zone & (new > 0.012)).sum()), "new_mm_max": round(float(new[zone].max() * 1000), 1)}
B["abs_x_mm_hist(0-20,20-60,60-120,120+)"] = [int(((np.abs(mid[zone, 0]) * 1000 >= lo) & (np.abs(mid[zone, 0]) * 1000 < hi)).sum()) for lo, hi in ((0, 20), (20, 60), (60, 120), (120, 1e9))]
B["y_front(-)_back(+)"] = [int((mid[zone, 1] < 0).sum()), int((mid[zone, 1] >= 0).sum())]
B["tail_axis_dist_mm_lt_90"] = int((np.hypot(mid[zone, 0] - txy[0], mid[zone, 1] - txy[1]) * 1000 < 90).sum())
ee = e[zone]; vsu, inv = np.unique(ee.ravel(), return_inverse=True); inv = inv.reshape(-1, 2)
_, lab = connected_components(coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(vsu),) * 2), directed=False)
cl = []
for k in range(lab.max() + 1):
    m = lab[inv[:, 0]] == k
    pts = Wenv[vsu[np.unique(inv[m].ravel())]]
    cl.append((int(m.sum()), [round(float(x) * 1000, 0) for x in pts.mean(0)], round(float(np.linalg.norm(pts.max(0) - pts.min(0))) * 1000, 1), round(float(new[np.flatnonzero(zone)][m].max()) * 1000, 1)))
cl.sort(reverse=True)
B["clusters"] = len(cl)
B["largest_clusters(edges, centroid_mm, extent_mm, new_mm_max)"] = cl[:10]
B["shift_mm_p95_max_z_0.74_0.82"] = [round(float(np.percentile(np.linalg.norm(P4 - Wenv, axis=1)[used][(Wenv[used][:, 2] >= 0.74) & (Wenv[used][:, 2] < 0.82)], 95)) * 1000, 1), round(float(np.linalg.norm(P4 - Wenv, axis=1)[used][(Wenv[used][:, 2] >= 0.74) & (Wenv[used][:, 2] < 0.82)].max()) * 1000, 1)]
rep["B_silhouette_1_fork_zone"] = B
print(json.dumps(B), flush=True)
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
