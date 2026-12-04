"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render): which edges the 4x guard flags at each fit stage (new length, place, cluster size), and whether the envelope's collapsed faces come from the profile or from the
envelope itself (envelope run on the unprofiled registered source, and on the profile stage).  Reads the stage arrays cached by codex_reconcile.py.

python -B docs/r14/evidence/f4/support-trace/edge_and_envelope.py     writes edge-and-envelope.json beside this file."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV
import tools.phase.deformation_integrity as DIM

OUT = Path(__file__).with_name("edge-and-envelope.json")
CACHE = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/stages.npz")
S = np.load(CACHE)
Wfig, Wso, Wenv, Wsh = S["Wfig"], S["Wso"], S["Wenv"], S["Wsh"]
h = r["hybrid"]
env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "rim_z_m": RIM}

e = np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]])
e = np.unique(np.sort(e, axis=1), axis=0)


def cluster(mask_edges):
    ee = e[mask_edges]
    if not len(ee):
        return []
    vs, inv = np.unique(ee.ravel(), return_inverse=True)
    inv = inv.reshape(-1, 2)
    g = coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(vs),) * 2)
    _, lab = connected_components(g, directed=False)
    return [(int((lab[inv[:, 0]] == k).sum()), k) for k in range(lab.max() + 1)], lab, inv, vs, ee


def edge_stage(name, A, B, limit=4.0):
    old = np.linalg.norm(A[e[:, 0]] - A[e[:, 1]], axis=1)
    new = np.linalg.norm(B[e[:, 0]] - B[e[:, 1]], axis=1)
    ok = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=ok)
    st = ok & (ratio > limit)
    mid = 0.5 * (A[e[:, 0]] + A[e[:, 1]])
    d_tail = np.hypot(mid[:, 0] - txy[0], mid[:, 1] - txy[1])
    cls = np.where(mid[:, 2] > RIM, "above_rim(discarded by the planar cut)", np.where(d_tail < 0.09, "tail_port_zone", np.where(np.abs(mid[:, 0]) < 0.03, "midline", "elsewhere_retained")))
    out = {"stage": name, "edges": int(len(e)), "stretched_gt_4x": int(st.sum()), "max_ratio": round(float(ratio.max()), 2), "new_length_mm_of_stretched": {}, "by_place": {}}
    for t in (3, 6, 12, 20, 40):
        out["new_length_mm_of_stretched"][">%d" % t] = int((st & (new * 1000 > t)).sum())
    out["new_length_mm_max"] = round(float(new[st].max() * 1000), 2) if st.any() else None
    out["old_length_mm_of_stretched_p50_max"] = [round(float(np.median(old[st]) * 1000), 2), round(float(old[st].max() * 1000), 2)] if st.any() else None
    for c in np.unique(cls):
        m = st & (cls == c)
        out["by_place"][str(c)] = {"stretched": int(m.sum()), "new_mm_max": round(float(new[m].max() * 1000), 2) if m.any() else None, "z_range": [round(float(mid[m, 2].min()), 3), round(float(mid[m, 2].max()), 3)] if m.any() else None}
    cl = cluster(st)
    if cl:
        sizes, lab, inv, vs, ee = cl
        sz = sorted((s_ for s_, _ in sizes), reverse=True)
        out["stretched_clusters"] = {"count": len(sz), "largest_edges": sz[:8], "singletons_and_pairs": int(sum(1 for s_ in sz if s_ <= 2))}
        big = sorted(sizes, reverse=True)[:5]
        out["largest_cluster_places"] = []
        for s_, k in big:
            m = lab[inv[:, 0]] == k
            pts = A[vs[np.unique(inv[m].ravel())]]
            ln = new[np.flatnonzero(st)][m]
            out["largest_cluster_places"].append({"edges": s_, "centroid_mm": [round(float(x) * 1000, 1) for x in pts.mean(0)], "z_range": [round(float(pts[:, 2].min()), 3), round(float(pts[:, 2].max()), 3)],
                                                  "extent_mm": round(float(np.linalg.norm(pts.max(0) - pts.min(0))) * 1000, 1), "new_mm_max": round(float(ln.max()) * 1000, 2), "dist_tail_axis_mm": round(float(np.hypot(pts[:, 0].mean() - txy[0], pts[:, 1].mean() - txy[1])) * 1000, 1)})
    # the same stage on RETAINED faces only (below the planar rim cut)
    retained = mid[:, 2] <= RIM
    out["stretched_gt_4x_retained_below_rim"] = int((st & retained).sum())
    return out


rep["edge_stages"] = [edge_stage("profile", w, Wfig), edge_stage("standoff", Wfig, Wso), edge_stage("envelope", Wso, Wenv), edge_stage("silhouette(3 passes)", Wenv, Wsh)]
for x in rep["edge_stages"]:
    print(x["stage"], x["stretched_gt_4x"], "retained", x["stretched_gt_4x_retained_below_rim"], x["new_length_mm_of_stretched"], x["by_place"], flush=True)

# ---- collapsed faces by stage: retained vs above the rim --------------------------------------------------------------------------------------------------------------------------------------------
def collapsed_split(name, A, B):
    a, b = A[gk], B[gk]
    oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    ok = oa > 1e-12
    col = ok & (np.divide(na, oa, out=np.ones_like(oa), where=ok) < 0.05)
    zc = a[:, :, 2].mean(1)
    return {"stage": name, "collapsed": int(col.sum()), "retained_below_rim": int((col & (zc <= RIM)).sum()), "above_rim": int((col & (zc > RIM)).sum())}


rep["collapsed_by_stage"] = [collapsed_split("profile", w, Wfig), collapsed_split("standoff", Wfig, Wso), collapsed_split("envelope", Wso, Wenv), collapsed_split("silhouette(3 passes)", Wenv, Wsh)]
print(rep["collapsed_by_stage"], flush=True)

# ---- envelope: cause.  (a) envelope alone on the UNPROFILED registered source, (b) on the standoff stage; body label under each collapsed face and the displacement field around it ---------------------------------------
label = np.full(len(bv), "other", dtype=object)
for n_, m_ in parts.items():
    label[m_] = n_
btree = cKDTree(bv)


def env_run(name, P0):
    cap = []
    real = DIM.require_intact

    def grab(before, after, faces, *, stage, **kw):
        try:
            return real(before, after, faces, stage=stage, **kw)
        except DIM.DeformationError as exc:
            cap.append((np.array(before), np.array(after), np.array(faces)))
            return {"pass": True}
    DIM.require_intact = grab
    try:
        Pn, info = EV.cap_outer_standoff(P0, bo, env["knots"], layer_cap=layer, faces=gk)
    finally:
        DIM.require_intact = real
    out = {"input": name, "max_shift_mm": info.get("max_shift_mm"), "collapsed_faces": 0}
    if not cap:
        return out, Pn
    before, after, faces = cap[0]
    # faces are component-local compact indices into the component's own vertex list; recover the global ones from the component with the most captured faces
    a, b = before[faces], after[faces]
    oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    ok = oa > 1e-12
    col = np.flatnonzero(ok & (np.divide(na, oa, out=np.ones_like(oa), where=ok) < 0.05))
    out["collapsed_faces"] = int(len(col))
    pts = a[col]
    cen = pts.mean(1)
    out["z_range"] = [round(float(cen[:, 2].min()), 3), round(float(cen[:, 2].max()), 3)]
    out["dist_tail_axis_mm_range"] = [round(float(np.hypot(cen[:, 0] - txy[0], cen[:, 1] - txy[1]).min()) * 1000, 1), round(float(np.hypot(cen[:, 0] - txy[0], cen[:, 1] - txy[1]).max()) * 1000, 1)]
    lab = {}
    for k in range(3):
        _, i = btree.query(pts[:, k])
        for n_ in label[i]:
            lab[n_] = lab.get(n_, 0) + 1
    out["nearest_body_label_of_face_vertices"] = lab
    _, i0 = btree.query(pts[:, 0]); _, i1 = btree.query(pts[:, 1]); _, i2 = btree.query(pts[:, 2])
    straddle = (label[i0] != label[i1]) | (label[i1] != label[i2])
    out["faces_whose_vertices_have_different_nearest_body_labels"] = int(straddle.sum())
    mv = b[col] - pts
    out["vertex_displacement_mm_p50_max"] = [round(float(np.median(np.linalg.norm(mv, axis=2))) * 1000, 2), round(float(np.linalg.norm(mv, axis=2).max()) * 1000, 2)]
    ang = []
    for f_ in range(len(col)):
        u = mv[f_]
        n_ = np.linalg.norm(u, axis=1)
        if n_.min() > 1e-6:
            c = (u @ u.T) / np.outer(n_, n_)
            ang.append(float(np.degrees(np.arccos(np.clip(c.min(), -1, 1)))))
    out["max_angle_between_vertex_displacements_deg_p50_max"] = [round(float(np.median(ang)), 1), round(float(max(ang)), 1)] if ang else None
    return out, Pn


rep["envelope_cause"] = []
for name, P0 in (("unprofiled registered source (no profile, no standoff)", w), ("profile + standoff (figure windows)", Wso)):
    o, _ = env_run(name, P0.copy())
    rep["envelope_cause"].append(o)
    print(o, flush=True)
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
