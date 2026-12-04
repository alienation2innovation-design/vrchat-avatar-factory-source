"""E3 STAGE 1: OFFLINE prediction of a shoulder-specific back-of-armpit corrective (Gary, 2026-11-10: stage 1 only).  DIAGNOSTIC.  Nothing is written to the avatar, Blender or Unity.

Input: lord-z-ship-z4m, capture arm-motion-t1 (Unity BakeMesh dumps, bindposes, weights, per-pose bone matrices) and the recorded web vertex set (arm-web-cause/web_vertices.json).
Model: a corrective is a blendshape, i.e. a per-vertex delta added in MESH (bind) space BEFORE skinning.  For each side and key pose (lateral 60, forward 45) a posed target is solved over the web set plus
a two-ring falloff (welded rings), every vertex outside held at the posed LBS surface; the bind-space delta that reproduces that target at the key pose is delta = M^-1 (target - lbs), M = the vertex's blended
skinning matrix at the key pose.  Every other captured pose is then skinned exactly with V + sum_k w_k(pose) delta_k.
Targets (three sub-variants, the bounded maximum):
  M   membrane: harmonic surface (rest cotangent weights) spanning the fixed boundary: the hanging bag collapses onto the span
  MT  membrane + tuck: M pulled toward the posed shoulder joint by TUCK_MM x a smooth bump (0 at the boundary, 1 at the middle): a concave fold line inward of the chord
  AR  as-rigid-as-possible to the rest patch, boundary fixed, the web's middle line (UpperArm share 0.35-0.65) anchored softly on the MT fold line (the recorded E3 proposal)
Driver MODEL (an assumption; the real contact driver's response is UNVERIFIED): pose-space weights from the upper-arm direction, phi = smoothstep(1 - angle/DRIVER_DEG), normalized so each key is exactly 1 at
its own key pose and 0 at the other; 0 at rest.

    python e3_predict.py solve      -> targets.npz, prediction.json
    python e3_predict.py sheets     -> matched before/after sheets
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from tools.phase import arm_weight_predict as AW, arm_surface as AS  # noqa: E402

BUILDS = Path("C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m")
T = BUILDS / "arm-motion-t1"
WEB = BUILDS / "arm-web-cause" / "web_vertices.json"
OUT = BUILDS / "arm-e3" / "predict"
EXPECT = {"fbx_sha256": "494a7e03ac2f763d90b9e94e60b320997af542819568b2ef5a178f6699b556d1", "web_sha256": "20a7bdfef58eb6cbc6432ddabcec7933d912b5f599a54e1fdda2dbe47c243f7f",
          "candidate": "lord-z-ship-z4m"}
SIDES = (("Left", "L"), ("Right", "R"))
KEYS = ("lat_e60", "fwd_e45")
RINGS = 2
TUCK_MM = 18.0
DRIVER_DEG = 75.0
VARIANTS = ("M", "MT", "AR")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_inputs():
    run = json.loads((T / "run.json").read_text(encoding="utf-8"))
    done = json.loads((T / "DONE.json").read_text(encoding="utf-8"))
    assert run["fbx_sha256"] == EXPECT["fbx_sha256"] == done["candidate_sha256"], "capture is not bound to the z4m FBX"
    assert done["avatar_id"] == EXPECT["candidate"] and done["status"] == "COMPLETED" and done["operation"] == "arm-motion-t1"
    assert sha(WEB) == EXPECT["web_sha256"], "web vertex set changed"
    return {"candidate": EXPECT["candidate"], "fbx_sha256": run["fbx_sha256"], "assembly_sha256": run["assembly_sha256"], "capture": "arm-motion-t1", "capture_run_id": done["run_id"],
            "capture_output_sha256": run["output_sha256"], "web_vertices_sha256": EXPECT["web_sha256"], "meta_sha256": sha(T / "meta.json")}


class Model:
    def __init__(self):
        self.cap = cap = AW.Capture(T)
        self.V = cap.V[:, :3]
        self.rep, self.nbrs = AW._weld_adjacency(self.V, cap.tri)
        nR = self.rep.max() + 1
        self.Vr = np.zeros((nR, 3)); self.Vr[self.rep] = self.V
        tr = self.rep[cap.tri]
        self.tr = tr[(tr[:, 0] != tr[:, 1]) & (tr[:, 1] != tr[:, 2]) & (tr[:, 0] != tr[:, 2])]
        self.w = self._cot()
        self.web = {s: np.array(v["vertex_indices_renderer0"]) for s, v in json.loads(WEB.read_text(encoding="utf-8"))["sides"].items()}
        self.S = {}

    def _cot(self):
        w = {}
        P = self.Vr
        for t in self.tr:
            for k in range(3):
                i, j, o = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
                u, v = P[i] - P[o], P[j] - P[o]
                c = (u @ v) / max(np.linalg.norm(np.cross(u, v)), 1e-12)
                key = (min(i, j), max(i, j))
                w[key] = w.get(key, 0.0) + 0.5 * c
        return {k: float(np.clip(v, 0.05, 5.0)) for k, v in w.items()}

    def wij(self, i, j):
        return self.w.get((min(i, j), max(i, j)), 0.05)

    def mats(self, pose):
        if pose not in self.S:
            self.S[pose] = AW._mats(self.cap.d, pose, 0, self.cap.nb) @ self.cap.bp
        return self.S[pose]

    def skin(self, pose, delta=None):
        cap = self.cap
        Vh = cap.V if delta is None else np.c_[self.V + delta, np.ones(cap.n)]
        S = self.mats(pose)
        out = np.zeros((cap.n, 3))
        for b in np.where(cap.W.any(axis=0))[0]:
            m = cap.W[:, b] > 0
            out[m] += cap.W[m, b:b + 1] * (Vh[m] @ S[b, :3, :].T)
        return out

    def blend3(self, pose, idx):
        S = self.mats(pose)
        return np.einsum("vb,bij->vij", self.cap.W[idx], S[:, :3, :3])

    def region(self, side):
        core = set(self.rep[self.web[side]].tolist())
        reg = set(core)
        for _ in range(RINGS):
            reg |= {j for i in reg for j in self.nbrs[i]}
        bnd = {j for i in reg for j in self.nbrs[i]} - reg
        return sorted(core), sorted(reg), sorted(bnd)

    def arm_dir(self, pose, side):
        b = self.cap.rows[pose]["bones"]
        d = np.array(b[side + "LowerArm"]) - np.array(b[side + "UpperArm"])
        return d / np.linalg.norm(d)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def driver_weights(mod, pose, side, t):
    d = mod.arm_dir(pose, side)
    kd = [mod.arm_dir("%s_%s" % (t, k), side) for k in KEYS]
    phi = lambda a, b: smooth(1 - np.degrees(np.arccos(np.clip(a @ b, -1, 1))) / DRIVER_DEG)
    Phi = np.array([[phi(a, b) for b in kd] for a in kd])
    r = np.array([phi(d, k) for k in kd])
    return np.clip(r @ np.linalg.inv(Phi), 0, 1)


def solve_targets(mod, side, t, pose):
    """Posed targets for the welded region vertices: {variant: (U, X)}."""
    cap = mod.cap
    core, U, B = mod.region(side)
    P = mod.skin(pose)
    Pr = np.zeros((len(mod.Vr), 3)); Pr[mod.rep] = P
    iu = {v: k for k, v in enumerate(U)}
    n = len(U)
    A = np.zeros((n, n)); rhs = np.zeros((n, 3))
    for i in U:
        for j in mod.nbrs[i]:
            w = mod.wij(i, j)
            A[iu[i], iu[i]] += w
            if j in iu:
                A[iu[i], iu[j]] -= w
            else:
                rhs[iu[i]] += w * Pr[j]
    XM = np.linalg.solve(A, rhs)
    bump = np.linalg.solve(A, np.ones(n)); bump /= bump.max()
    J = np.array(cap.rows[pose]["bones"][side + "UpperArm"])
    dirn = J - XM; dirn /= np.linalg.norm(dirn, axis=1, keepdims=True)
    XMT = XM + (TUCK_MM / 1000.0) * bump[:, None] * dirn
    # ARAP to the rest patch; the web's middle line anchored on the MT fold line
    ua = cap.bone(side + "UpperArm")
    uaw = np.zeros(len(mod.Vr)); uaw[mod.rep] = cap.W[:, ua]
    mid = [i for i in core if 0.35 <= uaw[i] <= 0.65]
    lam = 2.0 * float(np.mean(np.diag(A)))
    A2 = np.zeros((n, n))
    for i in U:
        for j in mod.nbrs[i]:
            w = mod.wij(i, j) * (2.0 if j in iu else 1.0)
            A2[iu[i], iu[i]] += w
            if j in iu:
                A2[iu[i], iu[j]] -= w
    for i in mid:
        A2[iu[i], iu[i]] += lam
    A2i = np.linalg.inv(A2)
    X = XMT.copy()
    for _ in range(12):
        cur = Pr.copy(); cur[U] = X
        R = np.zeros((n, 3, 3))
        for i in U:
            Sm = np.zeros((3, 3))
            for j in mod.nbrs[i]:
                Sm += mod.wij(i, j) * np.outer(mod.Vr[i] - mod.Vr[j], cur[i] - cur[j])
            u, _, vt = np.linalg.svd(Sm)
            Ri = vt.T @ u.T
            if np.linalg.det(Ri) < 0:
                vt[2] *= -1; Ri = vt.T @ u.T
            R[iu[i]] = Ri
        b = np.zeros((n, 3))
        for i in U:
            for j in mod.nbrs[i]:
                w = mod.wij(i, j); e = mod.Vr[i] - mod.Vr[j]
                if j in iu:
                    b[iu[i]] += w * ((R[iu[i]] + R[iu[j]]) @ e) + 2.0 * w * 0  # p_j is unknown: stays on the left side
                else:
                    b[iu[i]] += w * (R[iu[i]] @ e) + w * Pr[j]
        for i in mid:
            b[iu[i]] += lam * XMT[iu[i]]
        X = A2i @ b
    return {"U": U, "core": core, "mid": mid, "boundary": B, "lbs": Pr[U], "M": XM, "MT": XMT, "AR": X}


def to_delta(mod, pose, U, X):
    """Bind-space per-vertex delta (all duplicates of a welded vertex) reproducing posed target X at `pose`."""
    cap = mod.cap
    um = {v: k for k, v in enumerate(U)}
    idx = np.array([v for v in range(cap.n) if mod.rep[v] in um])
    P = mod.skin(pose)[idx]
    tgt = X[[um[mod.rep[v]] for v in idx]]
    Mb = mod.blend3(pose, idx)
    d = np.linalg.solve(Mb, (tgt - P)[:, :, None])[:, :, 0]
    full = np.zeros((cap.n, 3)); full[idx] = d
    return full, idx, float(np.linalg.cond(Mb).max())


def solve():
    ident = verify_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    mod = Model(); cap = mod.cap
    deltas, info = {}, {}
    for side, t in SIDES:
        for key in KEYS:
            pose = "%s_%s" % (t, key)
            sol = solve_targets(mod, side, t, pose)
            for var in VARIANTS:
                d, idx, cond = to_delta(mod, pose, sol["U"], sol[var])
                deltas["%s|%s|%s" % (var, side, key)] = d
                chk = np.linalg.norm(mod.skin(pose, d)[idx] - sol[var][[sol["U"].index(mod.rep[v]) for v in idx]], axis=1).max()
                info["%s|%s|%s" % (var, side, key)] = {"vertices_moved": int((np.linalg.norm(d, axis=1) > 1e-7).sum()), "welded_region": len(sol["U"]), "web_core_welded": len(sol["core"]),
                                                   "mid_line_anchors": len(sol["mid"]), "max_bind_delta_mm": round(float(np.linalg.norm(d, axis=1).max() * 1000), 2),
                                                   "max_posed_move_at_key_mm": round(float(np.linalg.norm(sol[var] - sol["lbs"], axis=1).max() * 1000), 2),
                                                   "blend_matrix_cond_max": round(cond, 2), "target_reproduction_error_mm": round(float(chk * 1000), 5)}
    np.savez_compressed(OUT / "targets.npz", **deltas)
    poses = [p for p in cap.rows if (T / "dump" / ("%s_r0_bonemats.f32" % p)).is_file()]
    weights = {p: {side: driver_weights(mod, p, side, t).round(4).tolist() for side, t in SIDES} for p in poses}
    base = {p: mod.skin(p) for p in poses}
    unity_err = max(np.abs(base[p] - AS._pose(T, p, 0, cap.n)).max() for p in poses if (T / "dump" / ("%s_r0_baked.f32" % p)).is_file()) * 1000
    sb = AS.analyse(T, 0, positions=base)
    f = lambda z: {"back_bad_tris": z["back"]["stretched"] + z["back"]["compressed"], "back_folds": z["back"]["fold_edges"], "under_bad_tris": z["under"]["stretched"] + z["under"]["compressed"],
                   "under_folds": z["under"]["fold_edges"], "all_folds": sum(v["fold_edges"] for v in z.values()), "top_compressed": z["top"]["compressed"],
                   "max_edge_stretch": round(max(v["max_edge_stretch"] for v in z.values()), 2)}
    pcheck = {p["name"]: p["state"] for p in json.loads((T / "pose_check.json").read_text(encoding="utf-8"))["poses"]}
    # garments (renderer 1, unchanged by a body corrective): garment vertices under the body surface near each shoulder
    g_n = next(x["vertices"] for x in cap.meta["dump_renderers"] if x["index"] == 1)

    def buried(P, pose):
        gp = T / "dump" / ("%s_r1_baked.f32" % pose)
        if not gp.is_file():
            return None
        G = np.fromfile(gp, dtype=np.float32).reshape(g_n, 3).astype(float)
        nrm, area = AS._normals(P, cap.tri)
        vn = np.zeros((cap.n, 3))
        for k in range(3):
            np.add.at(vn, cap.tri[:, k], nrm * area[:, None])
        out = {}
        for side, _ in SIDES:
            J = np.array(cap.rows[pose]["bones"][side + "UpperArm"])
            g = G[np.linalg.norm(G - J, axis=1) < 0.20]; bi = np.where(np.linalg.norm(P - J, axis=1) < 0.26)[0]
            if not len(g):
                out[side] = 0; continue
            d2 = ((g[:, None, :] - P[bi][None, :, :]) ** 2).sum(axis=2); nn = bi[d2.argmin(axis=1)]
            n = vn[nn] / np.maximum(np.linalg.norm(vn[nn], axis=1, keepdims=True), 1e-12)
            out[side] = int((np.einsum("ij,ij->i", g - P[nn], n) < -0.001).sum())
        return out

    result = {"schema": "af-e3-armpit-prediction/1", "scope": "OFFLINE DIAGNOSTIC PREDICTION; nothing written to the avatar; arm-write hold unchanged", "identity": ident,
              "parameters": {"rings": RINGS, "tuck_mm": TUCK_MM, "driver_deg": DRIVER_DEG, "keys": list(KEYS), "variants": {"M": "membrane", "MT": "membrane + tuck", "AR": "ARAP to rest, mid line anchored on the MT fold line"}},
              "offline_lbs_vs_unity_bakemesh_max_mm": round(float(unity_err), 5), "targets": info, "driver_model_weights": weights, "pose_validity": pcheck, "variants": {}}
    np.savez_compressed(OUT / "positions_baseline.npz", **{p: base[p].astype(np.float32) for p in poses})
    for var in VARIANTS:
        pos = {}
        for p in poses:
            d = np.zeros((cap.n, 3))
            for side, t in SIDES:
                w = weights[p][side]
                for k, key in enumerate(KEYS):
                    if w[k] > 0:
                        d += w[k] * deltas["%s|%s|%s" % (var, side, key)]
            pos[p] = mod.skin(p, d) if d.any() else base[p]
        np.savez_compressed(OUT / ("positions_%s.npz" % var), **{p: pos[p].astype(np.float32) for p in poses})
        sc = AS.analyse(T, 0, positions=pos)
        rows, worse, garment = {}, [], {}
        for side, t in SIDES:
            for p in sorted(sb["sides"][side]["poses"]):
                if not p.startswith(t + "_"):
                    continue
                b = f(sb["sides"][side]["poses"][p]["zones"]); c = f(sc["sides"][side]["poses"][p]["zones"])
                rows[p] = {"baseline": b, "predicted": c, "driver": weights[p][side], "pose_state": pcheck.get(p)}
                if c["back_bad_tris"] > b["back_bad_tris"] or c["all_folds"] > b["all_folds"] or c["under_bad_tris"] > b["under_bad_tris"]:
                    worse.append(p)
                if p.split("_", 1)[1] in ("lat_e60", "fwd_e45", "lat_e40", "lat_e80_shmax", "overhead_e85_shmax", "fwd_elbow90_utwist_p10", "elbow120"):
                    garment[p] = {"baseline": buried(base[p], p), "predicted": buried(pos[p], p)}
        other = {s: float(max(np.linalg.norm(pos["%s_%s" % (t, k)] - base["%s_%s" % (t, k)], axis=1)[np.isin(mod.rep, mod.region(o)[1])].max() for k in KEYS) * 1000)
                 for (s, t), (o, _) in zip(SIDES, SIDES[::-1])}
        tot = lambda key, which: sum(r[which][key] for r in rows.values())
        result["variants"][var] = {"rest_max_move_mm": round(float(np.linalg.norm(pos["rest"] - base["rest"], axis=1).max() * 1000), 5),
                                   "bind_max_move_mm": round(float(np.linalg.norm(pos["bind"] - base["bind"], axis=1).max() * 1000), 5),
                                   "return_rest_max_move_mm": round(float(np.linalg.norm(pos["return_rest"] - base["return_rest"], axis=1).max() * 1000), 5),
                                   "other_side_region_max_move_mm_when_one_arm_keyed": other,
                                   "totals_all_poses": {k: [tot(k, "baseline"), tot(k, "predicted")] for k in ("back_bad_tris", "back_folds", "under_bad_tris", "under_folds", "all_folds", "top_compressed")},
                                   "poses_with_any_count_above_baseline": worse, "garment_vertices_under_body_surface_1mm": garment, "rows": rows}
    (OUT / "prediction.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for var in VARIANTS:
        v = result["variants"][var]
        print(var, "rest %.4f mm" % v["rest_max_move_mm"], v["totals_all_poses"], "worse in", len(v["poses_with_any_count_above_baseline"]), "poses")
        for p in ("L_lat_e60", "R_lat_e60", "L_fwd_e45", "R_fwd_e45", "L_lat_e40", "L_lat_e20", "L_fwd_e0", "L_lat_e80_shmax", "L_overhead_e85_shmax", "L_fwd_elbow90_utwist_m10", "L_fwd_elbow90_utwist_p10", "L_elbow120"):
            r = v["rows"][p]
            print("   %-28s w %s  base %s  pred %s" % (p, r["driver"], list(r["baseline"].values()), list(r["predicted"].values())))
    print(json.dumps(info, indent=0)[:3000])


# ---------------------------------------------------------------- matched renders

def draw(ax, cap, P, G, gtri, pose, view, zoom=None, hl=None):
    from matplotlib.collections import PolyCollection
    M = np.array(cap.rows[pose]["renders_world_to_clip"]["%s_%s.png" % (pose, view)], float).reshape(4, 4)
    cam = np.linalg.inv(M); eye = cam @ np.array([0, 0, -1.0, 1.0]); eye = eye[:3] / eye[3]
    L = np.array([0.35, 0.6, 0.7]); L /= np.linalg.norm(L)
    polys, cols, depth = [], [], []
    for pts, tri, rgb, mark in ((P, cap.tri, (0.62, 0.52, 0.80), hl), (G, gtri, (0.85, 0.65, 0.15), None)):
        if pts is None:
            continue
        H = np.c_[pts, np.ones(len(pts))] @ M.T; ndc = H[:, :3] / H[:, 3:4]
        t = tri[(np.abs(ndc[tri][:, :, :2]) < 1.4).all(axis=(1, 2)) & (H[tri][:, :, 3] > 0).all(axis=1)]
        nrm, _ = AS._normals(pts, t)
        fc = np.einsum("ij,ij->i", nrm, pts[t].mean(axis=1) - eye) < 0
        if mark is not None or rgb[0] < 0.7:
            t, nrm = t[fc], nrm[fc]
        sh = 0.30 + 0.70 * np.clip(np.abs(nrm @ L), 0, 1)
        c = np.outer(sh, rgb)
        if mark is not None:
            m = np.isin(t, mark).all(axis=1); c[m] = np.outer(sh[m], (0.95, 0.75, 0.1))
        polys.append(ndc[t][:, :, :2]); cols.append(c); depth.append(ndc[t][:, :, 2].mean(axis=1))
    polys = np.concatenate(polys); cols = np.concatenate(cols); o = np.argsort(-np.concatenate(depth))
    ax.add_collection(PolyCollection(polys[o], facecolors=cols[o], edgecolors=cols[o], linewidths=0.2))
    x0, x1, y0, y1 = zoom or (-1, 1, -1, 1)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("auto")


def sheets(which=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ident = verify_inputs()
    cap = AW.Capture(T)
    g_n = next(x["vertices"] for x in cap.meta["dump_renderers"] if x["index"] == 1)
    gtri = np.fromfile(T / "dump" / "r1_triangles.i32", dtype=np.int32).reshape(-1, 3)
    pos = {v: np.load(OUT / ("positions_%s.npz" % v)) for v in VARIANTS}
    pj = json.loads((OUT / "prediction.json").read_text(encoding="utf-8"))
    names = {"M": "E3-M membrane", "MT": "E3-MT membrane + tuck", "AR": "E3-AR rest-shape (ARAP) + fold line"}
    foot = "lord-z-ship-z4m fbx %s  capture arm-motion-t1  OFFLINE PREDICTION, NOT APPLIED  (flat shading, no textures; garments gold, unchanged)" % ident["fbx_sha256"][:12]

    def unity(pose):
        return AS._pose(T, pose, 0, cap.n)

    def garm(pose):
        p = T / "dump" / ("%s_r1_baked.f32" % pose)
        return np.fromfile(p, dtype=np.float32).reshape(g_n, 3).astype(float) if p.is_file() else None

    def sheet(name, rows, cols, title, with_garments=True, size=4.4):
        """rows: [(pose, view)], cols: ['before', variant...]"""
        fig, axs = plt.subplots(len(rows), len(cols), figsize=(len(cols) * size, len(rows) * size * 0.82 + 0.5), dpi=100, squeeze=False)
        for i, (pose, view) in enumerate(rows):
            G = garm(pose) if with_garments else None
            side = "Left" if pose[0] == "L" else "Right"
            for k, c in enumerate(cols):
                P = unity(pose) if c == "before" else pos[c][pose].astype(float)
                draw(axs[i, k], cap, P, G, gtri, pose, view)
                w = pj["driver_model_weights"][pose][side]
                axs[i, k].set_title("%s | %s\n%s" % (pose, view, "BEFORE: Unity BakeMesh (z4m as built)" if c == "before" else "AFTER: %s  (driver lat %.2f fwd %.2f)" % (names[c], w[0], w[1])), fontsize=8)
        fig.suptitle(title + "\n" + foot, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(OUT / name); plt.close(fig)
        print("wrote", name)

    best = (which or "MT")
    jobs = {
        "A": lambda: [sheet("E3_A_key_%s_variants.png" % t, [("%s_lat_e60" % t, "shoulder%s_back34" % t), ("%s_lat_e60" % t, "shoulder%s_under" % t), ("%s_fwd_e45" % t, "shoulder%s_back34" % t), ("%s_fwd_e45" % t, "shoulder%s_under" % t)],
                            ["before", "M", "MT", "AR"], "E3 stage 1: key poses, %s side: before vs three target variants" % ("Left" if t == "L" else "Right")) for t in "LR"],
        "B": lambda: [sheet("E3_B_key_%s_%s_large.png" % (t, best), [("%s_lat_e60" % t, "shoulder%s_back34" % t), ("%s_fwd_e45" % t, "shoulder%s_back34" % t), ("%s_lat_e60" % t, "shoulder%s_under" % t), ("%s_fwd_e45" % t, "shoulder%s_under" % t),
                                                                     ("%s_lat_e60" % t, "back"), ("%s_fwd_e45" % t, "shoulder%s_front34" % t)], ["before", best], "E3 stage 1: key poses large, %s, before / after" % t, size=6.0) for t in "LR"],
        "C": lambda: [sheet("E3_C_transition_lateral_%s_%s.png" % (t, best), [("%s_lat_%s" % (t, e), "shoulder%s_back34" % t) for e in ("em20", "e0", "e20", "e30", "e40", "e50")], ["before", best],
                            "E3 stage 1: lateral raise transition (10 deg steps captured; between steps UNVERIFIED), %s" % t, size=4.6) for t in "LR"],
        "D": lambda: [sheet("E3_D_transition_forward_%s_%s.png" % (t, best), [("%s_fwd_%s" % (t, e), "shoulder%s_back34" % t) for e in ("e0", "e15", "e30", "e60")] + [("%s_fwd_e30" % t, "shoulder%s_under" % t)], ["before", best],
                            "E3 stage 1: forward reach transition (15 deg steps captured), %s" % t, size=4.6) for t in "LR"],
        "E": lambda: [sheet("E3_E_combined_%s_%s.png" % (t, best), [("%s_lat_e60_shmax" % t, "shoulder%s_back34" % t), ("%s_lat_e80_shmax" % t, "shoulder%s_back34" % t), ("%s_overhead_e85_shmax" % t, "shoulder%s_back34" % t),
                                                                    ("%s_overhead_e85_shmax" % t, "shoulder%s_under" % t), ("%s_fwd_elbow90_utwist_m10" % t, "shoulder%s_back34" % t), ("%s_fwd_elbow90_utwist_p10" % t, "shoulder%s_back34" % t),
                                                                    ("%s_fwd_elbow90_ftwist_p10" % t, "shoulder%s_back34" % t), ("%s_elbow120" % t, "shoulder%s_back34" % t)], ["before", best],
                            "E3 stage 1: combined motions (shoulder raised, overhead, upper-arm twist, forearm twist, elbow 120), %s" % t, size=4.6) for t in "LR"],
        "F": lambda: [sheet("E3_F_rest_and_cross_%s.png" % best, [("rest", "shoulderL_back34"), ("return_rest", "shoulderR_back34"), ("L_cross_e0_shfbp1", "shoulderL_back34"), ("R_cross_e0_shfbp1", "shoulderR_back34")], ["before", best],
                            "E3 stage 1: rest / return to rest (must be identical) and cross-body (pose INVALID in the capture: shown, UNVERIFIED)", size=4.6)],
    }
    for k in (sys.argv[3:] or list(jobs)):
        jobs[k]()


if __name__ == "__main__":
    {"solve": solve, "sheets": lambda: sheets(sys.argv[2] if len(sys.argv) > 2 else None)}[sys.argv[1]]()
