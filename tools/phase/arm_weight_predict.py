"""OFFLINE prediction of shoulder weight schemes on an AFArmMotion capture.  Nothing in the avatar changes: this reads the capture's dumped mesh vertices, bindposes, per-pose bone matrices and weights,
changes the weights in memory, and skins the result exactly as Unity does (qualified: max 0.0003 mm against Unity's BakeMesh on arm-motion-v2).  Whole-arm plan 2026-11-08 step 3: "prepare the experiment and
prediction without applying it" while the arm-write hold stands.

Schemes (each limited to the declared shoulder region of each side; every other vertex's weights are asserted unchanged):
  baseline           the candidate's own weights, skinned offline (the renderer and the metrics are then identical for every scheme)
  clavicle:<s>       move a share of UpperChest weight to the side's Shoulder (clavicle) bone on the skin above the armpit between the clavicle head and the shoulder joint.  share = s x a smooth ramp from 0 at
                     the clavicle head to 1 at 30 mm inside the joint, so the clavicle carries the trapezius / deltoid-cap skin it sits under.
  smooth:<k>         k Laplacian smoothing passes of the UpperArm / Shoulder / UpperChest / Chest / Spine weights over the welded surface inside the region (a wider, softer UpperArm handover)
  clavicle:<s>+smooth:<k>   both, clavicle first
  pivot:<mm>         JOINT-PLACEMENT experiment, weights unchanged: the captured bone rotations about an upper-arm pivot moved <mm> toward the back (see Capture.skin_fast); combinable with the weight schemes
Every scheme ends with Unity's four-influence limit (largest four kept, renormalized), so the prediction is realizable as an FBX.

    python -m tools.phase.arm_weight_predict <capture dir> --out <dir> --scheme baseline --scheme clavicle:1 --scheme smooth:8 [--render]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import arm_surface as AS  # noqa: E402

REGION_M = 0.20
SMOOTH_BONES = ("UpperArm", "Shoulder", "UpperChest", "Chest", "Spine")
RENDER_POSES = ("rest", "lateral_e60", "lateral_e60_shmax", "forward_e45", "forward_e45_shmax", "overhead_e85_shmax", "lateral_e0_elbow120")
RENDER_VIEWS = ("front", "shoulderL_front34", "shoulderL_back34", "shoulderL_under")


def _mats(d, name, r, nb):
    return np.fromfile(d / "dump" / ("%s_r%d_bonemats.f32" % (name, r)), dtype=np.float32).reshape(nb, 4, 4).transpose(0, 2, 1).astype(np.float64)


class Capture:
    def __init__(self, d, r=0):
        self.d, self.r = Path(d), r
        self.meta = json.loads((self.d / "meta.json").read_text(encoding="utf-8"))
        rr = next(x for x in self.meta["dump_renderers"] if x["index"] == r)
        self.n, self.nb = rr["vertices"], len(rr["bones"])
        self.hum = [h or b for h, b in zip(rr["bones_humanoid"], rr["bones"])]
        self.V = np.c_[np.fromfile(self.d / "dump" / ("r%d_vertices.f32" % r), dtype=np.float32).reshape(self.n, 3).astype(np.float64), np.ones(self.n)]
        self.bp = np.fromfile(self.d / "dump" / ("r%d_bindposes.f32" % r), dtype=np.float32).reshape(self.nb, 4, 4).transpose(0, 2, 1).astype(np.float64)
        bi = np.fromfile(self.d / "dump" / ("r%d_bw_index.i32" % r), dtype=np.int32).reshape(self.n, 4)
        bw = np.fromfile(self.d / "dump" / ("r%d_bw_weight.f32" % r), dtype=np.float32).reshape(self.n, 4).astype(np.float64)
        self.W = np.zeros((self.n, self.nb))
        for k in range(4):
            np.add.at(self.W, (np.arange(self.n), bi[:, k]), bw[:, k])
        self.tri = np.fromfile(self.d / "dump" / ("r%d_triangles.i32" % r), dtype=np.int32).reshape(-1, 3)
        self.rows = {x["name"]: x for x in self.meta["poses"]}
        self.rest = self.skin_fast(self.W, "rest")

    def bone(self, name):
        return self.hum.index(name)

    def arm_subtree(self, side):
        return [i for i, h in enumerate(self.hum) if h and h.startswith(side) and any(h[len(side):].startswith(k) for k in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]

    def skin_fast(self, W, pose, pivot_mm=0.0):
        """pivot_mm > 0: the same bone ROTATIONS as captured, but each upper arm (and everything it carries) rotating about a pivot moved pivot_mm toward the back (body-frame -forward) at bind.
        The subtree is translated by X_shoulder(q) - X_upperarm(q), q = the moved pivot at bind; at bind nothing moves, no length or angle changes (a joint-placement experiment, offline only)."""
        S = _mats(self.d, pose, self.r, self.nb) @ self.bp
        if pivot_mm:
            Sb = _mats(self.d, "bind", self.r, self.nb) @ self.bp
            fwd = np.array(self.meta["body_frame"]["forward"])
            S = S.copy()
            for side in ("Left", "Right"):
                ua, sh = self.bone(side + "UpperArm"), self.bone(side + "Shoulder")
                q = np.array(self.rows["bind"]["bones"][side + "UpperArm"]) - fwd * pivot_mm / 1000.0
                Xua = S[ua] @ np.linalg.inv(Sb[ua]); Xsh = S[sh] @ np.linalg.inv(Sb[sh])
                delta = (Xsh @ np.r_[q, 1.0])[:3] - (Xua @ np.r_[q, 1.0])[:3]
                for b in self.arm_subtree(side):
                    S[b, :3, 3] += delta
        out = np.zeros((self.n, 3))
        for b in np.where(W.any(axis=0))[0]:
            m = W[:, b] > 0
            out[m] += W[m, b:b + 1] * (self.V[m] @ S[b, :3, :].T)
        return out


def _rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def replaced_joints(cap, back_mm, side):
    """The proposed bind joints when the upper-arm joint moves back_mm toward the back (body-frame -forward); elbow and wrist joints unchanged.  Coordinates in metres, world, at bind."""
    rb = cap.rows["bind"]["bones"]; fwd = np.array(cap.meta["body_frame"]["forward"])
    j, e, w, c = (np.array(rb[side + k]) for k in ("UpperArm", "LowerArm", "Hand", "Shoulder"))
    q = j - fwd * back_mm / 1000.0
    return {"shoulder_joint_old": j, "shoulder_joint_new": q, "elbow": e, "wrist": w, "clavicle_head": c,
            "upper_arm_len_old": float(np.linalg.norm(e - j)), "upper_arm_len_new": float(np.linalg.norm(e - q)), "forearm_len": float(np.linalg.norm(w - e)),
            "clavicle_len_old": float(np.linalg.norm(j - c)), "clavicle_len_new": float(np.linalg.norm(q - c)),
            "upper_arm_axis_change_deg": float(np.degrees(np.arccos(np.clip(((e - j) / np.linalg.norm(e - j)) @ ((e - q) / np.linalg.norm(e - q)), -1, 1))))}


def skin_replaced(cap, W, pose, back_mm):
    """JOINT RE-PLACEMENT model (supersedes the uniform-shift `pivot` model for proposals): the upper-arm joint moves back_mm back at bind, the elbow and wrist joints do NOT move.  In each captured
    pose the clavicle carries the new joint (q' = X_shoulder(q)); the upper arm is the captured rotation re-aimed so its new axis points at the captured elbow; the forearm and hand keep their captured
    rotations and are carried to the new elbow.  At bind every transform is the identity, so the bind skin is exactly unchanged.  Weights are unchanged."""
    S = _mats(cap.d, pose, cap.r, cap.nb) @ cap.bp
    if back_mm:
        Sb = _mats(cap.d, "bind", cap.r, cap.nb) @ cap.bp
        S = S.copy()
        for side in ("Left", "Right"):
            J = replaced_joints(cap, back_mm, side)
            q, e = J["shoulder_joint_new"], J["elbow"]
            ua, sh = cap.bone(side + "UpperArm"), cap.bone(side + "Shoulder")
            Xua = S[ua] @ np.linalg.inv(Sb[ua]); Xsh = S[sh] @ np.linalg.inv(Sb[sh])
            qp = (Xsh @ np.r_[q, 1.0])[:3]; E = (Xua @ np.r_[e, 1.0])[:3]
            R = Xua[:3, :3]
            Rn = _rot_between(R @ (e - q), E - qp) @ R
            Xn = np.eye(4); Xn[:3, :3] = Rn; Xn[:3, 3] = qp - Rn @ q
            En = qp + Rn @ (e - q)
            S[ua] = Xn @ Sb[ua]
            for b in cap.arm_subtree(side):
                if b != ua:
                    S[b, :3, 3] += En - E
    out = np.zeros((cap.n, 3))
    for b in np.where(W.any(axis=0))[0]:
        m = W[:, b] > 0
        out[m] += W[m, b:b + 1] * (cap.V[m] @ S[b, :3, :].T)
    return out


def _mat_to_dq(M):
    """Rigid 4x4 (column-vector convention) -> unit dual quaternion (real (w,x,y,z), dual (w,x,y,z))."""
    R, t = M[:3, :3], M[:3, 3]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    w = np.sqrt(max(1e-12, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    if w > 1e-4:
        q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(1e-12, 1.0 + R[i, i] - R[j, j] - R[k, k])) * 2.0
        q = np.zeros(4); q[1 + i] = 0.25 * s; q[0] = (R[k, j] - R[j, k]) / s; q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
    q /= np.linalg.norm(q)
    tq = np.array([0.0, *t])
    d = 0.5 * _qmul(tq, q)
    return q, d


def _qmul(a, b):
    w1, x1, y1, z1 = a.T if a.ndim > 1 else a
    w2, x2, y2, z2 = b.T if b.ndim > 1 else b
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def skin_dqs(cap, W, pose, S=None):
    """Dual-quaternion skinning of the same bones and weights (a TARGET generator for correctives, not what Unity runs).  Skinning matrices are rigid here (no scale), so DQS is well defined."""
    S = (_mats(cap.d, pose, cap.r, cap.nb) @ cap.bp) if S is None else S
    Q = np.zeros((cap.nb, 4)); D = np.zeros((cap.nb, 4))
    for b in range(cap.nb):
        Q[b], D[b] = _mat_to_dq(S[b])
    # antipodality: align every bone to the vertex's dominant bone
    dom = np.argmax(W, axis=1)
    sign = np.sign(np.einsum("nbk,nk->nb", np.broadcast_to(Q, (cap.n,) + Q.shape), Q[dom]))
    sign[sign == 0] = 1.0
    Wq = W * sign
    q = Wq @ Q; d = Wq @ D
    nq = np.linalg.norm(q, axis=1, keepdims=True); q /= nq; d /= nq
    v = cap.V[:, :3]
    # rotate: q v q*, then translate 2 d q*
    qv = np.c_[np.zeros(cap.n), v]
    qc = q * np.array([1, -1, -1, -1])
    rot = _qmul(_qmul(q, qv), qc)[:, 1:]
    tr = 2.0 * _qmul(d, qc)[:, 1:]
    return rot + tr


def _weld_adjacency(P, tri):
    key = np.round(P / 1e-5).astype(np.int64)
    _, rep = np.unique(key, axis=0, return_inverse=True)
    rep = rep.ravel()
    nbrs = [set() for _ in range(rep.max() + 1)]
    for a, b, c in rep[tri]:
        nbrs[a].update((b, c)); nbrs[b].update((a, c)); nbrs[c].update((a, b))
    return rep, nbrs


def _limit4(W):
    out = np.zeros_like(W)
    top = np.argsort(-W, axis=1)[:, :4]
    rows = np.arange(W.shape[0])[:, None]
    out[rows, top] = W[rows, top]
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / np.maximum(s, 1e-12), W)


def regions(cap):
    """{side: bool mask}: within REGION_M of the side's UpperArm joint at rest, on the torso side of 120 mm down the upper arm (the arm itself, elbow and hand are outside)."""
    out = {}
    for side in ("Left", "Right"):
        j = np.array(cap.rows["rest"]["bones"][side + "UpperArm"]); e = np.array(cap.rows["rest"]["bones"][side + "LowerArm"])
        axis = (e - j) / np.linalg.norm(e - j)
        rel = cap.rest - j
        out[side] = (np.linalg.norm(rel, axis=1) < REGION_M) & (rel @ axis < 0.12)
    return out


def scheme(cap, spec, reg):
    W = cap.W.copy()
    for part in spec.split("+"):
        kind, _, arg = part.partition(":")
        if kind in ("baseline", "pivot"):
            continue
        for side, m in reg.items():
            j = np.array(cap.rows["rest"]["bones"][side + "UpperArm"]); c = np.array(cap.rows["rest"]["bones"][side + "Shoulder"])
            if kind == "clavicle":
                s = float(arg or 1.0)
                span = c - j; span[1] = 0.0
                L = np.linalg.norm(span); u = span / L
                t = np.clip(((cap.rest - j) @ u - 0.03) / max(L - 0.03, 1e-6), 0.0, 1.0)     # 0 at 30 mm inside the joint ... 1 at the clavicle head
                ramp = 1.0 - (t * t * (3 - 2 * t))
                above = cap.rest[:, 1] > j[1] - 0.02
                sel = m & above
                uc, sh = cap.bone("UpperChest"), cap.bone(side + "Shoulder")
                moved = W[sel, uc] * s * ramp[sel]
                W[sel, uc] -= moved; W[sel, sh] += moved
            elif kind == "smooth":
                k = int(arg or 8)
                rep, nbrs = _weld_adjacency(cap.rest, cap.tri)
                cols = [cap.bone(("%s%s" % (side, b)) if b in ("UpperArm", "Shoulder") else b) for b in SMOOTH_BONES]
                wm = np.zeros((rep.max() + 1, len(cols))); cnt = np.zeros(rep.max() + 1)
                np.add.at(wm, rep, W[:, cols]); np.add.at(cnt, rep, 1)
                wm /= cnt[:, None]
                inside = np.zeros(rep.max() + 1, bool); inside[rep[m]] = True
                idx = np.where(inside)[0]
                for _ in range(k):
                    nw = wm.copy()
                    for v in idx:
                        nb = list(nbrs[v])
                        if nb:
                            nw[v] = 0.5 * wm[v] + 0.5 * wm[nb].mean(axis=0)
                    wm = nw
                before = W[m][:, cols].sum(axis=1)
                after = wm[rep[m]]
                after *= (before / np.maximum(after.sum(axis=1), 1e-12))[:, None]     # the smoothed bones keep the share they had; other bones untouched
                W[np.ix_(np.where(m)[0], cols)] = after
            else:
                raise SystemExit("unknown scheme part %s" % part)
    W = _limit4(W)
    outside = ~(reg["Left"] | reg["Right"])
    if not np.allclose(W[outside], _limit4(cap.W)[outside], atol=1e-6):
        raise SystemExit("a scheme changed weights outside the declared shoulder regions")
    return W


def render(cap, P, pose, view, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    row = cap.rows[pose]
    key = "%s_%s.png" % (pose, view)
    M = np.array(row["renders_world_to_clip"][key], dtype=np.float64).reshape(4, 4)
    H = np.c_[P, np.ones(len(P))] @ M.T
    ndc = H[:, :3] / H[:, 3:4]
    t = cap.tri
    keep = (np.abs(ndc[t][:, :, :2]) < 1.3).all(axis=(1, 2)) & (H[t][:, :, 3] > 0).all(axis=1)
    t = t[keep]
    nrm, _ = AS._normals(P, t)
    cam = np.linalg.inv(M)
    eye = cam @ np.array([0, 0, -1.0, 1.0]); eye = eye[:3] / eye[3]
    centre = P[t].mean(axis=1)
    view_dir = centre - eye
    facing = np.einsum("ij,ij->i", nrm, view_dir) < 0
    t, nrm = t[facing], nrm[facing]
    light = np.array([0.35, 0.6, 0.7]); light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(np.abs(nrm @ light), 0, 1)
    depth = ndc[t][:, :, 2].mean(axis=1)
    order = np.argsort(-depth)
    polys = ndc[t][:, :, :2][order]
    fig = plt.figure(figsize=(3.8, 3.1), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.axis("off")
    col = np.c_[0.62 * shade[order], 0.52 * shade[order], 0.80 * shade[order]]
    ax.add_collection(PolyCollection(polys, facecolors=col, edgecolors="none"))
    ax.text(-0.97, 0.92, title, fontsize=7)
    fig.savefig(path); plt.close(fig)


def run(capture, out, schemes, do_render=False):
    cap = Capture(capture)
    reg = regions(cap)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    poses = [p for p in cap.rows if p not in ("rest",) and (cap.d / "dump" / ("%s_r0_bonemats.f32" % p)).is_file()]
    res = {"schema": "af-arm-weight-prediction/1", "capture": str(cap.d), "scope": "OFFLINE PREDICTION: weights changed in memory only; nothing applied to the avatar",
           "predictor": "linear-blend skinning from the dumped bindposes and bone matrices (qualified against Unity BakeMesh: max 0.0003 mm on arm-motion-v2)", "region_m": REGION_M,
           "region_vertices": {s: int(m.sum()) for s, m in reg.items()}, "schemes": {}}
    for spec in schemes:
        W = scheme(cap, spec, reg)
        piv = sum(float(x.partition(":")[2] or 0) for x in spec.split("+") if x.startswith("pivot"))
        pos = {p: cap.skin_fast(W, p, piv) for p in poses + ["rest"]}
        surf = AS.analyse(cap.d, 0, positions=pos)
        changed = np.abs(W - _limit4(cap.W)).max(axis=1) > 1e-6
        res["schemes"][spec] = {"vertices_changed": int(changed.sum()),
                                "bind_move_mm": round(float(np.linalg.norm(pos["bind"] - cap.skin_fast(cap.W, "bind"), axis=1).max()) * 1000, 3) if "bind" in pos else None,
                                "rest_move_mm": round(float(np.linalg.norm(pos["rest"] - cap.rest, axis=1).max()) * 1000, 3),
                                "surface": {side: {p: v for p, v in surf["sides"][side]["poses"].items()} for side in ("Left", "Right")}}
        if do_render:
            tag = spec.replace(":", "").replace("+", "_")
            for p in RENDER_POSES:
                for v in RENDER_VIEWS:
                    if "%s_%s.png" % (p, v) in (cap.rows[p].get("renders_world_to_clip") or {}):
                        render(cap, pos[p], p, v, out / ("%s__%s_%s.png" % (tag, p, v)), "%s  %s  %s" % (spec, p, v))
    (out / "prediction.json").write_text(json.dumps(res, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("capture"); ap.add_argument("--out", required=True); ap.add_argument("--scheme", action="append", default=[]); ap.add_argument("--render", action="store_true")
    a = ap.parse_args(argv)
    run(a.capture, a.out, a.scheme or ["baseline"], a.render)
    print(Path(a.out) / "prediction.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
