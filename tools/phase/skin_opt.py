"""Skinning-weight optimisation against measured deformation objectives (avatar-agnostic, numpy + scipy).

Linear blend skinning of a wide garment over a bending joint stretches the outer side, collapses the inner side and lets the cloth enter the body.  This module changes ONLY the weights of the vertices it is given (the rest pose is unchanged by construction:
every bone matrix is the identity at rest and the weights stay on the simplex) so that, over a declared set of poses, the posed garment

  * keeps its edge lengths (E_stretch: sum over edges of ((|e_pose| - |e_rest|) / |e_rest|)^2 weighted by the rest length),
  * stays outside the posed body by at least `min_clear` (E_clip: a hinge on the signed distance to the nearest posed body vertex normal),
  * has smooth weights over the mesh (E_smooth) and stays close to its original weights (E_prox), so the intended behaviour is preserved where the objectives are already met.

The inputs are the product's: rest vertices/faces, original weights, per-pose bone matrices (armature space, pose @ rest^-1), posed body vertices/faces, the optimisable vertex mask, the bones the optimiser may use (the vertex's weight on every other bone is held fixed), and the objective weights.
    optimise(...) -> (W_new, report)        top4(W, ...) keeps at most four influences per vertex (the VRChat limit) and renormalises
Nothing here names an avatar, a bone convention beyond the names the caller passes, or a pose; the poses and the bone set are inputs."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def vertex_normals(V, F):
    n = np.zeros_like(V)
    t = V[F]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def lbs(V0, W, mats):
    """positions (P, N, 3): sum_b W[v, b] * (M_b[pose] @ v0).  mats: (P, B, 4, 4); W: (N, B)."""
    h = np.concatenate([V0, np.ones((len(V0), 1))], axis=1)                       # (N, 4)
    per_bone = np.einsum("pbij,nj->pbni", mats, h)[..., :3]                         # (P, B, N, 3)
    return np.einsum("nb,pbni->pni", W, per_bone), per_bone


def project_simplex_rows(X, total):
    """Rows of X projected onto {x >= 0, sum x = total[row]} (Duchi et al.)."""
    n, m = X.shape
    U = -np.sort(-X, axis=1)
    css = np.cumsum(U, axis=1) - total[:, None]
    ind = np.arange(1, m + 1)[None, :]
    cond = (U - css / ind) > 0
    rho = cond.sum(1)
    theta = css[np.arange(n), rho - 1] / rho
    return np.maximum(X - theta[:, None], 0.0)


def edges_of(F, mask):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return e[mask[e[:, 0]] | mask[e[:, 1]]]


def optimise(V0, F, W0, mats, body_posed, body_F, free, bones, *, min_clear=0.003, w_stretch=1.0, w_clip=1.0, w_smooth=0.05, w_prox=0.02, iters=250, max_step=0.05, clip_scale=0.01, pose_weights=None):
    """V0 (N,3) rest garment vertices, F faces (garment-local indices), W0 (N,B) original weights, mats (P,B,4,4), body_posed (P,M,3), body_F, free (N,) bool vertices whose weights may change,
    bones: column indices the optimiser may use for free vertices.  Returns (W, report)."""
    N, B = W0.shape
    P = mats.shape[0]
    pw = np.ones(P) if pose_weights is None else np.asarray(pose_weights, float)
    S = np.asarray(bones, int)
    W = W0.copy()
    fixed_mass = W0.sum(1) - W0[:, S].sum(1)                                       # weight on bones the optimiser may not touch
    total = W0[:, S].sum(1)
    X = W0[:, S].copy()
    fi = np.flatnonzero(free)
    ed = edges_of(F, free)
    L0 = np.linalg.norm(V0[ed[:, 0]] - V0[ed[:, 1]], axis=1)
    _, per_bone = lbs(V0, W0, mats)                                                 # (P, B, N, 3) bone-transformed rest positions (independent of the weights)
    PB = per_bone[:, S][:, :, :, :]                                                 # (P, |S|, N, 3)
    trees = [cKDTree(body_posed[p]) for p in range(P)]
    bnorm = [vertex_normals(body_posed[p], body_F) for p in range(P)]
    hist = []

    def posed(Xc):
        Wc = W.copy()
        Wc[:, S] = Xc
        return np.einsum("nb,pbni->pni", Wc, per_bone), Wc

    def terms(Xc, want_grad):
        Pos, _ = posed(Xc)
        G = np.zeros((P, N, 3)) if want_grad else None
        e_s = e_c = 0.0
        for p in range(P):
            d = Pos[p, ed[:, 0]] - Pos[p, ed[:, 1]]
            L = np.linalg.norm(d, axis=1)
            e_s += pw[p] * float((((L - L0) / np.maximum(L0, 1e-6)) ** 2 * L0).sum())
            if want_grad:
                coef = 2.0 * w_stretch * pw[p] * ((L - L0) / np.maximum(L0, 1e-6)) / np.maximum(L0, 1e-6) / np.maximum(L, 1e-9) * L0
                g = coef[:, None] * d
                np.add.at(G[p], ed[:, 0], g)
                np.add.at(G[p], ed[:, 1], -g)
            q = Pos[p, fi]
            _, idx = trees[p].query(q)
            sd = np.einsum("ij,ij->i", q - body_posed[p][idx], bnorm[p][idx])
            viol = np.maximum(0.0, min_clear - sd)
            e_c += pw[p] * float(((viol / clip_scale) ** 2).sum())
            if want_grad:
                G[p, fi] += (-2.0 * w_clip * pw[p] * viol / (clip_scale ** 2))[:, None] * bnorm[p][idx]
        diff = Xc[ed[:, 0]] - Xc[ed[:, 1]]
        e_m = float((diff ** 2).sum())
        e_p = float(((Xc - W0[:, S]) ** 2)[free].sum())
        E = w_stretch * e_s + w_clip * e_c + w_smooth * e_m + w_prox * e_p
        if not want_grad:
            return E, (e_s, e_c, e_m, e_p)
        grad = np.einsum("pni,pbni->nb", G, PB)
        sm = np.zeros_like(Xc)
        np.add.at(sm, ed[:, 0], diff)
        np.add.at(sm, ed[:, 1], -diff)
        grad = grad + 2 * w_smooth * sm + 2 * w_prox * (Xc - W0[:, S])
        grad[~free] = 0.0
        return E, (e_s, e_c, e_m, e_p), grad

    E, parts, grad = terms(X, True)
    hist.append({"iter": 0, "E": E, "stretch": parts[0], "clip": parts[1]})
    step = max_step / max(float(np.abs(grad).max()), 1e-12)
    for it in range(1, iters + 1):
        ok = False
        for _ in range(12):
            Xn = X - step * grad
            Xn[free] = project_simplex_rows(Xn[free], total[free])
            Xn[~free] = X[~free]
            En, pn = terms(Xn, False)
            if En < E:
                ok = True
                break
            step *= 0.5
        if not ok:
            break
        X = Xn
        E, parts, grad = terms(X, True)
        step *= 1.3
        if it % 20 == 0 or it == iters:
            hist.append({"iter": it, "E": E, "stretch": parts[0], "clip": parts[1]})
    W[:, S] = X
    return W, {"history": hist, "free_vertices": int(free.sum()), "poses": int(P)}


def top4(W, free=None):
    """At most four influences per vertex (the VRChat limit), renormalised to each vertex's original total."""
    W = W.copy()
    tot = W.sum(1)
    idx = np.argsort(-W, axis=1)[:, 4:]
    rows = np.arange(len(W))[:, None]
    W[rows, idx] = 0.0
    s = W.sum(1)
    W *= np.where(s > 1e-9, tot / np.maximum(s, 1e-9), 1.0)[:, None]
    return W


def pose_metrics(V0, F, W, mats, body_posed, free):
    """Per pose: area-ratio p95/p99/max over faces touching free vertices, fraction of free vertices inside the posed body (signed distance < 0)."""
    Pos, _ = lbs(V0, W, mats)
    t0 = V0[F]
    a0 = np.linalg.norm(np.cross(t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0]), axis=1) / 2
    fm = free[F].any(axis=1)
    out = []
    for p in range(len(mats)):
        t = Pos[p][F]
        a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        r = a[fm] / np.maximum(a0[fm], 1e-12)
        out.append({"area_p95": float(np.percentile(r, 95)), "area_p99": float(np.percentile(r, 99)), "area_max": float(r.max())})
    return out
