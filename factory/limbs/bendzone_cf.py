"""K2 counterfactuals on the host skinner: weights-only re-split and joint move.

Both keep the MESH fixed and are host-side only (no Blender). Rest-pose
skinning is the identity in every one of them; ``rest_identity`` measures it.
"""
from __future__ import annotations

import numpy as np

from factory.limbs import bendzone as bz


def bone_names(side):
    return {"U": side + "UpperArm", "Z": "Z%sLowerArmTwist" % side, "Z1": "Z%sLowerArmTwist1" % side,
            "L": side + "LowerArm", "H": side + "Hand"}


def subtree_bones(rest, side):
    """Bones that ride the LowerArm: LowerArm, its helpers and the hand chain."""
    words = ("LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
    out = []
    for n in rest:
        if n.endswith("TwistUp"):
            continue
        if n.startswith("Z" + side + "LowerArmTwist") or n.startswith(tuple(side + w for w in words)):
            out.append(n)
    return out


def rest_inverses(rest):
    return {n: np.linalg.inv(M) for n, M in rest.items()}


def deform_rows(co_m, W, cols, worlds, rest_inv):
    """sum_b w_b (worlds_b rest_b^-1) v over the given rows (metres)."""
    V = np.c_[co_m, np.ones(len(co_m))]
    out = np.zeros((len(co_m), 3))
    for j, n in enumerate(cols):
        w = W[:, j]
        if not np.any(w):
            continue
        M = worlds[n] @ rest_inv[n]
        out += w[:, None] * (V @ M.T)[:, :3]
    return out


def move_joint(worlds, rest, side, d_mm):
    """JOINT-MOVE counterfactual: the LowerArm head and everything below
    (helpers, hand chain) translated rigidly by d_mm along the UpperArm->
    LowerArm bind axis in the REST pose, keeping every local joint rotation.
    Returns (worlds', rest'): every subtree bone's rest matrix is translated
    by d a; its posed matrix by the UpperArm-carried d a, so rest-pose skinning
    is the identity and the elbow pivots about the moved head."""
    n = bone_names(side)
    a = rest[n["L"]][:3, 3] - rest[n["U"]][:3, 3]
    a = a / np.linalg.norm(a)
    d = a * (d_mm / 1000.0)
    def nrm(M):                       # exported bone matrices are only orthonormal to ~1e-8: use the nearest rotation
        u, _, vt = np.linalg.svd(M[:3, :3])
        return u @ vt

    Ru = nrm(worlds[n["U"]]) @ nrm(rest[n["U"]]).T
    dn = Ru @ d
    w2, r2 = dict(worlds), dict(rest)
    for b in subtree_bones(rest, side):
        T = np.eye(4)
        T[:3, 3] = dn
        w2[b] = T @ worlds[b]
        T0 = np.eye(4)
        T0[:3, 3] = d
        r2[b] = T0 @ rest[b]
    return w2, r2


class Profiles:
    """Today's weight rule as functions of the arc station for ONE mesh: the
    proximal (UpperArm) share of the UpperArm + forearm-chain mass, and the
    chain's internal composition (helper, node, LowerArm), from ring means of
    the vertices whose mass is >= 0.5 (>= 0.3 chain mass for the composition)."""

    def __init__(self, st, mesh="body"):
        n = st.names
        sk, s = (st.body, st.s) if mesh == "body" else (st.cuff, st.cs)
        mask = st.arm_mask if mesh == "body" else np.ones(len(s), bool)
        M = sum(sk.col(n[k]) for k in ("U", "Z", "Z1", "L"))
        self.pU = sk.col(n["U"]) / np.maximum(M, 1e-9)
        cm = sum(sk.col(n[k]) for k in ("Z", "Z1", "L"))
        self.comp = np.stack([sk.col(n[k]) / np.maximum(cm, 1e-9) for k in ("Z", "Z1", "L")], axis=1)
        hi = st.s_end + 12.0
        cen, mem = bz.bin_members(s, mask & (M > 0.5), 0.0, hi, half=4.0)
        pu = np.array([self.pU[m].mean() if len(m) >= 2 else np.nan for m in mem])
        self.pu_fn = bz.profile_interp(cen, pu)
        self.centres, self.pu_bins = cen, pu
        cen2, mem2 = bz.bin_members(s, mask & (cm > 0.3), 0.0, hi, half=6.0)
        comp = np.array([self.comp[m].mean(axis=0) if len(m) >= 2 else [np.nan] * 3 for m in mem2])
        self.comp_fns = [bz.profile_interp(cen2, comp[:, k]) for k in range(3)]

    def comp_at(self, s):
        C = np.stack([f(s) for f in self.comp_fns], axis=1)
        C = np.clip(C, 0.0, None)
        return C / np.maximum(C.sum(axis=1, keepdims=True), 1e-9)


def _mesh(st, mesh):
    return (st.body, st.s) if mesh == "body" else (st.cuff, st.cs)


def weights_resplit(st, mesh, prof, c, length, kind="smoothstep"):
    """Counterfactual (a): UpperArm / forearm-chain mass re-split by a smooth
    partition of unity of width ``length`` centred on arc station ``c``."""
    sk, s = _mesh(st, mesh)
    n = st.names
    chain = [k for k in (n["Z"], n["Z1"], n["L"]) if k in sk.cols]
    idx = {n["Z"]: 0, n["Z1"]: 1, n["L"]: 2}
    sel = [idx[k] for k in chain]
    return bz.resplit(sk.W, sk.cols, s, n["U"], chain, c, length,
                      lambda x: prof.comp_at(x)[:, sel] / np.maximum(prof.comp_at(x)[:, sel].sum(axis=1, keepdims=True), 1e-9),
                      kind, p_today=prof.pu_fn(s))


def weights_shifted(st, mesh, prof, d_mm):
    """Counterfactual (b) weights: today's rule re-centred on the moved joint
    (delta form: today's per-vertex proximal share and chain composition plus
    the change of the RULE between station s and s - d; exact identity at
    d = 0, per-vertex deviations kept, totals kept)."""
    sk, s = _mesh(st, mesh)
    n = st.names
    W = np.array(sk.W)
    cols = sk.cols
    ip = cols.index(n["U"])
    names = [k for k in ("Z", "Z1", "L") if n[k] in cols]
    ic = [cols.index(n[k]) for k in names]
    sel = [("Z", "Z1", "L").index(k) for k in names]
    M = W[:, ip] + W[:, ic].sum(axis=1)
    cm = W[:, ic].sum(axis=1)
    p_now = np.where(M > 1e-9, W[:, ip] / np.maximum(M, 1e-9), 1.0)
    p_new = np.clip(p_now + (prof.pu_fn(s - d_mm) - prof.pu_fn(s)), 0.0, 1.0)
    c0 = prof.comp_at(s)[:, sel]
    c1 = prof.comp_at(s - d_mm)[:, sel]
    own = np.where(cm[:, None] > 1e-9, W[:, ic] / np.maximum(cm[:, None], 1e-9), np.nan)
    base = np.where(np.isfinite(own), own, c0)
    comp_new = np.clip(base + (c1 - c0), 0.0, None)
    comp_new = comp_new / np.maximum(comp_new.sum(axis=1, keepdims=True), 1e-9)
    W[:, ip] = M * p_new
    for k, i in enumerate(ic):
        W[:, i] = M * (1.0 - p_new) * comp_new[:, k]
    return W
