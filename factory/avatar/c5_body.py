"""BASE-v1 candidate 5, step 2 (pure numpy/scipy, no Blender): the PRODUCTION BODY from ONE clean template, retargeted to Lord Z's skeleton, subdivided once, cut under the jaw and wrapped onto the step-1 reference.

No welds, lofts or zipper joins: every vertex below the neck comes from the template; the only open boundary is the neck ring.  The template has five digits per hand but no Ring bone (the ring finger hangs on Hand/LowerArm), so a
synthetic Ring chain is derived from Middle and Little and the ring finger vertices are re-weighted to it before retargeting.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

DIGITS = ("Thumb", "Index", "Middle", "Little")
LZ_SEG = ("Proximal", "Intermediate", "Distal")


def launch_gate(compat_metrics, repo_root=None):
    """Director 2026-10-14: no sub-candidate is generated unless the mission check passes (live DAG + lineage) AND the pre-writer compatibility gate passes on the retargeted template."""
    from pathlib import Path
    from factory.avatar import c5_compat, mission_check
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    mission_check.require_launchable(root, {"milestone": "AF-R15", "lineage": "lord-z-full-rebuild-v1", "task_ids": [], "chronicle_seq_order": None})
    problems = c5_compat.compat_problems(compat_metrics)
    if problems:
        raise RuntimeError("COMPATIBILITY GATE REFUSED (no sub-candidate generated): " + "; ".join(problems))


def load_template(npz_path, skel_path):
    z = np.load(npz_path, allow_pickle=False)
    V, W, bones, flat, flen = z["V"].astype(float), z["W"].astype(float), [str(b) for b in z["bones"]], z["F"], z["face_len"]
    faces, k = [], 0
    for n in flen:
        faces.append([int(x) for x in flat[k:k + n]])
        k += n
    skel = json.load(open(skel_path))["bones"]
    return V, W, bones, faces, skel, z["head_verts"].astype(int)


def add_ring_chain(V, W, bones, skel, side):
    """Synthetic Ring1-3.<side> bones halfway between Middle and Little; re-weight the ring finger's vertices (found geometrically between the Middle and Little axes) to them.  Returns (W2, bones2, skel2, n_ring_verts)."""
    s = "." + side
    skel2 = {k: dict(v) for k, v in skel.items()}
    for i in (1, 2, 3):
        m, l = skel[f"Middle{i}{s}"], skel[f"Little{i}{s}"]
        skel2[f"Ring{i}{s}"] = {"head": ((np.array(m["head"]) + np.array(l["head"])) / 2).tolist(), "tail": ((np.array(m["tail"]) + np.array(l["tail"])) / 2).tolist(), "parent": "Hand" + s}
    bones2 = bones + [f"Ring{i}{s}" for i in (1, 2, 3)]
    W2 = np.hstack([W, np.zeros((len(W), 3))])
    base = np.array(skel2["Ring1" + s]["head"])
    mid_h, mid_t = np.array(skel["Middle3" + s]["head"]), np.array(skel["Middle3" + s]["tail"])
    axis = np.array(skel["Middle3" + s]["tail"]) - np.array(skel["Middle1" + s]["head"])
    axis /= np.linalg.norm(axis)
    ring_pts = [np.array(skel2[f"Ring{i}{s}"][k]) for i in (1, 2, 3) for k in ("head", "tail")]
    ring_axis = np.array(skel2["Ring3" + s]["tail"]) - np.array(skel2["Ring1" + s]["head"])
    L = np.linalg.norm(ring_axis)
    ring_axis /= L
    q = V - base
    along = q @ ring_axis
    lat = np.linalg.norm(q - np.outer(along, ring_axis), axis=1)
    # lateral distance to the Middle and Little axes: the ring finger is the nearer-to-Ring points between them
    def lat_to(chain_a, chain_b):
        a, b = np.array(skel[chain_a]["head"]), np.array(skel[chain_b]["tail"])
        d = (b - a) / np.linalg.norm(b - a)
        r = V - a
        return np.linalg.norm(r - np.outer(r @ d, d), axis=1)
    dm, dl = lat_to("Middle1" + s, "Middle3" + s), lat_to("Little1" + s, "Little3" + s)
    hand_like = (W[:, [bones.index(n) for n in bones if n.endswith(s) and n.split(".")[0] in ("Hand", "LowerArm", "Middle1", "Middle2", "Middle3", "Little1", "Little2", "Little3")]].sum(1) > 0.3)
    sel = hand_like & (along > -0.012) & (along < L * 1.06) & (lat < 0.0105) & (lat < dm) & (lat < dl)
    seg = np.clip(np.floor(np.clip(along, 0, L * 0.9999) / (L / 3)), 0, 2).astype(int)
    W2[sel] = 0.0
    for i in range(3):
        W2[sel & (seg == i), len(bones) + i] = 1.0
    return W2, bones2, skel2, int(sel.sum())


def refine_bones(ref_V, target, radii, iters=4, slabs=6):
    """Geometry-driven skeleton: for each named target bone, pull its head/tail onto the centre line of the reference geometry around it (mean of slab centroids within `radii[name]` of the bone segment, line-fitted), keeping
    the bone's extent along its own axis.  The rig's joints were placed for skinning, not at the centre of the surface (the arm rig is known to sit low), so the retarget is driven by the surface itself."""
    tree = cKDTree(ref_V)
    out = {k: {"head": np.array(v["head"], float), "tail": np.array(v["tail"], float)} for k, v in target.items()}
    moved = {}
    for name, rad in radii.items():
        if name not in out:
            continue
        h0, t0 = out[name]["head"].copy(), out[name]["tail"].copy()
        for _ in range(iters):
            h, t = out[name]["head"], out[name]["tail"]
            ax = t - h
            L = np.linalg.norm(ax)
            ax /= L
            samples = h + np.outer(np.linspace(0, 1, slabs * 3), t - h)
            idx = sorted({i for lst in tree.query_ball_point(samples, rad) for i in lst})
            if len(idx) < 30:
                break
            P = ref_V[idx]
            u = (P - h) @ ax
            keep = (u > -0.15 * L) & (u < 1.15 * L)
            P, u = P[keep], u[keep]
            cents, us = [], []
            for a in range(slabs):
                m = (u >= L * a / slabs) & (u < L * (a + 1) / slabs)
                if m.sum() >= 8:
                    cents.append(P[m].mean(0))
                    us.append(u[m].mean())
            if len(cents) < 3:
                break
            C = np.array(cents)
            c0 = C.mean(0)
            d = np.linalg.svd(C - c0)[2][0]
            if d @ ax < 0:
                d = -d
            # re-centre the bone on the fitted line, keeping its length and the along-axis position of its midpoint
            mid = (h + t) / 2
            mid_new = c0 + d * ((mid - c0) @ d)
            out[name] = {"head": mid_new - d * L / 2, "tail": mid_new + d * L / 2}
        moved[name] = round(float(np.linalg.norm(out[name]["head"] - h0) * 1000), 1)
    return out, moved


def retarget(V, W, bones, tskel, target):
    """Per-bone anisotropic transform blended by the template weights (same method as base_v1_common.retarget); the bone map includes the finger chains."""
    name = {"Hips": "Hips", "Spine": "Spine", "Chest": "Chest", "UpperChest": "UpperChest", "Neck": "Neck", "Head": "Head"}
    for s, side in ((".L", "Left"), (".R", "Right")):
        name.update({f"Shoulder{s}": f"{side}Shoulder", f"UpperArm{s}": f"{side}UpperArm", f"LowerArm{s}": f"{side}LowerArm", f"Hand{s}": f"{side}Hand", f"UpperLeg{s}": f"{side}UpperLeg",
                     f"LowerLeg{s}": f"{side}LowerLeg", f"Foot{s}": f"{side}Foot", f"Toe{s}": f"{side}Toes"})
        for d in DIGITS + ("Ring",):
            for i, seg in enumerate(LZ_SEG, 1):
                name[f"{d}{i}{s}"] = f"{side}{d}{seg}"
    out, wsum = np.zeros_like(V), np.zeros(len(V))
    for bi, b in enumerate(bones):
        t = name.get(b)
        if t is None or t not in target or b not in tskel:
            continue
        th, tt = np.array(tskel[b]["head"], float), np.array(tskel[b]["tail"], float)
        gh, gt = np.array(target[t]["head"], float), np.array(target[t]["tail"], float)
        tl, gl = np.linalg.norm(tt - th), np.linalg.norm(gt - gh)
        if tl < 1e-6 or gl < 1e-6:
            continue
        ta, ga = (tt - th) / tl, (gt - gh) / gl
        R = _rot_between(ta, ga)
        sl = gl / tl
        sat = min(max(sl, 0.85), 1.30)
        w = W[:, bi]
        sel = w > 1e-6
        q = V[sel] - th
        along = np.outer(q @ ta, ta)
        q2 = along * sl + (q - along) * sat
        out[sel] += w[sel, None] * (gh + q2 @ R.T)
        wsum[sel] += w[sel]
    miss = wsum < 1e-6
    out[~miss] /= wsum[~miss, None]
    out[miss] = V[miss]
    return out


def _rot_between(a, b):
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))


def catmull_clark(V, faces, extra=None):
    """One Catmull-Clark step on a quad/tri/n-gon mesh (closed OR open: boundary edges take the midpoint, boundary vertices the (6V + a + b)/8 rule).  `extra` (n, k) per-vertex attributes (weights) are carried by the same
    averaging rule.  Returns (V2, faces2, extra2)."""
    nV = len(V)
    E = {}
    for fi, f in enumerate(faces):
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            E.setdefault((min(a, b), max(a, b)), []).append(fi)
    A = V if extra is None else np.hstack([V, extra])
    FP = np.array([A[f].mean(0) for f in faces])
    keys = list(E)
    eid = {k: nV + len(faces) + i for i, k in enumerate(keys)}
    EP = np.array([((A[a] + A[b] + FP[E[(a, b)][0]] + FP[E[(a, b)][1]]) / 4.0) if len(E[(a, b)]) == 2 else (A[a] + A[b]) / 2.0 for a, b in keys])
    vf = [[] for _ in range(nV)]
    ve = [[] for _ in range(nV)]
    for fi, f in enumerate(faces):
        for v in f:
            vf[v].append(fi)
    for (a, b) in keys:
        ve[a].append((a, b))
        ve[b].append((a, b))
    NV = np.zeros_like(A)
    for v in range(nV):
        bnd = [e for e in ve[v] if len(E[e]) == 1]
        if len(bnd) == 2:
            nb = [e[0] if e[1] == v else e[1] for e in bnd]
            NV[v] = (6.0 * A[v] + A[nb[0]] + A[nb[1]]) / 8.0
            continue
        n = len(vf[v])
        Fm = FP[vf[v]].mean(0)
        Rm = np.array([(A[a] + A[b]) / 2 for a, b in ve[v]]).mean(0)
        NV[v] = (Fm + 2 * Rm + (n - 3) * A[v]) / n
    allp = np.vstack([NV, FP, EP])
    new = []
    for fi, f in enumerate(faces):
        m = len(f)
        for i in range(m):
            a, b, c = f[i], f[(i + 1) % m], f[(i - 1) % m]
            new.append([a, eid[(min(a, b), max(a, b))], nV + fi, eid[(min(a, c), max(a, c))]])
    V2 = allp[:, :3]
    return V2, new, (allp[:, 3:] if extra is not None else None)


def cut_faces(V, faces, extra, remove_vertex_mask):
    """Delete every face touching a removed vertex, drop unreferenced vertices.  Returns (V, faces, extra, old_index_of_new)."""
    keep = [f for f in faces if not any(remove_vertex_mask[v] for v in f)]
    used = np.unique(np.array([v for f in keep for v in f]))
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    return V[used], [[int(remap[v]) for v in f] for f in keep], (None if extra is None else extra[used]), used


def vertex_normals(V, faces):
    N = np.zeros_like(V)
    for f in faces:
        p = V[f]
        n = np.cross(p[1] - p[0], p[2] - p[0]) if len(f) == 3 else np.cross(p[2] - p[0], p[3] - p[1])
        for v in f:
            N[v] += n
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def adjacency(n, faces):
    nb = [set() for _ in range(n)]
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            nb[a].add(b)
            nb[b].add(a)
    return [np.array(sorted(s), int) for s in nb]


class Reference:
    def __init__(self, V, flat, flen):
        self.V = V.astype(float)
        faces, k = [], 0
        for n in flen:
            faces.append([int(x) for x in flat[k:k + n]])
            k += n
        self.faces = faces
        self.N = vertex_normals(self.V, faces)
        self.tree = cKDTree(self.V)

    def nearest(self, P):
        """Point-to-plane projection onto the reference at its nearest vertex (2 mm spacing: error well under 0.1 mm).  Returns (projected points, signed distance, nearest vertex index)."""
        d, i = self.tree.query(P)
        n = self.N[i]
        s = np.einsum("ij,ij->i", P - self.V[i], n)
        return P - n * s[:, None], s, i


def wrap(V, faces, ref: Reference, fixed_mask, passes=40, alpha=0.6, lam=0.35, max_step=0.004):
    """Iterative surface wrap: nearest-point projection (step-limited) alternated with umbrella smoothing of the displacement, so the template's loops are kept and only their positions go to the reference."""
    nb = adjacency(len(V), faces)
    X = V.copy()
    free = ~fixed_mask
    for it in range(passes):
        P, s, _ = ref.nearest(X)
        step = (P - X) * alpha
        L = np.linalg.norm(step, axis=1, keepdims=True)
        step = step * np.minimum(1.0, max_step / np.maximum(L, 1e-12))
        X[free] += step[free]
        sm = np.array([X[a].mean(0) if len(a) else X[i] for i, a in enumerate(nb)])
        l_ = lam * (1.0 - it / passes)
        X[free] += (sm - X)[free] * l_
    return X


def sha256_arrays(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
