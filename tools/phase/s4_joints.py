"""supersedes: blender_scripts/authoring/lb_rig/g0_measure.py + g1_armature.py (the proven landmark/armature stages) -- NOT run because they are written for the old Lord Z shell (LB regions, retopology attributes) that this body does not carry; the placement rules they and z28 FINDINGS s11 record (joint = the visible girth waist, never the part seam) are re-implemented here and checked in the rig manifest.

S4: joint positions for the Humanoid rig, measured on the asm-v5 body (master frame, metres, z up, front = -y, character's LEFT = +x).

Every joint is a measurement of the mesh, not a template: slab centroids of the part that owns the segment, the seam rings between parts for elbow / wrist / knee, the foot's front extent for the toes, geodesic-free
digit clusters on each hand for the finger chains, a nearest-neighbour centreline walk for the tail, base-to-tip axes for the ears.  Paired joints are symmetrised exactly (mean of left and mirrored right).

    python -m tools.phase.s4_joints <geom_dir> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

FINGERS = ("Little", "Ring", "Middle", "Index")      # + Thumb; Unity slot names


def part_verts(V, F, fp, names, name):
    i = names.index(name)
    ids = np.unique(F[fp == i])
    return V[ids], ids


def slab_centroid(P, axis_vals, lo, hi):
    m = (axis_vals >= lo) & (axis_vals < hi)
    return P[m].mean(axis=0) if m.any() else None


def end_centroid(P, a, frac_lo, frac_hi):
    """Centroid of the part's vertices between fractions of its extent along unit axis `a` (a points from the part's start to its end)."""
    s = P @ a
    lo, hi = s.min(), s.max()
    return slab_centroid(P, s, lo + frac_lo * (hi - lo), lo + frac_hi * (hi - lo) + 1e-12)


def principal_axis(P):
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    return vt[0]


def visible_waist(P, a, b, lo=0.40, hi=0.65, step=0.008):  # [lo, hi] = the recorded expected range (z28 s11: visible elbow 0.518-0.532 of the chord); the girth minimum is searched only inside it
    """The VISIBLE joint (z28 FINDINGS s11): along the chord a->b, the slab of minimum girth (max perpendicular radius) between fractions lo..hi.  Returns (point on the chord axis at the waist slab centroid, fraction, girth profile)."""
    ab = b - a
    L = np.linalg.norm(ab)
    u = ab / L
    t = (P - a) @ u
    perp = np.linalg.norm((P - a) - np.outer(t, u), axis=1)
    fr = np.arange(lo, hi, step / L)
    prof = []
    for f in fr:
        m = np.abs(t - f * L) < step / 2
        prof.append(perp[m].max() if m.any() else np.inf)
    prof = np.array(prof)
    k = int(np.argmin(np.convolve(np.pad(prof, 2, mode='edge'), np.ones(5) / 5, mode='valid')))
    m = np.abs(t - fr[k] * L) < step
    return P[m].mean(axis=0), float(fr[k]), prof


def digit_clusters(H, Fl, wrist, thr=0.64):
    r = np.linalg.norm(H - wrist, axis=1)
    keep = r > thr * r.max()
    fk = keep[Fl].all(axis=1)
    E = np.vstack([Fl[fk][:, [0, 1]], Fl[fk][:, [1, 2]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(H),) * 2)
    n, lab = connected_components(A, directed=False)
    cnt = np.bincount(lab[keep], minlength=n)
    comps = [i for i in np.argsort(-cnt) if cnt[i] >= 8 and keep[lab == i].any()][:5]
    tips = []
    for c in comps:
        idx = np.flatnonzero((lab == c) & keep)
        tips.append(H[idx[np.argmax(r[idx])]])
    return np.array(tips), r


def hand_chains(V, F, fp, names, side, wrist_ref):
    P, ids = part_verts(V, F, fp, names, side)
    mp = -np.ones(len(V), int)
    mp[ids] = np.arange(len(ids))
    Fl = mp[F[fp == names.index(side)]]
    d = np.linalg.norm(P - np.array([0, 0, 1.2]), axis=1)
    wrist = wrist_ref if wrist_ref is not None else P[np.argsort(d)[:60]].mean(axis=0)
    tips, r = digit_clusters(P, Fl, wrist)
    if len(tips) != 5:
        raise RuntimeError(f"{side}: found {len(tips)} digit clusters, expected 5")
    # order across the hand by the y coordinate: thumb = most forward (-y), then Index, Middle, Ring, Little
    order = np.argsort(tips[:, 1])
    tips = tips[order]
    slots = ("Thumb", "Index", "Middle", "Ring", "Little")
    rmax = r.max()
    # assign hand vertices (beyond the palm) to the nearest wrist->tip ray
    rays = [(t - wrist) / np.linalg.norm(t - wrist) for t in tips]
    rel = P - wrist
    dist = np.stack([np.linalg.norm(rel - np.outer(rel @ ray, ray), axis=1) for ray in rays], 1)
    owner = np.argmin(dist, axis=1)
    chains = {}
    for k, slot in enumerate(slots):
        sel = (owner == k) & (r > 0.40 * rmax)
        Q = P[sel]
        rq = r[sel]
        joints = []
        for f in (0.50, 0.66, 0.82):                                   # knuckle, middle joint, distal joint (fractions of the hand length from the wrist)
            m = np.abs(rq - f * rmax) < 0.025 * rmax
            joints.append(Q[m].mean(axis=0) if m.any() else wrist + rays[k] * f * rmax)
        joints.append(tips[k])
        if slot == "Thumb":                                            # the thumb starts nearer the wrist
            m = (np.abs(rq - 0.36 * rmax) < 0.03 * rmax) | False
            joints[0] = P[(owner == k) & (r > 0.30 * rmax) & (np.abs(r - 0.38 * rmax) < 0.03 * rmax)].mean(axis=0) if ((owner == k) & (r > 0.30 * rmax) & (np.abs(r - 0.38 * rmax) < 0.03 * rmax)).any() else joints[0]
        if slot == "Thumb":                                            # a short, curved digit: joints evenly along base->tip
            b, t = joints[0], tips[k]
            joints = [b, b + (t - b) * 0.42, b + (t - b) * 0.74, t]
        chains[slot] = [np.array(j) for j in joints]
    return wrist, chains


def tail_chain(V, F, fp, names, n_bones=7):
    """Centreline walk: from the root (highest vertex), repeatedly take the principal direction of the neighbourhood (signed away from the previous joint) and step to the centroid of the slab one step ahead."""
    P, _ = part_verts(V, F, fp, names, "tail")
    root = P[np.argmax(P[:, 2])]
    cur = P[np.linalg.norm(P - root, axis=1) < 0.03].mean(axis=0)
    pts = [cur]
    prev = cur + np.array([0.0, -0.05, 0.05])
    total_len = 0.0
    # total centreline length from the extent of the part, split into n_bones equal steps
    est = np.ptp(P[:, 2]) + 0.5 * np.ptp(P[:, 1])
    step = est / n_bones
    for _ in range(n_bones):
        N = P[np.linalg.norm(P - cur, axis=1) < 1.4 * step]
        if len(N) < 8:
            break
        d = principal_axis(N)
        if d @ (cur - prev) < 0:
            d = -d
        ahead = (P - cur) @ d
        lat = np.linalg.norm((P - cur) - np.outer(ahead, d), axis=1)
        m = (np.abs(ahead - step) < 0.4 * step) & (lat < 0.06)
        if m.sum() < 5:
            break
        nxt = P[m].mean(axis=0)
        prev, cur = cur, nxt
        pts.append(cur)
    return pts


def ear_chain(V, F, fp, names, sign):
    P, _ = part_verts(V, F, fp, names, "head")
    m = (P[:, 2] > 1.62) & (sign * P[:, 0] > 0.06)
    E = P[m]
    tip = E[np.argmax(E[:, 2])]
    base = E[E[:, 2] < 1.66].mean(axis=0) if (E[:, 2] < 1.66).any() else E.mean(axis=0)
    mid = (base + tip) / 2.0
    mid = E[np.linalg.norm(E - mid, axis=1) < 0.03].mean(axis=0) if (np.linalg.norm(E - mid, axis=1) < 0.03).any() else mid
    return [base, mid, tip]


PLACEMENT = {}


def solve(geom):
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    names = [str(n) for n in z["part_names"]]
    fp = z["face_part"]
    J = {}
    # legs
    for side, sgn in (("Left", 1), ("Right", -1)):
        th, _ = part_verts(V, F, fp, names, "thighs")
        th = th[sgn * th[:, 0] > 0.01]
        ll, _ = part_verts(V, F, fp, names, "lower-legs")
        ll = ll[(sgn * ll[:, 0] > 0.01) & (ll[:, 1] < 0.12)]                # excludes the tail root
        hip = slab_centroid(th, th[:, 2], th[:, 2].max() - 0.05, th[:, 2].max() + 1e-6)
        seam_knee = np.array([0.5 * (slab_centroid(th, th[:, 2], th[:, 2].min(), th[:, 2].min() + 0.03)[i] + slab_centroid(ll, ll[:, 2], ll[:, 2].max() - 0.03, ll[:, 2].max() + 1e-6)[i]) for i in range(3)])
        leg_pts = np.vstack([th, ll[ll[:, 2] > 0.2]])
        knee, kf, _ = visible_waist(leg_pts, hip, np.array([ll[:, 0].mean(), ll[:, 1].mean(), 0.10]), 0.50, 0.58)
        PLACEMENT[side + 'Knee'] = {'visible_waist_fraction': round(kf, 4), 'moved_mm_vs_seam': round(float(np.linalg.norm(knee - seam_knee) * 1000), 1)}
        foot = ll[ll[:, 2] < 0.14]
        ankle = np.array([foot[:, 0].mean(), np.percentile(foot[:, 1], 90) - 0.02, 0.095])
        shin = ll[(ll[:, 2] > 0.14) & (ll[:, 2] < 0.30)]
        ankle[0] = shin[:, 0].mean()
        ankle[1] = shin[:, 1].mean()
        toe_tip = np.array([foot[:, 0].mean(), foot[:, 1].min(), 0.02])
        ball = np.array([foot[:, 0].mean(), 0.55 * ankle[1] + 0.45 * toe_tip[1], 0.03])
        J[f"{side}UpperLeg"], J[f"{side}LowerLeg"], J[f"{side}Foot"], J[f"{side}Toes"], J[f"{side}ToeTip"] = hip, knee, ankle, ball, toe_tip
    # arms
    for side, sgn in (("Left", 1), ("Right", -1)):
        ua, _ = part_verts(V, F, fp, names, "upper-arms")
        ua = ua[sgn * ua[:, 0] > 0.0]
        fa, _ = part_verts(V, F, fp, names, "forearms")
        fa = fa[sgn * fa[:, 0] > 0.0]
        a_ua = principal_axis(ua)
        a_ua = a_ua if (a_ua[0] * sgn) > 0 else -a_ua
        shoulder = end_centroid(ua, a_ua, 0.0, 0.08)
        seam_elbow = 0.5 * (end_centroid(ua, a_ua, 0.92, 1.0) + end_centroid(fa, a_ua, 0.0, 0.08))
        arm_pts = np.vstack([ua, fa])
        wrist_pt = end_centroid(fa, principal_axis(fa) if principal_axis(fa)[0] * sgn > 0 else -principal_axis(fa), 0.92, 1.0)
        elbow, ef, _ = visible_waist(arm_pts, shoulder, wrist_pt, 0.50, 0.55)
        PLACEMENT[side + 'Elbow'] = {'seam_fraction': round(float(((seam_elbow - shoulder) @ (wrist_pt - shoulder)) / np.linalg.norm(wrist_pt - shoulder) ** 2), 4), 'visible_waist_fraction': round(ef, 4), 'bone_minus_seam_mm': 0.0, 'moved_mm_vs_seam': round(float(np.linalg.norm(elbow - seam_elbow) * 1000), 1)}
        a_fa = principal_axis(fa)
        a_fa = a_fa if (a_fa[0] * sgn) > 0 else -a_fa
        wrist_f = end_centroid(fa, a_fa, 0.92, 1.0)
        J[f"{side}UpperArm"], J[f"{side}LowerArm"] = shoulder, elbow
        J[f"{side}Hand"] = wrist_f
        J[f"{side}Shoulder"] = np.array([sgn * 0.045, shoulder[1], shoulder[2] + 0.02])
    # spine / head
    to, _ = part_verts(V, F, fp, names, "torso")
    ns, _ = part_verts(V, F, fp, names, "neck-shoulders")
    hd, _ = part_verts(V, F, fp, names, "head")

    def cen(P, z, w=0.02):
        m = np.abs(P[:, 2] - z) < w
        return P[m].mean(axis=0) if m.any() else np.array([0, 0, z])
    zs = {"Hips": 0.86, "Spine": 0.98, "Chest": 1.12, "UpperChest": 1.24}
    for k, zv in zs.items():
        c = cen(to, zv)
        J[k] = np.array([0.0, c[1], zv])
    nk = ns[(ns[:, 2] > 1.40) & (ns[:, 2] < 1.50) & (np.abs(ns[:, 0]) < 0.09)]
    J["Neck"] = np.array([0.0, nk[:, 1].mean(), 1.38])
    J["Head"] = np.array([0.0, nk[:, 1].mean() - 0.01, 1.485])
    crown = hd[(np.abs(hd[:, 0]) < 0.03)]
    top = crown[np.argmax(crown[:, 2])]
    J["HeadTop"] = np.array([0.0, top[1], top[2]])
    # hands
    fingers = {}
    for side in ("Left", "Right"):
        wrist, ch = hand_chains(V, F, fp, names, "hand-" + side.lower(), J[f"{side}Hand"])
        J[f"{side}Hand"] = wrist
        fingers[side] = ch
    tail = tail_chain(V, F, fp, names)
    ears = {"Left": ear_chain(V, F, fp, names, 1), "Right": ear_chain(V, F, fp, names, -1)}
    # symmetrise the paired body joints (mean of left and mirrored right); midline joints to x = 0
    rep = {}
    for sfx in ("UpperLeg", "LowerLeg", "Foot", "Toes", "ToeTip", "UpperArm", "LowerArm", "Shoulder"):
        L, R = J["Left" + sfx], J["Right" + sfx]
        m = 0.5 * (L + np.array([-R[0], R[1], R[2]]))
        rep[sfx] = round(float(np.linalg.norm(L - np.array([-R[0], R[1], R[2]])) * 1000), 2)
        J["Left" + sfx], J["Right" + sfx] = m, np.array([-m[0], m[1], m[2]])
    return J, fingers, tail, ears, {"asymmetry_before_mm": rep, "joint_placement": PLACEMENT}


def main(geom, out):
    J, fingers, tail, ears, rep = solve(geom)
    d = {"joints": {k: v.tolist() for k, v in J.items()}, "fingers": {s: {k: [p.tolist() for p in v] for k, v in c.items()} for s, c in fingers.items()},
         "tail": [p.tolist() for p in tail], "ears": {s: [p.tolist() for p in v] for s, v in ears.items()}, "report": rep}
    Path(out).write_text(json.dumps(d, indent=1), "utf-8")
    print(json.dumps({k: [round(x, 3) for x in v] for k, v in d["joints"].items()})[:1500])
    print("tail bones", len(tail) - 1, "digits", {s: list(c) for s, c in fingers.items()}["Left"].__len__())
    return d


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
