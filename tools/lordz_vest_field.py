"""Build the vest as a CLEAN STRUCTURED SHEET from the approved Meshy vest face set (host side, numpy/scipy; read-only on every avatar file).

    python -m tools.lordz_vest_field --inventory <source-inventory dir> --out <dir> [--step-deg 1.5]

What the Meshy vest is (measured, not assumed): in spherical coordinates about a centre point C in the upper torso (azimuth psi from the front, elevation e) each side is an inverted U - a front flap, an arch over the shoulder and a back flap - and a yoke strip crosses the
centre back joining the two sides; the chest between the flaps is open (necklace, medallion and collar are other components).  The face-set centroids of BOTH sides are folded onto one side (|x|), so the construction is exactly symmetric by construction.

Method: per-cell median radius over a (psi, e) grid (the median of the two cloth faces is the mid-surface), the ornament zone and stray patches removed by an explicit domain, the domain boundary made smooth and straight-edged through a smoothed signed distance field, the
surface low-passed (relief and borders are NOT sculpted here: they are separate owned ornament features), and a regular quad grid emitted with exact boundaries.  Outputs `vest_sheet.npz` (verts, quads, report).  Never fills a missing region by borrowing: cells with too few samples are
outside the domain."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

CENTRE = np.array([0.0, 0.0, 1.2])
PSI_MIN = 44.0          # flap inner edge: below this is the open chest (necklace / collar zone)
MIN_SAMPLES = 6
MIN_BOUNDARY_ANGLE = 55.0     # degrees: boundary corners sharper than this are spikes, not cloth outline
SUPPORT_M = 0.008            # a sheet vertex further than this from every Meshy master face is not on the cloth
OPEN_ITERS = 1
MIN_EDGE_FRAC = 0.28
OUTER_PCT = 85.0       # the OUTER cloth face: lower radii in a cell are the lining / inner face
WINDOW_HALF_X, WINDOW_TOP_Z, BACK_HEM_Z = 0.0605, 1.34, 0.919   # measured on the Meshy face set: back window edges, yoke bottom, flat back hem
BACK_OUT_X, BACK_OUT_TOP_Z, BACK_OUT_SHOULDER_X = 0.1875, 1.34, 0.212                       # measured: the back flap's outer edge is a vertical line up to the shoulder
FRONT_HEM_Z = 1.092                                                 # measured (p0.1 of the front flap z): the front flaps end in a flat hem
CORNER_R = 0.006                                                  # radius of the hem / window corners (m), larger than the rim bevel
E_MAX = 68.0           # above this elevation the face set holds collar / necklace, not cloth


def load_points(inventory: Path):
    fa = np.load(inventory / "master_face_attrs.npz")
    fi = np.load(inventory / "components/vest_and_shoulder_panels.npz")["face_idx"]
    return fa["cen"][fi].astype(np.float64)


def spherical(P):
    Q = P - CENTRE
    Q[:, 0] = np.abs(Q[:, 0])
    r = np.linalg.norm(Q, axis=1)
    psi = np.degrees(np.arctan2(Q[:, 0], -Q[:, 1]))
    e = np.degrees(np.arcsin(np.clip(Q[:, 2] / r, -1, 1)))
    return r, psi, e


def to_xyz(r, psi, e, sign=1.0):
    p, el = np.radians(psi), np.radians(e)
    return np.stack([sign * r * np.cos(el) * np.sin(p), -r * np.cos(el) * np.cos(p), CENTRE[2] + r * np.sin(el)], -1)


def _edge_counts(Q):
    from collections import Counter
    c = Counter()
    for q in Q.tolist():
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            c[(min(a, b), max(a, b))] += 1
    return c


def clean_sheet(V, Q, rounds=24, min_component_quads=None):
    """Make the sheet a clean manifold surface before it is solidified: remove degenerate / folded quads, quads attached to the rest through a single vertex (pinch), non-manifold vertices (keep the largest fan) and small detached pieces.  Returns (quads, verts, report)."""
    rep = {"degenerate": 0, "folded": 0, "pinch": 0, "detached": 0, "rounds": 0}
    for _ in range(rounds):
        before = len(Q)
        a, b, c, d = (V[Q[:, k]] for k in range(4))
        area = 0.5 * (np.linalg.norm(np.cross(c - a, d - b), axis=1))
        med = np.median(area)
        edges = np.stack([np.linalg.norm(V[Q[:, k]] - V[Q[:, (k + 1) % 4]], axis=1) for k in range(4)], 1)
        bad = (area < 0.08 * med) | (edges.min(1) < MIN_EDGE_FRAC * np.median(edges))     # thin boundary strips (< ~1.5 mm) would make rim faces smaller than the bevel
        rep["degenerate"] += int(bad.sum())
        Q = Q[~bad]
        # folded: normal disagrees with the majority of its edge neighbours
        n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        emap = {}
        for qi, q in enumerate(Q.tolist()):
            for i in range(4):
                a_, b_ = q[i], q[(i + 1) % 4]
                emap.setdefault((min(a_, b_), max(a_, b_)), []).append(qi)
        nb_dot = np.ones(len(Q))
        for qs in emap.values():
            if len(qs) == 2:
                dd = float(n[qs[0]] @ n[qs[1]])
                nb_dot[qs[0]] = min(nb_dot[qs[0]], dd)
                nb_dot[qs[1]] = min(nb_dot[qs[1]], dd)
        fold = nb_dot < -0.2
        rep["folded"] += int(fold.sum())
        Q = Q[~fold]
        # sharp ears: a boundary vertex whose two boundary edges close an angle below MIN_BOUNDARY_ANGLE (a spike) - drop the quads that make the ear
        ec = _edge_counts(Q)
        badj = {}
        for (a_, b_), c_ in ec.items():
            if c_ == 1:
                badj.setdefault(a_, []).append(b_)
                badj.setdefault(b_, []).append(a_)
        ear = set()
        for v_, nb_ in badj.items():
            if len(nb_) == 2:
                u1, u2 = V[nb_[0]] - V[v_], V[nb_[1]] - V[v_]
                cosv = float(u1 @ u2 / max(np.linalg.norm(u1) * np.linalg.norm(u2), 1e-12))
                if np.degrees(np.arccos(np.clip(cosv, -1, 1))) < MIN_BOUNDARY_ANGLE:
                    ear.add(v_)
        if ear:
            keep_ = np.array([not any(int(v) in ear for v in q) for q in Q.tolist()])
            rep["ears"] = rep.get("ears", 0) + int((~keep_).sum())
            Q = Q[keep_]
        # non-manifold vertices: more than one fan of quads around a vertex -> drop the smaller fans
        emap = {}
        for qi, q in enumerate(Q.tolist()):
            for i in range(4):
                a_, b_ = q[i], q[(i + 1) % 4]
                emap.setdefault((min(a_, b_), max(a_, b_)), []).append(qi)
        around = {}
        for qi, q in enumerate(Q.tolist()):
            for v in q:
                around.setdefault(v, []).append(qi)
        drop = set()
        for v, qs in around.items():
            parent = {x: x for x in qs}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            for qi in qs:
                qv = Q[qi].tolist()
                k = qv.index(v)
                for e_ in ((qv[k], qv[(k + 1) % 4]), (qv[k], qv[(k - 1) % 4])):
                    for qj in emap[(min(e_), max(e_))]:
                        if qj in parent and qj != qi:
                            parent[find(qi)] = find(qj)
            fans = {}
            for qi in qs:
                fans.setdefault(find(qi), []).append(qi)
            if len(fans) > 1:
                keep = max(fans.values(), key=len)
                for f_ in fans.values():
                    if f_ is not keep:
                        drop.update(f_)
        rep["pinch"] += len(drop)
        if drop:
            Q = Q[[i for i in range(len(Q)) if i not in drop]]
        # keep the largest connected piece
        emap = {}
        for qi, q in enumerate(Q.tolist()):
            for i in range(4):
                a_, b_ = q[i], q[(i + 1) % 4]
                emap.setdefault((min(a_, b_), max(a_, b_)), []).append(qi)
        comp = -np.ones(len(Q), int)
        nc = 0
        for s0 in range(len(Q)):
            if comp[s0] >= 0:
                continue
            st = [s0]
            comp[s0] = nc
            while st:
                x = st.pop()
                q = Q[x].tolist()
                for i in range(4):
                    for y in emap[(min(q[i], q[(i + 1) % 4]), max(q[i], q[(i + 1) % 4]))]:
                        if comp[y] < 0:
                            comp[y] = nc
                            st.append(y)
            nc += 1
        sizes = np.bincount(comp)
        keep = (comp == int(np.argmax(sizes))) if min_component_quads is None else (sizes[comp] >= min_component_quads)      # `min_component_quads`: keep EVERY component that large (a sheet that is meant to be several pieces, e.g. the strips either side of a slot)
        rep["detached"] += int((~keep).sum())
        Q = Q[keep]
        rep["rounds"] += 1
        if len(Q) == before:
            break
    used = np.unique(Q)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    return remap[Q], V[used], rep


def smin(a, b, r):
    """Polynomial smooth minimum (rounds the convex corner where two half-space cuts meet; r in the same unit as a, b)."""
    h = np.maximum(r - np.abs(a - b), 0.0) / r
    return np.minimum(a, b) - h * h * r * 0.25


def smax(a, b, r):
    return -smin(-a, -b, r)


def fill_smooth(R, iters=400):
    """Fill cells without data by Laplace diffusion from the cells that have data (smooth continuation of the cloth, never a constant copy of the nearest value)."""
    valid = np.isfinite(R)
    idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    F = R[tuple(idx)].copy()
    inv = ~valid
    for _ in range(iters):
        nb = (np.roll(F, 1, 0) + np.roll(F, -1, 0) + np.roll(F, 1, 1) + np.roll(F, -1, 1)) / 4.0
        F[inv] = nb[inv]
    return F


def body_envelope(body_npz, nps, nel, psi0, e0, step, Rs, window=0.03):
    """Outer radius of the approved body, per (psi, e) cell, of the body surface that lies UNDER the cloth: samples (vertices + triangle centres) no further than `window` outside the cloth radius.  Both sides are folded onto one (max, so the cover is symmetric)."""
    b = np.load(body_npz)
    Vb, Tb = b["V"], b["T"]
    S = np.concatenate([Vb, Vb[Tb].mean(1)])
    r, psi, e = spherical(S.copy())
    pi = np.rint((psi - psi0) / step).astype(int)
    ei = np.rint((e - e0) / step).astype(int)
    ok = (pi >= 0) & (pi < nps) & (ei >= 0) & (ei < nel)
    pi, ei, r = pi[ok], ei[ok], r[ok]
    under = r <= Rs[pi, ei] + window
    Rb = np.full((nps, nel), -np.inf)
    np.maximum.at(Rb, (pi[under], ei[under]), r[under])
    return Rb


def build(inventory: Path, step=1.5, sigma_surface=1.3, sigma_mask=1.2, body_npz=None, wall=0.0025, clearance=0.0004):
    P = load_points(inventory)
    r, psi, e = spherical(P)
    k0 = int(np.ceil((180.0 - PSI_MIN) / step)) + 3          # the last psi node is EXACTLY 180 (the centre-back line), so the mirrored halves weld
    psi0, e0 = 180.0 - k0 * step, -60.0
    nps, nel = k0 + 1, int(np.ceil((80.0 - e0) / step)) + 1
    pi = np.rint((psi - psi0) / step).astype(int)          # nodes at the cell CENTRES: the psi = 180 node holds the data up to the centre-back line
    ei = np.rint((e - e0) / step).astype(int)
    ok = (pi >= 0) & (pi < nps) & (ei >= 0) & (ei < nel)
    cnt = np.zeros((nps, nel))
    Rm = np.full((nps, nel), np.nan)
    order = np.lexsort((ei[ok], pi[ok]))
    pk, ek, rk = pi[ok][order], ei[ok][order], r[ok][order]
    key = pk * nel + ek
    cuts = np.nonzero(np.diff(key))[0] + 1
    for seg in np.split(np.arange(len(key)), cuts):
        a, b = pk[seg[0]], ek[seg[0]]
        cnt[a, b] = len(seg)
        Rm[a, b] = np.percentile(rk[seg], OUTER_PCT)
    raw = (cnt >= MIN_SAMPLES) & (np.arange(nps)[:, None] * step + psi0 >= PSI_MIN) & (np.arange(nel)[None, :] * step + e0 <= E_MAX)
    raw[-1, :] = raw[-2, :]              # the centre-back node holds half a cell of data
    raw = ndi.binary_opening(np.pad(raw, 4, mode="edge"), iterations=OPEN_ITERS)[4:-4, 4:-4]      # thin wedges and spikes of the source boundary (narrower than ~2 cells) are not cloth
    raw = ndi.binary_closing(np.pad(raw, 4, mode="edge"), iterations=3)[4:-4, 4:-4]      # padded: closing would otherwise erode the array border (the centre-back column)
    lab, n = ndi.label(raw)
    if n == 0:
        raise SystemExit("REFUSED: no vest domain found")
    sizes = ndi.sum(raw, lab, range(1, n + 1))
    dom = lab == (1 + int(np.argmax(sizes)))
    dom = ndi.binary_fill_holes(dom)
    # smooth signed distance (cells) -> smooth, straight-ish boundary
    sd = ndi.distance_transform_edt(dom) - ndi.distance_transform_edt(~dom)
    sd = ndi.gaussian_filter(sd, sigma_mask)
    # ANALYTIC CUTS (measured on the Meshy cloth, see CUTS): composed by min() so the corners where they meet the smooth outline stay crisp and the cut edges are exact lines
    ps_g = psi0 + np.arange(nps)[:, None] * step * np.ones((1, nel))
    el_g = e0 + np.arange(nel)[None, :] * step * np.ones((nps, 1))
    R0 = ndi.gaussian_filter(fill_smooth(Rm), 1.5)
    X = R0 * np.cos(np.radians(el_g)) * np.sin(np.radians(ps_g))
    Z = CENTRE[2] + R0 * np.sin(np.radians(el_g))
    cell = (R0 * np.radians(step)).mean()
    forced = (ps_g > 110.0) & (Z < WINDOW_TOP_Z) & (Z > BACK_HEM_Z) & (np.abs(X) > WINDOW_HALF_X) & (np.abs(X) < WINDOW_HALF_X + 0.03)
    xl_back = BACK_OUT_X + (BACK_OUT_SHOULDER_X - BACK_OUT_X) * np.clip((Z - BACK_OUT_TOP_Z + 0.04) / 0.10, 0.0, 1.0) ** 2 * (3 - 2 * np.clip((Z - BACK_OUT_TOP_Z + 0.04) / 0.10, 0.0, 1.0))
    back_out = (ps_g > 100.0) & (Z < BACK_OUT_TOP_Z + 0.08) & (Z > BACK_HEM_Z) & (np.abs(X) > xl_back - 0.002) & (np.abs(X) < xl_back + 0.02)
    back_hem_strip = (ps_g > 100.0) & (np.abs(X) > WINDOW_HALF_X) & (np.abs(X) < BACK_OUT_X + 0.01) & (Z < BACK_HEM_Z + 0.02) & (Z > BACK_HEM_Z - 0.03)
    forced = forced | back_hem_strip           # (the flaps' outer edges are the silhouette of a cloth that wraps the side of the torso, not free edges: no analytic outer cut)
    dom = dom | forced                      # the window edge is an exact line: the strip beside it exists even where the source relief broke the data
    sd = ndi.distance_transform_edt(dom) - ndi.distance_transform_edt(~dom)
    sd = ndi.gaussian_filter(sd, sigma_mask)
    rc = CORNER_R                           # corner radius (m): smin / smax work on the metre-valued cut functions
    back_hem_outer = smin(Z - BACK_HEM_Z, BACK_OUT_X - np.abs(X), rc)
    cuts = {"back_window": smax(np.abs(X) - WINDOW_HALF_X, Z - WINDOW_TOP_Z, rc * 1.0), "back_hem": np.where(ps_g > 100.0, Z - BACK_HEM_Z, 1.0),
            "front_hem": np.where(ps_g < 100.0, Z - FRONT_HEM_Z, 1.0)}
    for name_, f in cuts.items():
        sd = np.minimum(sd, f / cell)
    inside = sd > 0
    # radius field: nearest valid fill, low-pass
    Rs = ndi.gaussian_filter(ndi.median_filter(fill_smooth(Rm), size=3), sigma_surface)
    gx, gy = np.gradient(sd)
    ring = ~inside & ndi.binary_dilation(inside, iterations=2)
    # grid vertices: inside as is, ring vertices snapped to the sd == 0 contour along the gradient
    ii, jj = np.meshgrid(np.arange(nps), np.arange(nel), indexing="ij")
    Pi, Pj = ii.astype(float), jj.astype(float)
    g2 = np.maximum(gx ** 2 + gy ** 2, 1e-9)
    sn = np.where(ring, sd, 0.0)
    Pi = np.where(ring, Pi - sn * gx / g2, Pi)
    Pj = np.where(ring, Pj - sn * gy / g2, Pj)
    use = inside | ring
    # quads whose 4 corners are all used
    q = use[:-1, :-1] & use[1:, :-1] & use[1:, 1:] & use[:-1, 1:]
    # drop quads that are ring-only (no inside corner)
    anyin = inside[:-1, :-1] | inside[1:, :-1] | inside[1:, 1:] | inside[:-1, 1:]
    q &= anyin
    vid = -np.ones((nps, nel), np.int64)
    used = np.zeros((nps, nel), bool)
    qi, qj = np.nonzero(q)
    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
        used[qi + a, qj + b] = True
    vid[used] = np.arange(int(used.sum()))
    quads = np.stack([vid[qi, qj], vid[qi + 1, qj], vid[qi + 1, qj + 1], vid[qi, qj + 1]], 1)
    Ui, Uj = Pi[used], Pj[used]
    psiv = psi0 + Ui * step
    elv = e0 + Uj * step
    # radius at the (possibly snapped) positions: bilinear on the smooth field
    rv = ndi.map_coordinates(Rs, [Ui, Uj], order=1, mode="nearest")
    lift = np.zeros(1)
    if body_npz:
        Rb = body_envelope(body_npz, nps, nel, psi0, e0, step, Rs)
        has = np.isfinite(Rb)
        Rb0 = np.where(has, Rb, 0.0)
        # smooth envelope that never drops below the raw one: a body spike lifts the cloth as a soft cover, not as a dimple
        sm = ndi.gaussian_filter(Rb0, 1.5) / np.maximum(ndi.gaussian_filter(has.astype(float), 1.5), 1e-6)
        env = np.where(has | (ndi.gaussian_filter(has.astype(float), 1.5) > 0.05), np.maximum(sm, Rb0), 0.0)
        need = env + wall + clearance
        Rn = ndi.map_coordinates(np.where(need > 0, need, 0.0), [Ui, Uj], order=1, mode="nearest")
        lift = np.maximum(Rn - rv, 0.0)
        rv = rv + lift
    V = to_xyz(rv, psiv, elv)
    # join the two sides at the centre back (psi = 180 -> x = 0): mirror, weld, orient
    Vm = V * np.array([-1.0, 1.0, 1.0])
    VV = np.concatenate([V, Vm])
    QQ = np.concatenate([quads, quads[:, ::-1] + len(V)])           # mirrored winding
    # weld on exact coincidence (psi = 180 line and anything on x = 0)
    key = np.round(VV * 1e6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    VV = VV[first]
    QQ = inv[QQ]
    keepq = np.array([len(set(q_)) == 4 for q_ in QQ.tolist()])
    QQ = QQ[keepq]
    # orient every quad so its normal points away from the torso centre
    a, b, c = VV[QQ[:, 0]], VV[QQ[:, 1]], VV[QQ[:, 2]]
    nrm = np.cross(b - a, c - a)
    cen = VV[QQ].mean(1) - CENTRE
    flip = (nrm * cen).sum(1) < 0
    QQ[flip] = QQ[flip][:, ::-1]
    rv = rv - 0.0
    # SUPPORT: every vertex of the sheet must lie on the Meshy master (any class: gold borders and trim are not in the vest face set but are cloth).  A quad with an unsupported vertex bridges a gap and is dropped.
    from scipy.spatial import cKDTree
    allcen = np.load(inventory / "master_face_attrs.npz")["cen"]
    sup = cKDTree(np.concatenate([allcen, allcen * np.array([-1.0, 1.0, 1.0])]))
    dsup, _ = sup.query(VV)
    ok_v = dsup <= SUPPORT_M
    ok_q = ok_v[QQ].all(1)
    support_removed = int((~ok_q).sum())
    QQ = QQ[ok_q]
    QQ, VV, clean = clean_sheet(VV, QQ)
    clean["unsupported_quads"] = support_removed
    rep = {"step_deg": step, "centre": CENTRE.tolist(), "psi_min_deg": PSI_MIN, "domain_cells": int(dom.sum()), "verts": int(len(VV)), "quads": int(len(QQ)), "flipped_for_outward_normals": int(flip.sum()),
           "radius_range_m": [float(rv.min()), float(rv.max())], "source_points": int(len(P)), "cleanup": clean, "body_lift_mm": {"p50": float(np.percentile(lift, 50) * 1000), "p90": float(np.percentile(lift, 90) * 1000), "p99": float(np.percentile(lift, 99) * 1000), "max": float(lift.max() * 1000)}}
    return VV, QQ, rep, {"dom": dom, "inside": inside, "Rs": Rs, "psi0": psi0, "e0": e0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step-deg", type=float, default=1.5)
    ap.add_argument("--body", default="", help="approved body npz (lordz_body_dump): the cloth is lifted radially to clear it")
    ap.add_argument("--wall", type=float, default=0.0025)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    V, Q, rep, dbg = build(Path(a.inventory), a.step_deg, body_npz=a.body or None, wall=a.wall)
    np.savez(out / "vest_sheet.npz", verts=V, quads=Q)
    np.savez(out / "vest_debug.npz", **{k: v for k, v in dbg.items() if isinstance(v, np.ndarray)})
    (out / "vest_sheet.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
