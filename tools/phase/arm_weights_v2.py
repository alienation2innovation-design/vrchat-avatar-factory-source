"""supersedes: tools/phase/a0_port_weights.py + the shoulder-override/neighbour-smoothing blocks of tools/phase/s4_rig.py for the ARM and SHOULDER region (Y1/Y1b, 2026-10-21).

The ported weights (a0_port_weights) came from a rig Gary failed in game (Chronicle seq 10-12: "rubbery"), and the port was followed by a GLOBAL neighbour-smoothing pass that spread every joint band
wide: on ship-r6 the elbow transition measured 0.74 (upper 0.90 of the segment) to 0.75 (forearm 0.10) at 90 degrees, i.e. about 150 mm of deflated limb.  This module builds the arm weights from
the anatomy instead, with no smoothing pass:

  1. GEODESIC ARMPIT MASK.  `arm-ness` a(v) in [0,1] is the ratio of two SURFACE (edge-path) distances: from the vertex to the nearest unambiguous torso/neck seed and to the nearest unambiguous
     arm-belly seed.  Across the armpit gap the Euclidean distance is small but the surface distance goes around through the shoulder, so a torso vertex facing the arm stays torso and an inner-arm
     vertex stays arm.  Torso-domain vertices carry NO UpperArm/LowerArm weight; arm-domain vertices carry no Chest/Spine/Hips weight.
  2. CLAVICLE ENGAGEMENT.  The Shoulder bone owns the trapezius / clavicle region medial to the shoulder joint and the first part of the deltoid transition (`clav_share`), so a raised arm brings
     the shoulder cap with it over the first ~25-30 degrees instead of stretching the pec.
  3. AUTHORED DELTOID.  Lateral to the joint the cap follows the UpperArm; the pec stays on the chest and falls off at the anterior fold (the geodesic mask).
  4. TIGHT BANDS (Y1b).  The elbow transition is a smoothstep of half-width `elbow_half` (default 30 mm: a 60 mm band) centred on the bisector plane of the elbow; the wrist band `wrist_half`
     (35 mm).  Bicep and forearm bellies are 1.0 to their own bone outside 0.73 of the half-width.  Nothing is smoothed afterwards.

    apply(V, F, pov, bnames, bone_ends, gated, **params) -> (new_gated, report)
numpy + heapq only (it runs inside Blender's Python, which has no scipy).
"""
from __future__ import annotations

import heapq

import numpy as np

DEFAULTS = dict(elbow_half=0.030, wrist_half=0.035, mask_width=0.14, clav_share=0.45, torso_seed_r=0.16,
                arm_seed_lo=0.30, arm_seed_hi=0.60, arm_seed_radius=0.075, clav_medial=0.09, medial_falloff=0.10, sh_r0=0.04, sh_ramp=0.05, fair_iters=16, fair_lo=0.03, fair_hi=0.97)


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def band_weight(x, half):
    """0 above a joint band, 1 below it, a smoothstep of total width 2*half centred on the joint plane (x = signed distance along the bone from that plane)."""
    return sm((np.asarray(x, float) + half) / (2.0 * half))


def adjacency(V, F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    adj = [[] for _ in range(len(V))]
    for (a, b), l in zip(e.tolist(), w.tolist()):
        adj[a].append((b, l))
        adj[b].append((a, l))
    return adj


def geodesic(adj, seeds, limit=1e9):
    """Multi-source Dijkstra over mesh edges: surface distance (m) from the nearest seed vertex."""
    n = len(adj)
    dist = np.full(n, np.inf)
    h = []
    for s in seeds:
        dist[s] = 0.0
        h.append((0.0, int(s)))
    heapq.heapify(h)
    while h:
        d, u = heapq.heappop(h)
        if d > dist[u] or d > limit:
            continue
        for v, l in adj[u]:
            nd = d + l
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(h, (nd, v))
    return dist


def domain(V, F, S, ud, Lu, sign, torso_seed_mask, arm_seed_mask, width, adj=None):
    """arm-ness a(v) in [0,1] (1 = arm) from the two geodesic distances, plus the distances."""
    adj = adj if adj is not None else adjacency(V, F)
    g_t = geodesic(adj, np.flatnonzero(torso_seed_mask))
    g_a = geodesic(adj, np.flatnonzero(arm_seed_mask))
    fin = np.isfinite(g_t) & np.isfinite(g_a)
    a = np.where(fin, sm(0.5 + (g_t - g_a) / (2.0 * width)), 0.0)
    return a, g_t, g_a


def apply(V, F, pov, bnames, bone_ends, gated, **kw):
    P = dict(DEFAULTS)
    P.update(kw)
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    idx = {n: i for i, n in enumerate(bnames)}
    out = gated.copy()
    out = out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    adj = adjacency(V, F)
    rep = {"params": P, "sides": {}}
    parts = [set(p) for p in pov]
    in_part = lambda names: np.array([bool(p & names) for p in parts])
    torso_like = in_part({"torso"})
    neck_like = in_part({"neck-shoulders"})
    arm_part = in_part({"upper-arms", "forearms"})
    hand_part = in_part({"hand-left", "hand-right"})
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        S, E = bone_ends[side + "UpperArm"][0], bone_ends[side + "LowerArm"][0]
        W = bone_ends[side + "Hand"][0]
        Cl = bone_ends[side + "Shoulder"][0]
        ud = (E - S) / np.linalg.norm(E - S)
        Lu = float(np.linalg.norm(E - S))
        fd = (W - E) / np.linalg.norm(W - E)
        side_m = V[:, 0] * sign > 0.005
        tu = (V - S) @ ud / Lu
        radial = np.linalg.norm((V - S) - np.outer((V - S) @ ud, ud), axis=1)
        dS = np.linalg.norm(V - S, axis=1)
        # ---- 1. geodesic domain
        arm_seed = side_m & (tu >= P["arm_seed_lo"]) & (tu <= P["arm_seed_hi"]) & (radial <= P["arm_seed_radius"]) & ~hand_part
        torso_seed = (torso_like & (dS >= P["torso_seed_r"])) | (neck_like & (np.abs(V[:, 0]) < 0.06))
        a, g_t, g_a = domain(V, F, S, ud, Lu, sign, torso_seed, arm_seed, P["mask_width"], adj)
        # only vertices of this side's shoulder/arm region are rewritten: arm parts, and the neck-shoulders/torso vertices within reach of the joint
        zone = side_m & ~hand_part & (arm_part | ((torso_like | neck_like) & (dS < 0.26)))
        a = np.where(zone, a, 0.0)
        # ---- 2/3. shoulder weights inside the zone
        ua, la, hd, sh = idx[side + "UpperArm"], idx[side + "LowerArm"], idx[side + "Hand"], idx[side + "Shoulder"]
        # medial (towards the neck) distance of the vertex from the shoulder joint, in the horizontal direction of the clavicle bone
        cl_dir = (Cl - S)
        cl_dir[2] = 0.0
        cl_dir = cl_dir / np.linalg.norm(cl_dir)
        medial = (V - S) @ cl_dir
        superior = (V[:, 2] - S[2]) > -0.02                       # the cap and the trapezius, not the armpit side
        # clavicle share of the arm-domain weight: highest on the trapezius medial of the joint (0 at the joint, full `clav_medial` metres inward), 0 below the joint (armpit side)
        c = P["clav_share"] * sm(medial / P["clav_medial"]) * superior
        # trapezius / neck-side skin must not be lifted with the arm: the arm domain fades to zero `medial_falloff` metres medial of the joint (the Shoulder bone and the chest own it)
        a = a * (1.0 - sm(np.maximum(medial, 0.0) / P["medial_falloff"]))
        # ---- 4. elbow / wrist bands from the bone planes
        bis = ud + fd
        bis = bis / np.linalg.norm(bis)
        x_e = (V - E) @ bis                                       # signed distance from the elbow bisector plane
        h_e, h_w = P["elbow_half"], P["wrist_half"]
        w_la = band_weight(x_e, h_e)                              # 0 above the band, 1 below it
        x_w = (V - W) @ fd
        w_hd = band_weight(x_w, h_w)
        cl_a, cl_b = bone_ends[side + "Shoulder"]
        ab = cl_b - cl_a
        tcl = np.clip(((V - cl_a) @ ab) / (ab @ ab), 0.0, 1.0)
        d_cl = np.linalg.norm(V - (cl_a + np.outer(tcl, ab)), axis=1)         # distance to the clavicle bone segment
        torso_rows = out.copy()
        for i in np.flatnonzero(zone):
            row = np.zeros(len(bnames))
            ai = float(a[i])
            # arm share: UpperArm vs Shoulder (clavicle) in the shoulder region; elbow band below
            arm_row = np.zeros(len(bnames))
            sh_part = float(c[i]) * (1.0 - w_la[i])
            arm_row[sh] = sh_part
            arm_row[ua] = (1.0 - w_la[i]) - sh_part
            lo = w_la[i]
            arm_row[la] = lo * (1.0 - w_hd[i])
            arm_row[hd] = lo * w_hd[i] if arm_part[i] else 0.0
            if not arm_part[i]:
                arm_row[hd] = 0.0
                arm_row[la] = 0.0
                arm_row[ua] += lo
            # torso share: the existing region-gated row with every arm bone removed
            t = torso_rows[i].copy()
            for b in (ua, la, hd):
                t[b] = 0.0
            # the clavicle bone spans the whole chest, so heat gives it the pec; the pec belongs to the chest wall. Keep Shoulder weight only within `sh_r0` (+ ramp) of the clavicle bone itself (trapezius, collar, top of the cap), hand the rest to UpperChest.
            keep = float(1.0 - sm((d_cl[i] - P["sh_r0"]) / P["sh_ramp"]))
            moved = t[sh] * (1.0 - keep)
            t[sh] -= moved
            t[idx["UpperChest"]] += moved
            if t.sum() < 1e-9:                                    # a vertex with no torso candidate keeps its Shoulder/UpperChest weight
                t = np.zeros(len(bnames))
                t[idx["UpperChest"]] = 1.0
            t = t / t.sum()
            row = ai * arm_row + (1.0 - ai) * t
            out[i] = row / row.sum()
        # LOCAL FAIR (Y1b): a few neighbour-average passes over the transition vertices ONLY (and nothing else), so the armpit crease and the cap edge blend over a few rings instead of one edge
        T = set(np.flatnonzero(zone & (a > P["fair_lo"]) & (a < P["fair_hi"])).tolist())
        if T and P["fair_iters"]:
            fair_set = set(T)
            for v in list(T):
                fair_set.update(u for u, _ in adj[v])
            fair_set = sorted(fair_set)
            for _ in range(int(P["fair_iters"])):
                new = out.copy()
                for v in fair_set:
                    nb = [u for u, _ in adj[v]]
                    if nb:
                        new[v] = 0.5 * out[v] + 0.5 * out[nb].mean(axis=0)
                out = new
            rep.setdefault("fair", {})[side] = len(fair_set)
        rep["sides"][side] = {"zone_vertices": int(zone.sum()), "arm_domain_vertices": int((a > 0.5).sum()),
                              "torso_zone_vertices_with_arm_weight": int(((out[:, ua] + out[:, la]) > 0.02)[zone & ~arm_part & (a < 0.05)].sum())}
    return out, rep
