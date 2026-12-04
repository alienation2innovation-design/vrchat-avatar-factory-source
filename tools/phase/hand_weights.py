"""supersedes: the ARMATURE_AUTO bone-heat weights of tools/phase/s4_rig.py for the hand part (heat gave every vertex between two fingers weight from both, certify no_cross_digit_weights 0.493) and blender_scripts/authoring/lb_rig/g2_weights.py, which needs the old LB shell attributes this body lacks; an existing digit-weight recipe (contracts/recipes/hand-production) was read and its chain-owned-vertex idea kept.

Z2 digit + palm weights: authored from the finger chains, not from bone heat.

Heat weighting hands every vertex between two fingers some weight from both, so curling one finger drags its neighbour (certify gate no_cross_digit_weights, limit 0.05).  Here every hand vertex is owned by AT MOST ONE
digit: the digit whose chain polyline (MCP -> PIP -> DIP -> tip) is nearest, and only once the vertex lies past the finger root.  A vertex's weight is

    row = band_w * ( (1 - s) * Hand  +  s * digit_blend )  +  (1 - band_w) * LowerArm

  s           = smoothstep of the arc distance past the digit's MCP over `root_ramp` (0 in the palm and in the web behind the root, 1 up the finger)
  digit_blend = Proximal/Intermediate/Distal split by smoothstep windows of half-width `joint_half` around the PIP and DIP
  band_w      = the wrist band (the same band as arm_weights_v2): 0 on the forearm side, 1 on the hand side

so the palm and the roots belong to the Hand bone, a digit never carries another digit's weight, and the wrist hands over smoothly to the forearm.  Only vertices in the hand part (`hand-left`/`hand-right`) are rewritten.

2026-11-05 (audit, dr-0450/0451): OWNERSHIP IS NO LONGER THE NEAREST CHAIN.  It comes from independent digit membership (finger_ownership.establish_membership); see apply().
"""
from __future__ import annotations

import numpy as np

from tools.phase.arm_weights_v2 import band_weight, sm

DEFAULTS = dict(root_ramp=0.014, root_back=0.004, joint_half=0.0045, wrist_half=0.035, max_digit_dist=0.060)
SLOTS = ("Thumb", "Index", "Middle", "Ring", "Little")
SEGS = ("Proximal", "Intermediate", "Distal")


def chain_points(bone_ends, side, slot):
    pts = [bone_ends[side + slot + "Proximal"][0]]
    for sg in SEGS:
        pts.append(bone_ends[side + slot + sg][1])
    return np.array(pts)


def polyline_project(P, chain):
    """(distance, arc position from the chain start in metres) of each point to the polyline; before the root the arc is the (negative) signed distance along the first segment."""
    seg = chain[1:] - chain[:-1]
    ln = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    best_d = np.full(len(P), np.inf)
    best_s = np.zeros(len(P))
    for k in range(len(seg)):
        a, d = chain[k], seg[k]
        t = np.clip(((P - a) @ d) / (d @ d), 0.0, 1.0)
        q = a + np.outer(t, d)
        dist = np.linalg.norm(P - q, axis=1)
        m = dist < best_d
        best_d[m] = dist[m]
        best_s[m] = cum[k] + t[m] * ln[k]
    u0 = seg[0] / ln[0]
    along0 = (P - chain[0]) @ u0
    before = (along0 < 0) & (best_s <= 1e-9)
    best_s[before] = along0[before]
    return best_d, best_s, cum


def majority_owner(owner, hv, F, iters=2):
    """Smooth the digit ownership over the mesh: a vertex takes the digit most of its hand-vertex neighbours (and itself) have; ties keep its own."""
    pos = {int(v): i for i, v in enumerate(hv)}
    nb = [set() for _ in hv]
    for tri in np.asarray(F):
        ids = [pos[int(v)] for v in tri if int(v) in pos]
        for a in ids:
            nb[a].update(b for b in ids if b != a)
    owner = owner.copy()
    for _ in range(iters):
        new = owner.copy()
        for i, ns in enumerate(nb):
            if not ns:
                continue
            votes = np.bincount(np.r_[owner[i], [owner[j] for j in ns]], minlength=5)
            top = votes.max()
            if votes[owner[i]] < top:
                new[i] = int(np.argmax(votes))
        owner = new
    return owner


def apply(V, F, pov, bnames, bone_ends, gated, membership=None, rows=None, **kw):
    """Author the hand rows.  WHO OWNS A VERTEX comes from independent digit membership (tools/phase/finger_ownership.establish_membership: rest geometry + mesh connectivity), passed as
    `membership` {side: membership} or established here from `F`.  It is never the digit whose bone chain is merely nearest in space: where fingers touch, the neighbour's chain can be the nearer one,
    and that rule gave vertices of one finger wholly to the next (lord-z z2a, dr-0450/0451).  A vertex whose membership is undetermined is REFUSED, not guessed; there is no fallback.
    `rows` (optional vertex ids) limits the rewrite to those rows.  Every row this function does not rewrite is returned byte-identical -- it no longer normalises the whole body."""
    from tools.phase import finger_ownership as FO
    P = dict(DEFAULTS)
    P.update(kw)
    V = np.asarray(V, float)
    idx = {n: i for i, n in enumerate(bnames)}
    out = gated.copy()
    parts = [set(p) for p in pov]
    only = None if rows is None else {int(r) for r in rows}
    rep = {"params": P, "sides": {}}
    for side, part in (("Left", "hand-left"), ("Right", "hand-right")):
        hv = np.flatnonzero(np.array([part in p for p in parts]))
        if len(hv) == 0:
            rep["sides"][side] = {"hand_vertices": 0}
            continue
        mem = (membership or {}).get(side)
        if mem is None:
            if F is None:
                raise FO.MembershipRefused("%s hand: no digit membership was supplied and there is no mesh to establish it from; ownership is never taken from the nearest bone chain" % side)
            mem = FO.establish_membership(V, FO.edges_of_faces(F), bone_ends, side, hv)
        own_of = dict(zip(mem["vertices"], mem["digit"]))
        zone_of = dict(zip(mem["vertices"], mem["zone"]))
        X = V[hv]
        W, tail = bone_ends[side + "Hand"]
        E = bone_ends[side + "LowerArm"][0]
        fa = (W - E) / np.linalg.norm(W - E)
        dist = np.zeros((len(hv), 5))
        arc = np.zeros((len(hv), 5))
        cums = []
        for k, slot in enumerate(SLOTS):
            ch = chain_points(bone_ends, side, slot)
            d, s, cum = polyline_project(X, ch)
            dist[:, k], arc[:, k] = d, s
            cums.append(cum)
        wrist_w = band_weight((X - W) @ fa, P["wrist_half"])
        owned = {s: 0 for s in SLOTS}
        written = 0
        for j in range(len(hv)):
            v = int(hv[j])
            if only is not None and v not in only:
                continue
            who = own_of.get(v)
            if who is None or who == "Undetermined":
                raise FO.MembershipRefused("%s hand: vertex %d has no established digit membership; its row is not written" % (side, v))
            row = np.zeros(len(bnames))
            if who in SLOTS:
                k = SLOTS.index(who)
                s_arc = arc[j, k]
                share = float(sm(s_arc / P["root_ramp"])) if zone_of.get(v) == "root" else 1.0     # the digit takes over from the palm between its knuckle and root_ramp; a finger end is the digit's alone
                cum = cums[k]
                h = P["joint_half"]
                t1 = float(sm((s_arc - cum[1] + h) / (2 * h)))
                t2 = float(sm((s_arc - cum[2] + h) / (2 * h)))
                row[idx[side + "Hand"]] = 1.0 - share
                for sg, w in {SEGS[0]: 1.0 - t1, SEGS[1]: t1 - t2, SEGS[2]: t2}.items():
                    row[idx[side + who + sg]] += share * w
                if share > 0.5:
                    owned[who] += 1
            else:                                                 # palm and web: the Hand bone alone (a web vertex between two digits follows neither)
                row[idx[side + "Hand"]] = 1.0
            row *= wrist_w[j]
            row[idx[side + "LowerArm"]] += 1.0 - wrist_w[j]
            out[v] = row / row.sum()
            written += 1
        rep["sides"][side] = {"hand_vertices": int(len(hv)), "rows_written": written, "digit_vertices": owned, "membership": {k: mem[k] for k in ("pieces", "roots", "certainty")}, "web": mem["zone"].count("web"),
                              "undetermined": len(mem["undetermined"])}
    return out, rep


def max_cross_digit_weight(W, bnames, parts, side, membership=None):
    """The certify metric: the worst weight a vertex carries from a digit that is not ITS digit.  With `membership` (finger_ownership.establish_membership of that side) "its digit" is the finger the vertex
    sits on, established independently; a finger-end vertex carried wholly by its neighbour scores 1.0.  Without it the owner is the vertex's own largest digit weight (the older reading, which scores that
    same vertex 0.0 -- kept only for callers that have no membership, and named `owner_from_weights` in reports)."""
    idx = {n: i for i, n in enumerate(bnames)}
    digit_cols = [[idx[side + s + sg] for sg in SEGS] for s in SLOTS]
    D = np.stack([W[:, c].sum(axis=1) for c in digit_cols], axis=1)
    mx = 0.0
    if membership is not None:
        for v, d, z in zip(membership["vertices"], membership["digit"], membership["zone"]):
            if d not in SLOTS:
                continue
            o = np.delete(D[v], SLOTS.index(d))
            mx = max(mx, float(o.max()))
        return mx
    own = D.argmax(axis=1)
    for i in range(len(W)):
        if D[i, own[i]] < 0.05:
            continue
        o = np.delete(D[i], own[i])
        mx = max(mx, float(o.max()))
    return mx
