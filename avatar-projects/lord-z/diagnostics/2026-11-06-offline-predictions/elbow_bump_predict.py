"""READ-ONLY: does a small rest-shape volume behind the elbow (no weight change) produce an outer corner when the arm bends?  z4i's cached snapshot, numpy only.

The volume is placed on the posterior side at a station offset from the LowerArm head; where the skin there already follows the forearm (lower weight near 1) it rides
with the forearm like an olecranon.  Reported per design, at 103 and 130 degrees (the angles Unity actually reached): the outer silhouette's sharpest turn inside a
15 mm window, how far the outer corner stands out from the hinge along the outward bisector (mm, against the current shape), and the edge stretch in the bend zone."""
import json
from pathlib import Path

import numpy as np

SNAP = Path(r"C:\Projects\vrchat-avatar-factory\builds\_avatar\_component-snapshots")
SHA = "7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d"
z = np.load(SNAP / (SHA + ".npz"), allow_pickle=True)
meta = json.loads((SNAP / (SHA + ".json")).read_text(encoding="utf-8"))
body = meta["objects"]["Lord_Z_Base_Body"]
pre = body["prefix"] + "_"
V0, E, W, G = z[pre + "verts"].astype(np.float64), z[pre + "edges"], z[pre + "weights"].astype(np.float64), body["groups"]
bones = meta["rig"]["Armature"]["bones"]
head = lambda nme: np.array(bones[nme]["matrix_local"], dtype=np.float64).reshape(4, 4)[:3, 3]  # noqa: E731


def subtree(name):
    out, grew = {name}, True
    while grew:
        grew = False
        for b, d in bones.items():
            if d.get("parent") in out and b not in out:
                out.add(b)
                grew = True
    return out


def rot(axis, deg):
    a = axis / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def run(side):
    U, L, H = head(side + "UpperArm"), head(side + "LowerArm"), head(side + "Hand")
    low = [G.index(b) for b in subtree(side + "LowerArm") if b in G]
    wl = W[:, low].sum(1)
    wu = W[:, G.index(side + "UpperArm")]
    a = (H - U) / np.linalg.norm(H - U)
    s = (V0 - U) @ a
    sE = float((L - U) @ a)
    arm = (wl + wu > 0.6) & (s > 0.06) & (s < np.linalg.norm(H - U) - 0.03)
    hinge = np.cross(L - U, H - L)
    hinge /= np.linalg.norm(hinge)
    rest_bend = 180.0 - np.degrees(np.arccos(np.clip(((U - L) @ (H - L)) / (np.linalg.norm(U - L) * np.linalg.norm(H - L)), -1, 1)))
    if np.linalg.norm((rot(hinge, 5.0) @ (H - L) + L) - U) > np.linalg.norm(H - U):
        hinge = -hinge
    d_in = (rot(hinge, 5.0) @ (H - L)) - (H - L)
    d_in -= (d_in @ a) * a
    d_in /= np.linalg.norm(d_in)
    radial = (V0 - U) - np.outer(s, a)
    rr = np.linalg.norm(radial, axis=1)
    rhat = radial / np.maximum(rr, 1e-9)[:, None]
    cosphi = rhat @ (-d_in)
    idx = np.where(arm)[0]
    em = arm[E[:, 0]] & arm[E[:, 1]]
    Ea = E[em]

    def shape(h, offset, sigma):
        """Rest positions with a smooth posterior volume of height h centred at station sE + offset."""
        ang = np.clip((cosphi - 0.2) / 0.8, 0.0, 1.0)
        ang = ang * ang * (3 - 2 * ang)
        fall = np.exp(-0.5 * ((s - (sE + offset)) / sigma) ** 2)
        amt = np.where(arm, h * ang * fall, 0.0)
        return V0 + rhat * amt[:, None], amt

    def measure(V, deg):
        R = rot(hinge, deg - rest_bend)
        P = V + wl[:, None] * (((V - L) @ R.T + L) - V)
        L0 = np.linalg.norm(V[Ea[:, 0]] - V[Ea[:, 1]], axis=1)
        ratio = np.linalg.norm(P[Ea[:, 0]] - P[Ea[:, 1]], axis=1) / np.maximum(L0, 1e-9)
        mid = (s[Ea[:, 0]] + s[Ea[:, 1]]) / 2
        r = ratio[(mid > sE - 0.06) & (mid < sE + 0.06)]
        ridge = idx[cosphi[idx] > 0.9]
        # the outer silhouette in the bend plane: the outermost point per station (10 mm stations), smoothed once
        e1 = (U - L) / np.linalg.norm(U - L)
        e2 = np.cross(hinge, e1)
        pts = []
        for c in np.arange(sE - 0.09, sE + 0.09, 0.006):
            m = (s[ridge] >= c - 0.005) & (s[ridge] < c + 0.005)
            if m.sum() >= 3:
                q = P[ridge][m].mean(0) - L
                pts.append([q @ e1, q @ e2])
        pts = np.array(pts)
        pts[1:-1] = (pts[:-2] + 2 * pts[1:-1] + pts[2:]) / 4
        seg = np.diff(pts, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        sg = seg / np.maximum(ln[:, None], 1e-9)
        turn = np.degrees(np.arccos(np.clip((sg[:-1] * sg[1:]).sum(1), -1, 1)))
        arc = np.cumsum(ln)[:-1]
        best = max((turn[(arc >= x) & (arc < x + 0.015)].sum() for x in arc), default=0.0)
        # how far the outer corner stands out: the farthest outer point from the hinge, along the outward bisector of the two bones
        fore = (R @ (H - L)) / np.linalg.norm(H - L)
        bis = -(e1 + fore)
        bis /= np.linalg.norm(bis)
        pj = idx[(cosphi[idx] > 0.5) & (np.abs(s[idx] - sE) < 0.05)]
        stand = float(((P[pj] - L) @ bis).max())
        return {"p1": float(np.percentile(r, 1)), "p99": float(np.percentile(r, 99)), "max": float(r.max()), "turn15": float(best), "total_turn": float(turn.sum()), "stand_mm": stand * 1000}

    print("%s arm: elbow station %.0f mm; lower weight at +10/+18/+25 mm behind the joint on the posterior ridge: %s"
          % (side, sE * 1000, ["%.2f" % np.mean(wl[idx][(cosphi[idx] > 0.8) & (np.abs(s[idx] - (sE + o)) < 0.006)]) for o in (0.010, 0.018, 0.025)]))
    base = {deg: measure(V0, deg) for deg in (103, 130)}
    print("  %-34s " % "current shape" + "   ".join("%d: sharpest turn in 15 mm %4.1f of %5.1f deg, corner stands %5.1f mm, p1 %.2f p99 %.2f" % (d, m["turn15"], m["total_turn"], m["stand_mm"], m["p1"], m["p99"]) for d, m in base.items()))
    for h in (0.006, 0.010):
        for off in (0.0, 0.012, 0.022):
            for sig in (0.010, 0.016):
                V, amt = shape(h, off, sig)
                res = {deg: measure(V, deg) for deg in (103, 130)}
                print("  h %2.0f mm, %+3.0f mm, sigma %2.0f (rows %3d)   " % (h * 1000, off * 1000, sig * 1000, int((amt > 0.0005).sum()))
                      + "   ".join("%d: turn15 %4.1f (%+5.1f), stands %+5.1f mm, p1 %.2f p99 %.2f" % (d, m["turn15"], m["turn15"] - base[d]["turn15"], m["stand_mm"] - base[d]["stand_mm"], m["p1"], m["p99"]) for d, m in res.items()))


run("Left")
