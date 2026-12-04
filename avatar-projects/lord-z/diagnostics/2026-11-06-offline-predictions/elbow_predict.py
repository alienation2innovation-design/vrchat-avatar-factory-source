"""READ-ONLY offline elbow prediction on z4i's cached component snapshot (no application, nothing written to the project).

Linear blend skinning of the forearm subtree about the recorded elbow hinge, for the current weights and for per-sector weight designs, measured the way the defect's
criterion names: bend onset relative to the LowerArm head, edge stretch p1 (inner collapse) / p99 in the bend zone, and how concentrated the outer corner's turn is."""
import json
import sys
from pathlib import Path

import numpy as np

SNAP = Path(r"C:\Projects\vrchat-avatar-factory\builds\_avatar\_component-snapshots")
SHA = "7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d"
z = np.load(SNAP / (SHA + ".npz"), allow_pickle=True)
meta = json.loads((SNAP / (SHA + ".json")).read_text(encoding="utf-8"))
body = meta["objects"]["Lord_Z_Base_Body"]
pre = body["prefix"] + "_"
V, E, W = z[pre + "verts"].astype(np.float64), z[pre + "edges"], z[pre + "weights"].astype(np.float64)
G = body["groups"]
bones = meta["rig"]["Armature"]["bones"]


def head(name):
    return np.array(bones[name]["matrix_local"], dtype=np.float64).reshape(4, 4)[:3, 3]


def subtree(name):
    out = {name}
    grew = True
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


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def analyse(side, designs, angles):
    U, L, H = head(side + "UpperArm"), head(side + "LowerArm"), head(side + "Hand")
    low = [G.index(b) for b in subtree(side + "LowerArm") if b in G]
    iu = G.index(side + "UpperArm")
    w_low0, w_up0 = W[:, low].sum(1), W[:, iu]
    a = (H - U) / np.linalg.norm(H - U)
    s = (V - U) @ a
    sE = float((L - U) @ a)
    arm = (w_low0 + w_up0 > 0.6) & (s > 0.06) & (s < np.linalg.norm(H - U) - 0.03)
    hinge = np.cross(L - U, H - L)
    hinge /= np.linalg.norm(hinge)
    rest_deg = np.degrees(np.arccos(np.clip(((U - L) @ (H - L)) / (np.linalg.norm(U - L) * np.linalg.norm(H - L)), -1, 1)))
    rest_bend = 180.0 - rest_deg
    # sign: positive rotation must close the angle
    Hp = rot(hinge, 5.0) @ (H - L) + L
    if np.linalg.norm(Hp - U) > np.linalg.norm(H - U):
        hinge = -hinge
    d_in = (rot(hinge, 5.0) @ (H - L)) - (H - L)
    d_in -= (d_in @ a) * a
    d_in /= np.linalg.norm(d_in)                                            # the fold side (anterior)
    radial = (V - U) - np.outer(s, a)
    # distance from the bone line: upper bone for stations before the elbow, lower after
    rr = np.linalg.norm(radial, axis=1)
    cosphi = np.where(rr > 1e-6, (radial @ (-d_in)) / np.maximum(rr, 1e-9), 0.0)   # +1 = posterior (outer corner), -1 = anterior (fold)
    idx = np.where(arm)[0]
    inarm = np.zeros(len(V), bool)
    inarm[idx] = True
    em = inarm[E[:, 0]] & inarm[E[:, 1]]
    Ea = E[em]
    L0 = np.linalg.norm(V[Ea[:, 0]] - V[Ea[:, 1]], axis=1)
    # current profile width (stations where the mean lower weight crosses 0.1 / 0.5 / 0.9)
    order = np.argsort(s[idx])
    ss, ww = s[idx][order], w_low0[idx][order]
    bins = np.arange(0.10, 0.34, 0.005)
    prof = [(c, ww[(ss >= c - 0.0025) & (ss < c + 0.0025)].mean()) for c in bins if ((ss >= c - 0.0025) & (ss < c + 0.0025)).sum() >= 3]
    cross = lambda t: next((c for c, m in prof if m >= t), None)  # noqa: E731
    print("%s: upper %.0f mm, elbow station %.0f mm, rest bend %.1f deg, arm verts %d, lower weight 0.1/0.5/0.9 at %s mm"
          % (side, np.linalg.norm(L - U) * 1000, sE * 1000, rest_bend, len(idx), [None if cross(t) is None else round(cross(t) * 1000) for t in (0.1, 0.5, 0.9)]))
    other = 1.0 - (w_low0 + w_up0)                                           # weight on anything else (shoulder, twist helpers): untouched

    def profile(post_w, ant_w, shift_post=0.0, shift_ant=0.0):
        """Per-sector lower weight: a smooth ramp centred on the elbow station; 10-90 width post_w on the posterior side, ant_w on the anterior side, interpolated between."""
        t = (cosphi + 1.0) / 2.0                                             # 1 posterior, 0 anterior
        w1090 = ant_w + (post_w - ant_w) * smooth(t)
        c = sE + shift_ant + (shift_post - shift_ant) * smooth(t)
        full = w1090 / 0.608
        new = smooth((s - (c - full / 2)) / full)
        share = np.clip(1.0 - other, 0.0, 1.0)
        return np.where(arm, new * share, w_low0)

    rows = []
    for name, wl in [("current", w_low0)] + [(n, profile(**kw)) for n, kw in designs]:
        rec = {"design": name, "rows_changed": int((np.abs(wl - w_low0) > 1e-4).sum())}
        for deg in angles:
            R = rot(hinge, deg - rest_bend)
            P = V + wl[:, None] * (((V - L) @ R.T + L) - V)
            ratio = np.linalg.norm(P[Ea[:, 0]] - P[Ea[:, 1]], axis=1) / np.maximum(L0, 1e-9)
            mid = (s[Ea[:, 0]] + s[Ea[:, 1]]) / 2
            zone = (mid > sE - 0.06) & (mid < sE + 0.06)
            r = ratio[zone]
            # bend onset: first 5 mm station whose vertices moved more than 1 mm on average
            mv = np.linalg.norm(P[idx] - V[idx], axis=1)
            onset = next((c for c in bins if ((s[idx] >= c - 0.0025) & (s[idx] < c + 0.0025)).sum() >= 3 and mv[(s[idx] >= c - 0.0025) & (s[idx] < c + 0.0025)].mean() > 0.001), None)
            # outer corner: the posterior ridge as a polyline in the bend plane, by rest station; how much of the turn happens within 15 mm of its apex
            ridge = idx[cosphi[idx] > 0.85]
            pts = []
            for c in np.arange(sE - 0.08, sE + 0.08, 0.005):
                m = (s[ridge] >= c - 0.0025) & (s[ridge] < c + 0.0025)
                if m.sum() >= 2:
                    q = P[ridge][m].mean(0)
                    pts.append(q - (q @ hinge) * hinge)
            pts = np.array(pts)
            seg = np.diff(pts, axis=0)
            seg = seg / np.maximum(np.linalg.norm(seg, axis=1)[:, None], 1e-9)
            turn = np.degrees(np.arccos(np.clip((seg[:-1] * seg[1:]).sum(1), -1, 1)))
            arc = np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))[:-1]
            apex = arc[np.argmax(turn)] if len(turn) else 0.0
            near = np.abs(arc - apex) <= 0.015
            # outer radius kept at the corner: posterior vertices near the joint, distance from the hinge line relative to rest
            pj = ridge[np.abs(s[ridge] - sE) < 0.012]
            d0 = np.linalg.norm((V[pj] - L) - np.outer((V[pj] - L) @ hinge, hinge), axis=1)
            d1 = np.linalg.norm((P[pj] - L) - np.outer((P[pj] - L) @ hinge, hinge), axis=1)
            rec[deg] = {"p1": round(float(np.percentile(r, 1)), 2), "p99": round(float(np.percentile(r, 99)), 2), "max": round(float(r.max()), 2), "over2x": int((r > 2).sum()),
                        "onset_vs_bone_mm": None if onset is None else round((onset - sE) * 1000), "turn_within_15mm_pct": round(float(turn[near].sum() / max(turn.sum(), 1e-9) * 100)),
                        "max_turn_per_5mm_deg": round(float(turn.max()), 1) if len(turn) else None, "outer_radius_kept": round(float(np.median(d1 / np.maximum(d0, 1e-9))), 2)}
        rows.append(rec)
    return rows


DESIGNS = [("post%d ant%d" % (pw, aw), dict(post_w=pw / 1000.0, ant_w=aw / 1000.0)) for pw, aw in ((40, 40), (28, 40), (20, 40), (12, 40), (40, 70), (20, 70), (12, 90))] + [("shift%+d w%d ant%d" % (sh, pw, aw), dict(post_w=pw / 1000.0, ant_w=aw / 1000.0, shift_post=sh / 1000.0)) for sh in (-10, -15, -20, -28) for pw in (40, 55, 70) for aw in (40,)] + [("trial09-like shift-28 w40, ant +12", dict(post_w=0.040, ant_w=0.040, shift_post=-0.028, shift_ant=0.012))]
ANG = [90, 120, 130]
for side in ("Left", "Right"):
    rows = analyse(side, DESIGNS, ANG)
    for rec in rows:
        print("  %-34s rows %4d" % (rec["design"], rec["rows_changed"]), end="")
        print("      " + "   ".join("%d: p1 %.2f p99 %.2f max %.2f o2x %d on %+d R %.2f" % (deg, rec[deg]["p1"], rec[deg]["p99"], rec[deg]["max"], rec[deg]["over2x"], rec[deg]["onset_vs_bone_mm"], rec[deg]["outer_radius_kept"]) for deg in ANG))
    if "--one" in sys.argv:
        break
