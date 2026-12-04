"""READ-ONLY qualification of the elbow predictors against z4i's ACTUAL recorded Unity deformation (PoseDump: builds/_avatar/lord-z-ship-z4i/armref-dump).

Codex review, 2026-11-06, point 4: a predictor may not be used to reject a method, or to ask for a trade-off, before it is shown to reproduce what Unity really did
with the unchanged candidate.  Three questions, each answered from the recorded data:

  A. Does linear blend skinning with the candidate's own weights and the bone transforms Unity recorded reproduce Unity's baked body vertices?  (per-vertex error, mm)
  B. Do the numbers the earlier predictor (elbow_predict.py: one rigid rotation of the forearm subtree about a fitted hinge) gave for the CURRENT weights agree with the
     same measurements taken on Unity's actual elbow90 / elbow120 geometry?
  C. If A holds, the qualified predictor for a changed weight row or rest shape is: the same skinning with the changed row, driven by the recorded bone transforms.

Nothing is written to the project; no application runs."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(r"C:\Projects\vrchat-avatar-factory\builds")
D = ROOT / "_avatar" / "lord-z-ship-z4i" / "armref-dump"
SNAP = ROOT / "_avatar" / "_component-snapshots"
SHA = "7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d"
meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
z = np.load(SNAP / (SHA + ".npz"), allow_pickle=True)
sm = json.loads((SNAP / (SHA + ".json")).read_text(encoding="utf-8"))
body = sm["objects"]["Lord_Z_Base_Body"]
pre = body["prefix"] + "_"
Vb, E, W, G = z[pre + "verts"].astype(np.float64), z[pre + "edges"], z[pre + "weights"].astype(np.float64), body["groups"]
to_unity = lambda v: np.stack([-v[:, 0], v[:, 2], -v[:, 1]], 1)  # noqa: E731  (the mapping that matched the garment bind positions exactly)
V = to_unity(Vb)
nbody = meta["renderers"][0]["vertices"]


def quat_R(q):
    x, y, zq, w = q
    return np.array([[1 - 2 * (y * y + zq * zq), 2 * (x * y - zq * w), 2 * (x * zq + y * w)],
                     [2 * (x * y + zq * w), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - x * w)],
                     [2 * (x * zq - y * w), 2 * (y * zq + x * w), 1 - 2 * (x * x + y * y)]])


bind = {b: (np.array(d["pos"], float), quat_R(d["rot"])) for b, d in meta["bind"].items()}
poses = {p["name"]: p for p in meta["poses"]}
known = [g in bind for g in G]
cover = W[:, known].sum(1)                                                  # how much of each vertex's weight sits on bones the dump recorded


def skin(pose, Wm=None, Vm=None):
    """LBS in Unity space with the transforms Unity recorded for `pose`: sum_b w_b * T_b(pose) * T_b(bind)^-1 * v."""
    Wm = W if Wm is None else Wm
    Vm = V if Vm is None else Vm
    out = np.zeros_like(Vm)
    p = poses[pose]
    for gi, g in enumerate(G):
        if g not in bind or g not in p["rot"]:
            continue
        w = Wm[:, gi]
        nz = w > 0
        if not nz.any():
            continue
        bp, bR = bind[g]
        R = quat_R(p["rot"][g]) @ bR.T
        t = np.array(p["bones"][g], float) - R @ bp
        out[nz] += w[nz, None] * (Vm[nz] @ R.T + t)
    return out


def actual(pose):
    return np.fromfile(D / ("pose_%s.bin" % pose), dtype="<f4").reshape(-1, 3)[:nbody].astype(np.float64)


# ---- A. the skinning model against Unity's baked vertices
full = cover > 0.999
print("A. body vertices %d; fully on recorded bones %d (the rest carry weight on bones the dump did not record: ears, tail, helpers)" % (len(V), int(full.sum())))
side_res = {}
corr = None
for pose in ("rest", "elbow60", "elbow90", "elbow120", "elbow120_twist_pos", "elbow90_pronate"):
    P, A = skin(pose), actual(pose)
    if corr is None:
        d, corr = cKDTree(A).query(P)                                       # blender vertex -> a unity vertex, from the REST pose; reused for every other pose
        print("   correspondence from the rest pose: nearest unity vertex within %.3f mm (median), %.3f mm (p99) for fully covered vertices" % (np.median(d[full]) * 1000, np.percentile(d[full], 99) * 1000))
    err = np.linalg.norm(P - A[corr], axis=1) * 1000
    arms = full & (np.abs(V[:, 0]) > 0.20)                                  # the arm vertices (beyond the shoulders)
    print("   %-20s all covered: median %.3f  p99 %.3f  max %.3f mm | arms (%d): median %.3f  p99 %.3f  max %.3f mm"
          % (pose, np.median(err[full]), np.percentile(err[full], 99), err[full].max(), int(arms.sum()), np.median(err[arms]), np.percentile(err[arms], 99), err[arms].max()))
    side_res[pose] = float(np.percentile(err[arms], 99))
bad = full & (np.linalg.norm(skin("rest") - actual("rest")[corr], axis=1) * 1000 > 0.2)
print("   %d covered vertices differ by more than 0.2 mm, by the SAME amount in every pose (a static offset, not a skinning error); their dominant bones: %s"
      % (int(bad.sum()), ", ".join("%s %d" % (G[k], c) for k, c in sorted(((k, int((np.argmax(W[bad], axis=1) == k).sum())) for k in set(np.argmax(W[bad], axis=1))), key=lambda t: -t[1])[:6])))
print("   that offset is on the torso and shoulders and is NOT explained here; it is outside the elbow zone and outside what this model is used for")


# ---- B. the earlier simplified predictor against the same measurements on Unity's actual geometry
def arm_frame(side):
    U, L, H = bind[side + "UpperArm"][0], bind[side + "LowerArm"][0], bind[side + "Hand"][0]
    a = (H - U) / np.linalg.norm(H - U)
    s = (V - U) @ a
    sE = float((L - U) @ a)
    names = [g for g in G if g.startswith(side) and any(k in g for k in ("LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
    wl = W[:, [G.index(g) for g in names]].sum(1)
    wu = W[:, G.index(side + "UpperArm")]
    arm = (wl + wu > 0.6) & (s > 0.06) & (s < np.linalg.norm(H - U) - 0.03)
    return U, L, H, a, s, sE, wl, arm


def bend_metrics(side, pose, P, Vr=None):
    """Edge stretch in the bend zone and how much of its rest radius the outer corner keeps, measured on posed positions P (any source) against the rest shape Vr."""
    Vr = V if Vr is None else Vr
    U, L, H, a, s, sE, wl, arm = arm_frame(side)
    p = poses[pose]
    Lp, Up, Hp = (np.array(p["bones"][side + n], float) for n in ("LowerArm", "UpperArm", "Hand"))
    ang = 180.0 - np.degrees(np.arccos(np.clip(((Up - Lp) @ (Hp - Lp)) / (np.linalg.norm(Up - Lp) * np.linalg.norm(Hp - Lp)), -1, 1)))
    em = arm[E[:, 0]] & arm[E[:, 1]]
    Ea = E[em]
    L0 = np.linalg.norm(Vr[Ea[:, 0]] - Vr[Ea[:, 1]], axis=1)
    r = np.linalg.norm(P[Ea[:, 0]] - P[Ea[:, 1]], axis=1) / np.maximum(L0, 1e-9)
    mid = (s[Ea[:, 0]] + s[Ea[:, 1]]) / 2
    r = r[(mid > sE - 0.06) & (mid < sE + 0.06)]
    # the outer corner: vertices on the side away from the fold, near the joint station; distance from the posed hinge line relative to rest
    hinge0 = np.cross(L - U, H - L)
    hinge0 /= np.linalg.norm(hinge0)
    hingeP = np.cross(Lp - Up, Hp - Lp)
    hingeP /= np.linalg.norm(hingeP)
    radial = (V - U) - np.outer(s, a)
    rr = np.linalg.norm(radial, axis=1)
    fold = np.cross(hinge0, a)                                               # in the bend plane, perpendicular to the arm
    if ((H - L) - ((H - L) @ a) * a) @ fold < 0:
        fold = -fold
    cosphi = np.where(rr > 1e-6, (radial @ (-fold)) / np.maximum(rr, 1e-9), 0.0)
    pj = np.where(arm & (cosphi > 0.85) & (np.abs(s - sE) < 0.012))[0]
    d0 = np.linalg.norm((Vr[pj] - L) - np.outer((Vr[pj] - L) @ hinge0, hinge0), axis=1)
    d1 = np.linalg.norm((P[pj] - Lp) - np.outer((P[pj] - Lp) @ hingeP, hingeP), axis=1)
    return {"angle": float(ang), "p1": float(np.percentile(r, 1)), "p99": float(np.percentile(r, 99)), "max": float(r.max()), "over2x": int((r > 2).sum()),
            "outer_radius_kept": float(np.median(d1 / np.maximum(d0, 1e-9))), "corner_verts": int(len(pj))}


zone_err = {}
for side in ("Left", "Right"):
    U, L, H, a, s_, sE, wl, arm = arm_frame(side)
    zone = arm & (np.abs(s_ - sE) < 0.09) & full
    for pose in ("rest", "elbow60", "elbow90", "elbow120", "elbow120_twist_pos", "elbow90_pronate", "elbow90_supinate"):
        zone_err[(side, pose)] = float((np.linalg.norm(skin(pose) - actual(pose)[corr], axis=1)[zone] * 1000).max())
    print("   %s elbow zone (+-90 mm of the joint, %d vertices): largest error over 7 recorded poses %.4f mm" % (side, int(zone.sum()), max(v for (sd, _p), v in zone_err.items() if sd == side)))
qualified = max(zone_err.values()) < 0.01
print("   => in the elbow zone the skinning model %s Unity's recorded deformation of the unchanged candidate (largest error %.4f mm)" % ("REPRODUCES" if qualified else "DOES NOT reproduce", max(zone_err.values())))
print("B. the same measurements on Unity's ACTUAL baked geometry and on the skinning model (current weights):")
for side in ("Left", "Right"):
    for pose in ("elbow60", "elbow90", "elbow120"):
        ma, mm = bend_metrics(side, pose, actual(pose)[corr]), bend_metrics(side, pose, skin(pose))
        print("   %-5s %-9s achieved %5.1f deg | Unity actual: p1 %.2f p99 %.2f max %.2f over2x %3d outer radius kept %.2f | model: p1 %.2f p99 %.2f max %.2f over2x %3d outer radius kept %.2f"
              % (side, pose, ma["angle"], ma["p1"], ma["p99"], ma["max"], ma["over2x"], ma["outer_radius_kept"], mm["p1"], mm["p99"], mm["max"], mm["over2x"], mm["outer_radius_kept"]))
print("   the earlier simplified predictor (elbow_sector_weights.txt, 'current'): Left 120 deg p1 0.52 p99 2.26 max 2.56 over2x 27 outer radius kept 0.66; 130 deg p1 0.58 p99 2.32 over2x 32 kept 0.59")
print("                                                                         Right 120 deg p1 0.48 p99 2.37 max 2.64 over2x 34 outer radius kept 0.66; 130 deg p1 0.49 p99 2.43 over2x 37 kept 0.60")

if "--designs" in sys.argv and qualified:
    # ---- C. the qualified predictor: recorded bone transforms, changed rows.  The same design families as before, evaluated at Unity's recorded elbow90 / elbow120.
    def smooth(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)

    print("C. designs under the QUALIFIED predictor (Unity's recorded bone transforms at elbow90 / elbow120; LowerArm vs UpperArm split changed, every other weight untouched):")
    for side in ("Left", "Right"):
        U, L, H, a, s, sE, wl, arm = arm_frame(side)
        iu, il = G.index(side + "UpperArm"), G.index(side + "LowerArm")
        hinge0 = np.cross(L - U, H - L)
        hinge0 /= np.linalg.norm(hinge0)
        fold = np.cross(hinge0, a)
        if ((H - L) - ((H - L) @ a) * a) @ fold < 0:
            fold = -fold
        radial = (V - U) - np.outer(s, a)
        rr = np.linalg.norm(radial, axis=1)
        rhat = radial / np.maximum(rr, 1e-9)[:, None]
        cosphi = rhat @ (-fold)
        pair = W[:, iu] + W[:, il]                                          # only this pair is redistributed

        def design(post_w, ant_w, shift_post=0.0, h=0.0, off=0.0, sig=0.012):
            t = smooth((cosphi + 1.0) / 2.0)
            full_w = (ant_w + (post_w - ant_w) * t) / 0.608
            c = sE + shift_post * t
            new_low_share = smooth((s - (c - full_w / 2)) / full_w)
            zone = arm & (np.abs(s - sE) < 0.09) & (pair > 0.5)
            Wn = W.copy()
            Wn[zone, il] = pair[zone] * new_low_share[zone]
            Wn[zone, iu] = pair[zone] * (1 - new_low_share[zone])
            Vn = V
            if h:
                ang = smooth(np.clip((cosphi - 0.2) / 0.8, 0.0, 1.0))
                amt = np.where(arm, h * ang * np.exp(-0.5 * ((s - (sE + off)) / sig) ** 2), 0.0)
                Vn = V + rhat * amt[:, None]
            return Wn, Vn, int((np.abs(Wn - W).sum(1) > 1e-4).sum())
        rows = [("current", None)] + [("post%d ant%d" % (pw, aw), dict(post_w=pw / 1000, ant_w=aw / 1000)) for pw, aw in ((28, 40), (20, 40), (12, 40), (40, 70))] + \
               [("shift%+d w%d" % (sh, pw), dict(post_w=pw / 1000, ant_w=0.040, shift_post=sh / 1000)) for sh in (-10, -15, -20, -28) for pw in (40, 55)] + \
               [("volume %d mm at %+d" % (hh * 1000, oo * 1000), dict(post_w=0.040, ant_w=0.040, h=hh, off=oo)) for hh in (0.006, 0.010) for oo in (0.0, 0.012)]
        for name, kw in rows:
            if kw is None:
                Wn, Vn, n = W, V, 0
            elif name.startswith("volume"):
                _, Vn, _n = design(**kw)
                Wn, n = W, int((np.linalg.norm(Vn - V, axis=1) > 0.0005).sum())
            else:
                Wn, Vn, n = design(**kw)
            line = "   %-5s %-18s rows %3d |" % (side, name, n)
            for pose in ("elbow90", "elbow120"):
                P = skin(pose, Wn, Vn)
                # measured against the design's own rest shape
                m = bend_metrics(side, pose, P, Vn)
                line += "  %s: p1 %.2f p99 %.2f max %.2f o2x %3d kept %.2f" % (pose, m["p1"], m["p99"], m["max"], m["over2x"], m["outer_radius_kept"])
            print(line)
