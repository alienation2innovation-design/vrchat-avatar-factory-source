"""Forearm target R5, OFFLINE part (numpy only; no Blender; nothing written to the avatar).

Method (materially different from R4): NO reference surface is transferred and NO section is replaced.  The arm's own exterior is edited in place, same vertices and faces:
  A. groove fill: the radial height field of the arm's own surface is raised ONLY where it lies below the surface spanning the neighbouring crests (a one-sided relaxation:
     h <- max(h, blur(h))).  Crests never move, nothing is lowered, nothing is averaged into a tube; grooves narrower than a muscle mass close, broad masses stay.
  B. local strokes (r5_strokes.json): each one a recorded, named correction of a defect seen in a matched view (kind, centre, extent, amount), kept only if the views improve.
Everything is weighted to zero outside the permitted span.  Writes target_r5<tag>.npz (z4m vertex index -> new position) and offline previews (software renders, NOT captures).
Usage: python -B r5_build.py <tag> [strokes.json]"""
import json
import sys

import numpy as np
from PIL import Image

import r5_common as C

P = C.P
TAG = sys.argv[1] if len(sys.argv) > 1 else "a"
STROKES = json.loads(open(sys.argv[2]).read()) if len(sys.argv) > 2 else {"fill": {"radius_mm": 11.0, "soften_mm": 2.5}, "strokes": []}
LO_A, LO_B, HI_A, HI_B = 0.10, 0.20, 0.70, 0.80          # the package's permitted span: 0.0 mm at and above 0.10 (elbow side) and at and beyond 0.80 (toward the wrist ring)
NSEC = 144
ST = np.round(np.arange(-0.06, 1.0601, 0.01), 3)
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))

V, T, used, rest, tri = C.arm_mesh()
E, A, SPAN, E1, E2 = C.ELBOW, C.A, C.SPAN, C.E1, C.E2
# centreline: bbox centres of the limb's own cuts, cubic in s (as R4 did, so the frame is the arm's own)
cs, cc = [], []
for s in np.arange(0.0, 1.001, 0.02):
    q = P.limb_cut(rest, tri, E, A, SPAN, float(s))
    if len(q) >= 24:
        cs.append(s); cc.append((q.max(0) + q.min(0)) / 2)
cfit = [np.polyfit(cs, np.array(cc)[:, k], 3) for k in range(3)]
cen = lambda s: np.stack([np.polyval(cfit[k], s) for k in range(3)], -1)
theta = (np.arange(NSEC) + 0.5) / NSEC * 2 * np.pi - np.pi


def coords(X):
    s = (X - E) @ A / SPAN
    q = (X - E) - np.outer((X - E) @ A, A) - cen(s)
    return s, q, np.linalg.norm(q, axis=1), np.arctan2(q @ E2, q @ E1)


# ---- the arm's own radial height field H[station, angle] (metres), read from its sections
H = np.zeros((len(ST), NSEC))
for i, s in enumerate(ST):
    q = P.limb_cut(rest, tri, E, A, SPAN, float(s)) - cen(float(s))
    r = np.linalg.norm(q - np.outer(q @ A, A), axis=1)
    th = np.arctan2(q @ E2, q @ E1)
    o = np.argsort(th)
    H[i] = np.interp(theta, np.concatenate([th[o] - 2 * np.pi, th[o], th[o] + 2 * np.pi]), np.tile(r[o], 3))


def blur(F, sig_s, sig_t):
    def ker(sig):
        n = int(np.ceil(sig * 3)); x = np.arange(-n, n + 1); k = np.exp(-0.5 * (x / sig) ** 2); return k / k.sum()
    ks, kt = ker(sig_s), ker(sig_t)
    G = np.pad(F, ((len(ks) // 2,) * 2, (0, 0)), mode="edge")
    G = sum(ks[j] * G[j:j + len(F)] for j in range(len(ks)))
    G2 = np.pad(G, ((0, 0), (len(kt) // 2,) * 2), mode="wrap")
    return sum(kt[j] * G2[:, j:j + NSEC] for j in range(len(kt)))


# ---- A. groove fill: a morphological CLOSING of the height field with a disc of radius_mm on the surface (raise-only; a groove narrower than the disc's diameter is bridged
# at the height of its lower rim, a concavity broader than that is left).  The raise is then softened a little (soften_mm) so a filled groove has no flat floor edge.
fill = STROKES.get("fill") or {}
Hn = H.copy()
if fill:
    ds_mm = 0.01 * SPAN * 1000
    dt_mm = float(H.mean()) * 1000 * 2 * np.pi / NSEC
    rad = float(fill["radius_mm"])
    offs = [(i, j) for i in range(-int(rad / ds_mm) - 1, int(rad / ds_mm) + 2) for j in range(-int(rad / dt_mm) - 1, int(rad / dt_mm) + 2) if (i * ds_mm) ** 2 + (j * dt_mm) ** 2 <= rad ** 2]

    def morph(F, fn):
        G = np.pad(F, ((40, 40), (0, 0)), mode="edge")
        return fn([np.roll(np.roll(G, i, 0), j, 1) for i, j in offs], axis=0)[40:-40]

    Hc = morph(morph(H, np.max), np.min)
    Dr = np.maximum(Hc - H, 0.0)
    if fill.get("cord_radius_mm"):                                    # the opposite sign, at a smaller scale: a cord narrower than this disc's diameter standing proud of the
        rad = float(fill["cord_radius_mm"])                           # filled surface is lowered to the surface beside it (an OPENING); anything broader is left
        offs = [(i, j) for i in range(-int(rad / ds_mm) - 1, int(rad / ds_mm) + 2) for j in range(-int(rad / dt_mm) - 1, int(rad / dt_mm) + 2) if (i * ds_mm) ** 2 + (j * dt_mm) ** 2 <= rad ** 2]
        Dr = morph(morph(Hc, np.min), np.max) - H
    if fill.get("soften_mm"):
        Dr = blur(Dr, fill["soften_mm"] / ds_mm, fill["soften_mm"] / dt_mm)
    Hn = H + Dr * float(fill.get("amount", 1.0))
D_fill = Hn - H

# ---- B. local strokes: {"kind": "push", "s": centre, "theta_deg": centre, "ds": half-extent along the span, "dtheta_deg": half-extent around, "mm": amount (+ out, - in), "why", "view"}
D_str = np.zeros_like(H)
SS, TT = np.meshgrid(ST, np.degrees(theta), indexing="ij")
for k in [k for k in STROKES.get("strokes") or [] if k.get("kind") == "push"]:
    da = (TT - k["theta_deg"] + 180) % 360 - 180
    fs = np.exp(-0.5 * ((SS - k["s"]) / (k["ds"] / 2)) ** 2)
    ft = np.exp(-0.5 * (da / (k["dtheta_deg"] / 2)) ** 2) if k.get("dtheta_deg", 0) < 179 else 1.0
    D_str += k["mm"] / 1000 * fs * ft
# strokes that follow a path: {"kind": "path", "points": [[s, theta_deg], ...], "width_mm": full width across, "mm": amount}
for k in [k for k in STROKES.get("strokes") or [] if k.get("kind") == "path"]:
    pts = np.array(k["points"], float)
    ps = np.linspace(pts[0, 0], pts[-1, 0], 200)
    pt = np.interp(ps, pts[:, 0], pts[:, 1])
    rmm = float(H.mean()) * 1000
    d2 = np.full(SS.shape, 1e9)
    for a_, b_ in zip(ps, pt):
        d2 = np.minimum(d2, ((SS - a_) * SPAN * 1000) ** 2 + (np.radians((TT - b_ + 180) % 360 - 180) * rmm) ** 2)
    ends = smooth((SS - pts[0, 0]) / 0.06) * (1 - smooth((SS - pts[-1, 0] + 0.06) / 0.06)) if k.get("fade_ends", True) else 1.0
    D_str += k["mm"] / 1000 * np.exp(-0.5 * d2 / (k["width_mm"] / 2) ** 2) * ends
Wst = smooth((ST - LO_A) / (LO_B - LO_A)) * (1 - smooth((ST - HI_A) / (HI_B - HI_A)))
Wstr = smooth((ST - LO_A) / (float(STROKES.get("stroke_ramp_to", LO_B)) - LO_A)) * (1 - smooth((ST - HI_A) / (HI_B - HI_A)))
DT = D_fill * Wst[:, None] + D_str * Wstr[:, None]
if "--furrow" in sys.argv:
    Hb = blur(H, 12, 12)
    for i, s_ in enumerate(ST):
        if 0.08 <= s_ <= 0.6 and abs(s_ * 100 % 4) < 0.5:
            j = [j for j in range(NSEC) if 0 <= np.degrees(theta[j]) <= 150]
            jj = j[int(np.argmin((H - Hb)[i, j]))]
            print("s %.2f furrow theta %.0f depth %.1f mm" % (s_, np.degrees(theta[jj]), (H - Hb)[i, jj] * 1000))


def delta_at(s, th):
    fi = np.interp(s, ST, np.arange(len(ST)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(ST) - 2); t = fi - i0
    tb = (th + np.pi) / (2 * np.pi) * NSEC - 0.5
    j0 = np.floor(tb).astype(int); w = tb - j0
    g = lambda i, j: DT[i, j % NSEC]
    return (1 - t) * ((1 - w) * g(i0, j0) + w * g(i0, j0 + 1)) + t * ((1 - w) * g(i0 + 1, j0) + w * g(i0 + 1, j0 + 1))


def apply(X):
    s, q, r, th = coords(X)
    ok = (s > LO_A) & (s < HI_B) & (r < 0.36 * SPAN)
    d = np.where(ok, delta_at(np.clip(s, ST[0], ST[-1]), th), 0.0)
    return X + q / np.maximum(r[:, None], 1e-9) * d[:, None], d, s


Xn, d, s_all = apply(V)
moved = np.abs(d)
rep = {"schema": "lead-forearm-target-r5-offline/1", "tag": TAG, "candidate_sha256": P.CANDIDATE_SHA, "permitted_span": [LO_A, HI_B], "ramps": [LO_A, LO_B, HI_A, HI_B], "recipe": STROKES,
       "vertices_moved": int((moved > 1e-7).sum()), "max_out_mm": round(float(d.max()) * 1000, 2), "max_in_mm": round(float(d.min()) * 1000, 2),
       "max_outside_span_mm": round(float(moved[(s_all <= LO_A) | (s_all >= HI_B)].max()) * 1000, 6),
       "fill_grid": {"max_mm": round(float(D_fill.max()) * 1000, 2), "mean_mm_in_span": round(float(D_fill[(ST > .2) & (ST < .7)].mean()) * 1000, 2)}}
prof = []
for s in np.arange(0.1, 0.801, 0.05):
    i = int(np.argmin(np.abs(ST - s)))
    Hc, Ht = H[i], H[i] + DT[i]
    w_of = lambda Hx, dirv: float(np.ptp((np.outer(np.cos(theta), E1) + np.outer(np.sin(theta), E2)) @ dirv * Hx)) * 1000
    f = lambda Hx: np.abs(np.fft.rfft(Hx)) / NSEC * 2
    prof.append({"s": round(float(s), 2), "front_w": [round(w_of(Hc, C.SIDE), 1), round(w_of(Ht, C.SIDE), 1)], "side_w": [round(w_of(Hc, C.FRONT), 1), round(w_of(Ht, C.FRONT), 1)],
                 "mean_r": [round(float(Hc.mean()) * 1000, 1), round(float(Ht.mean()) * 1000, 1)],
                 "h6_14_pct": [round(float(np.sqrt((f(Hc)[6:15] ** 2).sum()) / Hc.mean() * 100), 2), round(float(np.sqrt((f(Ht)[6:15] ** 2).sum()) / Ht.mean() * 100), 2)],
                 "h2_5_pct": [round(float(np.sqrt((f(Hc)[2:6] ** 2).sum()) / Hc.mean() * 100), 2), round(float(np.sqrt((f(Ht)[2:6] ** 2).sum()) / Ht.mean() * 100), 2)]})
rep["profile_current_vs_target"] = prof
(C.OUT / ("r5_offline_%s.json" % TAG)).write_text(json.dumps(rep, indent=1))
print("theta of view directions (deg):", {n: round(float(np.degrees(np.arctan2(v @ E2, v @ E1))), 1) for n, v in C.VIEW.items()})
print(json.dumps({k: v for k, v in rep.items() if k != "profile_current_vs_target"}, indent=1))
for p_ in prof:
    print(p_)
np.savez_compressed(C.OUT / ("target_r5_%s.npz" % TAG), z4m_index=used, new=Xn, old=V, delta=d, s=s_all)
V1, T1, ue = C.subdivide(V, T)
if "--dense" in sys.argv:                                            # preview of the field carried by a subdivided surface (what the Blender step builds on the target only)
    V1, T1, _ = C.subdivide(V1, T1)
    X1 = apply(V1)[0]
else:
    X1 = np.concatenate([Xn, (Xn[ue[:, 0]] + Xn[ue[:, 1]]) / 2])
a_, b_ = C.render_views(V1, T1, colour=(150, 150, 190)), C.render_views(X1, T1, colour=(190, 172, 150))
for pair in (("front", "back"), ("inner", "outer")):
    ims = [a_[pair[0]], b_[pair[0]], a_[pair[1]], b_[pair[1]]]
    sheet = Image.new("RGB", (sum(i.width for i in ims) + 24, ims[0].height), (0, 0, 0))
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0)); x += im.width + 8
    sheet.save(C.OUT / ("offline_%s_%s_%s.png" % (TAG, pair[0], pair[1])))
