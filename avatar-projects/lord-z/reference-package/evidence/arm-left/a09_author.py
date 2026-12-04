"""Arm candidate lineage A, OFFLINE: the forearm as an AUTHORED surface (method "authored section loft").

What is different from a07 (furrow filling / cord lowering) and from the R4 / R5 targets: those all computed the result FROM the existing relief (close a furrow, lower a
cord, add a reference's difference), so every cord boundary of the generated surface survived as a smaller copy of itself.  Here the existing relief is not an input at
all.  Between the elbow blend and the hand boundary the surface is rebuilt from three authored layers and the mesh is placed ON it:
  1. the SILHOUETTE: each section's girth, centre and oval (angular harmonics 0..`base_harmonics` of the candidate's own sections, smoothed along the arm over
     `base_smooth_mm`).  This is the arm's size, taper and the turn of its oval from the elbow's width to the wrist's flat; no cord can pass it (a cord is harmonic 6+).
  2. the MASSES: a few broad forms defined in the arm's own anatomical frame (angle psi about the forearm axis: 0 = lateral / outer, 90 = anterior / the side the
     elbow folds toward, 180 = medial / body side, 270 = posterior), each a path psi(t), a width and a fullness curve along the arm (t = 0 elbow, 1 wrist hinge).
  3. the PLANES: shallow negative forms (the hollow between the two flexor-side masses in front, the flat of the ulnar border behind).
Everything is a parameter in a JSON file; nothing is read from a reference surface.  The field is stored on a grid; the Blender step s02 evaluates it on a locally
subdivided forearm and REPLACES each vertex's radius (it does not add a difference).

Writes author_<tag>.npz / .json, and matched offline previews (existing surface and authored surface lofted on the same dense grid, four checked views).
Usage: python -B a09_author.py <design full npz> <out tag> [params.json]"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

import arm_common as C

DESIGN, TAG = sys.argv[1], sys.argv[2]
PRM = {
    "base_harmonics": 2, "base_smooth_mm": 16.0, "end_harmonics": 5, "end_smooth_mm": 5.0, "end_from_before_hinge_mm": 26.0,
    "in_mm": [14.0, 62.0],                      # elbow side: the authored surface fades in between these distances from the elbow centre
    "out_before_end_mm": [13.0, 2.0],           # hand side: fades out just before the transition zone's end (the protected hand begins beyond it)
    "masses": [
        {"name": "radial mass (brachioradialis and the long radial extensor)", "psi_deg": [28.0, 78.0], "width_deg": [42.0, 30.0], "peak_t": 0.24, "rise_t": 0.20, "fall_t": 0.42, "tail": 0.16, "amount": 0.085},
        {"name": "flexor mass (the common flexor belly on the body side)", "psi_deg": [168.0, 188.0], "width_deg": [48.0, 36.0], "peak_t": 0.30, "rise_t": 0.24, "fall_t": 0.42, "tail": 0.10, "amount": 0.075},
        {"name": "extensor mass (the finger extensors on the outer back)", "psi_deg": [-58.0, -18.0], "width_deg": [36.0, 30.0], "peak_t": 0.34, "rise_t": 0.26, "fall_t": 0.40, "tail": 0.08, "amount": 0.045},
        {"name": "front hollow (between the radial and flexor masses, below the elbow fold)", "psi_deg": [98.0, 128.0], "width_deg": [24.0, 30.0], "peak_t": 0.16, "rise_t": 0.16, "fall_t": 0.34, "tail": 0.0, "amount": -0.045},
        {"name": "ulnar border (the flat of the bone behind)", "psi_deg": [252.0, 262.0], "width_deg": [26.0, 26.0], "peak_t": 0.55, "rise_t": 0.45, "fall_t": 0.50, "tail": 0.35, "amount": -0.030},
    ],
    "girth": {"fullness_amount": 0.0, "fullness_peak_t": 0.26, "fullness_width_t": 0.22},     # optional authored change of the silhouette's fullness below the elbow
}
if len(sys.argv) > 3:
    PRM.update(json.loads(open(sys.argv[3]).read()))
Z = np.load(C.OUT / DESIGN, allow_pickle=True)
PA = np.load(C.OUT.parent / "session" / "candidate" / "parent_arrays.npz", allow_pickle=True)
T = PA["body_tri"].astype(int)
V0, V = Z["body_old"].astype(float), Z["body_new"].astype(float)
unit = lambda v: v / np.linalg.norm(v)
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
NSEC = 180
theta = (np.arange(NSEC) + 0.5) / NSEC * 2 * np.pi - np.pi
ee = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); ee = np.unique(np.sort(ee, 1), axis=0)
FWD = np.array([0.0, -1.0, 0.0])                # the avatar faces -y


def cut(X, o, a, s_m, sg, radius=0.14):
    d = (X - o) @ a - s_m
    e = ee[(d[ee[:, 0]] * d[ee[:, 1]]) < 0]
    t = d[e[:, 0]] / (d[e[:, 0]] - d[e[:, 1]])
    q = X[e[:, 0]] + (X[e[:, 1]] - X[e[:, 0]]) * t[:, None]
    return q[(np.linalg.norm(q - (o + a * s_m), axis=1) < radius) & (sg * q[:, 0] > 0.15)]


def gsmooth(F, sig):
    n = int(np.ceil(sig * 3)); x = np.arange(-n, n + 1); k = np.exp(-0.5 * (x / sig) ** 2); k /= k.sum()
    G = np.pad(F, ((n, n),) + ((0, 0),) * (F.ndim - 1), mode="edge")
    return sum(k[j] * G[j:j + len(F)] for j in range(len(k)))


def bump(t, peak, rise, fall, tail):
    """fullness along the arm: smooth rise to the peak, smooth fall to a tendon-level tail"""
    up = smooth((t - (peak - rise)) / rise)
    down = 1 - smooth((t - peak) / fall)
    return np.where(t < peak, up, tail + (1 - tail) * down)


out, rep = {}, {"schema": "lead-arm-candidate-authored-forearm/1", "design": DESIGN, "tag": TAG, "parameters": PRM, "sides": {},
                "frame": "psi about the forearm axis: 0 lateral (outer), 90 anterior (the side the elbow folds toward), 180 medial (body side), 270 posterior; t = 0 elbow centre, 1 wrist hinge"}
Vc = V.copy()
LOFT = {}
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    centre, fd = Z["%s_zone_centre" % side], unit(Z["%s_zone_fd" % side])
    s_hinge = float((Z["%s_new_Hand" % side] - centre) @ fd)
    s_end = float(Z["%s_zone_s_end" % side])
    ant = unit(FWD - fd * (FWD @ fd))                                     # anterior: the elbow folds forward (the forearm already leans that way from the upper arm)
    lat = unit(np.cross(ant, fd)) * sg                                    # lateral: away from the body
    assert lat[0] * sg > 0.3, "lateral must point away from the body"
    e1, e2 = lat, ant
    ST = np.round(np.arange(-0.02, s_end + 0.0201, 0.002), 4)
    cen = []
    for s in ST:
        q = cut(V, centre, fd, float(s), sg); cen.append((q.max(0) + q.min(0)) / 2)
    cen = np.array(cen)
    cfit = [np.polyfit(ST, cen[:, k], 4) for k in range(3)]
    cline = lambda s: np.stack([np.polyval(cfit[k], s) for k in range(3)], -1)
    H = np.zeros((len(ST), NSEC))
    for i, s in enumerate(ST):
        q = cut(V, centre, fd, float(s), sg) - cline(float(s))
        r = np.linalg.norm(q - np.outer(q @ fd, fd), axis=1); th = np.arctan2(q @ e2, q @ e1); o = np.argsort(th)
        H[i] = np.interp(theta, np.concatenate([th[o] - 2 * np.pi, th[o], th[o] + 2 * np.pi]), np.tile(r[o], 3))
    # 1. silhouette
    F = np.fft.rfft(H, axis=1)
    Fb = np.zeros_like(F); nb = int(PRM["base_harmonics"])
    Fb[:, :nb + 1] = gsmooth(F[:, :nb + 1], PRM["base_smooth_mm"] / 2.0)
    base = np.fft.irfft(Fb, n=NSEC, axis=1)
    # toward the hand the silhouette must follow the real flare into the hand base (still without wrinkles): more harmonics, little smoothing along the arm
    Fe = np.zeros_like(F); ne = int(PRM["end_harmonics"]); Fe[:, :ne + 1] = gsmooth(F[:, :ne + 1], PRM["end_smooth_mm"] / 2.0)
    we = smooth((ST - (s_hinge - PRM["end_from_before_hinge_mm"] / 1000)) / (PRM["end_from_before_hinge_mm"] / 1000))[:, None]
    base = base * (1 - we) + np.fft.irfft(Fe, n=NSEC, axis=1) * we
    r0 = base.mean(1)
    t = ST / s_hinge
    g = PRM["girth"]
    base = base * (1 + g["fullness_amount"] * np.exp(-0.5 * ((t - g["fullness_peak_t"]) / g["fullness_width_t"]) ** 2))[:, None]
    for gt in PRM.get("girth_terms", []):                              # further authored silhouette terms (e.g. the taper of the lower third)
        base = base * (1 + gt["amount"] * np.exp(-0.5 * ((t - gt["peak_t"]) / gt["width_t"]) ** 2))[:, None]
    # 2 + 3. masses and planes
    R = base.copy(); layers = []
    for m in PRM["masses"]:
        psi = np.radians(m["psi_deg"][0] + (m["psi_deg"][1] - m["psi_deg"][0]) * smooth(t))
        wid = np.radians(m["width_deg"][0] + (m["width_deg"][1] - m["width_deg"][0]) * np.clip(t, 0, 1))
        d = (theta[None, :] - psi[:, None] + np.pi) % (2 * np.pi) - np.pi
        A = m["amount"] * bump(t, m["peak_t"], m["rise_t"], m["fall_t"], m["tail"])
        L = (A * r0)[:, None] * np.exp(-0.5 * np.abs(d / wid[:, None]) ** float(m.get("power", 2.0)))
        R += L; layers.append({"name": m["name"], "max_mm": round(float(np.abs(L).max()) * 1000, 2)})
    w = smooth((ST * 1000 - PRM["in_mm"][0]) / (PRM["in_mm"][1] - PRM["in_mm"][0])) * (1 - smooth((ST - (s_end - PRM["out_before_end_mm"][0] / 1000)) / ((PRM["out_before_end_mm"][0] - PRM["out_before_end_mm"][1]) / 1000)))
    Hn = H + w[:, None] * (R - H)
    out.update({"%s_ST" % side: ST, "%s_R" % side: R, "%s_w" % side: w, "%s_cfit" % side: np.array(cfit), "%s_e1" % side: e1, "%s_e2" % side: e2, "%s_centre" % side: centre, "%s_fd" % side: fd,
                "%s_s_hinge" % side: s_hinge, "%s_s_end" % side: s_end, "%s_H_before" % side: H, "%s_H_after" % side: Hn})
    # the coarse body on the authored surface (for the cuff fit and for whole-figure context)
    sv = (V - centre) @ fd
    q = V - cline(sv); q = q - np.outer(q @ fd, fd)
    r = np.linalg.norm(q, axis=1); th = np.arctan2(q @ e2, q @ e1)
    okv = (sv > ST[0]) & (sv < s_end) & (r < 0.12) & (sg * V[:, 0] > 0.15)
    fi = np.interp(sv[okv], ST, np.arange(len(ST))); i0 = np.clip(np.floor(fi).astype(int), 0, len(ST) - 2); tt = fi - i0
    tb = (th[okv] + np.pi) / (2 * np.pi) * NSEC - 0.5; j0 = np.floor(tb).astype(int); wq = tb - j0
    bil = lambda G_: (1 - tt) * ((1 - wq) * G_[i0, j0 % NSEC] + wq * G_[i0, (j0 + 1) % NSEC]) + tt * ((1 - wq) * G_[i0 + 1, j0 % NSEC] + wq * G_[i0 + 1, (j0 + 1) % NSEC])
    wv = np.interp(sv[okv], ST, w)
    rn = r[okv] + wv * (bil(R) - r[okv])
    Vc[okv] = V[okv] + q[okv] / np.maximum(r[okv, None], 1e-9) * (rn - r[okv])[:, None]
    fa = lambda Hx: np.abs(np.fft.rfft(Hx, axis=1)) / NSEC * 2
    mid = (ST > 0.07) & (ST < s_hinge - 0.03)
    band = lambda Hx, a, b: round(float(np.sqrt((fa(Hx)[mid][:, a:b] ** 2).sum(1)).mean() / Hx[mid].mean() * 100), 2)
    hand_side = np.cross(fd, np.array([0, 0, 1.0]))
    rep["sides"][side] = {"hinge_s_mm": round(s_hinge * 1000, 1), "zone_end_s_mm": round(s_end * 1000, 1), "anterior": [round(float(x), 3) for x in ant], "lateral": [round(float(x), 3) for x in lat],
                          "authored_span_mm_from_elbow_centre": [PRM["in_mm"][0], round(s_end * 1000 - PRM["out_before_end_mm"][1], 1)], "fully_authored_span_mm": [PRM["in_mm"][1], round(s_end * 1000 - PRM["out_before_end_mm"][0], 1)],
                          "layers": layers, "surface_change_mm (min, max)": [round(float((Hn - H).min()) * 1000, 2), round(float((Hn - H).max()) * 1000, 2)],
                          "girth_mm_every_30mm (before, after)": [[int(round(s * 1000)), round(float(2 * np.pi * H[i].mean()) * 1000, 1), round(float(2 * np.pi * Hn[i].mean()) * 1000, 1)] for i, s in enumerate(ST) if abs((s * 1000) % 30) < 1e-6 and s > 0],
                          "relief_pct_of_radius (before, after)": {"harmonics_2_3 (oval, sides)": [band(H, 2, 4), band(Hn, 2, 4)], "harmonics_4_5 (broad masses)": [band(H, 4, 6), band(Hn, 4, 6)],
                                                                     "harmonics_6_14 (straps and cords)": [band(H, 6, 15), band(Hn, 6, 15)], "harmonics_15_40 (wrinkles)": [band(H, 15, 41), band(Hn, 15, 41)]},
                          "coarse_vertices_moved": int((np.linalg.norm(Vc - V, axis=1)[okv] > 1e-7).sum())}
    # dense lofts of both surfaces on the same grid for the preview
    sel = (ST >= 0.0)
    ring = lambda Hx: (cline(ST[sel])[:, None, :] + Hx[sel][:, :, None] * (np.cos(theta)[None, :, None] * e1 + np.sin(theta)[None, :, None] * e2)).reshape(-1, 3)
    ns = int(sel.sum()); idx = np.arange(ns * NSEC).reshape(ns, NSEC)
    a_, b_, c_, d_ = idx[:-1], np.roll(idx, -1, 1)[:-1], idx[1:], np.roll(idx, -1, 1)[1:]
    LT = np.concatenate([np.stack([a_, b_, c_], -1).reshape(-1, 3), np.stack([b_, d_, c_], -1).reshape(-1, 3)])
    LOFT[side] = (ring(H), ring(Hn), LT, cline(np.array([s_hinge * 0.5])), fd, s_hinge)
np.savez_compressed(C.OUT / ("author_%s.npz" % TAG), coarse_body=Vc, **out)
(C.OUT / ("author_%s.json" % TAG)).write_text(json.dumps(rep, indent=1))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("anterior", "lateral")} for k, v in rep["sides"].items()}, indent=1))
VF = C.VF
for side in ("Left", "Right"):
    A0, A1, LT, mid_, fd, sh = LOFT[side]
    hand = (V[:, 0] * (1 if side == "Left" else -1) > 0.2)
    Tk = T[hand[T].all(1)]
    # context: the candidate's hand and elbow (coarse body, authored) drawn with the loft over the zone
    rows = []
    for view in ("front", "back", "lateral", "medial"):
        ims = []
        for label, loft, body in (("EXISTING (v006 base surface, dense resample)", A0, V), ("AUTHORED %s" % TAG, A1, Vc)):
            X = np.concatenate([body, loft]); TT = np.concatenate([Tk[~(((body[Tk] - Z["%s_zone_centre" % side]) @ fd > 0.004).all(1) & ((body[Tk] - Z["%s_zone_centre" % side]) @ fd < float(Z["%s_zone_s_end" % side]) - 0.004).all(1))], LT + len(body)])
            im = C.render(X, TT, view, side.lower(), mid_[0], 210, 430, axis=fd, up=-fd, px_per_mm=1.6)
            ImageDraw.Draw(im).text((6, 6), "%s | %s arm | %s" % (label, side.lower(), view), fill=(255, 255, 120))
            ims.append(im)
        row = Image.new("RGB", (sum(i.width for i in ims) + 6, ims[0].height), (0, 0, 0)); x = 0
        for im in ims:
            row.paste(im, (x, 0)); x += im.width + 6
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width * 4 + 24, rows[0].height), (0, 0, 0))
    for k, r_ in enumerate(rows):
        sheet.paste(r_, (k * (rows[0].width + 8), 0))
    sheet.save(C.OUT / ("author_%s_%s.png" % (TAG, side.lower())))
