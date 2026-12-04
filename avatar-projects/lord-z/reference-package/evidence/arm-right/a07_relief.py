"""Arm candidate lineage A, OFFLINE: the forearm's broad relief.  NOT another narrow radial variant: it works at the scale of the strap boundaries themselves.
On the candidate's own forearm (after the taper), read as a height field around the forearm's own centreline:
  * furrows up to about twice `furrow_radius_mm` wide (the diagonal boundaries between the strap-like bands) are raised toward the surface spanning their rims by
    `furrow_amount` (not to it: a division between two masses must stay readable under skin, as a shallow change of plane);
  * cords narrower than about twice `cord_radius_mm` are lowered to the surface beside them;
  * masses broader than that (the forearm's fullness below the elbow, the flexor and extensor sides, the oval turning toward the wrist) are not moved.
The field is stored on a grid so the Blender step can evaluate it on a locally subdivided forearm (the coarse mesh cannot carry it).  Writes relief_<tag>.npz, a JSON
and an offline preview on the coarse mesh.  Usage: python -B a07_relief.py <design tag> [params.json]"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

import arm_common as C

TAG = sys.argv[1]
PRM = {"furrow_radius_mm": 20.0, "furrow_amount": 0.7, "cord_radius_mm": 9.0, "soften_mm": 7.0, "in_from_mm": 8.0, "in_to_mm": 40.0, "out_before_hinge_mm": [45.0, 18.0]}
if len(sys.argv) > 2:
    PRM.update(json.loads(open(sys.argv[2]).read()))
Z = np.load(C.OUT / ("design_%s.npz" % TAG), allow_pickle=True)
PA = np.load(C.OUT.parent / "session" / "candidate" / "parent_arrays.npz", allow_pickle=True)
T = PA["body_tri"].astype(int)
V0, V = Z["V_old"], Z["V_new"]
unit = lambda v: v / np.linalg.norm(v)
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
NSEC = 144
theta = (np.arange(NSEC) + 0.5) / NSEC * 2 * np.pi - np.pi
ee = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); ee = np.unique(np.sort(ee, 1), axis=0)


def cut(X, o, a, s_m, radius=0.14):
    d = (X - o) @ a - s_m
    e = ee[(d[ee[:, 0]] * d[ee[:, 1]]) < 0]
    t = d[e[:, 0]] / (d[e[:, 0]] - d[e[:, 1]])
    q = X[e[:, 0]] + (X[e[:, 1]] - X[e[:, 0]]) * t[:, None]
    return q[np.linalg.norm(q - (o + a * s_m), axis=1) < radius]


def blur(F, sig_s, sig_t):
    def ker(sig):
        n = int(np.ceil(sig * 3)); x = np.arange(-n, n + 1); k = np.exp(-0.5 * (x / sig) ** 2); return k / k.sum()
    ks, kt = ker(sig_s), ker(sig_t)
    G = np.pad(F, ((len(ks) // 2,) * 2, (0, 0)), mode="edge"); G = sum(ks[j] * G[j:j + len(F)] for j in range(len(ks)))
    G2 = np.pad(G, ((0, 0), (len(kt) // 2,) * 2), mode="wrap")
    return sum(kt[j] * G2[:, j:j + NSEC] for j in range(len(kt)))


out, rep = {}, {"schema": "lead-arm-candidate-relief/1", "design": TAG, "parameters": PRM, "sides": {}}
Vr = V.copy()
for side in ("Left", "Right"):
    centre, fd = Z["%s_zone_centre" % side], Z["%s_zone_fd" % side]
    s_hinge = float((Z["%s_new_Hand" % side] - centre) @ fd)
    e1 = unit(np.cross(fd, [0.0, 1.0, 0.0])); e2 = np.cross(fd, e1)
    ST = np.round(np.arange(-0.03, s_hinge + 0.0301, 0.002), 4)
    cen, H = [], np.zeros((len(ST), NSEC))
    for i, s in enumerate(ST):
        q = cut(V, centre, fd, float(s))
        c = (q.max(0) + q.min(0)) / 2
        cen.append(c)
    cen = np.array(cen)
    cfit = [np.polyfit(ST, cen[:, k], 4) for k in range(3)]
    cline = lambda s: np.stack([np.polyval(cfit[k], s) for k in range(3)], -1)
    for i, s in enumerate(ST):
        q = cut(V, centre, fd, float(s)) - cline(float(s))
        r = np.linalg.norm(q - np.outer(q @ fd, fd), axis=1); th = np.arctan2(q @ e2, q @ e1); o = np.argsort(th)
        H[i] = np.interp(theta, np.concatenate([th[o] - 2 * np.pi, th[o], th[o] + 2 * np.pi]), np.tile(r[o], 3))
    ds_mm, dt_mm = 2.0, float(H.mean()) * 1000 * 2 * np.pi / NSEC

    def morph(F, rad, fn_a, fn_b):
        offs = [(i, j) for i in range(-int(rad / ds_mm) - 1, int(rad / ds_mm) + 2) for j in range(-int(rad / dt_mm) - 1, int(rad / dt_mm) + 2) if (i * ds_mm) ** 2 + (j * dt_mm) ** 2 <= rad ** 2]
        G = np.pad(F, ((40, 40), (0, 0)), mode="edge")
        A_ = fn_a([np.roll(np.roll(G, i, 0), j, 1) for i, j in offs], axis=0)
        return fn_b([np.roll(np.roll(A_, i, 0), j, 1) for i, j in offs], axis=0)[40:-40]

    closed = morph(H, PRM["furrow_radius_mm"], np.max, np.min)
    Hf = H + (closed - H) * PRM["furrow_amount"]
    opened = morph(Hf, PRM["cord_radius_mm"], np.min, np.max)
    Dr = blur(opened - H, PRM["soften_mm"] / ds_mm, PRM["soften_mm"] / dt_mm)
    o0, o1 = s_hinge - PRM["out_before_hinge_mm"][0] / 1000, s_hinge - PRM["out_before_hinge_mm"][1] / 1000
    w = smooth((ST - PRM["in_from_mm"] / 1000) / ((PRM["in_to_mm"] - PRM["in_from_mm"]) / 1000)) * (1 - smooth((ST - o0) / (o1 - o0)))
    Dg = Dr * w[:, None]
    out.update({"%s_relief_ST" % side: ST, "%s_relief_D" % side: Dg, "%s_relief_cfit" % side: np.array(cfit), "%s_relief_e1" % side: e1, "%s_relief_e2" % side: e2,
                "%s_relief_centre" % side: centre, "%s_relief_fd" % side: fd})
    # coarse preview
    sv = (V - centre) @ fd
    q = (V - centre) - np.outer(sv, fd) - (cline(sv) - centre - np.outer(sv, fd) * 0)
    q = (V - cline(sv)); q = q - np.outer(q @ fd, fd)
    r = np.linalg.norm(q, axis=1); th = np.arctan2(q @ e2, q @ e1)
    sg = 1.0 if side == "Left" else -1.0
    okv = (sv > ST[0]) & (sv < ST[-1]) & (r < 0.12) & (sg * V[:, 0] > 0.2)
    fi = np.interp(sv[okv], ST, np.arange(len(ST))); i0 = np.clip(np.floor(fi).astype(int), 0, len(ST) - 2); t = fi - i0
    tb = (th[okv] + np.pi) / (2 * np.pi) * NSEC - 0.5; j0 = np.floor(tb).astype(int); wq = tb - j0
    g = lambda i, j: Dg[i, j % NSEC]
    d = (1 - t) * ((1 - wq) * g(i0, j0) + wq * g(i0, j0 + 1)) + t * ((1 - wq) * g(i0 + 1, j0) + wq * g(i0 + 1, j0 + 1))
    Vr[okv] = V[okv] + q[okv] / np.maximum(r[okv, None], 1e-9) * d[:, None]
    f = lambda Hx: np.abs(np.fft.rfft(Hx, axis=1)) / NSEC * 2
    mid = (ST > 0.05) & (ST < s_hinge - 0.05)
    band = lambda Hx, a, b: float(np.sqrt((f(Hx)[mid][:, a:b] ** 2).sum(1)).mean() / Hx[mid].mean() * 100)
    rep["sides"][side] = {"hinge_s_mm": round(s_hinge * 1000, 1), "field_max_out_mm": round(float(Dg.max()) * 1000, 2), "field_max_in_mm": round(float(Dg.min()) * 1000, 2), "mean_raise_mm": round(float(Dg[mid].mean()) * 1000, 2),
                          "relief_pct_of_radius (before, after)": {"harmonics_2_3 (the oval and the two sides)": [round(band(H, 2, 4), 2), round(band(H + Dg, 2, 4), 2)],
                                                                     "harmonics_4_5 (broad masses)": [round(band(H, 4, 6), 2), round(band(H + Dg, 4, 6), 2)],
                                                                     "harmonics_6_14 (straps and cords)": [round(band(H, 6, 15), 2), round(band(H + Dg, 6, 15), 2)]},
                          "coarse_preview_vertices_moved": int((np.linalg.norm(Vr - V, axis=1)[okv] > 1e-7).sum())}
OUTTAG = TAG + (sys.argv[3] if len(sys.argv) > 3 else "")
np.savez_compressed(C.OUT / ("relief_%s.npz" % OUTTAG), coarse_body=Vr, **out)
(C.OUT / ("relief_%s.json" % OUTTAG)).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
VF = C.VF
for side in ("Left",):
    fd = Z["%s_zone_fd" % side]; Je = Z["%s_new_LowerArm" % side]
    keep = V[:, 0] > 0.2
    Tk = T[keep[T].all(1)]
    centre_v = Je + fd * 0.15
    rows = []
    for view in VF.VIEWS:
        ims = []
        for tag, X in (("ORIGINAL z4m", V0), ("design %s (taper, wrist)" % TAG, V), ("+ broad relief (coarse-mesh preview)", Vr)):
            im = C.render(X, Tk, view, side.lower(), centre_v, 190, 400, axis=fd, up=-fd, px_per_mm=2.0)
            ImageDraw.Draw(im).text((6, 6), "%s | %s | %s" % (tag, side.lower(), view), fill=(255, 255, 120))
            ims.append(im)
        row = Image.new("RGB", (sum(i.width for i in ims) + 12, ims[0].height), (0, 0, 0)); x = 0
        for im in ims:
            row.paste(im, (x, 0)); x += im.width + 6
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width * 2 + 8, rows[0].height * 2 + 8), (0, 0, 0))
    for k, r_ in enumerate(rows):
        sheet.paste(r_, ((k % 2) * (rows[0].width + 8), (k // 2) * (rows[0].height + 8)))
    sheet.save(C.OUT / ("relief_%s_%s.png" % (OUTTAG, side.lower())))
