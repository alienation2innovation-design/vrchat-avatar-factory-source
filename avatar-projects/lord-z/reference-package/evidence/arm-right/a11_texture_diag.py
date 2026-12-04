"""Arm candidate lineage A, OFFLINE, read-only: WHERE along the forearm the strand detail lives, by channel.  For one saved version: per 20 mm band from the elbow centre,
(a) geometry: relief in angular harmonics 6..14 as percent of radius (from the authored record), (b) texture: mean strand-band contrast (detail between about 3 and 14
pixels) of the albedo luminance and of the normal map's x/y, in the ORIGINAL images and in the candidate's copies, sampled at the forearm's own triangles.
Usage: python -B a11_texture_diag.py <author npz> <uv npz> <albedo copy> <normal copy> <out json>"""
import json
import sys

import numpy as np
from PIL import Image

import arm_common as C

Image.MAX_IMAGE_PIXELS = None
A = np.load(C.OUT / sys.argv[1], allow_pickle=True); U = np.load(sys.argv[2], allow_pickle=True)
mat = json.loads((C.OUT.parent / "session" / "candidate" / "body_material.json").read_text())
src = {n["name"]: n["filepath"] for n in mat["nodes"] if n["type"] == "TEX_IMAGE"}
N = 4096


def box(a, r):
    c = np.cumsum(np.pad(a, ((r + 1, r), (0, 0)), mode="edge"), axis=0, dtype=np.float64); a = (c[2 * r + 1:] - c[:-2 * r - 1]) / (2 * r + 1)
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r)), mode="edge"), axis=1, dtype=np.float64); return (c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) / (2 * r + 1)


def band(img):
    g = lambda a, r: box(box(box(a, r), r), r)
    return np.abs(g(img, 2) - g(img, 9))


def chans(alb, nor):
    a = np.asarray(Image.open(alb).convert("RGB")).astype(np.float32); n = np.asarray(Image.open(nor).convert("RGB")).astype(np.float32)
    return {"albedo_luminance": band(a @ np.array([0.299, 0.587, 0.114], np.float32)), "normal_xy": band(n[:, :, 0]) + band(n[:, :, 1])}


orig, cand = chans(src["Albedo"], src["Normal"]), chans(sys.argv[3], sys.argv[4])
co, tv, tl, uv = U["co"].astype(float), U["tri_vertices"], U["tri_loops"], U["uv"].astype(float)
rep = {"schema": "lead-arm-candidate-strand-diagnosis/1", "author": sys.argv[1], "uv": sys.argv[2], "copies": [sys.argv[3], sys.argv[4]], "bands_mm": 20, "sides": {}}
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    c, fd, cfit, ST, w = A["%s_centre" % side], A["%s_fd" % side], A["%s_cfit" % side], A["%s_ST" % side], A["%s_w" % side]
    cen = co[tv].mean(1); s = (cen - c) @ fd
    cl = np.stack([np.polyval(cfit[k], s) for k in range(3)], -1); q = cen - cl; r = np.linalg.norm(q - np.outer(q @ fd, fd), axis=1)
    ok = (s > -0.04) & (s < float(A["%s_s_end" % side])) & (r < 0.12) & (sg * cen[:, 0] > 0.15)
    px = (uv[tl].mean(1) * N); x = np.clip(px[:, 0].astype(int), 0, N - 1); y = np.clip(((1 - uv[tl].mean(1)[:, 1]) * N).astype(int), 0, N - 1)
    Hb, Ha = A["%s_H_before" % side], A["%s_H_after" % side]
    fa = lambda Hx: np.sqrt(((np.abs(np.fft.rfft(Hx, axis=1)) / Hx.shape[1] * 2)[:, 6:15] ** 2).sum(1)) / Hx.mean(1) * 100
    rows = []
    for s0 in range(-40, int(float(A["%s_s_end" % side]) * 1000), 20):
        m = ok & (s * 1000 >= s0) & (s * 1000 < s0 + 20)
        st = (ST * 1000 >= s0) & (ST * 1000 < s0 + 20)
        if m.sum() < 5:
            continue
        rows.append({"from_elbow_mm": s0, "authored_weight": round(float(np.interp((s0 + 10) / 1000, ST, w)), 2),
                     "geometry_cord_relief_pct (before, after)": [round(float(fa(Hb)[st].mean()), 2), round(float(fa(Ha)[st].mean()), 2)] if st.any() else None,
                     **{k + " (original, candidate)": [round(float(orig[k][y[m], x[m]].mean()), 2), round(float(cand[k][y[m], x[m]].mean()), 2)] for k in orig}})
    rep["sides"][side] = rows
open(sys.argv[5], "w").write(json.dumps(rep, indent=1))
for side in rep["sides"]:
    print(side)
    for r_ in rep["sides"][side]:
        print("  %4d mm  w %.2f  geom %s  albedo %s  normal %s" % (r_["from_elbow_mm"], r_["authored_weight"], r_["geometry_cord_relief_pct (before, after)"], r_["albedo_luminance (original, candidate)"], r_["normal_xy (original, candidate)"]))
