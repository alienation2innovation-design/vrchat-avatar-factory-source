"""v5f F4: the grounded "matches the Meshy design" instrument.  The candidate is projected through cameras.json for each of the four plates and its silhouette is compared with the plate's foreground mask:
per view and per region window the IoU and the boundary distance (p95 / max, world mm, symmetric).  A judge-a anatomy verdict is kept only when it names a window this instrument puts over 2 mm (`ground_verdicts`)."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt

from factory.avatar import reference_images as RI

GATE_P95_MM = 4.0
GROUNDING_MM = 2.0
# world-z bands (m) of the plates' body: the "region windows" of the silhouette report
MASK_MARGIN_PX = 5      # calibrated by the synthetic test: the plates' body-only masks carry a 5 px margin around the rendered mesh (centres of mass agree to 0.2 px)
WINDOWS = {"head": (1.46, 1.80), "neck-shoulders-torso": (1.05, 1.46), "pelvis-thighs": (0.55, 1.05), "lower-legs-feet": (0.0, 0.55)}
# the rest pose holds the arms out (T-pose) while the plates hang them: in the front/back views a window is read only within |x| <= this (m), so arm POSE is not scored as body shape
FRONT_BACK_XLIM = {"head": 0.15, "neck-shoulders-torso": 0.19, "pelvis-thighs": 0.19, "lower-legs-feet": 0.30}


def rasterize(V, F, view, cams):
    w, h = cams["resolution"]
    px = RI.project(np.asarray(V, float), view, cams)
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for t in np.asarray(F, np.int64).reshape(-1, 3):
        d.polygon([tuple(px[t[0]]), tuple(px[t[1]]), tuple(px[t[2]])], fill=255)
    return np.asarray(im) > 127


def _boundary(m):
    return m & ~binary_erosion(m)


def window_rows(window_m, view, cams):
    """Pixel row range of a world-z band in the plate."""
    z0, z1 = window_m
    pts = np.array([[0.0, 0.0, z0], [0.0, 0.0, z1]])
    y = RI.project(pts, view, cams)[:, 1]
    return int(max(0, min(y))), int(min(cams["resolution"][1], max(y) + 1))


def compare(cand, plate, view, cams, windows=WINDOWS):
    mm = float(cams["views"][view]["millimetres_per_pixel"])
    bc, bp = _boundary(cand), _boundary(plate)
    to_p = distance_transform_edt(~bp) * mm                 # distance of any pixel to the plate boundary
    to_c = distance_transform_edt(~bc) * mm
    out = {}
    for name, win in windows.items():
        r0, r1 = window_rows(win, view, cams)
        sl = slice(r0, r1)
        c, p = cand[sl].copy(), plate[sl].copy()
        bcw, bpw = bc[sl].copy(), bp[sl].copy()
        if view in ("front", "back") and name in FRONT_BACK_XLIM:
            xs = RI.project(np.array([[-FRONT_BACK_XLIM[name], 0, 0], [FRONT_BACK_XLIM[name], 0, 0]]), view, cams)[:, 0]
            x0, x1 = int(min(xs)), int(max(xs)) + 1
            keep = np.zeros(c.shape[1], bool)
            keep[max(x0, 0):x1] = True
            c[:, ~keep] = False
            p[:, ~keep] = False
            bcw[:, ~keep] = False
            bpw[:, ~keep] = False
        inter, union = int((c & p).sum()), int((c | p).sum())
        d = np.concatenate([to_p[sl][bcw], to_c[sl][bpw]])
        out[name] = {"iou": round(inter / union, 4) if union else None, "boundary_p95_mm": round(float(np.percentile(d, 95)), 2) if len(d) else None,
                     "boundary_max_mm": round(float(d.max()), 2) if len(d) else None}
    return out


def measure(V, F, masks=None, windows=WINDOWS, cams=None):
    cams = cams or RI.binding()["cameras"]
    res = {}
    for v in RI.VIEWS:
        plate = masks[v] if masks else binary_erosion(np.asarray(Image.open(RI.BLUEPRINT / f"mask-{v}-body-only.png").convert("L")) > 127, iterations=MASK_MARGIN_PX)
        res[v] = compare(rasterize(V, F, v, cams), plate, v, cams, windows)
    return res


def over_gate(res, limit=GATE_P95_MM):
    return [(v, w, r["boundary_p95_mm"]) for v, ws in res.items() for w, r in ws.items() if r["boundary_p95_mm"] is not None and r["boundary_p95_mm"] > limit]


def ground_verdicts(verdicts, res, limit=GROUNDING_MM):
    """verdicts: [{panel, window, view, text}].  Kept only when the named window's boundary p95 is over `limit`; the rest are judge_noise."""
    kept, noise = [], []
    for v in verdicts:
        r = (res.get(v.get("view")) or {}).get(v.get("window"))
        (kept if r and r["boundary_p95_mm"] is not None and r["boundary_p95_mm"] > limit else noise).append(v)
    return kept, noise


def overlay_panel(cand, plate, view, at, ortho_m, size, cams):
    """v5g G3: the 4th column of a reference panel.  `cand` / `plate` are plate-resolution boolean masks (plate already margin-eroded).  Crop the window of the panel (centre `at`, side `ortho_m`), draw the plate outline in gold and
    the candidate outline in cyan, and return (image, stats) with the boundary distance p95 / max (world mm) of the pixels inside the crop."""
    mm = float(cams["views"][view]["millimetres_per_pixel"])
    cx, cy = RI.project(np.asarray(at, float).reshape(1, 3), view, cams)[0]
    half = int(round(ortho_m / 2.0 / (mm / 1000.0)))
    x0, x1, y0, y1 = int(cx) - half, int(cx) + half, int(cy) - half, int(cy) + half
    bc, bp = _boundary(cand), _boundary(plate)
    to_p = distance_transform_edt(~bp) * mm
    to_c = distance_transform_edt(~bc) * mm
    H, W = cand.shape
    def crop(a):
        out = np.zeros((2 * half, 2 * half), a.dtype)
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
        return out
    cb, pb, cm, pm = crop(bc), crop(bp), crop(cand), crop(plate)
    d = np.concatenate([crop(to_p)[cb], crop(to_c)[pb]])
    rgb = np.full((2 * half, 2 * half, 3), 60, np.uint8)
    rgb[pm] = (110, 110, 110)
    rgb[cm & ~pm] = (60, 110, 130)
    from scipy.ndimage import binary_dilation
    rgb[binary_dilation(pb, iterations=2)] = (255, 200, 0)
    rgb[binary_dilation(cb, iterations=2)] = (0, 220, 255)
    im = Image.fromarray(rgb).resize(size)
    st = {"boundary_p95_mm": round(float(np.percentile(d, 95)), 2) if len(d) else None, "boundary_max_mm": round(float(d.max()), 2) if len(d) else None, "iou": round(float((cm & pm).sum() / max((cm | pm).sum(), 1)), 4)}
    ImageDraw.Draw(im).text((6, 6), f"silhouette p95 {st['boundary_p95_mm']} mm  max {st['boundary_max_mm']} mm  (plate gold, candidate cyan)", fill=(255, 255, 255))
    return im, st
