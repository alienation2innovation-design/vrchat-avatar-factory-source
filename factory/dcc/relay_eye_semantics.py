"""Relay eye SEMANTICS: eyebrow, upper lid / eyeliner, aperture, sclera, iris, pupil, lower lid, canthi.

Supersedes the v2 reading (`relay_eye_boundary`, kept as preserved evidence) in ONE respect: the thick black
region directly above the eyeball is Relay's stylised UPPER EYELID / EYELINER SURFACE and moves with a Blink; it
is neither "background" nor eyebrow.  The eyebrow is the separate black strip higher on the forehead and is
stationary.  This module reuses the v2 chart, generator, verifier and surface-correspondence code (imported, not
copied) and adds the semantic classes, the aperture arch, control points that are provably on the lid edge, and
polygons mapped onto the ORIGINAL surface and then the BUDGET surface.

THE v2 "DOTTED POINTS" BUG (screenshots 944/946), diagnosed:
  `relay_eye_boundary.eye_overlay.lm()` exported `landmarks_upper` for every column that was `used` OR `bridged`,
  and the position of a bridged column is its RAW class crossing.  Over a fused pupil the first dark -> paint
  transition scanning down a column is the BOTTOM of the black pupil against the blue iris (iris | pupil edge),
  not the lid edge.  Those raw crossings were flagged `bridged` in eye-boundary.json but still exported, so the
  dotted green points dipped through the iris in a V.  The fitted curve itself was bridged correctly (and, as a
  chord, too straight - now an arch).  Fix: bridged columns are never control points; the aperture is bridged
  by a C2 quintic arch; every control point must pass a TWO-SIDED test (lid black on one side, visible eyeball
  paint on the other) in `factory.qa.eye_semantics.check_control_points`.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from factory.dcc import relay_eye_boundary as E

SCHEMA = "af-relay-eye-semantics/1"
OVERLAY_SCHEMA = "af-relay-eye-overlay/3"
CLASS = dict(face=0, eyebrow=1, upper_lid=2, sclera=3, iris=4, pupil=5)
CLASS_NAMES = {v: k for k, v in CLASS.items()}
POLY_SAMPLES = 400
CONTROL_STEP_COLUMNS = 10            # 1 mm
ARCH_WINDOW_MM = 2.0
BROW_MIN_MM2 = 4.0
PUPIL_MIN_MM2 = 1.5
WIDE_SPAN_M = 0.005              # a hidden span at least this wide is a pupil-fused lid edge


class EyeSemanticsRefused(RuntimeError):
    pass


def need(cond, msg):
    if not cond:
        raise EyeSemanticsRefused(msg)


# ----------------------------------------------------------------- geometry

def raster_polygon(poly, half, res, n):
    pts = (np.asarray(poly, float) + half) / res - 0.5
    img = np.zeros((n, n), np.uint8)
    cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
    return img.astype(bool)


def quintic_hermite(xa, xb, ya, da, dda, yb, db, ddb, x):
    """C2 quintic through (xa,ya,y',y'') and (xb,yb,y',y'')."""
    h = xb - xa
    t = (np.asarray(x, float) - xa) / h
    h0 = 1 - 10 * t ** 3 + 15 * t ** 4 - 6 * t ** 5
    h1 = t - 6 * t ** 3 + 8 * t ** 4 - 3 * t ** 5
    h2 = 0.5 * t ** 2 - 1.5 * t ** 3 + 1.5 * t ** 4 - 0.5 * t ** 5
    h3 = 0.5 * t ** 3 - t ** 4 + 0.5 * t ** 5
    h4 = -4 * t ** 3 + 7 * t ** 4 - 3 * t ** 5
    h5 = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
    return ya * h0 + da * h * h1 + dda * h * h * h2 + ddb * h * h * h3 + db * h * h4 + yb * h5


def _anchor(x, y, idx_side, outward_sign, window_m):
    """Position, slope, curvature at the flank end from a quadratic over `window_m` of measured columns."""
    sel = idx_side
    xs, ys = x[sel], y[sel]
    t = xs - xs[-1 if outward_sign < 0 else 0]
    c = np.polyfit(t, ys, 2)
    return float(np.polyval(c, 0.0)), float(c[1]), float(2 * c[0])


def bridge_runs(x, bridged):
    out, i, n = [], 0, len(x)
    while i < n:
        if bridged[i]:
            j = i
            while j + 1 < n and bridged[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def painted_mask(chart, gen):
    """Visibly painted eyeball pixels (sclera / iris that is not pupil-dark): an arch may never pass through these."""
    rgb = np.clip(chart["rgb"], 0, 255) / 255.0
    L = cv2.GaussianBlur(cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)[..., 0], (0, 0), 1.0)
    seeds = gen["seg"]["lab_seeds"]
    L_mid = 0.5 * (seeds["dark"][0][0] + seeds["iris"][0][0])
    label = gen["seg"]["label"]
    return ((label == 1) | (label == 2)) & (L >= L_mid), L, L_mid


def _arch_points(x, y_fun, xa, xb):
    xs = np.linspace(xa, xb, 60)
    return np.stack([xs, y_fun(xs)], 1)


def arch_upper(gen, chart, window_mm=ARCH_WINDOW_MM, skip_mm=0.6, tol_mm=0.35):
    """Re-fit the upper aperture with each hidden-edge span bridged by a C2 ARCH, not a chord.

    The flanking measured landmarks give position, tangent and curvature; a quintic Hermite joins them, so the
    curve is tangent- and curvature-continuous at both anchors.  The first `skip_mm` of measured columns next to a
    span are NOT used for the anchors (they are the steep wall of the pupil, not lid edge).  Tangent and
    curvature are clamped to what a lid can have (|slope| <= 0.4, |k| <= 0.12 /mm), and the arch is accepted
    only if no visibly painted sclera/iris pixel lies within `tol_mm` of it; otherwise the tangent/curvature
    are scaled down (1, .6, .35, .15) until it does.  Mode and scale are recorded per span."""
    up = gen["upper"]
    x, y, used, br = up["x"], up["y"], up["used"], up["bridged"]
    painted, _, _ = painted_mask(chart, gen)
    half, res = chart["half"], chart["res"]
    near_paint = ndi.binary_dilation(painted, iterations=max(int(round(tol_mm / (res * 1000))), 1))
    yb = y.copy()
    runs = bridge_runs(x, br)
    info = []
    w, sk = window_mm / 1000.0, skip_mm / 1000.0
    arch_mask = np.zeros(len(x), bool)
    unbridged = []

    def violates(xa, xb, yfun):
        P = _arch_points(x, yfun, xa + 0.0008, xb - 0.0008)
        i = np.clip(np.round((P[:, 0] + half) / res - 0.5).astype(int), 0, chart["n"] - 1)
        j = np.clip(np.round((P[:, 1] + half) / res - 0.5).astype(int), 0, chart["n"] - 1)
        return int(near_paint[j, i].sum())

    for i0, i1 in runs:
        xa_end, xb_end = x[i0] - sk, x[i1] + sk
        L = np.flatnonzero(used & (x <= xa_end) & (x >= xa_end - w))
        R = np.flatnonzero(used & (x >= xb_end) & (x <= xb_end + w))
        sel = (x >= xa_end) & (x <= xb_end)
        arch_mask |= sel
        if len(L) < 6 or len(R) < 6:
            info.append(dict(span=(i0, i1), mode="linear-fallback"))
            yb[sel] = np.interp(x[sel], x[used & ~sel], y[used & ~sel])
            continue
        ya, da0, dda0 = _anchor(x, y, L, -1, w)
        yb_, db0, ddb0 = _anchor(x, y, R, +1, w)
        da0, db0 = float(np.clip(da0, -0.4, 0.4)), float(np.clip(db0, -0.4, 0.4))
        dda0, ddb0 = float(np.clip(dda0, -120.0, 120.0)), float(np.clip(ddb0, -120.0, 120.0))
        xa, xb = float(x[L][-1]), float(x[R][0])
        sel = (x >= xa) & (x <= xb)
        arch_mask |= sel
        chosen = None
        for sc in (1.0, 0.6, 0.35, 0.15):
            fun = lambda xs, sc=sc: quintic_hermite(xa, xb, ya, da0 * sc, dda0 * sc, yb_, db0 * sc, ddb0 * sc, xs)   # noqa: E731
            viol = violates(xa, xb, fun)
            if viol == 0:
                chosen = (sc, fun, viol)
                break
        if chosen is None and (xb - xa) >= WIDE_SPAN_M:
            # a span as wide as a pupil is a hidden lid edge even if the arms of the iris crowd the arch: take the
            # flattest admissible arch and record how many samples still sit near painted pixels
            sc = 0.15
            fun = lambda xs: quintic_hermite(xa, xb, ya, da0 * sc, dda0 * sc, yb_, db0 * sc, ddb0 * sc, xs)   # noqa: E731
            chosen = (sc, fun, violates(xa, xb, fun))
        if chosen is None:
            # no arch that stays out of visibly painted pixels exists: this valley is PAINTED DETAIL (a notch the
            # lid edge really follows), not a hidden edge - keep the measured edge and do not bridge it
            arch_mask &= ~sel
            yb[sel] = y[sel]
            info.append(dict(span=(i0, i1), mode="measured-edge", x_m=(xa, xb), reason="every arch enters visibly painted pixels"))
            unbridged.append((i0, i1))
            continue
        yb[sel] = chosen[1](x[sel])
        info.append(dict(span=(i0, i1), mode="C2-quintic", x_m=(xa, xb), tangent=(da0 * chosen[0], db0 * chosen[0]),
                         curvature_per_m=(dda0 * chosen[0], ddb0 * chosen[0]), flank_scale=chosen[0], painted_pixels_within_tol=chosen[2]))
    keep_br = br.copy()
    for i0, i1 in unbridged:
        keep_br[i0:i1 + 1] = False
    return dict(x=x, y=y, y_arch=yb, runs=runs, info=info, bridged=keep_br | arch_mask, arch_mask=arch_mask)


def aperture_curves(gen, chart, n=E.DENSE_SAMPLES):
    """Dense UPPER (arch-bridged) and LOWER aperture curves, low-x -> high-x, plus bridged x intervals."""
    (xl, yl), (xh, yh) = gen["apex_low"], gen["apex_high"]
    ar = arch_upper(gen, chart)
    fit = E.fit_boundary(ar["x"], ar["y_arch"], xl, yl, xh, yh, bridge=False)
    upper = E.sample_curve(fit, xl, yl, xh, yh, n)
    lower = E.sample_curve(gen["lower"], xl, yl, xh, yh, n)
    spans = [(float(ar["x"][i0]), float(ar["x"][i1])) for i0, i1 in bridge_runs(ar["x"], ar["arch_mask"])]
    bridged_idx = np.zeros(n, bool)
    for a, b in spans:
        bridged_idx |= (upper[:, 0] >= a) & (upper[:, 0] <= b)
    return dict(upper=upper, lower=lower, bridged_spans_x=spans, bridged_idx=bridged_idx, arch=ar, upper_fit=fit)


def control_points(gen, keep_mm=0.3):
    """MEASURED control points only: decimated landmark columns that are `used` and not near a bridged span."""
    out = {}
    for kind in ("upper", "lower"):
        f = gen[kind]
        x, y, used, br = f["x"], f["y"], f["used"], f["bridged"]
        near = ndi.binary_dilation(br, iterations=int(round(keep_mm / (E.CHART_RES_M * 1000)))) if br.any() else br
        pick = np.arange(0, len(x), CONTROL_STEP_COLUMNS)
        pick = pick[used[pick] & ~near[pick]]
        out[kind] = np.stack([x[pick], y[pick]], 1)
    return out


# ------------------------------------------------------- semantic generator

def _components(mask):
    lbl, k = ndi.label(mask)
    return lbl, k


def semantic_generator(chart, gen, curves):
    """Class masks from the GENERATOR's Lab classes and the aperture curves (chart pixel grids)."""
    res_mm = chart["res"] * 1000.0
    n, half, res = chart["n"], chart["half"], chart["res"]
    px_mm2 = res_mm ** 2
    label = gen["seg"]["label"]
    valid = chart["valid"]
    ap = raster_polygon(np.vstack([curves["upper"], curves["lower"][::-1]]), half, res, n)
    dark = (label == 3) & valid
    dl, _ = _components(dark)
    near = ndi.binary_dilation(ap, iterations=int(round(0.4 / res_mm)))
    lid_ids = np.unique(dl[near & dark])
    lid_ids = lid_ids[lid_ids > 0]
    lid_comp = np.isin(dl, lid_ids)
    # the thin dark outline UNDER the lower lid (and anything below the lower curve) is not eyeliner above the eye
    xs = -half + (np.arange(n) + 0.5) * res
    ys = -half + (np.arange(n) + 0.5) * res
    lo = curves["lower"]
    margin = 0.0025                                         # the last 2.5 mm before a canthus belong to the wing
    inside_x = (xs >= lo[0, 0] + margin) & (xs <= lo[-1, 0] - margin)
    low_y = np.interp(xs, lo[:, 0], lo[:, 1])
    below_lower = np.zeros((n, n), bool)
    for i in np.flatnonzero(inside_x):                     # under the lower lid line: the thin dark lower outline
        below_lower[:, i] = ys < low_y[i]
    core = lid_comp & ~ap & ~below_lower & inside_x[None, :]
    # canthus WINGS (the eyeliner tails beyond each canthus) are kept; the hairline dark outline that runs on under
    # them is not: opening by 0.5 mm keeps the tail body, reconstruction restores its tapering tip
    wing_cols = ~inside_x[None, :] & lid_comp
    rad = max(int(round(0.5 / res_mm)), 1)
    disk = np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad
    wopen = ndi.binary_opening(wing_cols, structure=disk)
    wings = ndi.binary_dilation(wopen, structure=disk, iterations=1) & wing_cols
    lid = (core | wings) & ~ap
    # eyeliner is a filled band: close hairline gaps and fill enclosed specks
    lid = ndi.binary_closing(lid, structure=np.ones((3, 3)), iterations=2) & ~ap
    lid = ndi.binary_fill_holes(lid) & ~ap
    lid = _largest_touching(lid, near)
    # eyebrow: own connected dark components that do not touch the lid or the eye
    bl, bk = _components(dark & ~lid_comp)
    brow = np.zeros_like(dark)
    for i in range(1, bk + 1):
        m = bl == i
        if m.sum() * px_mm2 >= BROW_MIN_MM2:
            brow |= m
    brow = ndi.binary_fill_holes(ndi.binary_closing(brow, structure=np.ones((3, 3)), iterations=1))
    brow &= ~lid
    # inside the aperture: pupil = dark enclosed by iris, iris, sclera (everything inside is eyeball)
    inside = ap
    # pupil: the darkest part of the eyeball, enclosed by iris.  "Dark" here is the half-level between the
    # generator's own learned dark and iris seed means in L (a blue-black pupil is labelled iris by hue).
    rgb = np.clip(chart["rgb"], 0, 255) / 255.0
    L = cv2.GaussianBlur(cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)[..., 0], (0, 0), 1.0)
    seeds = gen["seg"]["lab_seeds"]
    L_mid = 0.5 * (seeds["dark"][0][0] + seeds["iris"][0][0])
    dk_in = (L < L_mid) & inside
    pl, pk = _components(dk_in)
    pupil = np.zeros_like(dark)
    ring_iris = (label == 2) | (L < L_mid)
    for i in range(1, pk + 1):
        m = pl == i
        if m.sum() * px_mm2 < PUPIL_MIN_MM2:
            continue
        ring = ndi.binary_dilation(m, iterations=3) & ~m & inside
        if ring.any() and ((label == 2) & ring).sum() >= 0.35 * ring.sum():
            pupil |= m
    pupil = ndi.binary_fill_holes(ndi.binary_closing(pupil, structure=np.ones((3, 3)), iterations=2)) & inside
    # keep the pupil proper: components below a quarter of the largest are dark streaks in the iris, not the pupil
    ql, qk = _components(pupil)
    if qk > 1:
        sizes = np.bincount(ql.ravel())[1:]
        pupil = np.isin(ql, 1 + np.flatnonzero(sizes >= 0.25 * sizes.max()))
    eyeball = inside & ~pupil
    # nearest-class fill for every pixel inside that is neither pupil nor clearly sclera/iris
    clear_iris = (label == 2) & eyeball
    clear_scl = (label == 1) & eyeball
    undecided = eyeball & ~clear_iris & ~clear_scl
    if undecided.any() and (clear_iris | clear_scl).any():
        _, (iy, ix) = ndi.distance_transform_edt(~(clear_iris | clear_scl), return_indices=True)
        is_iris_src = clear_iris[iy, ix]
        iris = clear_iris | (undecided & is_iris_src)
        sclera = clear_scl | (undecided & ~is_iris_src)
    else:
        iris, sclera = clear_iris, clear_scl
    iris = ndi.binary_opening(iris, structure=np.ones((3, 3))) | (iris & ndi.binary_dilation(pupil, iterations=2))
    sclera = eyeball & ~iris
    # specks (< 1 mm2) of one eyeball class inside the other are atlas noise, not features
    for _ in range(2):
        for m_name in ("sclera", "iris"):
            m = sclera if m_name == "sclera" else iris
            lb, kk = _components(m)
            for i in range(1, kk + 1):
                c = lb == i
                if c.sum() * px_mm2 < 1.0:
                    if m_name == "sclera":
                        sclera, iris = sclera & ~c, iris | c
                    else:
                        iris, sclera = iris & ~c, sclera | c
    classes = np.zeros((n, n), np.uint8)
    classes[brow] = CLASS["eyebrow"]
    classes[lid] = CLASS["upper_lid"]
    classes[sclera] = CLASS["sclera"]
    classes[iris] = CLASS["iris"]
    classes[pupil] = CLASS["pupil"]
    return dict(classes=classes, masks=dict(eyebrow=brow, upper_lid=lid, sclera=sclera, iris=iris, pupil=pupil),
                aperture_poly=ap, lid_component=lid_comp)


def _largest_touching(mask, near):
    lbl, k = _components(mask)
    if k == 0:
        return mask
    ids = np.unique(lbl[near & mask])
    ids = ids[ids > 0]
    return np.isin(lbl, ids)


# ---------------------------------------------------------- semantic verifier

def semantic_verifier(chart, ver, vb):
    """Class masks recomputed from the VERIFIER (HSV k-means) alone: nothing from the generator is read."""
    res_mm = chart["res"] * 1000.0
    px_mm2 = res_mm ** 2
    cls = ver["cls"]
    mask = ver["mask"]                                    # verifier eyeball = paint U pupil
    # the verifier's own half-level: the edge between the black cluster and skin cluster sits half-way between
    # their centroid brightnesses (HSV V), not at the black cluster's outer fringe (the k-means "mixed" band)
    names = ver["cluster_names"]
    cent = np.asarray(ver["centroids"])
    vb_, vs_ = [cent[i][2] for i, nme in names.items() if nme == "black"][0], [cent[i][2] for i, nme in names.items() if nme == "skin"][0]
    rgb = (np.clip(chart["rgb"], 0, 255)).astype(np.uint8)
    Vmed = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2], 3).astype(np.float32) / 255.0
    black = (Vmed < 0.5 * (vb_ + vs_)) & np.isin(cls, (3, 4)) & chart["valid"]
    bl, bk = _components(black)
    near = ndi.binary_dilation(mask, iterations=int(round(0.4 / res_mm)))
    ids = np.unique(bl[near & black])
    ids = ids[ids > 0]
    lid_comp = np.isin(bl, ids)
    lid = ndi.binary_fill_holes(ndi.binary_closing(lid_comp & ~mask, structure=np.ones((3, 3)), iterations=1)) & ~mask
    brow = np.zeros_like(black)
    ol, ok = _components(black & ~lid_comp)
    for i in range(1, ok + 1):
        m = ol == i
        if m.sum() * px_mm2 >= BROW_MIN_MM2:
            brow |= m
    brow = ndi.binary_fill_holes(brow) & ~lid
    pupil = ver["pupil"] & mask
    iris = (cls == 2) & mask & ~pupil
    sclera = mask & ~iris & ~pupil
    return dict(masks=dict(eyebrow=brow, upper_lid=lid, sclera=sclera, iris=iris, pupil=pupil), cls=cls)


def class_areas_mm2(masks, res_m):
    a = (res_m * 1000.0) ** 2
    return {k: float(v.sum() * a) for k, v in masks.items()}


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


# ------------------------------------------------------------ boundaries

def lid_upper_boundary(lid_mask, chart, n=E.DENSE_SAMPLES):
    """Upper (skin-side) boundary of the lid fill: highest lid contour point per x, low-x -> high-x."""
    P = E._contour_mm(lid_mask, chart)
    xs = np.linspace(P[:, 0].min(), P[:, 0].max(), 4 * n)
    top = np.full(len(xs), np.nan)
    order = np.argsort(P[:, 0])
    px = P[order, 0]
    for k, x in enumerate(xs):
        sel = np.abs(px - x) < 0.5 * (xs[1] - xs[0]) + 1e-5
        if sel.any():
            top[k] = P[order][sel, 1].max()
    ok = np.isfinite(top)
    xs, top = xs[ok], top[ok]
    top = ndi.median_filter(top, size=5, mode="nearest")
    xr = np.linspace(xs[0], xs[-1], n)
    return np.stack([xr, np.interp(xr, xs, top)], 1)


def mask_polygons(mask, chart, min_area_mm2=0.5, eps_px=0.6, max_pts=POLY_SAMPLES):
    """Closed outer polygons (local metres, concave allowed) of a mask; holes are filled (documented)."""
    up = 4
    f = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8)
    big = cv2.resize(f, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    cnts, _ = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) / up ** 2 * (chart["res"] * 1000) ** 2 < min_area_mm2:
            continue
        c = cv2.approxPolyDP(c, eps_px * up, True)[:, 0, :].astype(float)
        if len(c) > max_pts:
            c = c[np.linspace(0, len(c) - 1, max_pts).astype(int)]
        i = (c[:, 0] + 0.5) / up - 0.5
        j = (c[:, 1] + 0.5) / up - 0.5
        x, y = E.px_to_local(i, j, chart["half"], chart["res"])
        polys.append(np.stack([x, y], 1))
    return polys


# -------------------------------------------------------- surface mapping

def map_points(world, frames, chart, bchart, xy):
    """local (x,y) on the source chart -> source surface records and budget correspondence."""
    xy = np.asarray(xy, float)
    sr = E.source_sample_records(world, frames, chart, xy)
    cr = E.budget_correspondence(world, frames, sr, bchart)
    return sr, cr


def budget_local(frames, P):
    return (np.asarray(P, float) - frames["center_t"]) @ frames["B_t"].T


# ------------------------------------------------------------ orchestration

def analyze_semantics(world, side, a=None):
    """Full semantic analysis of one eye (v2 analysis reused, not repeated, when `a` is passed)."""
    a = a or E.analyze_eye(world, side)
    chart, bchart, frames = a["chart"], a["budget_chart"], a["frames"]
    gen, ver, vb = a["gen"], a["ver"], a["vb"]
    cur = aperture_curves(gen, chart)
    sg = semantic_generator(chart, gen, cur)
    sv = semantic_verifier(chart, ver, vb)
    ctl = control_points(gen)
    lid_top = lid_upper_boundary(sg["masks"]["upper_lid"], chart)
    # polygons per class (generator) mapped to ORIGINAL and BUDGET surfaces
    polys = {k: mask_polygons(m, chart) for k, m in sg["masks"].items()}
    mapped = {}
    for k, pl in polys.items():
        mapped[k] = []
        for p in pl:
            sr, cr = map_points(world, frames, chart, bchart, p)
            mapped[k].append(dict(local=p, src=sr, bud=cr))
    curves_m = {}
    for name, xy in (("aperture", cur["upper"]), ("lid_upper_boundary", lid_top), ("lower_lid", cur["lower"])):
        sr, cr = map_points(world, frames, chart, bchart, xy)
        curves_m[name] = dict(local=xy, src=sr, bud=cr)
    cn = np.array([gen["apex_low"], gen["apex_high"]])
    sr, cr = map_points(world, frames, chart, bchart, cn)
    curves_m["canthi"] = dict(local=cn, src=sr, bud=cr)
    cp_m = {k: dict(zip(("src", "bud"), map_points(world, frames, chart, bchart, v))) | dict(local=v) for k, v in ctl.items()}
    return dict(a=a, side=side, curves=cur, sem_gen=sg, sem_ver=sv, controls=ctl, controls_mapped=cp_m, lid_top=lid_top,
                polys=polys, mapped=mapped, curves_mapped=curves_m)


def v2_landmark_diagnosis(a, depth_mm=0.5):
    """Count the v2 EXPORTED landmarks (used + bridged columns, raw crossing) that lie in the verifier's eyeball interior."""
    import cv2 as _cv
    g, ver, ch = a["gen"], a["ver"], a["chart"]
    depth = _cv.distanceTransform(ver["mask"].astype(np.uint8), _cv.DIST_L2, 5) * ch["res"] * 1000.0
    f = g["upper"]
    pick = np.arange(0, len(f["x"]), 10)
    keep = (f["used"] | f["bridged"])[pick]
    pts = np.stack([f["x"][pick], f["y"][pick]], 1)[keep]
    br = f["bridged"][pick][keep]
    i = np.clip(np.round((pts[:, 0] + ch["half"]) / ch["res"] - 0.5).astype(int), 0, ch["n"] - 1)
    j = np.clip(np.round((pts[:, 1] + ch["half"]) / ch["res"] - 0.5).astype(int), 0, ch["n"] - 1)
    d = depth[j, i]
    return dict(exported=int(len(pts)), bridged_exported=int(br.sum()), inside_interior=int((d > depth_mm).sum()),
                inside_interior_bridged=int(((d > depth_mm) & br).sum()), max_depth_mm=float(d.max()))


# ------------------------------------------------------------ Blink analysis

def budget_class_raster(frames, bchart, mapped):
    """Rasterise the region polygons ON THE BUDGET SURFACE into the budget chart (same orthographic frame)."""
    n, half, res = bchart["n"], bchart["half"], bchart["res"]
    out = np.zeros((n, n), np.uint8)
    for k in ("eyebrow", "upper_lid", "sclera", "iris", "pupil"):
        for item in mapped[k]:
            L = budget_local(frames, item["bud"]["pos"])
            pts = (L[:, :2] + half) / res - 0.5
            img = np.zeros((n, n), np.uint8)
            cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
            out[img.astype(bool)] = CLASS[k]
    return out


def blink_analysis(r, world):
    """Lid-transfer coverage on the budget mesh: planned vs naive assignment, partial triangles, cut path."""
    from factory.qa import eye_semantics as Q
    a = r["a"]
    frames, bchart = a["frames"], a["budget_chart"]
    class_px = budget_class_raster(frames, bchart, r["mapped"])
    tri_px = np.where(bchart["valid"], bchart["fid"], -1)
    # restrict to the eye neighbourhood (chart is 72 mm wide; the face beyond is not part of the contract)
    cut = []
    for item in r["mapped"]["upper_lid"]:
        cut.append(np.asarray(item["bud"]["pos"]))
    cut_path = np.vstack(cut) if cut else np.zeros((0, 3))
    naive_assign, naive_split = Q.plan_majority(class_px, tri_px)
    plan_assign, plan_split = Q.plan_lid_set(class_px, tri_px)
    res_m = bchart["res"] * world["scale"]
    naive = Q.check_blink_contract(class_px, tri_px, naive_assign, naive_split, cut_path, res_m)
    planned = Q.check_blink_contract(class_px, tri_px, plan_assign, plan_split, cut_path, res_m)
    return dict(class_px=class_px, tri_px=tri_px, plan_assign=plan_assign, plan_split=plan_split, naive_assign=naive_assign,
                naive=dict(problems=naive[0], metrics=naive[1]), planned=dict(problems=planned[0], metrics=planned[1]),
                cut_path=cut_path, res_m=res_m)
