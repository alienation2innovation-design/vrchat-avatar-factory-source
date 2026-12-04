"""Relay eye boundary: measured upper/lower lid boundaries of the PAINTED eye.

Host-side only (numpy/scipy/cv2/PIL).  No Blender.  Deterministic.  Pure analysis.

This REPLACES the failed first lane (`relay_eye_map`, commit bc8e385a), which
(a) read the REDUCED BUDGET model's smeared texture, (b) took the upper path as
a chord through the iris paint, (c) took the lower path from a rounded convex
hull and (d) validated its 0.998 area ratio against the very hull that made it.

APPEARANCE AUTHORITY is the ORIGINAL Meshy source (full-resolution texture).
The budget model is only the DESTINATION topology: every sample is mapped from
the original surface to the budget surface by an explicit, measured
closest-point correspondence with residual, normal-agreement and layer checks.

UV FINDING (measured, see `uv_chart_report`): the original atlas is NOT a
continuous chart at the eyes.  The ~30 mm neighbourhood of each eye is spread
over 14 (left) / 22 (right) UV islands of ~60 px each.  Raw-UV work is
therefore impossible; like the first lane we render a planar eye-local chart
by looking every triangle up through its OWN barycentric UV, but the texels are
the original's (about 0.5 mm per texel on the face, far cleaner than the
budget's).  Chart pixels keep (source triangle, barycentric), so landmarks map
back to the surface exactly.

GENERATOR (this module)             -> Lab space, Mahalanobis classes, seeds
                                       learned from the surrounding skin and
                                       from unambiguous sclera/iris/black
                                       pixels near the eye centre.
VERIFIER  (`verifier_segment`)      -> HSV cone space, median filter, k-means
                                       (k=5), clusters named by centroid, a
                                       different smoothing, a different pupil
                                       rule, apex from arc line intersection.
No array, seed, threshold or smoothing parameter is shared between them.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import UnivariateSpline

SCHEMA = "af-relay-eye-boundary/1"
OVERLAY_SCHEMA = "af-relay-eye-overlay/2"
PATH_SAMPLES = 33
DENSE_SAMPLES = 129
CHART_HALF_M = 0.036            # source metres
CHART_RES_M = 0.0001            # 0.1 mm / px in SOURCE units
SKIN_RMIN_MM, SKIN_RMAX_MM = 20.0, 34.0
SEED_RMAX_MM = 14.0
FIT_SIGMA_MM = 0.10             # target rms of the smoothing spline (1/5 texel): follows real concavity
CANTHUS_FIT_MM = (0.6, 2.6)     # thickness window used to extrapolate the wedge apex
TEXTURE_RES = 4096
# correspondence tolerances (documented in qa/eye_boundary.py)
CORR_RESIDUAL_MM = 1.0
CORR_NORMAL_COS = math.cos(math.radians(35))
CORR_LAYER_MM = 0.4
CORR_NEIGHBOURS = 48


class EyeBoundaryRefused(RuntimeError):
    pass


def need(cond, msg):
    if not cond:
        raise EyeBoundaryRefused(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------- loading

def load_world(source_glb, source_sha, target_glb, target_sha, params_path, registration_path, old_overlay_path=None):
    """Both models + decoded base-colour images + registration + eye parameters."""
    from blender_scripts.authoring import relay_source_import as I
    from blender_scripts.qa import normal_transfer_surface as N
    from factory.dcc import gltf
    from PIL import Image

    def decode(model):
        d = model["document"]
        b = gltf._read_container(Path(model["path"]))[1]
        ti = d["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        image = d["images"][d["textures"][ti]["source"]]
        payload, _ = gltf._view_bytes(d, [b], image["bufferView"])
        need(hashlib.sha256(payload).hexdigest() == model["material_roles"]["base_color"], "base colour identity mismatch")
        return np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))

    src = I.load_source(source_glb, source_sha)
    tgt = N.load_target(target_glb, target_sha)
    reg = json.loads(Path(registration_path).read_text("utf-8"))
    M = np.asarray(reg["acceptance"]["normal_surface"]["target_to_source_gltf"], float)
    A = M[:3, :3]
    scale = float(np.cbrt(abs(np.linalg.det(A))))
    Rm = A / scale
    need(np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-5) and np.linalg.det(Rm) > 0, "registration is not similarity")
    params = json.loads(Path(params_path).read_text("utf-8"))
    world = dict(src=src, tgt=tgt, src_img=decode(src), tgt_img=decode(tgt), M=M, scale=scale, R=Rm,
                 params=params, params_sha256=sha256_file(params_path), registration_sha256=sha256_file(registration_path),
                 registration_path=str(registration_path), params_path=str(params_path),
                 source_sha256=source_sha, target_sha256=target_sha)
    if old_overlay_path:
        world["old_overlay"] = json.loads(Path(old_overlay_path).read_text("utf-8"))
        world["old_overlay_sha256"] = sha256_file(old_overlay_path)
    return world


def eye_frames(world, side):
    """Budget-space frame (from parameters.json) and the same frame on the original source."""
    e = world["params"]["eyes"][side]
    B = np.array([e["axis"], e["up"], e["forward"]], float)
    need(np.abs(B @ B.T - np.eye(3)).max() < 2e-3 and float(np.cross(B[0], B[1]) @ B[2]) > 0.99, "bad eye frame " + side)
    c_t = np.asarray(e["center"], float)
    c_s = (world["M"] @ np.append(c_t, 1.0))[:3]
    B_s = B @ world["R"].T
    inward = -math.copysign(1.0, c_t[0])      # direction (+/-x) towards the midline
    inner_sign = 1.0 if B[0, 0] * inward > 0 else -1.0   # +1: axis points inward
    return dict(center_t=c_t, B_t=B, center_s=c_s, B_s=B_s, inner_sign=inner_sign)


# ------------------------------------------------------------------ chart

def render_chart(pos, idx, uv, img, center, B, half, res, zmin=-0.03, zmax=0.06):
    """Orthographic eye-local chart.  Row index = +up(y), column = +axis(x).

    Per pixel: colour through the covering triangle's OWN barycentric UV,
    triangle id, barycentric weights and local z (nearest triangle wins).
    """
    L = (pos - center) @ B.T
    tri = L[idx]
    inb = ((tri[:, :, 0].max(1) > -half) & (tri[:, :, 0].min(1) < half)
           & (tri[:, :, 1].max(1) > -half) & (tri[:, :, 1].min(1) < half))
    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    sel = np.flatnonzero(inb & (nz > 1e-14) & (tri[:, :, 2].max(1) > zmin) & (tri[:, :, 2].min(1) < zmax))
    n = int(round(2 * half / res))
    order = sel[np.argsort(tri[sel][:, :, 2].mean(1))]
    fid = np.zeros((n, n), np.int32)
    for f in order:
        p = ((tri[f, :, :2] + half) / res) * 16
        cv2.fillConvexPoly(fid, np.round(p).astype(np.int32), int(f) + 1, shift=4)
    ys, xs = np.nonzero(fid)
    f = fid[ys, xs] - 1
    q = tri[f]
    px = (xs + 0.5) * res - half
    py = (ys + 0.5) * res - half
    w = _bary(q[:, :, :2], np.stack([px, py], 1))
    u = np.einsum("mk,mkj->mj", w, uv[idx[f]])
    col = _bilinear(img, u)
    rgb = np.zeros((n, n, 3), np.float32)
    rgb[ys, xs] = col
    z = np.full((n, n), -9.0, np.float32)
    z[ys, xs] = np.einsum("mk,mk->m", w, q[:, :, 2])
    fm = np.full((n, n), -1, np.int64)
    fm[ys, xs] = f
    return dict(rgb=rgb, z=z, fid=fm, valid=fm >= 0, half=half, res=res, n=n)


def _bary(q, p):
    a, b, c = q[:, 0], q[:, 1], q[:, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    d = np.where(np.abs(d) < 1e-30, 1e-30, d)
    w1 = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / d
    w2 = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / d
    w = np.stack([1 - w1 - w2, w1, w2], 1)
    w = np.clip(w, 0, None)
    return w / w.sum(1, keepdims=True)


def _bilinear(img, u):
    H, W, _ = img.shape
    x = np.clip(u[:, 0] * W - 0.5, 0, W - 1.001)
    y = np.clip(u[:, 1] * H - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    return ((im[y0, x0] * (1 - fx) + im[y0, x0 + 1] * fx) * (1 - fy)
            + (im[y0 + 1, x0] * (1 - fx) + im[y0 + 1, x0 + 1] * fx) * fy)


def local_to_px(x, y, half, res):
    return (np.asarray(x, float) + half) / res - 0.5, (np.asarray(y, float) + half) / res - 0.5


def px_to_local(i, j, half, res):
    return -half + (np.asarray(i, float) + 0.5) * res, -half + (np.asarray(j, float) + 0.5) * res


def uv_chart_report(model, center, radius_m=0.03, near_m=0.016):
    """Measured UV fragmentation around an eye centre (is the atlas a continuous chart?)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pos = model["positions"].astype(float)
    idx, uv = model["indices"], model["uv"].astype(float)
    near = np.flatnonzero(np.linalg.norm(pos[idx].mean(1) - center, axis=1) < near_m)
    key = np.round(uv[idx[near]] * 16384).astype(np.int64)
    ids, rows, cols = {}, [], []
    lab = np.array([[ids.setdefault((int(a), int(b)), len(ids)) for a, b in tri] for tri in key])
    rows = np.concatenate([lab[:, 0], lab[:, 1]])
    cols = np.concatenate([lab[:, 1], lab[:, 2]])
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), len(ids)))
    nc, lbl = connected_components(g, directed=False)
    comp = lbl[lab[:, 0]]
    sizes = []
    for cc in np.unique(comp):
        u = uv[idx[near[comp == cc]]].reshape(-1, 2)
        sizes.append(((u.max(0) - u.min(0)) * TEXTURE_RES).round().tolist())
    return dict(triangles_within_mm=int(near_m * 1000), triangles=int(len(near)), uv_islands=int(len(np.unique(comp))),
                island_px_extents=sizes, continuous_chart=bool(len(np.unique(comp)) == 1))


# ------------------------------------------------------------- generator

def _fill_invalid(a, valid):
    if valid.all():
        return a
    _, (iy, ix) = ndi.distance_transform_edt(~valid, return_indices=True)
    return a[iy, ix]


def _trimmed_gaussian(X, iters=6, chi2=8.9):
    mu = np.median(X, 0)
    mad = np.median(np.abs(X - mu), 0) * 1.4826 + 1e-3
    cov = np.diag(mad ** 2)
    for _ in range(iters):
        d = X - mu
        m2 = np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)
        keep = X[m2 < chi2]
        need(len(keep) > 50, "too few pixels to learn a class")
        mu = keep.mean(0)
        cov = np.cov(keep.T) + np.eye(3) * 0.5
    return mu, cov


def _gauss(X):
    mu = X.mean(0)
    return mu, np.cov(X.T) + np.eye(3) * 1.0


def _score(lab, mu, cov):
    """Mahalanobis^2 with the POOLED covariance (LDA).  A per-class covariance plus log-det term biases
    the decision boundary towards the broadest class (the pale, variable sclera) and moves a blurred
    edge off its half-intensity level; the pooled form puts it at the midpoint between class means."""
    d = lab - mu
    return np.einsum("...j,jk,...k->...", d, np.linalg.inv(cov), d)


def generator_segment(chart):
    """Lab / Mahalanobis classes.  Seeds are learned from this eye's own pixels."""
    res_mm = chart["res"] * 1000.0
    n = chart["n"]
    valid = chart["valid"]
    rgb = _fill_invalid(chart["rgb"], valid) if True else chart["rgb"]
    lab = cv2.cvtColor((np.clip(rgb, 0, 255) / 255.0).astype(np.float32), cv2.COLOR_RGB2Lab).astype(np.float64)
    lab = cv2.GaussianBlur(lab, (0, 0), 1.0)
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(xx - n / 2 + 0.5, yy - n / 2 + 0.5) * res_mm
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    ann = valid & (r > SKIN_RMIN_MM) & (r < SKIN_RMAX_MM)
    skin = _trimmed_gaussian(lab[ann])
    near = valid & (r < SEED_RMAX_MM)
    seed_sclera = near & (L > 80) & (chroma < 15)
    seed_iris = near & (b < -15) & (L > 25) & (L < 85)
    seed_dark = near & (L < 20)
    for nm, s in (("sclera", seed_sclera), ("iris", seed_iris), ("dark", seed_dark)):
        need(s.sum() > 300, "unambiguous %s seed pixels not found near the eye centre (%d)" % (nm, int(s.sum())))
    cls = {"skin": skin, "sclera": _gauss(lab[seed_sclera]), "iris": _gauss(lab[seed_iris]), "dark": _gauss(lab[seed_dark])}
    names = list(cls)
    pooled = np.mean([cls[k][1] for k in names], axis=0)
    D = np.stack([_score(lab, cls[k][0], pooled) for k in names], -1)
    label = D.argmin(-1)
    paint_d = np.minimum(D[..., 1], D[..., 2])
    other_d = np.minimum(D[..., 0], D[..., 3])
    score = other_d - paint_d                          # >0 : paint-like (signed, continuous)
    score = np.where(valid, score, -50.0)
    paint = score > 0
    # eye component(s): thin slivers (eyebrow-edge highlights, 1-2 px wide) are removed by an
    # opening before components are chosen, then the full paint under the kept blobs is restored.
    opened = ndi.binary_opening(paint, structure=np.ones((3, 3)), iterations=2)
    lbl, k = ndi.label(opened)
    keep_open = np.zeros_like(paint)
    area_px = (1.0 / res_mm) ** 2
    for i in range(1, k + 1):
        m = lbl == i
        if m.sum() < 3.0 * area_px:
            continue
        cy, cx = ndi.center_of_mass(m)
        if math.hypot(cx - n / 2, cy - n / 2) * res_mm < 20:
            keep_open |= m
    need(keep_open.any(), "no painted-eye component found")
    lbl2, _ = ndi.label(paint)
    keep = np.isin(lbl2, np.unique(lbl2[keep_open])) & ndi.binary_dilation(keep_open, iterations=6)
    dark = label == 3
    dl, dk = ndi.label(dark)
    touching = np.unique(dl[ndi.binary_dilation(keep, iterations=3) & dark])
    lid = np.isin(dl, touching[touching > 0])
    return dict(lab_seeds={k: [np.round(v[0], 3).tolist(), np.round(v[1], 3).tolist()] for k, v in cls.items()},
                seed_counts={"sclera": int(seed_sclera.sum()), "iris": int(seed_iris.sum()), "dark": int(seed_dark.sum()),
                             "skin_annulus": int(ann.sum())},
                label=label, score=score, paint=keep, lid=lid, class_names=names, res_mm=res_mm)


def _column_crossings(seg, chart):
    """Per column: upper / lower subpixel class-transition heights (local metres)."""
    score, paint = seg["score"], seg["paint"]
    n = chart["n"]
    half, res = chart["half"], chart["res"]
    allowed = ndi.binary_dilation(paint, iterations=2)
    up = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    for i in range(n):
        rows = np.flatnonzero(paint[:, i] & allowed[:, i])
        if len(rows) == 0:
            continue
        jt, jb = rows.max(), rows.min()
        col = score[:, i]
        t = col[jt] / max(col[jt] - col[min(jt + 1, n - 1)], 1e-9)
        up[i] = jt + np.clip(t, 0, 1)
        t = col[jb] / max(col[jb] - col[max(jb - 1, 0)], 1e-9)
        lo[i] = jb - np.clip(t, 0, 1)
    xs = -half + (np.arange(n) + 0.5) * res
    to_y = lambda j: -half + (j + 0.5) * res
    return xs, to_y(up), to_y(lo)


def _ransac_cubic(x, y, rng, thr, iters=3000):
    best, best_n = None, -1
    idx = np.arange(len(x))
    for _ in range(iters):
        s = rng.choice(idx, 4, replace=False)
        try:
            c = np.polyfit(x[s], y[s], 3)
        except Exception:
            continue
        m = int((np.abs(np.polyval(c, x) - y) < thr).sum())
        if m > best_n:
            best, best_n = c, m
    inl = np.abs(np.polyval(best, x) - y) < thr
    return np.polyfit(x[inl], y[inl], 3)


def fusion_runs(x, y, window_m=0.008, depth_m=0.001, min_len_m=0.002, rejoin_m=0.0002):
    """Columns where the upper crossing lies in a VALLEY below both flanks (pupil fused to the lid band).

    In such columns the first class transition is dark pupil | iris at the BOTTOM of the pupil, not the
    lid edge (black over black: the lid edge is not visible there) and the columns are bridged.
    A column is in a valley when it lies more than `depth_m` below the HIGHEST landmark within
    `window_m` on its left AND the highest within `window_m` on its right.  A monotone slope can
    never qualify (one side's maximum is the column itself), so ordinary lid slope is not bridged."""
    n = len(x)
    step = float(np.median(np.diff(x)))
    w = max(int(round(window_m / step)), 1)
    yy = np.where(np.isfinite(y), y, -np.inf)
    left = np.array([yy[max(0, i - w):i + 1].max() for i in range(n)])
    right = np.array([yy[i:i + w + 1].max() for i in range(n)])
    ref = np.minimum(left, right)
    fused = (ref - yy) > depth_m
    # grow each valley outward to where the crossing rejoins its flank level
    out = fused.copy()
    i = 0
    while i < n:
        if fused[i]:
            j = i
            while j + 1 < n and fused[j + 1]:
                j += 1
            lvl = ref[i:j + 1].min()
            a_ = i
            while a_ > 0 and yy[a_ - 1] < lvl - rejoin_m:
                a_ -= 1
            b_ = j
            while b_ + 1 < n and yy[b_ + 1] < lvl - rejoin_m:
                b_ += 1
            out[a_:b_ + 1] = True
            i = b_ + 1
        else:
            i += 1
    return out


def split_valleys(x, fused, min_len_m=0.002):
    """(bridged, dropped): wide valleys are a hidden lid edge (bridged); valleys narrower than ~4 texels
    are painted detail such as the dark iris outline slit, which no lid edge can follow (dropped)."""
    lab, k = ndi.label(fused)
    bridged = np.zeros(len(x), bool)
    for r in range(1, k + 1):
        m = lab == r
        if (x[m].max() - x[m].min()) >= min_len_m:
            bridged |= m
    return bridged, fused & ~bridged


def fit_boundary(x, y, xa, ya, xb, yb, sigma_m=FIT_SIGMA_MM / 1000.0, bridge=False, spike_m=1.0e-3):
    """Smooth boundary y(x) with SHARED endpoints (xa,ya),(xb,yb).

    Smoothing spline whose residual rms is ~`sigma_m` (far below a texel): real concavity and bumps in the
    boundary are followed, not chorded.  Columns in a pupil-fusion run (`bridge=True`, upper only) are
    bridged by the spline and flagged; isolated single-column spikes beyond `spike_m` of a 2 mm running
    median are dropped."""
    ok = np.isfinite(y) & (x >= xa) & (x <= xb)
    x, y = x[ok], y[ok]
    need(len(x) > 20, "too few boundary landmarks")
    valley = fusion_runs(x, y) if bridge else np.zeros(len(x), bool)
    fused, narrow = split_valleys(x, valley)
    med = ndi.median_filter(y, size=21, mode="nearest")
    spike = ((np.abs(y - med) > spike_m) & ~fused) | narrow
    used = ~fused & ~spike
    yfit = y.copy()
    if fused.any():
        # the lid edge is not visible across a fused pupil (black over black): reconstruct it as the
        # straight bridge between the flanking measured landmarks.  FLAGGED `bridged`, never "measured".
        yfit[fused] = np.interp(x[fused], x[used], y[used])
    fit_cols = used | fused
    yfit[spike] = np.interp(x[spike], x[used], y[used]) if spike.any() else yfit[spike]
    xs = np.concatenate([[xa], x[fit_cols], [xb]])
    ys = np.concatenate([[ya], yfit[fit_cols], [yb]])
    w = np.concatenate([[30.0], np.ones(fit_cols.sum()), [30.0]]) / sigma_m
    f = UnivariateSpline(xs, ys, w=w, k=3, s=float(len(xs)))
    return dict(f=f, x=x, y=y, used=used, bridged=fused, rejected=spike)


def _apex(xs, up, lo, inner_is_low_x, h0, h1):
    """Wedge apex: extrapolate paint thickness to zero from the first stretch inside the tip."""
    T = up - lo
    good = np.isfinite(T) & (T > h0)
    need(good.any(), "no paint thickness found")
    ii = np.flatnonzero(good)
    runs = np.split(ii, np.flatnonzero(np.diff(ii) > 1) + 1)
    main = max(runs, key=len)
    x0, x1 = xs[main[0]], xs[main[-1]]
    out = {}
    mid = (up + lo) / 2
    for tag, order in (("low", main), ("high", main[::-1])):
        k = int(np.argmax(T[order] > h1)) if (T[order] > h1).any() else len(order)
        sel = order[:max(k, 6)][:40]
        need(len(sel) >= 4, "apex fit window empty")
        p = np.polyfit(xs[sel], T[sel], 1)
        xz = -p[1] / p[0]
        pm = np.polyfit(xs[sel], mid[sel], 1)
        out[tag] = (float(xz), float(np.polyval(pm, xz)), float(abs(p[0])))
    return out, (float(x0), float(x1))


def extract_generator(chart, side_info):
    """Generator output: classes, canthi, landmarks, fitted curves (local metres)."""
    seg = generator_segment(chart)
    xs, up, lo = _column_crossings(seg, chart)
    apex, extent = _apex(xs, up, lo, True, CANTHUS_FIT_MM[0] / 1000.0, CANTHUS_FIT_MM[1] / 1000.0)
    (xl, yl, sl), (xh, yh, sh) = apex["low"], apex["high"]
    need(xh - xl > 0.02, "eye shorter than 20 mm: apex search failed")
    cu = fit_boundary(xs, up, xl, yl, xh, yh, bridge=True)
    cl = fit_boundary(xs, lo, xl, yl, xh, yh)
    return dict(seg=seg, xs=xs, up=up, lo=lo, apex_low=(xl, yl), apex_high=(xh, yh), apex_slopes=(sl, sh),
                extent=extent, upper=cu, lower=cl)


def sample_curve(fit, xa, ya, xb, yb, n):
    """Arclength resample of y=f(x), exact shared endpoints, from low x to high x."""
    f = fit["f"]
    xd = np.linspace(xa, xb, 4001)
    yd = f(xd)
    yd = yd + (ya - yd[0]) * (xb - xd) / (xb - xa) + (yb - yd[-1]) * (xd - xa) / (xb - xa)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xd), np.diff(yd)))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, xd), np.interp(t, s, yd)], 1)


# --------------------------------------------------------------- verifier

def verifier_segment(chart, seed=12345, k=5):
    """INDEPENDENT segmentation: HSV cone space + median filter + k-means.

    Nothing is shared with `generator_segment`: no Lab, no Gaussian blur, no
    Mahalanobis, no learned seeds (clusters are NAMED from their centroids), a
    different eye-mask rule (pupil = dark pixels enclosed by iris on three sides)
    and a different canthus rule (intersection of lines fitted to the two arcs).
    """
    res_mm = chart["res"] * 1000.0
    n = chart["n"]
    valid = chart["valid"]
    rgb = _fill_invalid(chart["rgb"], valid)
    hsv = cv2.cvtColor((np.clip(rgb, 0, 255) / 255.0).astype(np.float32), cv2.COLOR_RGB2HSV)
    H = np.deg2rad(hsv[..., 0])
    S, V = hsv[..., 1], hsv[..., 2]
    F = np.stack([S * np.cos(H), S * np.sin(H), V], -1)
    Fm = cv2.medianBlur(((F + 1) / 2 * 255).astype(np.uint8), 3).astype(np.float32) / 255 * 2 - 1
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(xx - n / 2 + 0.5, yy - n / 2 + 0.5) * res_mm
    win = valid & (r < 24)
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    _, lab_win, cent = cv2.kmeans(Fm[win].astype(np.float32), k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    cs = np.hypot(cent[:, 0], cent[:, 1])
    ch = (np.degrees(np.arctan2(cent[:, 1], cent[:, 0])) % 360)
    cv_ = cent[:, 2]
    counts = np.bincount(lab_win.ravel(), minlength=k)
    black = int(np.argmin(cv_))
    rest = [i for i in range(k) if i != black]
    sclera = max(rest, key=lambda i: cv_[i] - cs[i] if cs[i] < 0.15 else -9)
    blue = max((i for i in rest if i != sclera), key=lambda i: cs[i] if 170 <= ch[i] <= 270 else -9)
    skin = max((i for i in rest if i not in (sclera, blue)), key=lambda i: counts[i])
    names = {black: "black", sclera: "sclera", blue: "iris", skin: "skin"}
    need(len(names) == 4 and cs[blue] > 0.25 and cs[sclera] < 0.15 and cv_[black] < 0.3, "cluster naming ambiguous: %s" % cent.tolist())
    # label EVERY valid pixel by nearest centroid
    d = ((Fm[..., None, :] - cent[None, None]) ** 2).sum(-1)
    lab_all = d.argmin(-1)
    cmap = np.full(k, 4)                 # 4 = mixed edge colour
    for i, nm in names.items():
        cmap[i] = ("skin", "sclera", "iris", "black").index(nm) if nm != "skin" else 0
    cmap[sclera], cmap[blue], cmap[black], cmap[skin] = 1, 2, 3, 0
    cls = cmap[lab_all]
    cls = np.where(valid, cls, 0)
    paint0 = (cls == 1) | (cls == 2)
    lbl, kk = ndi.label(paint0)
    best, best_a = 0, 0.0
    c0 = (n / 2, n / 2)
    for i in range(1, kk + 1):
        m = lbl == i
        a = m.sum()
        if a < 2 * (1.0 / res_mm) ** 2:
            continue
        cy, cx = ndi.center_of_mass(m)
        if math.hypot(cx - c0[0], cy - c0[1]) * res_mm < 20 and a > best_a:
            best, best_a = i, a
    need(best, "verifier found no eye paint")
    # painted detail narrower than ~1 texel (0.5 mm) - the dark iris-outline slit between iris and sclera -
    # is below the atlas resolution and is not part of the aperture outline: close it (disk r = 5 px).
    rad = int(round(0.5 / res_mm))
    disk = np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad
    paint = ndi.binary_fill_holes(ndi.binary_closing(lbl == best, structure=disk))
    iris = (cls == 2) & ndi.binary_dilation(paint, iterations=2)
    # pupil: black pixels whose first non-black neighbour left, right and below is IRIS, within R
    R = int(round(9.0 / res_mm))
    black_m = cls == 3
    pupil = np.zeros_like(paint)
    jj, ii = np.nonzero(black_m & (r < 18))
    for j, i in zip(jj, ii):
        ok = True
        for dj, di in ((0, -1), (0, 1), (-1, 0)):
            hit = False
            for s in range(1, R + 1):
                jy, ix = j + dj * s, i + di * s
                if not (0 <= jy < n and 0 <= ix < n):
                    break
                c = cls[jy, ix]
                if c == 3:
                    continue
                hit = (c == 2)
                break
            if not hit:
                ok = False
                break
        pupil[j, i] = ok
    pupil = ndi.binary_closing(pupil, iterations=2) & black_m
    mask = ndi.binary_fill_holes(paint | pupil)
    return dict(cls=cls, paint=paint, pupil=pupil, mask=mask, res_mm=res_mm,
                centroids=np.round(cent, 4).tolist(), cluster_names={int(i): v for i, v in names.items()},
                counts=counts.tolist(), kmeans_seed=seed, k=k, feature_space="HSV-cone(S cos H, S sin H, V)")


def _contour_mm(mask, chart, up=4):
    """Subpixel outline of a mask (upsampled blurred 0.5 level) in LOCAL metres, CCW arbitrary."""
    half, res = chart["half"], chart["res"]
    f = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    big = cv2.resize(f, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    cnts, _ = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    need(cnts, "empty verifier mask")
    c = max(cnts, key=lambda a: cv2.contourArea(a))[:, 0, :].astype(float)
    i = (c[:, 0] + 0.5) / up - 0.5
    j = (c[:, 1] + 0.5) / up - 0.5
    x, y = px_to_local(i, j, half, res)
    return np.stack([x, y], 1)


def verifier_boundaries(ver, chart):
    """Verifier upper / lower polylines, apex tips, indeterminate (pupil-fused) span."""
    P = _contour_mm(ver["mask"], chart)
    half, res = chart["half"], chart["res"]
    ia, ib = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    # split the closed contour at the extreme-x vertices; both arcs run low-x -> high-x
    def arc(a, b):
        return P[a:b + 1] if a <= b else np.vstack([P[a:], P[:b + 1]])
    arc1, arc2 = arc(ia, ib), arc(ib, ia)[::-1]
    upper, lower = (arc1, arc2) if arc1[:, 1].mean() > arc2[:, 1].mean() else (arc2, arc1)
    # apex: intersect lines fitted to the last 3 mm of each arc at each tip
    tips = []
    for side_sign in (-1, +1):
        lines = []
        for arc_ in (upper, lower):
            xe = arc_[:, 0].min() if side_sign < 0 else arc_[:, 0].max()
            m = (np.abs(arc_[:, 0] - xe) < 0.0035) & (np.abs(arc_[:, 0] - xe) > 0.0008)
            need(m.sum() > 6, "verifier tip arc too short")
            p = np.polyfit(arc_[m, 0], arc_[m, 1], 1)
            lines.append(p)
        (m1, c1), (m2, c2) = lines
        need(abs(m1 - m2) > 1e-6, "parallel tip lines")
        xa = (c2 - c1) / (m1 - m2)
        tips.append((float(xa), float(m1 * xa + c1)))
    # both arcs end at the verifier's own apex (its arcs stop where the thin tip leaves the mask)
    for nm in ("upper", "lower"):
        arc_ = upper if nm == "upper" else lower
        arc_ = np.vstack([np.array([tips[0]]), arc_, np.array([tips[1]])])
        if nm == "upper":
            upper = arc_
        else:
            lower = arc_
    # indeterminate: upper polyline points whose neighbourhood touches the verifier's pupil
    pi_, pj = local_to_px(upper[:, 0], upper[:, 1], half, res)
    near_pupil = ndi.binary_dilation(ver["pupil"], iterations=int(round(0.4e-3 / res)) + 1)
    ii = np.clip(np.round(pi_).astype(int), 0, chart["n"] - 1)
    jj = np.clip(np.round(pj).astype(int), 0, chart["n"] - 1)
    indeterminate = near_pupil[jj, ii]
    return dict(upper=upper, lower=lower, tip_low=tips[0], tip_high=tips[1], upper_indeterminate=indeterminate,
                contour=P)


def _monotone_ratio(poly):
    dx = np.diff(poly[:, 0])
    return float(np.mean(dx >= -1e-9)) if len(dx) else 1.0


# --------------------------------------------------- source-surface mapping

def locate_on_chart(chart, src, xy):
    """Source triangle + barycentric + position for local (x,y) samples."""
    half, res = chart["half"], chart["res"]
    ci, cj = local_to_px(xy[:, 0], xy[:, 1], half, res)
    ii = np.clip(np.round(ci).astype(int), 0, chart["n"] - 1)
    jj = np.clip(np.round(cj).astype(int), 0, chart["n"] - 1)
    f = chart["fid"][jj, ii]
    need((f >= 0).all(), "boundary sample has no source surface under it")
    return f


def source_sample_records(world, frames, chart, xy):
    src = world["src"]
    pos = src["positions"].astype(float)
    idx = src["indices"]
    uv = src["uv"].astype(float)
    nrm = src["normals"].astype(float)
    f = locate_on_chart(chart, src, xy)
    L = (pos - frames["center_s"]) @ frames["B_s"].T
    q = L[idx[f]]
    w = _bary(q[:, :, :2], xy)
    P = np.einsum("mk,mkj->mj", w, pos[idx[f]])
    N = np.einsum("mk,mkj->mj", w, nrm[idx[f]])
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    U = np.einsum("mk,mkj->mj", w, uv[idx[f]])
    a3 = np.linalg.norm(np.cross(pos[idx[f, 1]] - pos[idx[f, 0]], pos[idx[f, 2]] - pos[idx[f, 0]]), axis=1) / 2
    ua = uv[idx[f]]
    a2 = np.abs((ua[:, 1, 0] - ua[:, 0, 0]) * (ua[:, 2, 1] - ua[:, 0, 1]) - (ua[:, 1, 1] - ua[:, 0, 1]) * (ua[:, 2, 0] - ua[:, 0, 0])) / 2
    texel_m = np.sqrt(a3 / np.maximum(a2 * TEXTURE_RES ** 2, 1e-18))
    return dict(tri=f, bary=w, pos=P, normal=N, uv=U, texel_mm=texel_m * 1000.0)


def _closest_on_triangles(p, a, b, c):
    """Closest point to p on triangle abc (vectorised, Ericson).  Returns point, barycentric."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    out_w = np.zeros(p.shape[:-1] + (3,))
    done = np.zeros(p.shape[:-1], bool)

    def setw(mask, w):
        m = mask & ~done
        out_w[m] = np.broadcast_to(np.asarray(w, float), out_w.shape)[m] if np.ndim(w) > 1 else np.asarray(w, float)
        done[m] = True

    setw((d1 <= 0) & (d2 <= 0), [1, 0, 0])
    setw((d3 >= 0) & (d4 <= d3), [0, 1, 0])
    t = np.where(np.abs(d1 - d3) > 1e-30, d1 / (d1 - d3 + 1e-30), 0)
    setw((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - t, t, 0 * t], -1))
    setw((d6 >= 0) & (d5 <= d6), [0, 0, 1])
    t = np.where(np.abs(d2 - d6) > 1e-30, d2 / (d2 - d6 + 1e-30), 0)
    setw((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - t, 0 * t, t], -1))
    t = np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-30, (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-30), 0)
    setw((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack([0 * t, 1 - t, t], -1))
    den = 1.0 / np.maximum(va + vb + vc, 1e-300)
    vv, ww = vb * den, vc * den
    setw(~done, np.stack([1 - vv - ww, vv, ww], -1))
    pt = out_w[..., 0:1] * a + out_w[..., 1:2] * b + out_w[..., 2:3] * c
    return pt, out_w


def budget_correspondence(world, frames, src_rec, budget_chart):
    """Closest-point projection of source samples onto the BUDGET surface (after registration)."""
    from scipy.spatial import cKDTree
    tgt = world["tgt"]
    P = tgt["positions"].astype(float)
    F = tgt["indices"]
    cent = P[F].mean(1)
    tree = cKDTree(cent)
    M = world["M"]
    Minv = np.linalg.inv(M)
    p_t = (Minv @ np.vstack([src_rec["pos"].T, np.ones(len(src_rec["pos"]))]))[:3].T
    _, cand = tree.query(p_t, k=CORR_NEIGHBOURS)
    out = []
    bh, br = budget_chart["half"], budget_chart["res"]
    zb = budget_chart["z"]
    nb = budget_chart["n"]
    tol_t = CORR_LAYER_MM / 1000.0 / world["scale"]
    for i in range(len(p_t)):
        tri = F[cand[i]]
        pt, w = _closest_on_triangles(np.broadcast_to(p_t[i], (len(tri), 3)), P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]])
        d = np.linalg.norm(pt - p_t[i], axis=1)
        # LAYER (reported per sample, gated in qa): the chosen triangle is the nearest to the ORIGINAL
        # surface; it is on the visible layer only if nothing - eyebrow, hair, lash, fold - sits in
        # front of it in the budget's own depth buffer by more than the tolerance.
        Lc = (pt - frames["center_t"]) @ frames["B_t"].T
        ci, cj = local_to_px(Lc[:, 0], Lc[:, 1], bh, br)
        ii = np.clip(np.round(ci).astype(int), 0, nb - 1)
        jj = np.clip(np.round(cj).astype(int), 0, nb - 1)
        front = zb[jj, ii]
        eligible = (front - Lc[:, 2]) <= tol_t
        # SOURCE-consistent triangle: nearest to the original surface; among candidates that are all
        # within the residual tolerance the visible front-layer one is preferred.  When none is both,
        # the nearest is kept and its layer gap is reported (and gated), never hidden.
        tol_res_t = CORR_RESIDUAL_MM / 1000.0 / world["scale"]
        good = eligible & (d <= tol_res_t)
        j = int(np.argmin(np.where(good, d, np.inf))) if good.any() else int(np.argmin(d))
        out.append((int(cand[i][j]), w[j], pt[j], float(d[j]), bool(eligible[j])))
    tri = np.array([o[0] for o in out])
    w = np.array([o[1] for o in out])
    pt = np.array([o[2] for o in out])
    resid_t = np.array([o[3] for o in out])
    layer_ok = np.array([o[4] for o in out])
    nrm_f = np.cross(P[F[tri, 1]] - P[F[tri, 0]], P[F[tri, 2]] - P[F[tri, 0]])
    nrm_f /= np.linalg.norm(nrm_f, axis=1, keepdims=True)
    nrm_src_t = src_rec["normal"] @ world["R"]            # source normal rotated into budget space
    nv = np.einsum("mk,mkj->mj", w, tgt["normals"].astype(float)[F[tri]])
    nv /= np.linalg.norm(nv, axis=1, keepdims=True)
    cosang = (nv * nrm_src_t).sum(1)                       # smooth surface normal vs smooth surface normal
    cos_face = (nrm_f * nrm_src_t).sum(1)                  # flat facet (decimated) vs original, looser bound
    uv = world["tgt"]["uv"].astype(float)
    uvs = np.einsum("mk,mkj->mj", w, uv[F[tri]])
    # layer check: closest-point triangle must be the visible front surface at its chart position
    Lb = (pt - frames["center_t"]) @ frames["B_t"].T
    ci, cj = local_to_px(Lb[:, 0], Lb[:, 1], budget_chart["half"], budget_chart["res"])
    ii = np.clip(np.round(ci).astype(int), 0, budget_chart["n"] - 1)
    jj = np.clip(np.round(cj).astype(int), 0, budget_chart["n"] - 1)
    zbuf = budget_chart["z"][jj, ii]
    layer_gap_t = zbuf - Lb[:, 2]
    s = world["scale"]
    return dict(tri=tri, bary=w, pos=pt, uv=uvs,
                layer_ok=layer_ok, residual_mm=resid_t * s * 1000.0,          # in SOURCE millimetres
                normal_cos=cosang, normal_cos_face=cos_face, layer_gap_mm=layer_gap_t * s * 1000.0, face_normal=nrm_f)


# ---------------------------------------------------------------- analysis

def analyze_eye(world, side, frames=None):
    """Full per-eye analysis -> dict (arrays are numpy; `to_jsonable` flattens)."""
    frames = frames or eye_frames(world, side)
    src, tgt = world["src"], world["tgt"]
    chart = render_chart(src["positions"].astype(float), src["indices"], src["uv"].astype(float), world["src_img"],
                         frames["center_s"], frames["B_s"], CHART_HALF_M, CHART_RES_M)
    bchart = render_chart(tgt["positions"].astype(float), tgt["indices"], tgt["uv"].astype(float), world["tgt_img"],
                          frames["center_t"], frames["B_t"], CHART_HALF_M / world["scale"], CHART_RES_M / world["scale"])
    gen = extract_generator(chart, frames)
    ver = verifier_segment(chart)
    vb = verifier_boundaries(ver, chart)
    (xl, yl), (xh, yh) = gen["apex_low"], gen["apex_high"]
    up33 = sample_curve(gen["upper"], xl, yl, xh, yh, PATH_SAMPLES)
    lo33 = sample_curve(gen["lower"], xl, yl, xh, yh, PATH_SAMPLES)
    upD = sample_curve(gen["upper"], xl, yl, xh, yh, DENSE_SAMPLES)
    loD = sample_curve(gen["lower"], xl, yl, xh, yh, DENSE_SAMPLES)
    # landmarks (decimated columns actually used by the fit, plus the bridged ones flagged)
    def landmarks(fit):
        x, y, used, br = fit["x"], fit["y"], fit["used"], fit["bridged"]
        pick = np.arange(0, len(x), 10)
        return np.stack([x[pick], y[pick]], 1), used[pick], br[pick]
    lmU, lmU_used, lmU_br = landmarks(gen["upper"])
    lmL, lmL_used, lmL_br = landmarks(gen["lower"])
    recs = {}
    for name, xy in (("upper", up33), ("lower", lo33), ("upper_dense", upD), ("lower_dense", loD),
                     ("landmarks_upper", lmU), ("landmarks_lower", lmL),
                     ("canthi", np.array([[xl, yl], [xh, yh]]))):
        sr = source_sample_records(world, frames, chart, xy)
        cr = budget_correspondence(world, frames, sr, bchart)
        recs[name] = dict(xy=xy, src=sr, bud=cr)
    return dict(side=side, frames=frames, chart=chart, budget_chart=bchart, gen=gen, ver=ver, vb=vb, samples=recs,
                landmark_flags=dict(upper_used=lmU_used, upper_bridged=lmU_br, lower_used=lmL_used, lower_bridged=lmL_br),
                uv_report=uv_chart_report(src, frames["center_s"]))


# --------------------------------------------------------------- gate glue

GEN_PROV = dict(method="Lab Mahalanobis classes + column-scan class crossings + smoothing spline",
                feature_space="CIE Lab", smoothing="gaussian sigma 1 px, spline rms 0.10 mm",
                seed_rule="skin: trimmed Gaussian of 20-34 mm annulus; sclera/iris/dark: seed ranges near eye centre",
                seed_source="learned", pupil_rule="valley below both 8 mm flanks -> bridged",
                apex_rule="paint thickness extrapolated to zero")
VER_PROV = dict(method="k-means k=5 on HSV cone + connected component + enclosure pupil",
                feature_space="HSV cone (S cos H, S sin H, V)", smoothing="median 3x3 (+ blurred 4x contour)",
                seed_rule="kmeans++ (cv2 RNG seed 12345); clusters named from centroids",
                seed_source="centroid-named", pupil_rule="dark pixels enclosed by iris left/right/below within 9 mm",
                apex_rule="intersection of lines fitted to the last 3 mm of each contour arc")


def _runs_x(x, mask):
    out = []
    i, n = 0, len(x)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((float(x[i]), float(x[j])))
            i = j + 1
        else:
            i += 1
    return out


def gate_inputs(a):
    """Arguments for `factory.qa.eye_boundary.eye_problems` from an `analyze_eye` result."""
    g, vb, ch = a["gen"], a["vb"], a["chart"]
    S = a["samples"]
    ver = dict(mask=a["ver"]["mask"], upper=vb["upper"], lower=vb["lower"],
               upper_indeterminate_xrange=_runs_x(vb["upper"][:, 0], vb["upper_indeterminate"]))
    bridged_x = _runs_x(g["upper"]["x"], g["upper"]["bridged"])
    curves = dict(upper=S["upper"]["xy"], lower=S["lower"]["xy"])
    dense = dict(upper=S["upper_dense"]["xy"], lower=S["lower_dense"]["xy"])
    gen_tips = (g["apex_low"], g["apex_high"])
    ver_tips = (vb["tip_low"], vb["tip_high"])
    texel = float(np.mean(np.concatenate([S["upper"]["src"]["texel_mm"], S["lower"]["src"]["texel_mm"]])))
    return dict(curves=curves, dense=dense, ver=ver, gen_tips=gen_tips, ver_tips=ver_tips, half=ch["half"], res=ch["res"],
                texel_mm=texel, bridged_x=bridged_x, gen_prov=GEN_PROV, ver_prov=VER_PROV,
                gen_classmap=g["seg"]["label"], ver_classmap=a["ver"]["cls"])


def correspondence_arrays(a):
    out = {}
    for k in ("upper", "lower"):
        b = a["samples"][k]["bud"]
        out[k] = dict(residual_mm=b["residual_mm"], normal_cos=b["normal_cos"], normal_cos_face=b["normal_cos_face"], layer_gap_mm=b["layer_gap_mm"])
    return out


def old_hull_curves(world, frames, side):
    """The preserved FAILED contour (budget model, hull based) in the original's local eye frame."""
    ov = world["old_overlay"]["eyes"][side]
    M = world["M"]

    def loc(P):
        p = (M @ np.vstack([np.asarray(P, float).T, np.ones(len(P))]))[:3].T
        return (p - frames["center_s"]) @ frames["B_s"].T
    up, lo = loc(ov["upper"]), loc(ov["lower"])
    if up[0, 0] > up[-1, 0]:
        up, lo = up[::-1], lo[::-1]
    from factory.qa import eye_boundary as Q
    return dict(curves=dict(upper=up[:, :2], lower=lo[:, :2]),
                dense=dict(upper=Q.resample(up[:, :2], DENSE_SAMPLES), lower=Q.resample(lo[:, :2], DENSE_SAMPLES)),
                gen_tips=(tuple(up[0, :2]), tuple(up[-1, :2])), world_points=dict(upper=ov["upper"], lower=ov["lower"]))


# ------------------------------------------------------------------ records

def _f(a, nd=6):
    return np.round(np.asarray(a, float), nd).tolist()


def inner_to_outer(frames, n=None):
    """True when sample arrays (built low-x -> high-x) must be REVERSED to run inner -> outer."""
    return bool(frames["inner_sign"] > 0)      # axis points towards the midline: high x is inner


def sample_records(a, name, order):
    """Per-sample provenance for one sample set, in inner->outer order (`order` index array)."""
    r = a["samples"][name]
    s, b = r["src"], r["bud"]
    out = []
    for k in order:
        out.append(dict(
            local_xy_m=_f(r["xy"][k], 7),
            source=dict(triangle=int(s["tri"][k]), barycentric=_f(s["bary"][k], 6), uv=_f(s["uv"][k], 6),
                        position_m=_f(s["pos"][k], 7), texel_mm=round(float(s["texel_mm"][k]), 4)),
            budget=dict(triangle=int(b["tri"][k]), barycentric=_f(b["bary"][k], 6), uv=_f(b["uv"][k], 6),
                        position_m=_f(b["pos"][k], 7), residual_mm=round(float(b["residual_mm"][k]), 4),
                        normal_cos=round(float(b["normal_cos"][k]), 5), normal_cos_face=round(float(b["normal_cos_face"][k]), 5),
                        layer_gap_mm=round(float(b["layer_gap_mm"][k]), 4))))
    return out


def eye_overlay(world, a):
    """The two overlay blocks (BUDGET surface / ORIGINAL surface) for one eye, arrays inner -> outer."""
    fr = a["frames"]
    rev = inner_to_outer(fr)
    S = a["samples"]

    def order(name):
        n = len(S[name]["xy"])
        return np.arange(n)[::-1] if rev else np.arange(n)

    def pts(name, which):
        idx = order(name)
        key = "bud" if which == "bud" else "src"
        return _f(S[name][key]["pos"][idx], 7)

    fl = a["landmark_flags"]

    def lm(name, used, br, which):
        idx = order(name)
        P = np.asarray(S[name]["bud" if which == "bud" else "src"]["pos"])[idx]
        keep = (np.asarray(used) | np.asarray(br))[idx]      # measured or bridged (flagged in eye-boundary.json)
        return _f(P[keep], 7)

    ci = S["canthi"]
    inner_k, outer_k = (1, 0) if rev else (0, 1)
    out = {}
    for which in ("bud", "src"):
        key = "bud" if which == "bud" else "src"
        out[which] = dict(
            upper=pts("upper", which), lower=pts("lower", which),
            inner_canthus=_f(ci[key]["pos"][inner_k], 7), outer_canthus=_f(ci[key]["pos"][outer_k], 7),
            landmarks_upper=lm("landmarks_upper", fl["upper_used"], fl["upper_bridged"], which),
            landmarks_lower=lm("landmarks_lower", fl["lower_used"], fl["lower_bridged"], which))
    B_t, B_s = fr["B_t"], fr["B_s"]
    out["bud"].update(center=_f(fr["center_t"], 7), axis=_f(B_t[0], 7), up=_f(B_t[1], 7), forward=_f(B_t[2], 7))
    out["src"].update(center=_f(fr["center_s"], 7), axis=_f(B_s[0], 7), up=_f(B_s[1], 7), forward=_f(B_s[2], 7))
    return out["bud"], out["src"]
