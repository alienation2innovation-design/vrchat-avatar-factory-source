"""Relay eye map: classify the eye geometry and extract the PAINTED visible eye.

Host-side only (numpy/scipy/PIL).  No Blender.  Deterministic.  Pure analysis:
nothing here authors or edits a mesh.

WHY A SURFACE CHART AND NOT A RAW UV IMAGE
    Relay's Meshy atlas is a triangle-soup atlas: the 23/43 eye-patch triangles
    (and every neighbouring skin triangle) live in tiny UV islands scattered all
    over the 4096^2 texture, so no contiguous painted-eye region exists in raw
    UV space.  The painted eye is only continuous once every triangle's texels
    are looked up through that triangle's OWN barycentric UV (the same
    per-triangle sampling the lid pipeline uses; never an interpolation across
    unrelated charts).  `render_chart` does exactly that into a planar chart in
    the eye-local frame.  Every chart pixel keeps (target face id, barycentric),
    so the extracted contour maps back to the surface exactly (sub-triangle),
    and its UV is the piecewise per-triangle UV.  The texture is still the only
    source of the outline: no eyelash, eyebrow, centroid or proximity mask.

PAINTED-EYE SEGMENTATION (documented method, per eye, independent)
    1. skin model: robust (trimmed, iterated) Lab mean/covariance learned from
       valid chart pixels at least `SKIN_MIN_RADIUS` from the eye centre.
    2. paint = pixels that are not skin and are sclera-like (bright, low
       chroma) or iris-like (blue hue).  These are the only "eye art" colours.
    3. lash/brow line = very dark non-skin pixels.  They are NOT part of the
       aperture: the lash line is the lid thickness drawn above the opening.
       Dark pixels count as pupil only when they lie between paint pixels of the
       same column (the aperture is vertically convex between its lid margins);
       dark pixels connected to the outside dark line stay lash.
    4. component containing the eye-patch centre (else the nearest large one),
       closed with a small disk, column-filled, Gaussian smoothed.
    5. sub-pixel marching squares at 0.5, closed contour, resampled by arclength.
"""
from __future__ import annotations

import hashlib
import io
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

SCHEMA = "af-relay-eye-mapping/1"
PATH_SAMPLES = 33
CONTOUR_SAMPLES = 256
CHART_HALF_M = 0.040
CHART_RES_M = 0.0001
SKIN_MIN_RADIUS_M = 0.022
# classification thresholds (documented; see classify_eye)
SPHERE_REL_RMS_TRUE = 0.06
RELIEF_REL_TRUE = 0.35
SAWTOOTH_REVERSAL_FRACTION = 0.20
PAINT_OUTSIDE_PATCH_FRACTION = 0.10


class EyeMapRefused(RuntimeError):
    pass


def need(cond, msg):
    if not cond:
        raise EyeMapRefused(msg)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ frame

def eye_frame(e, tol=2e-3):
    """Rows (axis, up, forward) after verifying orthonormal + right-handed."""
    axis, up, fwd = (np.asarray(e[k], float) for k in ("axis", "up", "forward"))
    B = np.array([axis, up, fwd])
    need(np.isfinite(B).all(), "non-finite eye frame")
    need(np.abs(np.linalg.norm(B, axis=1) - 1).max() < tol, "eye frame not unit length")
    need(abs(axis @ up) < tol and abs(axis @ fwd) < tol and abs(up @ fwd) < tol, "eye frame not orthogonal")
    need(float(np.cross(axis, up) @ fwd) > 0.99, "eye frame not right-handed (axis x up != forward)")
    return B


def lateral_sign(e):
    """+1 when the frame axis points away from the model midline (x=0)."""
    s = math.copysign(1.0, float(e["axis"][0]) * float(e["center"][0]))
    return s


# ------------------------------------------------------------------ scene

def load_scene(glb_path, sha256):
    """Target arrays + decoded base-colour image (uint8 HxWx3)."""
    from blender_scripts.qa import normal_transfer_surface as N
    from factory.dcc import gltf
    from PIL import Image
    glb_path = Path(glb_path)
    target = N.load_target(glb_path, sha256)
    d, b = gltf._read_container(glb_path)
    pbr = d["materials"][0]["pbrMetallicRoughness"]
    img_i = d["textures"][pbr["baseColorTexture"]["index"]]["source"]
    payload, _ = gltf._view_bytes(d, [b], d["images"][img_i]["bufferView"])
    img = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
    target["base_color_sha256"] = sha256_bytes(payload)
    need(target["base_color_sha256"] == target["material_roles"]["base_color"], "base colour image identity mismatch")
    return target, img


def _bilinear(img, u):
    h, w, _ = img.shape
    x = np.clip(u[:, 0] * w - 0.5, 0, w - 1.0001)
    y = np.clip(u[:, 1] * h - 0.5, 0, h - 1.0001)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    i = img.astype(np.float32)
    return ((i[y0, x0] * (1 - fx) + i[y0, x0 + 1] * fx) * (1 - fy) + (i[y0 + 1, x0] * (1 - fx) + i[y0 + 1, x0 + 1] * fx) * fy)


def _select_chart_triangles(target, e, half):
    B = eye_frame(e)
    c = np.asarray(e["center"], float)
    L = (np.asarray(target["positions"], float) - c) @ B.T
    tri = L[target["indices"]]
    inside = (tri[:, :, 0].max(1) > -half) & (tri[:, :, 0].min(1) < half) & (tri[:, :, 1].max(1) > -half) & (tri[:, :, 1].min(1) < half)
    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    sel = np.flatnonzero(inside & (nz > 1e-14) & (tri[:, :, 2].max(1) > -0.03) & (tri[:, :, 2].min(1) < 0.05))
    return L, tri, sel


def render_chart(target, image, e, half=CHART_HALF_M, res=CHART_RES_M):
    """Planar eye-local chart: colour via per-triangle UV, face id, barycentric, depth.

    Row index = +up, column index = +axis (so images are flipped vertically for
    viewing).  Depth-buffered on forward (nearest-to-viewer triangle wins).
    """
    L, tri, sel = _select_chart_triangles(target, e, half)
    n = int(round(2 * half / res))
    Z = np.full((n, n), -9.0, np.float32)
    rgb = np.zeros((n, n, 3), np.float32)
    fid = np.full((n, n), -1, np.int64)
    bary = np.zeros((n, n, 3), np.float32)
    uv = np.asarray(target["uv"], float)
    idx = target["indices"]
    for fi in sel:
        q = tri[fi]
        xy = (q[:, :2] + half) / res
        x0, y0 = np.floor(xy.min(0)).astype(int)
        x1, y1 = np.ceil(xy.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, n - 1), min(y1, n - 1)
        if x1 < x0 or y1 < y0:
            continue
        M = np.array([xy[0] - xy[2], xy[1] - xy[2]]).T
        det = np.linalg.det(M)
        if abs(det) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        ab = np.linalg.solve(M, np.stack([gx.ravel(), gy.ravel()]) - xy[2][:, None])
        w = np.vstack([ab, 1 - ab.sum(0)]).T
        ok = (w >= -1e-9).all(1)
        if not ok.any():
            continue
        w = w[ok]
        ix = (gx.ravel()[ok] - 0.5).astype(int)
        iy = (gy.ravel()[ok] - 0.5).astype(int)
        zz = w @ q[:, 2]
        win = zz > Z[iy, ix]
        if not win.any():
            continue
        w, ix, iy, zz = w[win], ix[win], iy[win], zz[win]
        Z[iy, ix] = zz
        fid[iy, ix] = fi
        bary[iy, ix] = w
        rgb[iy, ix] = _bilinear(image, w @ uv[idx[fi]])
    return {"rgb": rgb, "z": Z, "fid": fid, "bary": bary, "half": half, "res": res, "n": n,
            "frame": B_to_list(eye_frame(e))}


def B_to_list(B):
    return np.asarray(B).tolist()


def px_to_local(ix, iy, half, res):
    return -half + (np.asarray(ix, float) + 0.5) * res, -half + (np.asarray(iy, float) + 0.5) * res


def local_to_px(x, y, half, res):
    return (np.asarray(x, float) + half) / res - 0.5, (np.asarray(y, float) + half) / res - 0.5


# ------------------------------------------------------------------ classification

def _weld(positions, faces, decimals=7):
    keys = np.round(positions[faces.ravel()].astype(np.float64), decimals)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    return inv.reshape(-1, 3)


def boundary_loops(positions, faces):
    """Ordered boundary loops of a face set (position-welded). Returns (loops, welded_pos)."""
    faces = np.asarray(faces)
    w = _weld(np.asarray(positions), faces)
    keep = (w[:, 0] != w[:, 1]) & (w[:, 1] != w[:, 2]) & (w[:, 0] != w[:, 2])  # zero-area (pole) triangles carry no boundary
    faces, w = faces[keep], w[keep]
    wpos = np.zeros((w.max() + 1, 3))
    wpos[w.ravel()] = np.asarray(positions)[faces.ravel()]
    cnt = defaultdict(list)
    for a, b, c in w:
        for p, q in ((a, b), (b, c), (c, a)):
            cnt[(min(p, q), max(p, q))].append((int(p), int(q)))
    edges = [v[0] for v in cnt.values() if len(v) == 1]
    nonmanifold = sum(1 for v in cnt.values() if len(v) > 2)
    nxt = defaultdict(list)
    for p, q in edges:
        nxt[p].append(q)
    loops, used = [], set()
    for p, q in edges:
        if (p, q) in used:
            continue
        loop = [p]
        cur = (p, q)
        while cur not in used:
            used.add(cur)
            loop.append(cur[1])
            cand = [r for r in nxt[cur[1]] if (cur[1], r) not in used]
            if not cand:
                break
            cur = (cur[1], cand[0])
        if loop[0] == loop[-1]:
            loop = loop[:-1]
        loops.append(loop)
    return loops, wpos, nonmanifold


def sphere_fit(points):
    """Algebraic least-squares sphere. Returns centre, radius, rms (m)."""
    p = np.asarray(points, float)
    if len(p) < 4:
        return None, float("nan"), float("nan")
    A = np.c_[2 * p, np.ones(len(p))]
    b = (p ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    r2 = sol[3] + c @ c
    r = math.sqrt(max(r2, 0.0))
    rms = float(np.sqrt(np.mean((np.linalg.norm(p - c, axis=1) - r) ** 2)))
    return c, r, rms


def turning_reversals(poly):
    """Fraction of interior vertices of a closed 2D polygon where the turn sign flips."""
    p = np.asarray(poly, float)
    d = np.roll(p, -1, axis=0) - p
    cr = d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1)
    s = np.sign(cr[np.abs(cr) > 1e-18])
    if len(s) < 3:
        return 0.0, 0
    flips = int(np.sum(s != np.roll(s, -1)))
    return flips / len(s), flips


def classify_eye(target, e, chart=None, mask=None):
    """TRUE_GEOMETRY | IRREGULAR_PATCH | TEXTURE_ONLY | AMBIGUOUS with the evidence.

    Never assumes a spherical eye: sphere residual is one measurement among
    closedness, outline sawtooth, relief against the surrounding skin layer and
    the share of painted-eye pixels that fall outside the patch faces.
    `mask` is the painted aperture mask on `chart` (optional but required for
    anything other than TRUE_GEOMETRY; without it the answer is AMBIGUOUS).
    """
    P = np.asarray(target["positions"], float)
    F = np.asarray(target["indices"])
    ids = np.asarray(e["target_face_ids"], int)
    B = eye_frame(e)
    c = np.asarray(e["center"], float)
    m = {"face_count": int(len(ids))}
    if len(ids) == 0:
        patch_kind = "none"
    faces = F[ids] if len(ids) else np.zeros((0, 3), int)
    if len(ids):
        loops, wpos, nonman = boundary_loops(P, faces)
        m["boundary_loops"] = len(loops)
        m["nonmanifold_edges"] = int(nonman)
        m["closed"] = len(loops) == 0 and nonman == 0
        pts = wpos
        cen, r, rms = sphere_fit(pts)
        m["sphere_radius_mm"] = None if cen is None else round(r * 1000, 3)
        m["sphere_rms_mm"] = None if cen is None else round(rms * 1000, 3)
        m["sphere_rel_rms"] = None if cen is None or r == 0 else round(rms / r, 4)
        # outline sawtooth in the eye frame (longest loop)
        if loops:
            lp = max(loops, key=len)
            loc = (wpos[lp] - c) @ B.T
            frac, flips = turning_reversals(loc[:, :2])
            m["outline_vertices"] = len(lp)
            m["outline_turn_reversals"] = flips
            m["outline_turn_reversal_fraction"] = round(frac, 4)
            m["outline_local_xy_m"] = np.round(loc[:, :2], 6).tolist()
            m["outline_xyz"] = np.round(wpos[lp], 6).tolist()
        else:
            m["outline_turn_reversal_fraction"] = 0.0
        # relief against the surrounding skin layer: quadric z(x,y) from ring triangles
        L, tri, sel = _select_chart_triangles(target, e, 0.045)
        patch = set(int(i) for i in ids)
        ring = np.array([i for i in sel if int(i) not in patch])
        if len(ring):
            rv = tri[ring].reshape(-1, 3)
            d = np.hypot(rv[:, 0], rv[:, 1])
            pr = np.hypot(*((((pts - c) @ B.T)[:, :2]).T)).max()
            keep = (d > pr * 1.05) & (d < pr * 2.2)
            rv = rv[keep]
            if len(rv) > 20:
                X = np.c_[np.ones(len(rv)), rv[:, 0], rv[:, 1], rv[:, 0] ** 2, rv[:, 0] * rv[:, 1], rv[:, 1] ** 2]
                coef, *_ = np.linalg.lstsq(X, rv[:, 2], rcond=None)
                ploc = (pts - c) @ B.T
                Xp = np.c_[np.ones(len(ploc)), ploc[:, 0], ploc[:, 1], ploc[:, 0] ** 2, ploc[:, 0] * ploc[:, 1], ploc[:, 1] ** 2]
                res = ploc[:, 2] - Xp @ coef
                m["relief_max_mm"] = round(float(np.abs(res).max()) * 1000, 3)
                m["relief_rms_mm"] = round(float(np.sqrt(np.mean(res ** 2))) * 1000, 3)
                m["relief_vs_radius"] = None if not r else round(float(np.abs(res).max()) / r, 4)
        # patch projected area
        tri_p = ((P[faces] - c) @ B.T)[:, :, :2]
        a = 0.5 * np.abs((tri_p[:, 1, 0] - tri_p[:, 0, 0]) * (tri_p[:, 2, 1] - tri_p[:, 0, 1]) - (tri_p[:, 2, 0] - tri_p[:, 0, 0]) * (tri_p[:, 1, 1] - tri_p[:, 0, 1]))
        m["patch_projected_area_mm2"] = round(float(a.sum()) * 1e6, 3)
    mask_area = None
    if chart is not None and mask is not None:
        px = chart["res"] ** 2
        mask_area = float(mask.sum()) * px
        m["painted_aperture_area_mm2"] = round(mask_area * 1e6, 3)
        m["painted_pixels_outside_patch_fraction"] = round(
            float((mask & ~np.isin(chart["fid"], ids)).sum()) / max(int(mask.sum()), 1), 4)
        if len(ids):
            m["patch_area_over_painted_area"] = round(m["patch_projected_area_mm2"] / (mask_area * 1e6), 4)
    # --- decision (thresholds are module constants, documented above)
    cls, why = "AMBIGUOUS", []
    spherical = m.get("sphere_rel_rms") is not None and m["sphere_rel_rms"] <= SPHERE_REL_RMS_TRUE
    closed = m.get("closed", False)
    relief = m.get("relief_vs_radius")
    saw = m.get("outline_turn_reversal_fraction", 0.0)
    outside = m.get("painted_pixels_outside_patch_fraction")
    if len(ids) and closed and spherical and relief is not None and relief >= RELIEF_REL_TRUE:
        cls = "TRUE_GEOMETRY"
        why.append("closed, spherical, standing proud of the skin layer")
    elif mask is None:
        why.append("no painted-eye mask: cannot separate patch from texture")
    elif len(ids) == 0 or (mask_area is not None and len(ids) and m["patch_projected_area_mm2"] < 0.05 * mask_area * 1e6):
        cls = "TEXTURE_ONLY"
        why.append("no (or negligible) eye geometry under the painted eye")
    elif not closed and (saw >= SAWTOOTH_REVERSAL_FRACTION or not spherical) and outside is not None and outside >= PAINT_OUTSIDE_PATCH_FRACTION:
        cls = "IRREGULAR_PATCH"
        why.append("open patch, non-spherical/sawtooth outline, painted eye extends outside it")
    else:
        why.append("measurements do not match any class unambiguously")
    m["class"] = cls
    m["class_reason"] = why
    return m


# ------------------------------------------------------------------ colour

def srgb_to_lab(rgb):
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def learn_skin(lab, valid, radius_px_map, min_radius_px, iters=4):
    """Trimmed Lab mean/cov of the surrounding skin (excludes the eye neighbourhood)."""
    pool = lab[valid & (radius_px_map >= min_radius_px)]
    need(len(pool) > 2000, "not enough surrounding pixels to learn a skin model")
    mu = np.median(pool, axis=0)
    keep = np.linalg.norm(pool - mu, axis=1) < 16
    for _ in range(iters):
        sub = pool[keep]
        need(len(sub) > 1000, "skin model collapsed")
        mu = sub.mean(0)
        cov = np.cov(sub.T) + np.eye(3) * 4.0
        w_, V_ = np.linalg.eigh(cov)  # cap each principal std at 5 Lab units so cream/white outliers cannot widen "skin"
        cov = (V_ * np.minimum(w_, 25.0)) @ V_.T
        d = pool - mu
        keep = np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d) < 3.5 ** 2
    return mu, cov, int(keep.sum())


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def segment_paint(chart, e, patch_ids=None):
    """Return dict(masks..., skin model) for one eye chart.  Masks are (n,n) bool, row=+up."""
    rgb = chart["rgb"]
    valid = chart["fid"] >= 0
    n, half, res = chart["n"], chart["half"], chart["res"]
    lab = srgb_to_lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    yy, xx = np.mgrid[0:n, 0:n]
    rad = np.hypot(*px_to_local(xx, yy, half, res))
    mu, cov, nskin = learn_skin(lab, valid, rad, SKIN_MIN_RADIUS_M)
    d = lab - mu
    mah = np.sqrt(np.einsum("...j,jk,...k->...", d, np.linalg.inv(cov), d))
    nonskin = valid & (mah > 4.5)
    sclera = nonskin & (L > 68) & (chroma < 32)
    iris = nonskin & (b < -6) & (chroma > 12)
    paint = ndi.binary_opening(sclera | iris, structure=_disk(1))
    dark = nonskin & (L < 42) & ~iris | (nonskin & (L < 22))
    return {"paint": paint, "iris": iris, "dark": dark, "nonskin": nonskin, "lab": lab, "skin_mean": mu.tolist(),
            "skin_pixels": nskin, "valid": valid}


def _label_choose(mask, seed_px, min_px):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return None
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    sx, sy = int(round(seed_px[0])), int(round(seed_px[1]))
    if 0 <= sy < mask.shape[0] and 0 <= sx < mask.shape[1] and lab[sy, sx] > 0 and sizes[lab[sy, sx] - 1] >= min_px:
        return lab == lab[sy, sx]
    # nearest sufficiently large component to the seed
    best, bd = None, 1e18
    for k in range(1, n + 1):
        if sizes[k - 1] < min_px:
            continue
        ys, xs = np.nonzero(lab == k)
        dist = np.hypot(xs - sx, ys - sy).min()
        if dist < bd:
            best, bd = k, dist
    return None if best is None else lab == best


def painted_eye_mask(chart, e, patch_ids, close_px=4):
    """Aperture mask (sclera+iris+enclosed pupil), lash mask, evidence masks."""
    seg = segment_paint(chart, e)
    n, half, res = chart["n"], chart["half"], chart["res"]
    # seed: centre of the patch's chart pixels, else the eye centre
    pf = np.isin(chart["fid"], np.asarray(patch_ids, int))
    if pf.any():
        ys, xs = np.nonzero(pf)
        seed = (xs.mean(), ys.mean())
    else:
        seed = local_to_px(0.0, 0.0, half, res)
    paint = seg["paint"]
    closed = ndi.binary_closing(np.pad(paint, close_px + 2), structure=_disk(close_px))[close_px + 2:-close_px - 2, close_px + 2:-close_px - 2]
    comp = _label_choose(closed, seed, min_px=int(0.0001 / res ** 2 * 0.5))
    need(comp is not None, "no painted eye component found near the eye patch")
    core = comp & paint
    # The aperture is convex (lid margins), and the lash line overlaps the iris top, so the
    # visible opening is the convex hull of the painted sclera+iris pixels of the component.
    from scipy.spatial import ConvexHull
    ys, xs = np.nonzero(core)
    need(len(xs) > 50, "painted eye component too small")
    hull = ConvexHull(np.c_[xs, ys].astype(float))
    hv = np.c_[xs, ys][hull.vertices].astype(float)
    from factory.qa.eye_rim import rasterize_polygon
    hull_xy = np.c_[px_to_local(hv[:, 0], hv[:, 1], half, res)]
    ap = rasterize_polygon(hull_xy, {"n": n, "half_m": half, "res_m": res})
    # dark pixels: connected to dark mass outside the aperture = lash/brow line, except the part of it
    # that lies between painted pixels of the same column (pupil merged into the lash line)
    dark = seg["dark"]
    dlab, dn = ndi.label(dark, structure=np.ones((3, 3)))
    lash = np.zeros_like(dark)
    if dn:
        outside_touch = np.unique(dlab[(~ap) & dark])
        lash = np.isin(dlab, outside_touch[outside_touch > 0])
    iris_core = seg["iris"] & core
    pupil = lash & ap & (np.cumsum(iris_core, axis=0) > 0)  # dark pixel with iris below it in its column
    lash = lash & ~pupil
    return {"aperture": ap, "paint": core, "lash": lash, "pupil": pupil, "seg": seg, "seed_px": seed}


# ------------------------------------------------------------------ contour

def iso_contours(f, level=0.5):
    """Sub-pixel marching squares.  Returns closed polylines [(x,y)] in array coords (x=col,y=row)."""
    f = np.pad(np.asarray(f, float), 1, constant_values=0.0)
    ins = f >= level
    a, b, c, d = ins[:-1, :-1], ins[:-1, 1:], ins[1:, 1:], ins[1:, :-1]
    case = a * 1 + b * 2 + c * 4 + d * 8
    I, J = np.nonzero((case > 0) & (case < 15))

    def pt(key):
        t, i, j = key
        if t == "h":
            v0, v1 = f[i, j], f[i, j + 1]
            s = (level - v0) / (v1 - v0) if v1 != v0 else 0.5
            return (j + s, float(i))
        v0, v1 = f[i, j], f[i + 1, j]
        s = (level - v0) / (v1 - v0) if v1 != v0 else 0.5
        return (float(j), i + s)

    adj = defaultdict(list)
    for i, j in zip(I, J):
        top, bot, left, right = ("h", i, j), ("h", i + 1, j), ("v", i, j), ("v", i, j + 1)
        cs = int(case[i, j])
        tab = {1: [(left, top)], 2: [(top, right)], 3: [(left, right)], 4: [(right, bot)], 6: [(top, bot)], 7: [(left, bot)],
               8: [(bot, left)], 9: [(top, bot)], 11: [(right, bot)], 12: [(left, right)], 13: [(top, right)], 14: [(left, top)]}
        if cs in tab:
            segs = tab[cs]
        else:
            center = (f[i, j] + f[i, j + 1] + f[i + 1, j + 1] + f[i + 1, j]) / 4 >= level
            if cs == 5:
                segs = [(top, right), (left, bot)] if center else [(left, top), (right, bot)]
            else:
                segs = [(left, top), (right, bot)] if center else [(top, right), (left, bot)]
        for p, q in segs:
            adj[p].append(q)
            adj[q].append(p)
    seen, loops = set(), []
    for start in list(adj):
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nbrs = [k for k in adj[cur] if k != prev]
            nxt = next((k for k in nbrs if k not in seen), None)
            if nxt is None:
                break
            seen.add(nxt)
            loop.append(nxt)
            prev, cur = cur, nxt
        loops.append([(pt(k)[0] - 1, pt(k)[1] - 1) for k in loop])
    return loops


def polygon_area(p):
    p = np.asarray(p, float)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def resample_closed(p, n):
    p = np.asarray(p, float)
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]


def resample_open(p, n):
    p = np.asarray(p, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def painted_eye_contour(chart, e, patch_ids, sigma_px=4.0, n=CONTOUR_SAMPLES):
    """Smooth closed sub-pixel contour (eye-local metres, CCW) of the painted visible eye."""
    pm = painted_eye_mask(chart, e, patch_ids)
    ap = pm["aperture"]
    field = ndi.gaussian_filter(ap.astype(float), sigma_px)
    loops = [l for l in iso_contours(field, 0.5) if len(l) > 8]
    need(loops, "marching squares found no contour")
    loops.sort(key=lambda l: -abs(polygon_area(l)))
    big = loops[0]
    # a second sizeable loop means the aperture is disconnected or has a hole: refuse
    if len(loops) > 1 and abs(polygon_area(loops[1])) > 0.05 * abs(polygon_area(big)):
        raise EyeMapRefused("painted aperture is not a single simple region (extra loop of %.0f%% area)"
                            % (100 * abs(polygon_area(loops[1])) / abs(polygon_area(big))))
    arr = np.asarray(big)
    x, y = px_to_local(arr[:, 0], arr[:, 1], chart["half"], chart["res"])
    xy = np.c_[x, y]
    if polygon_area(xy) < 0:
        xy = xy[::-1]
    xy = resample_closed(xy, n)
    pm["contour_xy"] = xy
    pm["field"] = field
    return pm


# ------------------------------------------------------------------ surface mapping

def map_points_to_surface(xy, chart, target, e, ring_px=0):
    """Barycentric address of eye-local chart points on the target triangles.

    Exact point-in-triangle on the projected (eye-local xy) triangles, front-most
    triangle wins (the same rule as the chart depth buffer).  Never nearest-vertex.
    """
    L, tri, sel = _select_chart_triangles(target, e, chart["half"] + 0.002)
    t2 = tri[sel][:, :, :2]
    tz = tri[sel][:, :, 2]
    lo, hi = t2.min(1), t2.max(1)
    out_f, out_b, out_p, out_n, out_l = [], [], [], [], []
    P = np.asarray(target["positions"], float)
    N = np.asarray(target["normals"], float)
    B = eye_frame(e)
    c = np.asarray(e["center"], float)
    for pnt in np.asarray(xy, float):
        cand = np.flatnonzero((lo[:, 0] <= pnt[0] + 1e-12) & (hi[:, 0] >= pnt[0] - 1e-12) & (lo[:, 1] <= pnt[1] + 1e-12) & (hi[:, 1] >= pnt[1] - 1e-12))
        best = None
        for k in cand:
            q = t2[k]
            M = np.array([q[0] - q[2], q[1] - q[2]]).T
            det = np.linalg.det(M)
            if abs(det) < 1e-18:
                continue
            ab = np.linalg.solve(M, pnt - q[2])
            w = np.array([ab[0], ab[1], 1 - ab.sum()])
            if (w >= -1e-9).all():
                z = float(w @ tz[k])
                if best is None or z > best[0]:
                    best = (z, int(sel[k]), w)
        need(best is not None, "contour sample falls outside every surface triangle (chart edge/seam gap)")
        _, fi, w = best
        vid = target["indices"][fi]
        p3 = w @ P[vid]
        nrm = w @ N[vid]
        nrm = nrm / np.linalg.norm(nrm)
        out_f.append(fi)
        out_b.append(w)
        out_p.append(p3)
        out_n.append(nrm)
        out_l.append((p3 - c) @ B.T)
    return {"face": np.array(out_f), "bary": np.array(out_b), "xyz": np.array(out_p), "normal": np.array(out_n), "local": np.array(out_l)}


def _split_paths(xy, lat_sign):
    """Canthi (extremes along the lateral eye axis) and ordered upper/lower arcs inner->outer."""
    t = lat_sign * xy[:, 0]
    i_in, i_out = int(np.argmin(t)), int(np.argmax(t))
    n = len(xy)

    def arc(a, b):
        idx = [a]
        k = a
        while k != b:
            k = (k + 1) % n
            idx.append(k)
        return idx

    a1 = arc(i_in, i_out)
    a2 = arc(i_out, i_in)[::-1]  # also inner -> outer
    up1 = xy[a1][:, 1].mean() > xy[a2][:, 1].mean()
    upper, lower = (a1, a2) if up1 else (a2, a1)
    return i_in, i_out, upper, lower


def build_eye_mapping(side, target, image, e, image_sha256=None, half=CHART_HALF_M, res=CHART_RES_M):
    chart = render_chart(target, image, e, half, res)
    pm = painted_eye_contour(chart, e, e["target_face_ids"])
    cls = classify_eye(target, e, chart, pm["aperture"])
    xy = pm["contour_xy"]
    ls = lateral_sign(e)
    i_in, i_out, up_idx, lo_idx = _split_paths(xy, ls)
    raw_up, raw_lo = xy[up_idx], xy[lo_idx]
    up33 = resample_open(raw_up, PATH_SAMPLES)
    lo33 = resample_open(raw_lo, PATH_SAMPLES)
    # canthi are shared exactly: both paths start and end on the same two points
    inner, outer = xy[i_in], xy[i_out]
    up33[0] = lo33[0] = inner
    up33[-1] = lo33[-1] = outer
    allxy = np.vstack([xy, up33, lo33, raw_up, raw_lo, inner[None], outer[None]])
    mp = map_points_to_surface(allxy, chart, target, e)
    k = np.cumsum([0, len(xy), PATH_SAMPLES, PATH_SAMPLES, len(raw_up), len(raw_lo), 1, 1])

    def part(i):
        return {key: (v[k[i]:k[i + 1]]) for key, v in mp.items()}

    def pack(p, xy_):
        return {"xy": np.round(xy_, 7).tolist(), "xyz": np.round(p["xyz"], 7).tolist(), "face": p["face"].tolist(),
                "bary": np.round(p["bary"], 6).tolist(), "normal": np.round(p["normal"], 5).tolist(),
                "local": np.round(p["local"], 7).tolist()}

    pc, pu, pl, pru, prl, pin, pout = (part(i) for i in range(7))
    from factory.qa import eye_rim
    mapping = {
        "side": side,
        "classification": {k_: v for k_, v in cls.items() if k_ != "outline_local_xy_m" and k_ != "outline_xyz"},
        "frame": {"center": list(map(float, e["center"])), "axis": list(map(float, e["axis"])), "up": list(map(float, e["up"])),
                  "forward": list(map(float, e["forward"])), "lateral_sign": ls,
                  "radius": float(e["radius"]), "width": float(e["width"]), "height": float(e["height"])},
        "chart": {"half_m": chart["half"], "res_m": chart["res"], "n": chart["n"]},
        "contour": pack(pc, xy),
        "upper": pack(pu, up33), "lower": pack(pl, lo33),
        "upper_raw": pack(pru, raw_up), "lower_raw": pack(prl, raw_lo),
        "inner_canthus": {"xy": inner.tolist(), "xyz": pin["xyz"][0].tolist(), "face": int(pin["face"][0]), "bary": pin["bary"][0].tolist()},
        "outer_canthus": {"xy": outer.tolist(), "xyz": pout["xyz"][0].tolist(), "face": int(pout["face"][0]), "bary": pout["bary"][0].tolist()},
        "old_patch_outline_xyz": cls.get("outline_xyz"),
        "old_patch_outline_local_xy": cls.get("outline_local_xy_m"),
        "evidence": {"paint_mask": eye_rim.pack_mask(pm["paint"]), "aperture_mask": eye_rim.pack_mask(pm["aperture"]),
                     "lash_mask": eye_rim.pack_mask(pm["lash"])},
        "segmentation": {"skin_lab_mean": np.round(pm["seg"]["skin_mean"], 3).tolist(), "skin_pixels": pm["seg"]["skin_pixels"],
                         "method": "Lab skin model + sclera/iris colour classes; dark lash line excluded; column-convex aperture; Gaussian sigma 2px; marching squares 0.5"},
        "provenance": {"image_sha256": image_sha256, "target_face_ids": [int(i) for i in e["target_face_ids"]],
                       "uv_footprint_faces": len(e["target_face_ids"]), "chart_faces_used": int(np.unique(chart["fid"][chart["fid"] >= 0]).size)},
    }
    return mapping, chart, pm


def build_mapping(glb_path, glb_sha256, params):
    target, image = load_scene(glb_path, glb_sha256)
    eyes, charts = {}, {}
    for side in ("left", "right"):
        m, ch, pm = build_eye_mapping(side, target, image, params["eyes"][side], target["base_color_sha256"])
        eyes[side] = m
        charts[side] = (ch, pm)
    mapping = {"schema": SCHEMA, "eyes": eyes,
               "provenance": {"target_glb": str(glb_path), "target_sha256": glb_sha256, "base_color_sha256": target["base_color_sha256"]}}
    return mapping, target, image, charts


# ------------------------------------------------------------------ synthetic scene (self-test fixture)

def synthetic_scene(size=1536, extent=0.07, cell=0.004):
    """Skin plane z=0 with two painted eyes (different shapes) and an eyebrow, scattered UV islands.

    Every triangle gets its OWN UV island (shifted copy of the planar UV inside a private
    tile grid is unnecessary here: the texture is sampled per triangle through the
    barycentric UV, which is what the real atlas needs).  Returns (target, image, eyes)
    with the same keys the real parameters use.  Left eye at +x, right eye at -x; both
    frames have axis=+x (as in the real data), so the right eye has lateral_sign -1.
    """
    from PIL import Image, ImageDraw, ImageFilter
    n = int(round(2 * extent / cell))
    xs = np.linspace(-extent, extent, n + 1)
    X, Y = np.meshgrid(xs, xs)
    pos = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)].astype(np.float32)
    ids = np.arange(X.size).reshape(n + 1, n + 1)
    faces = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = ids[i, j], ids[i, j + 1], ids[i + 1, j + 1], ids[i + 1, j]
            faces += [[a, b, c], [a, c, d]]
    faces = np.array(faces)
    uv = np.c_[(pos[:, 0] + extent) / (2 * extent), (extent - pos[:, 1]) / (2 * extent)].astype(np.float32)
    nrm = np.tile(np.array([0, 0, 1], np.float32), (len(pos), 1))
    W = size
    im = Image.new("RGB", (W, W), (196, 146, 114))

    def px(x, y):
        return ((x + extent) / (2 * extent) * W, (extent - y) / (2 * extent) * W)

    def ell(cx, cy, a, b, th, k=90):
        t = np.linspace(0, 2 * np.pi, k, endpoint=False)
        x = a * np.cos(t)
        y = b * np.sin(t)
        return [px(cx + x[i] * math.cos(th) - y[i] * math.sin(th), cy + x[i] * math.sin(th) + y[i] * math.cos(th)) for i in range(k)]

    d = ImageDraw.Draw(im)
    spec = {"left": dict(cx=0.032, cy=0.0, a=0.014, b=0.0065, th=0.12, ir=0.0048, io=0.002),
            "right": dict(cx=-0.034, cy=0.001, a=0.0125, b=0.0072, th=-0.2, ir=0.0050, io=-0.001)}
    for s_, q in spec.items():
        d.polygon(ell(q["cx"], q["cy"] + 0.8 * q["b"], 1.2 * q["a"], 1.3 * q["b"], q["th"]), fill=(8, 8, 12))  # lash band
        d.polygon(ell(q["cx"], q["cy"] + 0.016, 1.3 * q["a"], 0.0025, q["th"] * .5), fill=(8, 8, 12))      # eyebrow
        d.polygon(ell(q["cx"], q["cy"], q["a"], q["b"], q["th"]), fill=(246, 246, 242))                   # sclera
        d.polygon(ell(q["cx"] + q["io"], q["cy"], q["ir"], q["ir"], 0), fill=(60, 130, 190))             # iris
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    target = {"positions": pos, "indices": faces, "uv": uv, "normals": nrm}
    eyes = {}
    for s_, q in spec.items():
        cen = np.array([q["cx"], q["cy"], 0.0])
        r2 = np.linalg.norm(pos[faces].mean(1)[:, :2] - cen[:2], axis=1)
        eyes[s_] = {"center": cen.tolist(), "axis": [1.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "forward": [0.0, 0.0, 1.0],
                    "radius": 0.012, "width": 2 * q["a"], "height": 2 * q["b"],
                    "target_face_ids": np.flatnonzero(r2 < 0.0085 + 0.0015 * ((np.arange(len(faces)) % 3) == 0)).tolist(),
                    "_truth": {k: v for k, v in q.items()}}
    return target, np.asarray(im), eyes
