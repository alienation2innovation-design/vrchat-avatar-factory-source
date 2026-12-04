"""Source-matched eye measurements (REPORT-ONLY: they support visual review and are never an approval).

The same functions measure the ORIGINAL Meshy painted eye (the source seen along the eye forward) and the CANDIDATE (the authored face rendered by factory.qa.eye_glb with
the SAME camera, origin and pixel size), so every value has its source value beside it.  Pure numpy / scipy / cv2 on images + masks; distances are in model millimetres
(`px_mm` per pixel).

  aperture            area, width (along the eye axis), height, aspect = width / height, centroid, IoU of candidate vs source
  iris                width / height of the (blue + pupil) region inside the aperture, fraction of the aperture width, area fraction
  pupil               width, area-equivalent diameter, edge width (10 % - 90 % of the contrast across the boundary, mm; larger = softer)
  eyeliner            thickness of the dark pigment above the upper aperture edge, marched along the upward normal (median / p10 / p90, mm)
  lower_rim           CIELAB dE between the eye side and the lid side of the lower aperture edge (mean / p95): the 'pale ring' measure
  canthus             radius of curvature (mm) of the aperture contour at each end (circle fit within a window of the tip): small = angular
"""
from __future__ import annotations

import numpy as np

DARK_MAX = 85.0                                    # a pixel whose brightest channel is below this is dark pigment (liner / pupil)


def _lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def masks(rgb, dark_max=DARK_MAX, blue_margin=25.0, blue_min=90.0):
    rgb = np.asarray(rgb, float)
    dark = rgb.max(-1) < dark_max
    blue = (rgb[..., 2] > rgb[..., 0] + blue_margin) & (rgb[..., 2] > blue_min) & (rgb[..., 2] > rgb[..., 1])
    white = rgb.min(-1) > 170
    return dict(dark=dark, blue=blue, white=white)


def _extent(m, px_mm):
    ys, xs = np.nonzero(m)
    if not len(xs):
        return 0.0, 0.0
    return float((xs.max() - xs.min() + 1) * px_mm), float((ys.max() - ys.min() + 1) * px_mm)


def largest_component(mask):
    """The largest 4-connected component of a boolean mask (single pixels seen through micron T-junction cracks are not part of the aperture)."""
    from scipy import ndimage as ndi
    m = np.asarray(mask, bool)
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return lab == 1 + int(np.argmax(sizes))


def aperture(mask, px_mm):
    m = np.asarray(mask, bool)
    w, h = _extent(m, px_mm)
    ys, xs = np.nonzero(m)
    return dict(area_mm2=float(m.sum() * px_mm ** 2), width_mm=w, height_mm=h, aspect=float(w / h) if h else 0.0,
                centroid_px=[float(xs.mean()), float(ys.mean())] if len(xs) else [0.0, 0.0])


def iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def iris_pupil(rgb, ap_mask, iris_circle_px, px_mm, dark_max=DARK_MAX, blue_margin=25.0, blue_min=90.0, reach=1.1):
    """iris_circle_px = (cx, cy, r) in pixels, the design circle used to tell the pupil from the liner: dark pixels inside the aperture AND inside 1.1 r are pupil."""
    from scipy import ndimage as ndi
    M = masks(rgb, dark_max, blue_margin, blue_min)
    ap = np.asarray(ap_mask, bool)
    yy, xx = np.mgrid[0 : ap.shape[0], 0 : ap.shape[1]]
    cx, cy, r = iris_circle_px
    inc = np.hypot(xx - cx, yy - cy) <= reach * r
    pupil = M["dark"] & ap & inc
    lab, n = ndi.label(pupil)
    if n:
        sizes = ndi.sum(pupil, lab, range(1, n + 1))
        pupil = lab == 1 + int(np.argmax(sizes))
    iris = (M["blue"] & ap) | pupil
    aw, ah = _extent(ap, px_mm)
    iw, ih = _extent(iris, px_mm)
    pw, ph = _extent(pupil, px_mm)
    # pupil edge width: contrast across the boundary divided by the mean gradient magnitude on it
    lum = np.asarray(rgb, float).mean(-1)
    gy, gx = np.gradient(ndi.gaussian_filter(lum, 0.7))
    gm = np.hypot(gx, gy)
    ring = ndi.binary_dilation(pupil, iterations=2) & ~ndi.binary_erosion(pupil, iterations=2) & ap
    inner = pupil & ~ndi.binary_dilation(~pupil, iterations=3)
    outer = ndi.binary_dilation(pupil, iterations=6) & ~ndi.binary_dilation(pupil, iterations=3) & ap & ~M["dark"]
    if ring.any() and inner.any() and outer.any() and gm[ring].mean() > 1e-6:
        contrast = abs(float(lum[outer].mean() - lum[inner].mean()))
        edge_px = 0.8 * contrast / float(gm[ring].mean())                   # 10-90 % width of a linear ramp = 0.8 * contrast / slope
    else:
        edge_px = float("nan")
    return dict(iris_width_mm=iw, iris_height_mm=ih, iris_fraction_of_aperture_width=float(iw / aw) if aw else 0.0, iris_area_fraction_of_aperture=float(iris.sum() / max(ap.sum(), 1)),
                pupil_width_mm=pw, pupil_height_mm=ph, pupil_equivalent_diameter_mm=float(2 * np.sqrt(pupil.sum() * px_mm ** 2 / np.pi)), pupil_edge_width_mm=float(edge_px * px_mm))


def _boundary(mask):
    from scipy import ndimage as ndi
    m = np.asarray(mask, bool)
    return m & ~ndi.binary_erosion(m)


def eyeliner_thickness(rgb, ap_mask, px_mm, step_mm=0.1, max_mm=8.0):
    """Dark-pigment thickness above the upper aperture edge: for every column of the aperture, start at the topmost aperture pixel and march UP while the pixel is dark."""
    rgb = np.asarray(rgb, float)
    ap = np.asarray(ap_mask, bool)
    dark = rgb.max(-1) < DARK_MAX
    out = []
    cols = np.flatnonzero(ap.any(0))
    for c in cols[:: max(1, int(round(0.3 / px_mm)))]:
        top = np.flatnonzero(ap[:, c])[0]
        k = 0
        y = top - 1
        while y >= 0 and dark[y, c] and k * px_mm < max_mm:
            k += 1
            y -= 1
        out.append(k * px_mm)
    a = np.array(out)
    if not len(a):
        return dict(median_mm=0.0, p10_mm=0.0, p90_mm=0.0, columns=0)
    return dict(median_mm=float(np.median(a)), p10_mm=float(np.percentile(a, 10)), p90_mm=float(np.percentile(a, 90)), columns=int(len(a)))


def lower_rim_discontinuity(rgb, ap_mask, px_mm, offset_mm=0.5):
    """CIELAB dE76 between the pixel `offset_mm` inside the lowest aperture pixel of each column (eye side) and `offset_mm` below it (lid side)."""
    ap = np.asarray(ap_mask, bool)
    lab = _lab(np.asarray(rgb, float))
    k = max(1, int(round(offset_mm / px_mm)))
    de = []
    for c in np.flatnonzero(ap.any(0)):
        bot = np.flatnonzero(ap[:, c])[-1]
        if bot - k < 0 or bot + k >= ap.shape[0]:
            continue
        de.append(float(np.linalg.norm(lab[bot - k, c] - lab[bot + k, c])))
    a = np.array(de)
    if not len(a):
        return dict(mean_de=0.0, p95_de=0.0, columns=0)
    return dict(mean_de=float(a.mean()), p95_de=float(np.percentile(a, 95)), columns=int(len(a)))


def canthus_curvature(ap_mask, px_mm, window_mm=1.5):
    """Radius of curvature (mm) of the aperture contour at its two ends (min / max column of the mask): least-squares circle through the boundary pixels within window_mm of the tip."""
    import cv2
    m = np.asarray(ap_mask, np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return dict(left_radius_mm=0.0, right_radius_mm=0.0)
    pts = max(cs, key=len)[:, 0, :].astype(float)
    out = {}
    for name, tip in (("left", pts[np.argmin(pts[:, 0])]), ("right", pts[np.argmax(pts[:, 0])])):
        near = pts[np.hypot(pts[:, 0] - tip[0], pts[:, 1] - tip[1]) <= window_mm / px_mm]
        if len(near) < 5:
            out[name + "_radius_mm"] = 0.0
            continue
        A = np.c_[2 * near, np.ones(len(near))]
        sol = np.linalg.lstsq(A, (near ** 2).sum(1), rcond=None)[0]
        rad = float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0)))
        out[name + "_radius_mm"] = rad * px_mm
    return out


def measure_all(rgb, ap_mask, iris_circle_px, px_mm, **mask_params):
    return dict(aperture=aperture(ap_mask, px_mm), iris_pupil=iris_pupil(rgb, ap_mask, iris_circle_px, px_mm, **mask_params), eyeliner=eyeliner_thickness(rgb, ap_mask, px_mm),
                lower_rim=lower_rim_discontinuity(rgb, ap_mask, px_mm), canthus=canthus_curvature(ap_mask, px_mm))


def boundary_roughness(mask, px_mm, step_mm=0.5):
    """Smoothness of the aperture outline: top and bottom boundary height sampled every step_mm along the axis, second difference (mm).  A straight or smoothly curved edge gives ~0;
    a stepped / sawtooth edge gives a large RMS and maximum."""
    m = np.asarray(mask, bool)
    cols = np.flatnonzero(m.any(0))
    if len(cols) < 8:
        return dict(upper_rms_mm=0.0, upper_max_mm=0.0, lower_rms_mm=0.0, lower_max_mm=0.0)
    k = max(1, int(round(step_mm / px_mm)))
    cs = cols[::k]
    top = np.array([np.flatnonzero(m[:, c])[0] for c in cs], float) * px_mm
    bot = np.array([np.flatnonzero(m[:, c])[-1] for c in cs], float) * px_mm
    out = {}
    for name, y in (("upper", top), ("lower", bot)):
        d2 = y[:-2] - 2 * y[1:-1] + y[2:]
        out[name + "_rms_mm"] = float(np.sqrt(np.mean(d2 ** 2)))
        out[name + "_max_mm"] = float(np.abs(d2).max())
    return out


def uv_anisotropy(vertices, tris, uv, forward, cos_min=0.35):
    """Texture stretching of an eyeball over the part that faces the viewer (centroid within ~70 deg of `forward`): per triangle ratio of the singular values of the 3D->UV
    Jacobian (1 = isotropic, large = polar stretching).  Returns dict(median, p95, max, triangles).  Report-only; the authored azimuthal UV measures <= 1.6, the rejected
    projected-patch eyeball 9b97fde0 measures 5.7."""
    V, T, U = np.asarray(vertices, float), np.asarray(tris), np.asarray(uv, float)
    fw = np.asarray(forward, float)
    c = V[T].mean(1)
    keep = T[(c @ fw) > cos_min * np.linalg.norm(c, axis=1)]
    out = []
    for t in keep:
        p, u = V[t], U[t]
        e1, e2 = p[1] - p[0], p[2] - p[0]
        n = np.cross(e1, e2)
        if np.linalg.norm(n) < 1e-18 or np.linalg.norm(e1) < 1e-12:
            continue
        x = e1 / np.linalg.norm(e1)
        y = np.cross(n, x)
        y /= np.linalg.norm(y)
        M3 = np.array([[e1 @ x, e2 @ x], [e1 @ y, e2 @ y]])
        M2 = np.array([u[1] - u[0], u[2] - u[0]]).T
        if abs(np.linalg.det(M2)) < 1e-18:
            continue
        s = np.linalg.svd(M2 @ np.linalg.inv(M3), compute_uv=False)
        out.append(s[0] / s[1])
    a = np.array(out)
    if not len(a):
        return dict(median=0.0, p95=0.0, max=0.0, triangles=0)
    return dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()), triangles=int(len(a)))


def angular_uniformity(rgb_tex, r_lo, r_hi, bins=90):
    """Spokes measure of an azimuthal iris texture (n,n,3): coefficient of variation of the mean luminance per angle bin on the annulus r_lo..r_hi (UV radius, 0..0.5).
    High-pass coefficient of variation: uniform radial fibres give a large value, a smooth iris a small one."""
    img = np.asarray(rgb_tex, float).mean(-1)
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    u, v = (xx + 0.5) / n - 0.5, (yy + 0.5) / n - 0.5
    r = np.hypot(u, v)
    m = (r >= r_lo) & (r <= r_hi)
    b = ((np.arctan2(v, u) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    prof = np.bincount(b[m], img[m], bins) / np.maximum(np.bincount(b[m], minlength=bins), 1)
    k = max(3, bins // 18)                                                       # high-pass: spokes are fine angular structure, slow irregularity is not
    ext = np.concatenate([prof[-k:], prof, prof[:k]])
    slow = np.convolve(ext, np.ones(k) / k, mode="same")[k:-k]
    return float((prof - slow).std() / max(prof.mean(), 1e-9))


def flatten(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flatten(v, prefix + k + ".")
        else:
            yield prefix + k, v


UNITS = {"area_mm2": "mm2", "width_mm": "mm", "height_mm": "mm", "aspect": "", "fraction": "", "mm": "mm", "de": "dE"}


def comparison_table(source, candidate):
    """Rows (metric, source value, candidate value) for every scalar present in both measurement dicts (centroid vectors and counts are skipped)."""
    s, c = dict(flatten(source)), dict(flatten(candidate))
    rows = []
    for k in s:
        if k in c and isinstance(s[k], (int, float)) and not k.endswith("columns") and not k.endswith("centroid_px"):
            rows.append(dict(metric=k, source=float(s[k]), candidate=float(c[k])))
    return rows


def contour_roughness(mask, sigma=2.0):
    """Excess boundary length of a mask over its Gaussian-smoothed self (0 = smooth contour); see factory.qa.face_fidelity.boundary_roughness."""
    from factory.qa.face_fidelity import boundary_roughness
    return boundary_roughness(mask, sigma)


def mask_agreement(candidate_mask, source_mask):
    """Full-mask IoU / area ratio / boundary roughness of a candidate feature against the same feature of the source (same camera and grid)."""
    from factory.qa.face_fidelity import contour_comparison
    return contour_comparison(candidate_mask, source_mask)
