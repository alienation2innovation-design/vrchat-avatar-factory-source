"""Purpose-authored PROCEDURAL eyeball for the Relay functional eye (no painted-eye projection).

The Meshy painted eye is used only as a visual DESIGN REFERENCE (iris size / position / palette).  The eyeball is a clean sphere whose texture is generated here:
white sclera, a blue iris with a dark limbal ring and soft radial fibres, a dark pupil, and a smooth falloff -- all in the iris's OWN frame, so the iris is a
true circle on the sphere and the texture is isotropic where the eye is seen.

UV mapping: azimuthal equidistant about the IRIS AXIS: r_uv = 0.5 * theta / pi, angle psi about the axis; theta = 0 at the iris centre (texture centre), theta = pi at
the back pole (texture edge).  The Jacobian anisotropy is theta / sin(theta): 1.0 at the iris, 1.2 at 40 degrees, 1.6 at 90 degrees.  Nothing is projected from the
painted face.

Every output-affecting number is read from the frozen rules (factory.dcc.relay_eye_author.RULES, loaded from the frozen contract); this module carries no code defaults for them.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np

from factory.dcc import relay_eye_author as A

TEXTURE_METHOD = "authored_front_facing_iris_uv"          # the only accepted method (factory/qa/eye_routing.CLEAN_TEXTURE_METHOD)


def iris_frame(forward, up, iris_dir):
    """Orthonormal frame (axis, e1, e2) of the iris: axis = unit direction of the iris centre from the sphere centre; e1 = the eye 'up' projected perpendicular to it."""
    ax = np.asarray(iris_dir, float)
    ax = ax / np.linalg.norm(ax)
    e1 = np.asarray(up, float) - ax * (np.asarray(up, float) @ ax)
    e1 /= np.linalg.norm(e1)
    return ax, e1, np.cross(ax, e1)


def eyeball_uv(dirs, frame):
    """UV of unit directions (n,3) from the sphere centre in the iris frame (azimuthal equidistant)."""
    ax, e1, e2 = frame
    d = np.asarray(dirs, float)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    cos_t = np.clip(d @ ax, -1.0, 1.0)
    theta = np.arccos(cos_t)
    psi = np.arctan2(d @ e2, d @ e1)
    r = 0.5 * theta / np.pi
    return np.stack([0.5 + r * np.cos(psi), 0.5 + r * np.sin(psi)], 1)


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def make_texture(size, sphere_radius_m, iris_radius_m, pupil_ratio, pupil_edge_m, limbus_edge_m, palette, rules=None):
    """The eyeball texture (size x size x 3 uint8) in the azimuthal frame above.  Radii are physical (metres) on the sphere of radius sphere_radius_m.  pupil_edge_m / limbus_edge_m are the
    10-90 % widths of the pupil and iris edges (metres on the sphere); the limbal ring is a soft, low-contrast darkening; the iris structure is a smooth low-frequency radial
    modulation (no uniform spokes).  palette: iris_outer, iris_inner, sclera, sclera_shade (rgb).  Every other number is read from the frozen rules."""
    from scipy import ndimage as ndi
    R_ = A.RULES if rules is None else rules
    n = int(size)
    P = {k: np.array(v, float) for k, v in palette.items()}
    P["limbal"] = np.array(R_["limbal_rgb"], float)
    P["pupil"] = np.array(R_["pupil_rgb"], float)
    yy, xx = np.mgrid[0:n, 0:n]
    u = (xx + 0.5) / n - 0.5
    v = (yy + 0.5) / n - 0.5
    theta = 2.0 * np.pi * np.hypot(u, v)             # r_uv = 0.5 * theta / pi
    psi = np.arctan2(v, u)
    th_i = iris_radius_m / sphere_radius_m
    px = 2.0 * np.pi / n
    min_edge = R_["texture_min_edge_px"] * px
    w_p = max((pupil_edge_m or 0.0) / sphere_radius_m / 0.61, min_edge)          # smoothstep 10-90 % width = 0.61 of its support
    w_l = max((limbus_edge_m or 0.0) / sphere_radius_m / 0.61, min_edge)
    rel = theta / th_i
    shade = _smooth(theta, R_["sclera_shade_iris_factor"] * th_i + R_["sclera_shade_start_rad"], R_["sclera_shade_end_rad"])
    sh = R_["sclera_shade_strength"]
    sclera = P["sclera"][None, None, :] * (1 - sh * shade[..., None]) + P["sclera_shade"][None, None, :] * (sh * shade[..., None])
    k = np.clip((rel - pupil_ratio) / (1.0 - pupil_ratio), 0.0, 1.0)
    iris = P["iris_inner"][None, None, :] * (1 - k[..., None]) + P["iris_outer"][None, None, :] * k[..., None]
    rng = np.random.default_rng(int(R_["texture_seed"]))
    cell = int(R_["iris_noise_cell_px"])
    noise = rng.normal(size=(n // cell, n // cell))
    noise = ndi.zoom(ndi.gaussian_filter(noise, R_["iris_noise_sigma"], mode="wrap"), cell, order=3)[:n, :n]
    noise = noise / max(np.abs(noise).max(), 1e-9)
    nb = int(R_["iris_angular_bins"])
    ang = ndi.gaussian_filter1d(rng.normal(size=nb), R_["iris_angular_sigma"], mode="wrap")                 # smooth irregularity around the iris (no regular spokes)
    ang = ang / max(np.abs(ang).max(), 1e-9)
    ang_i = ang[(((psi + np.pi) / (2 * np.pi) * nb).astype(int)) % nb]
    iris = iris * (1.0 + R_["iris_noise_amplitude"] * noise[..., None] + R_["iris_angular_amplitude"] * ang_i[..., None] * (R_["iris_angular_floor"] + k[..., None]))
    if "iris_vertical_gradient" in R_:                  # the iris is lighter at the bottom and shaded under the upper band (the source's blue crescent): cos(psi) = 1 towards the eye's up
        iris = iris * (1.0 - R_["iris_vertical_gradient"] * np.cos(psi)[..., None] * np.clip(rel, 0.0, 1.0)[..., None])
    ring = _smooth(rel, 1.0 - R_["limbal_inner_fraction"], 1.0) * (1 - _smooth(rel, 1.0, 1.0 + w_l / th_i))
    ls = R_["limbal_strength"]
    iris = iris * (1 - ls * ring[..., None]) + P["limbal"][None, None, :] * (ls * ring[..., None])
    pup = 1 - _smooth(rel, pupil_ratio - 0.5 * w_p / th_i, pupil_ratio + 0.5 * w_p / th_i)
    iris = iris * (1 - pup[..., None]) + P["pupil"][None, None, :] * pup[..., None]
    m_iris = 1 - _smooth(rel, 1.0 - 0.5 * w_l / th_i, 1.0 + 0.5 * w_l / th_i)
    out = sclera * (1 - m_iris[..., None]) + iris * m_iris[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def png_bytes(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def sha256_png(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def fit_iris(panel, inside, scale, half_m=0.04, res_m=1.0e-4, rules=None):
    """Design-reference fit of the iris circle from the painted eye (the Meshy panel seen along the eye forward, inside the opening).  The blue region's boundary
    that is not the opening edge and not next to the dark lid is fitted by RANSAC.  Returns dict(centre_xy_mm, radius_mm, inliers, points) in the BUDGET frame of the
    eye (mm, relative to the opening centroid; x along the eye axis, y up) or raises ValueError when the fit is not supported.  It is a visual reference for the texture,
    NOT a measurement of an eye centre or pivot.  Thresholds and search bounds come from the frozen rules."""
    from scipy import ndimage as ndi
    R_ = A.RULES if rules is None else rules
    rgb = np.asarray(panel, float)
    blue = (rgb[..., 2] > rgb[..., 0] + R_["design_blue_margin"]) & (rgb[..., 2] > R_["design_blue_min"]) & (rgb[..., 2] > rgb[..., 1]) & np.asarray(inside, bool)
    lab, nlab = ndi.label(blue)
    if not nlab:
        raise ValueError("no blue (iris) region inside the opening")
    sizes = ndi.sum(blue, lab, range(1, nlab + 1))
    m = lab == 1 + int(np.argmax(sizes))
    edge = m & ~ndi.binary_erosion(m)
    ne = int(R_["design_boundary_erosion_px"])
    polyedge = inside & ~ndi.binary_erosion(inside, iterations=ne)
    near_dark = ndi.binary_dilation((rgb.max(2) < R_["design_near_dark_max"]) & inside, iterations=int(R_["design_dark_dilate_px"]))
    pts = np.argwhere(edge & ~polyedge & ~near_dark)[:, ::-1].astype(float)
    if len(pts) < int(R_["design_min_boundary_points"]):
        raise ValueError("too few iris boundary points (%d)" % len(pts))
    rng = np.random.default_rng(int(R_["design_seed"]))
    best = None
    lo, hi = R_["design_radius_px_min"], R_["design_radius_px_max"]
    for _ in range(int(R_["design_ransac_iterations"])):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(d) < 1e-6:
            continue
        ux = ((a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])) / d
        uy = ((a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])) / d
        rad = float(np.hypot(a[0] - ux, a[1] - uy))
        if not (lo < rad < hi):
            continue
        n = int((np.abs(np.hypot(pts[:, 0] - ux, pts[:, 1] - uy) - rad) < R_["design_inlier_px"]).sum())
        if best is None or n > best[0]:
            best = (n, ux, uy, rad)
    if best is None or best[0] < R_["design_min_inlier_fraction"] * len(pts):
        raise ValueError("iris circle fit unsupported (inliers %s of %d)" % (None if best is None else best[0], len(pts)))
    n, ux, uy, rad = best
    cx = ((ux + 0.5) * res_m - half_m) / scale
    cy = (half_m - (uy + 0.5) * res_m) / scale
    return dict(centre_xy_mm=[cx * 1e3, cy * 1e3], radius_mm=rad * res_m / scale * 1e3, inliers=n, points=int(len(pts)))


def fit_design(panel, inside, scale, rules=None):
    """Iris / pupil DESIGN reference from the painted eye, by analysis-by-synthesis: start from the RANSAC iris circle and search (centre, radius, pupil ratio; ranges and steps from the
    frozen rules) for the disc / annulus that best reproduces the blue mask (iris ring) and the dark mask (pupil) inside the aperture polygon (summed IoU on a coarse grid).  Also returns
    the iris colours (low / high brightness percentile of the blue pixels).  All lengths in budget mm like fit_iris."""
    R_ = A.RULES if rules is None else rules
    base = fit_iris(panel, inside, scale, rules=R_)
    rgb = np.asarray(panel, float)
    ins = np.asarray(inside, bool)
    blue = (rgb[..., 2] > rgb[..., 0] + R_["design_blue_margin"]) & (rgb[..., 2] > R_["design_blue_min"]) & (rgb[..., 2] > rgb[..., 1]) & ins
    dark = (rgb.max(2) < R_["design_dark_max"]) & ins
    px_mm_b = 1.0e-4 / scale * 1e3                       # budget mm per source pixel
    f = int(R_["design_grid"])
    n = rgb.shape[0]
    blue_s = blue[: n // f * f, : n // f * f].reshape(n // f, f, n // f, f).mean((1, 3)) > 0.5
    dark_s = dark[: n // f * f, : n // f * f].reshape(n // f, f, n // f, f).mean((1, 3)) > 0.5
    ins_s = ins[: n // f * f, : n // f * f].reshape(n // f, f, n // f, f).mean((1, 3)) > 0.5
    yy, xx = np.mgrid[0 : n // f, 0 : n // f]
    X = ((xx + 0.5) * f - n / 2) * px_mm_b
    Y = (n / 2 - (yy + 0.5) * f) * px_mm_b
    best = None
    c0 = np.array(base["centre_xy_mm"])
    st, ex = R_["design_search_step_mm"], R_["design_search_extent_mm"]
    offs = np.arange(-ex, ex + 0.01 * st, st)
    ratios = np.arange(R_["design_pupil_ratio_min"], R_["design_pupil_ratio_max"] + 0.01 * R_["design_pupil_ratio_step"], R_["design_pupil_ratio_step"])
    reach = R_["design_pupil_dark_reach"]
    for dx in offs:
        for dy in offs:
            d2 = np.hypot(X - (c0[0] + dx), Y - (c0[1] + dy))
            for dr in offs:
                ri = base["radius_mm"] + dr
                inc = d2 <= ri
                for ratio in ratios:
                    pup = d2 <= ratio * ri
                    ring = inc & ~pup & ins_s
                    sc_ = (ring & blue_s).sum() / max((ring | blue_s).sum(), 1) + ((pup & ins_s) & dark_s).sum() / max(((pup & ins_s) | (dark_s & (d2 <= reach * ri))).sum(), 1)
                    if best is None or sc_ > best[0]:
                        best = (sc_, c0[0] + dx, c0[1] + dy, ri, ratio)
    sc_, cx, cy, ri, ratio = best
    bl = rgb[blue]
    lum = bl.mean(1)
    pc = R_["palette_percentile"]
    lo = bl[lum <= np.percentile(lum, pc)].mean(0)
    hi = bl[lum >= np.percentile(lum, 100.0 - pc)].mean(0)
    return dict(centre_xy_mm=[float(cx), float(cy)], radius_mm=float(ri), pupil_ratio=float(ratio), score=float(sc_), ransac=base,
                iris_outer=[float(x) for x in lo], iris_inner=[float(x) for x in hi])


def match_design(design, ap_mask, src_measure, px_mm, rules=None):
    """Refine the design circle so that the VISIBLE iris / pupil of the authored eye (the disc / annulus clipped by the aperture) has the width / equivalent diameter MEASURED on the
    source (eye_measure.iris_pupil): iris radius by bisection on the iris width, pupil ratio by bisection on the pupil equivalent diameter.  px_mm = budget mm per pixel of ap_mask.
    Returns a copy of design with radius_mm / pupil_ratio replaced and the unmatched fit kept under 'fit'."""
    R_ = A.RULES if rules is None else rules
    ap = np.asarray(ap_mask, bool)
    n = ap.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    X = ((xx + 0.5) - n / 2) * px_mm
    Y = (n / 2 - (yy + 0.5)) * px_mm
    c = design["centre_xy_mm"]
    d = np.hypot(X - c[0], Y - c[1])
    ip = src_measure["iris_pupil"]
    iters = int(R_["design_match_iterations"])

    def width(m):
        xs = np.nonzero(m.any(0))[0]
        return (xs.max() - xs.min() + 1) * px_mm if len(xs) else 0.0
    rg = R_["design_match_radius_range_mm"]
    lo, hi = design["radius_mm"] - rg, design["radius_mm"] + rg
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if width((d <= mid) & ap) < ip["iris_width_mm"]:
            lo = mid
        else:
            hi = mid
    r_i = 0.5 * (lo + hi)
    lo, hi = R_["pupil_ratio_floor"], R_["pupil_ratio_ceiling"]
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        eq = 2 * np.sqrt(((d <= mid * r_i) & ap).sum() * px_mm ** 2 / np.pi)
        if eq < ip["pupil_equivalent_diameter_mm"]:
            lo = mid
        else:
            hi = mid
    out = dict(design)
    out["fit"] = dict(radius_mm=design["radius_mm"], pupil_ratio=design["pupil_ratio"])
    out["radius_mm"] = float(r_i)
    out["pupil_ratio"] = float(min(0.5 * (lo + hi), R_["pupil_ratio_cap"]))
    return out
