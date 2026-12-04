"""SYNTHETIC cheek-patch world for the local-defect gate tests.  A 200 x 200 mm height-field patch on a 250 mm sphere (1 mm mesh spacing), rendered by the REAL face_fidelity
z-buffer from an orthographic camera (512 x 512, 0.469 mm per pixel), with a procedural skin albedo evaluated from the rasterised UV.  The defects mirror calibration controls
N11 (6 mm / 1 mm dent) and N12 (18 mm / 2 mm dent).  Nothing here is Relay geometry or Relay appearance evidence."""
from __future__ import annotations

import numpy as np

from factory.qa import face_fidelity as FF

RES = 512
ORTHO = 0.24                                   # metres across the image -> 0.46875 mm per pixel
MM = 0.001
PX_MM = ORTHO / RES / MM
HALF = 0.1                                     # patch half width, metres
SPHERE_R = 0.25
LENGTH_SCALE = 0.228895988                     # the Relay camera set's length scale (head height)
N_GRID = 201                                   # 1 mm spacing
CAMERA = {"name": "cheek", "projection": "orthographic", "ortho_scale": ORTHO, "length_scale": LENGTH_SCALE, "position": [0.0, 0.0, 1.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0],
          "resolution": [RES, RES]}
WHOLE_CAMERA = dict(CAMERA, name="whole", ortho_scale=0.3)       # the patch (and its silhouette) well inside the frame


def grid_mesh():
    xs = np.linspace(-HALF, HALF, N_GRID)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    Z = np.sqrt(SPHERE_R ** 2 - X ** 2 - Y ** 2)
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(N_GRID * N_GRID).reshape(N_GRID, N_GRID)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([c, b, d], 1)])
    UV = np.stack([(P[:, 0] + HALF) / (2 * HALF), (P[:, 1] + HALF) / (2 * HALF)], 1)
    return P, F.astype(np.int64), UV.astype(np.float32)


_P0, _F, _UV = grid_mesh()


def base_positions():
    return _P0.copy()


def render(P, camera=CAMERA) -> dict:
    """depth (NaN background), normal, uv, coverage from the real rasteriser.  Normals follow the positions by the same rule for every render (face_fidelity.smooth_normals)."""
    mesh = {"positions": np.asarray(P, np.float32), "faces": _F, "normals": FF.smooth_normals(P, _F).astype(np.float32), "face_material": np.zeros(len(_F), np.int32), "uv": _UV}
    r = FF.rasterize(mesh, FF.normalize_camera(camera))
    cov = ~np.isnan(r["depth"])
    return {"depth": r["depth"], "normal": r["normal"], "uv": r["uv"], "cov": cov}


def skin(uv: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Procedural linear skin albedo of the rasterised UV: smooth shading plus a fine 'pore' pattern (period ~3.2 mm = 7 px) so blur and shifts are measurable."""
    u, v = uv[..., 0].astype(np.float64), uv[..., 1].astype(np.float64)
    pore = 0.12 * np.sin(2 * np.pi * u * 62) * np.sin(2 * np.pi * v * 62)
    a = np.zeros(cov.shape + (4,), np.float32)
    a[..., 0] = 0.62 + 0.10 * np.sin(2 * np.pi * u * 5) + pore
    a[..., 1] = 0.40 + 0.08 * np.sin(2 * np.pi * v * 4) + pore
    a[..., 2] = 0.32 + 0.06 * np.sin(2 * np.pi * (u + v) * 3) + pore * 0.8
    a[..., 3] = cov
    a[~cov] = 0.0
    return a


def layers(src: dict, cand: dict, mask=None, *, albedo_s=None, albedo_c=None) -> dict:
    """The input dict of face_local_defects.measure_camera for a matched source / candidate render."""
    cov_s, cov_c = src["cov"], cand["cov"]
    return {"cov_s": cov_s, "cov_c": cov_c, "mask": np.zeros(cov_s.shape, bool) if mask is None else mask,
            "depth_s": src["depth"], "depth_c": cand["depth"], "normal_s": src["normal"], "normal_c": cand["normal"],
            "albedo_s": skin(src["uv"], cov_s) if albedo_s is None else albedo_s, "albedo_c": skin(cand["uv"], cov_c) if albedo_c is None else albedo_c}


def disk(cx, cy, r, shape=(RES, RES)) -> np.ndarray:
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    return (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r


def px_of(x_m: float, y_m: float):
    """Pixel centre (cx, cy) of a patch point (the camera looks down -z, +y up)."""
    return RES / 2 + x_m / (ORTHO / RES), RES / 2 - y_m / (ORTHO / RES)


# ------------------------------------------------------------------ geometric defects (vertex edits along the view axis; normals follow by smooth_normals)
def dent(P, centre_xy_m, radius_mm, depth_mm):
    """N11 / N12 construction: cos^2 falloff, pressed into the surface (the patch normal here is ~+z)."""
    P = P.copy()
    r = np.hypot(P[:, 0] - centre_xy_m[0], P[:, 1] - centre_xy_m[1])
    R = radius_mm * MM
    w = np.where(r < R, np.cos(np.pi * r / (2 * R)) ** 2, 0.0)
    P[:, 2] -= w * depth_mm * MM
    return P


def band_step(P, y_m, half_width_mm, dz_mm, x_range_m):
    """A hard seam: a strip of the surface displaced along the view axis (vertices within half_width_mm of the line y = y_m and inside x_range_m)."""
    P = P.copy()
    sel = (np.abs(P[:, 1] - y_m) <= half_width_mm * MM) & (P[:, 0] >= x_range_m[0]) & (P[:, 0] <= x_range_m[1])
    P[sel, 2] += dz_mm * MM
    return P


def one_ulp(P):
    """Every vertex moved by one float32 unit in the last place (harmless rasterisation noise at the bit level)."""
    q = np.asarray(P, np.float32)
    return np.nextafter(q, np.float32(np.inf)).astype(np.float64)


def jitter_camera(camera, px_fraction, direction=(1.0, 0.5)):
    """The same camera shifted by a sub-pixel amount in the image plane (orthographic): a different sampling of the same surface."""
    s = px_fraction * ORTHO / RES
    c = dict(camera)
    c["position"] = [camera["position"][0] + direction[0] * s, camera["position"][1] + direction[1] * s, camera["position"][2]]
    c["target"] = [camera["target"][0] + direction[0] * s, camera["target"][1] + direction[1] * s, camera["target"][2]]
    return c


# ------------------------------------------------------------------ appearance defects (post-hoc on the rendered albedo, confined to a patch)
def box_blur(img, k):
    p = np.pad(img, ((k, k), (k, k), (0, 0)), mode="edge")
    c = np.cumsum(np.cumsum(np.pad(p, ((1, 0), (1, 0), (0, 0))), 0), 1)
    n = 2 * k + 1
    return ((c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)).astype(np.float32)


def blur_patch(albedo, region, k=4):
    out = albedo.copy()
    b = box_blur(albedo, k)
    out[region] = b[region]
    return out


def uv_shift_patch(render_, region, shift_px):
    """Re-evaluate the albedo with the UV shifted inside `region` only (a texture misregistration confined to a patch); shift_px is in screen pixels on the surface."""
    uv = render_["uv"].copy()
    uv[region, 0] += shift_px * (ORTHO / RES) / (2 * HALF)
    return skin(uv, render_["cov"])


def black_blocks(albedo, fraction, block=8, seed=7, cov=None):
    """A bake miss: block x block squares of black pixels scattered over the covered area until `fraction` of covered pixels is black."""
    out = albedo.copy()
    rng = np.random.default_rng(seed)
    cov = albedo[..., 3] > 0 if cov is None else cov
    target = fraction * cov.sum()
    got = 0
    H, W = cov.shape
    while got < target:
        y, x = int(rng.integers(0, H - block)), int(rng.integers(0, W - block))
        sel = cov[y:y + block, x:x + block]
        if sel.sum() < block * block:
            continue
        before = (out[y:y + block, x:x + block, :3].sum(-1) > 0).sum()
        out[y:y + block, x:x + block, :3] = 0.0
        got += int(before)
    return out


def hot_pixels(shape, n, seed=3, cluster2=0, bounds=None):
    """A boolean image with n isolated single pixels and `cluster2` isolated 2 x 2 clusters (rasterisation noise stand-ins)."""
    rng = np.random.default_rng(seed)
    m = np.zeros(shape, bool)
    y0, y1, x0, x1 = bounds or (8, shape[0] - 8, 8, shape[1] - 8)
    for _ in range(n):
        m[int(rng.integers(y0, y1)), int(rng.integers(x0, x1))] = True
    for _ in range(cluster2):
        y, x = int(rng.integers(y0, y1 - 1)), int(rng.integers(x0, x1 - 1))
        m[y:y + 2, x:x + 2] = True
    return m
