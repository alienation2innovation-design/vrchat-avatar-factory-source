"""AF-RC1 silhouette machinery — masks, boundaries, distances, contours.

Everything the comparator needs to turn pixels and geometry into
comparable shape evidence, implemented on numpy and the standard
library alone.

WHY IT IS ALL HAND-WRITTEN

The project's installed numeric stack is numpy 2.2.6 and trimesh
4.12.2. SciPy, OpenCV, scikit-image and Pillow are all absent, and
`contracts.GATE_DEPENDENCIES` only permits numpy inside a PASS/FAIL
calculation — an unpinned third-party metric silently moving a visual
gate is a stop condition for this mission. So the Euclidean distance
transform, the polygon rasteriser and the contour sampler are written
here, exactly, rather than imported.

Everything in this module is deterministic: no randomness, no
iteration-order dependence, no floating-point reduction whose result
depends on thread count. The same inputs always produce bit-identical
outputs.

A NOTE ON WHAT A "REGION MASK" MEANS

For a CANDIDATE we know exactly which pixels belong to which anatomical
region, because we rasterise the mesh and every vertex carries its
region. For a REFERENCE IMAGE we do not — a photograph or a concept
sheet has no per-pixel anatomy. Regional attribution against a
reference therefore uses a region's ZONE (the candidate's region mask,
dilated) as the window in which reference/candidate disagreement is
counted. That is an honest approximation with one real limit, stated
here because a caller must know it: if a candidate region is grossly
mislocated, its zone follows the candidate, and attribution degrades.
`region_zones` therefore accepts an optional second set of zones (from
target landmarks) and takes the union, so a badly misplaced region is
still measured where it OUGHT to be as well as where it is.
"""

from __future__ import annotations

import math

import numpy as np

from factory.rc1.contracts import RC1Error

SILHOUETTE_VERSION = "rc1-silhouette-0.1.0"

_INF = 1e20


class SilhouetteError(RC1Error):
    """A silhouette operation could not be performed meaningfully."""


# ---------------------------------------------------------------------
# Masks from images
# ---------------------------------------------------------------------


def mask_from_luma(luma: np.ndarray, background: float,
                   tolerance: float = 0.02) -> np.ndarray:
    """Subject mask from a render with a known flat background.

    The Workbench renders this project produces sit a light subject on
    a flat world colour, so a tolerance band around that colour is an
    exact, parameter-free separation. `background` is required rather
    than guessed: inferring it from a corner pixel would silently
    mis-segment any image whose subject touches the frame.
    """
    array = np.asarray(luma, dtype=np.float64)
    if array.ndim != 2:
        raise SilhouetteError(
            f"expected a 2-D luma image, got shape {array.shape}")
    if not 0.0 <= background <= 1.0:
        raise SilhouetteError(
            f"background luma {background!r} is outside [0, 1]")
    if tolerance < 0.0:
        raise SilhouetteError("tolerance must be non-negative")
    return np.abs(array - background) > tolerance


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected component.

    Used to drop stray specks. Deterministic: components are labelled
    in raster order and ties are broken by first appearance, so the
    result never depends on iteration order.
    """
    array = np.asarray(mask, dtype=bool)
    labels = np.zeros(array.shape, dtype=np.int32)
    height, width = array.shape
    current = 0
    sizes: list[int] = [0]
    for y in range(height):
        row = array[y]
        if not row.any():
            continue
        for x in np.flatnonzero(row):
            if labels[y, x]:
                continue
            current += 1
            size = 0
            stack = [(y, int(x))]
            labels[y, x] = current
            while stack:
                cy, cx = stack.pop()
                size += 1
                for ny, nx in ((cy - 1, cx), (cy + 1, cx),
                               (cy, cx - 1), (cy, cx + 1)):
                    if (0 <= ny < height and 0 <= nx < width
                            and array[ny, nx] and not labels[ny, nx]):
                        labels[ny, nx] = current
                        stack.append((ny, nx))
            sizes.append(size)
    if current == 0:
        return np.zeros_like(array)
    best = int(np.argmax(np.asarray(sizes[1:]))) + 1
    return labels == best


# ---------------------------------------------------------------------
# Boundaries
# ---------------------------------------------------------------------


def boundary_mask(mask: np.ndarray) -> np.ndarray:
    """Pixels inside the mask that touch the outside (4-connectivity).

    The frame edge counts as outside, so a subject running off the
    frame has a boundary there — hiding it would understate the error
    exactly where framing went wrong.
    """
    array = np.asarray(mask, dtype=bool)
    padded = np.zeros((array.shape[0] + 2, array.shape[1] + 2),
                      dtype=bool)
    padded[1:-1, 1:-1] = array
    interior = (padded[:-2, 1:-1] & padded[2:, 1:-1]
                & padded[1:-1, :-2] & padded[1:-1, 2:])
    return array & ~interior


def boundary_points(mask: np.ndarray) -> np.ndarray:
    """Boundary pixel coordinates as an (N, 2) float array of (y, x),
    in raster order — deterministic by construction."""
    ys, xs = np.nonzero(boundary_mask(mask))
    return np.stack([ys, xs], axis=1).astype(np.float64)


# ---------------------------------------------------------------------
# Exact Euclidean distance transform (Felzenszwalb & Huttenlocher)
# ---------------------------------------------------------------------


def _edt_1d(f: np.ndarray) -> np.ndarray:
    """Exact 1-D squared distance transform of a sampled function.

    Felzenszwalb & Huttenlocher's lower-envelope algorithm, O(n).
    Exact, so the result carries no approximation error into a gate.
    """
    n = f.shape[0]
    d = np.empty(n, dtype=np.float64)
    v = np.zeros(n, dtype=np.int64)
    z = np.empty(n + 1, dtype=np.float64)
    k = 0
    z[0] = -_INF
    z[1] = _INF
    for q in range(1, n):
        fq = f[q] + q * q
        while True:
            vk = v[k]
            s = (fq - (f[vk] + vk * vk)) / (2.0 * q - 2.0 * vk)
            if s > z[k]:
                break
            k -= 1
            if k < 0:
                k = 0
                s = -_INF
                break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = _INF
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        vk = v[k]
        d[q] = (q - vk) * (q - vk) + f[vk]
    return d


def distance_transform(mask: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from every pixel to the nearest True
    pixel of `mask`, in pixels. An empty mask raises rather than
    returning a field of infinities that would poison a metric."""
    array = np.asarray(mask, dtype=bool)
    if not array.any():
        raise SilhouetteError(
            "distance transform of an empty mask is undefined; the "
            "caller must handle an empty region explicitly")
    field = np.where(array, 0.0, _INF)
    for y in range(field.shape[0]):
        field[y] = _edt_1d(field[y])
    for x in range(field.shape[1]):
        field[:, x] = _edt_1d(field[:, x])
    return np.sqrt(field)


def boundary_distance_field(mask: np.ndarray) -> np.ndarray:
    """Distance from every pixel to the mask's own boundary."""
    return distance_transform(boundary_mask(mask))


# ---------------------------------------------------------------------
# Morphology (the little that is needed)
# ---------------------------------------------------------------------


def dilate(mask: np.ndarray, radius: float) -> np.ndarray:
    """Exact Euclidean dilation by `radius` pixels.

    Implemented as a union of shifted copies over the disk's integer
    offsets. That is exactly `distance_transform(mask) <= radius` but
    costs O(r^2) cheap array ORs instead of a full transform, which
    matters because region zones are rebuilt every iteration of the
    fast loop. Use `distance_transform` directly when several radii
    are needed from one mask.
    """
    array = np.asarray(mask, dtype=bool)
    if radius <= 0 or not array.any():
        return array.copy()
    reach = int(math.floor(radius))
    offsets = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    disk = (offsets[0] ** 2 + offsets[1] ** 2) <= radius * radius
    height, width = array.shape
    out = array.copy()
    for oy, ox in zip(offsets[0][disk].tolist(),
                      offsets[1][disk].tolist()):
        if oy == 0 and ox == 0:
            continue
        sy0, sy1 = max(0, -oy), height - max(0, oy)
        sx0, sx1 = max(0, -ox), width - max(0, ox)
        if sy0 >= sy1 or sx0 >= sx1:
            continue
        out[sy0 + oy:sy1 + oy, sx0 + ox:sx1 + ox] |= \
            array[sy0:sy1, sx0:sx1]
    return out


def frame_for(points2d: np.ndarray, size: int,
              margin: float = 0.04) -> dict:
    """The square raster frame a set of projected points defines.

    Two masks may only be compared in the SAME frame — otherwise the
    comparison measures framing rather than shape — so a caller
    computes one frame (usually from the head's own points) and passes
    it to every `rasterise` call that must line up.
    """
    points = np.asarray(points2d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise SilhouetteError(
            f"expected a non-empty (N, 2) point set, got "
            f"{points.shape}")
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    centre = (lo + hi) / 2.0
    extent = float(np.max(hi - lo)) * (1.0 + 2.0 * margin)
    if extent <= 0.0:
        raise SilhouetteError("projected points have no extent")
    return {"x0": float(centre[0] - extent / 2.0),
            "y0": float(centre[1] - extent / 2.0),
            "extent": extent, "size": int(size)}


def frame_bounds(frame: dict) -> tuple:
    """The `(x0, y0, extent)` tuple `rasterise` takes."""
    return (frame["x0"], frame["y0"], frame["extent"])


# ---------------------------------------------------------------------
# Rasterising geometry
# ---------------------------------------------------------------------


def project_orthographic(verts, axis_right: tuple, axis_up: tuple
                         ) -> np.ndarray:
    """Project 3-D vertices onto two orthonormal axes.

    This is deliberately a plain orthographic projector for
    rasterisation and testing. The CALIBRATED camera lives in
    `factory.rc1.camera`; this one claims nothing about matching a
    reference view.
    """
    points = np.asarray(verts, dtype=np.float64)
    right = np.asarray(axis_right, dtype=np.float64)
    up = np.asarray(axis_up, dtype=np.float64)
    for name, axis in (("axis_right", right), ("axis_up", up)):
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            raise SilhouetteError(f"{name} is degenerate")
        axis /= norm
    if abs(float(np.dot(right, up))) > 1e-9:
        raise SilhouetteError("projection axes must be orthogonal")
    return np.stack([points @ right, points @ up], axis=1)


def rasterise(points2d: np.ndarray, faces, size: int,
              bounds: tuple | None = None,
              margin: float = 0.04) -> tuple[np.ndarray, dict]:
    """Fill the projected faces into a boolean mask of `size` x `size`.

    A scanline fill over each face's bounding box using barycentric
    containment on its triangle fan. Every face is filled the same way
    regardless of order, so the result does not depend on face
    ordering — which matters, because the AF-A0C determinism rule
    already caught bpy primitives producing process-dependent face
    order.

    Returns the mask and the frame it was rasterised in, so a second
    rasterisation can be made in the SAME frame (essential: two masks
    compared in different frames measure framing, not shape).
    """
    points = np.asarray(points2d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise SilhouetteError(
            f"expected (N, 2) projected points, got {points.shape}")
    if size < 8:
        raise SilhouetteError("raster size must be at least 8")
    if bounds is None:
        lo = points.min(axis=0)
        hi = points.max(axis=0)
        centre = (lo + hi) / 2.0
        extent = float(np.max(hi - lo)) * (1.0 + 2.0 * margin)
        if extent <= 0.0:
            raise SilhouetteError("projected geometry has no extent")
        bounds = (float(centre[0] - extent / 2.0),
                  float(centre[1] - extent / 2.0),
                  float(extent))
    x0, y0, extent = bounds
    scale = size / extent
    # +y in the projection is up; image rows run downward
    px = (points[:, 0] - x0) * scale
    py = (size - 1) - (points[:, 1] - y0) * scale

    mask = np.zeros((size, size), dtype=bool)
    for face in faces:
        indices = list(face)
        for corner in range(1, len(indices) - 1):
            tri = (indices[0], indices[corner], indices[corner + 1])
            ax, ay = px[tri[0]], py[tri[0]]
            bx, by = px[tri[1]], py[tri[1]]
            cx, cy = px[tri[2]], py[tri[2]]
            area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(area) < 1e-12:
                continue
            lo_x = max(0, int(math.floor(min(ax, bx, cx))))
            hi_x = min(size - 1, int(math.ceil(max(ax, bx, cx))))
            lo_y = max(0, int(math.floor(min(ay, by, cy))))
            hi_y = min(size - 1, int(math.ceil(max(ay, by, cy))))
            if lo_x > hi_x or lo_y > hi_y:
                continue
            xs = np.arange(lo_x, hi_x + 1) + 0.5
            ys = np.arange(lo_y, hi_y + 1) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            # barycentric weights, normalised through the SIGNED area
            # so either winding is filled identically
            l0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) / area
            l1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) / area
            l2 = 1.0 - l0 - l1
            inside = (l0 >= 0.0) & (l1 >= 0.0) & (l2 >= 0.0)
            if inside.any():
                mask[lo_y:hi_y + 1, lo_x:hi_x + 1] |= inside
    return mask, {"x0": x0, "y0": y0, "extent": extent, "size": size}


def rasterise_depth(points2d: np.ndarray, depth: np.ndarray, faces,
                    size: int, bounds: tuple
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise a nearest-surface depth buffer in a GIVEN frame.

    Returns `(mask, depth_map)`; `depth_map` is NaN wherever the mask
    is False. Depth is interpolated barycentrically and reduced with a
    minimum, which is order-independent — the buffer therefore does not
    depend on face ordering, the same determinism rule the AF-A0C
    clean-room lane already enforces on geometry.

    WHY DEPTH EXISTS IN A VISUAL COMPARATOR

    A silhouette cannot see an interior feature. In a front view a
    receded chin, a shrunken eye aperture and a swollen cranium can all
    leave the outline untouched — and those are precisely the defects
    the last two head architectures were rejected for. Depth restores
    that missing dimension.

    It is only available when BOTH sides are geometry: candidate versus
    candidate (an ablation, a champion against a challenger, an old
    rejected head against the current one). A concept sheet has no
    depth, so a depth metric is never evidence of agreement with a
    REFERENCE. Callers must not present it as one.
    """
    points = np.asarray(points2d, dtype=np.float64)
    values = np.asarray(depth, dtype=np.float64)
    if values.shape[0] != points.shape[0]:
        raise SilhouetteError(
            f"{values.shape[0]} depths for {points.shape[0]} points")
    x0, y0, extent = bounds
    scale = size / extent
    px = (points[:, 0] - x0) * scale
    py = (size - 1) - (points[:, 1] - y0) * scale

    buffer = np.full((size, size), np.inf, dtype=np.float64)
    for face in faces:
        indices = list(face)
        for corner in range(1, len(indices) - 1):
            i0, i1, i2 = (indices[0], indices[corner],
                          indices[corner + 1])
            ax, ay = px[i0], py[i0]
            bx, by = px[i1], py[i1]
            cx, cy = px[i2], py[i2]
            area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(area) < 1e-12:
                continue
            lo_x = max(0, int(math.floor(min(ax, bx, cx))))
            hi_x = min(size - 1, int(math.ceil(max(ax, bx, cx))))
            lo_y = max(0, int(math.floor(min(ay, by, cy))))
            hi_y = min(size - 1, int(math.ceil(max(ay, by, cy))))
            if lo_x > hi_x or lo_y > hi_y:
                continue
            xs = np.arange(lo_x, hi_x + 1) + 0.5
            ys = np.arange(lo_y, hi_y + 1) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            l0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) / area
            l1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) / area
            l2 = 1.0 - l0 - l1
            inside = (l0 >= 0.0) & (l1 >= 0.0) & (l2 >= 0.0)
            if not inside.any():
                continue
            z = (l0 * values[i0] + l1 * values[i1] + l2 * values[i2])
            window = buffer[lo_y:hi_y + 1, lo_x:hi_x + 1]
            np.minimum(window, np.where(inside, z, np.inf),
                       out=window)
    mask = np.isfinite(buffer)
    depth_map = np.where(mask, buffer, np.nan)
    return mask, depth_map


def rasterise_region(points2d: np.ndarray, faces, regions,
                     region_name, size: int, bounds) -> np.ndarray:
    """Rasterise only the faces whose vertices all lie in `regions`
    matching `region_name`, in a GIVEN frame.

    Faces are included only when every corner belongs to the region, so
    a region's mask never bleeds across an anatomical boundary.
    """
    wanted = ({region_name} if isinstance(region_name, str)
              else set(region_name))
    selected = [face for face in faces
                if all(regions[v] in wanted for v in face)]
    if not selected:
        return np.zeros((size, size), dtype=bool)
    mask, _frame = rasterise(points2d, selected, size, bounds=bounds)
    return mask


# ---------------------------------------------------------------------
# Contours
# ---------------------------------------------------------------------


def contour_samples(mask: np.ndarray, count: int = 180,
                    centre: tuple | None = None) -> np.ndarray:
    """Radial silhouette profile: the distance from `centre` to the
    outermost mask pixel along `count` evenly spaced rays.

    Deterministic and frame-relative, so two silhouettes sampled about
    the same centre are directly comparable ray by ray. A ray that hits
    nothing yields NaN, which callers must handle explicitly rather
    than have a zero silently read as "perfect agreement".
    """
    array = np.asarray(mask, dtype=bool)
    if count < 8:
        raise SilhouetteError("need at least 8 contour rays")
    if not array.any():
        raise SilhouetteError("contour of an empty mask is undefined")
    ys, xs = np.nonzero(array)
    if centre is None:
        centre = (float(ys.mean()), float(xs.mean()))
    cy, cx = centre
    dy = ys - cy
    dx = xs - cx
    radius = np.hypot(dy, dx)
    angle = np.arctan2(dy, dx)                       # (-pi, pi]
    bins = np.floor((angle + math.pi) / (2.0 * math.pi) * count)
    bins = np.clip(bins.astype(np.int64), 0, count - 1)
    out = np.full(count, np.nan, dtype=np.float64)
    # np.maximum.at is order-independent, so the profile does not
    # depend on pixel iteration order
    acc = np.full(count, -1.0, dtype=np.float64)
    np.maximum.at(acc, bins, radius)
    hit = acc >= 0.0
    out[hit] = acc[hit]
    return out


# ---------------------------------------------------------------------
# Set metrics
# ---------------------------------------------------------------------


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union. Two empty masks are 1.0 (identical),
    one empty is 0.0 — stated explicitly because the 0/0 case is
    exactly where a silent NaN would slip into a gate."""
    left = np.asarray(a, dtype=bool)
    right = np.asarray(b, dtype=bool)
    if left.shape != right.shape:
        raise SilhouetteError(
            f"mask shapes differ: {left.shape} vs {right.shape}")
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left & right)) / union


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Sørensen-Dice coefficient, with the same empty-set convention."""
    left = np.asarray(a, dtype=bool)
    right = np.asarray(b, dtype=bool)
    if left.shape != right.shape:
        raise SilhouetteError(
            f"mask shapes differ: {left.shape} vs {right.shape}")
    total = int(np.count_nonzero(left)) + int(np.count_nonzero(right))
    if total == 0:
        return 1.0
    return 2.0 * float(np.count_nonzero(left & right)) / total


def symmetric_boundary_distances(a: np.ndarray, b: np.ndarray
                                 ) -> np.ndarray:
    """Every boundary pixel's distance to the other mask's boundary,
    both directions pooled.

    Computed by exact pairwise distance in chunks rather than by a
    distance transform: at the sizes AF-RC1 uses this is both faster
    and exactly, obviously correct.
    """
    pa = boundary_points(a)
    pb = boundary_points(b)
    if len(pa) == 0 or len(pb) == 0:
        raise SilhouetteError(
            "boundary distance needs a non-empty boundary on both "
            "sides; an empty region must be handled by the caller")
    return np.concatenate([_nearest(pa, pb), _nearest(pb, pa)])


def _nearest(points: np.ndarray, other: np.ndarray,
             chunk: int = 2048) -> np.ndarray:
    out = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), chunk):
        stop = min(start + chunk, len(points))
        block = points[start:stop, None, :] - other[None, :, :]
        out[start:stop] = np.sqrt((block ** 2).sum(axis=2)).min(axis=1)
    return out
