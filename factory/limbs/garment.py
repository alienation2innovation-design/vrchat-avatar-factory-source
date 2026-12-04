"""A garment on a limb as its OWN closed component, sampled from the source
surface it was fused into. Blender-free core; the driver is
`blender_scripts/authoring/limb/garment_component.py`.

WHY THIS EXISTS. A generated master (Meshy) fuses a cuff into the arm: one
surface, one material, garment where skin would be. The separation contract
(`contracts/arm/<avatar>-arm-component-separation.json`) requires the cuff to
become a REAL component -- its own mesh, its own identity -- that preserves
the source's placement, raised borders, ornament and silhouette, with only
the hidden skin beneath it reconstructed. Earlier attempts either replaced
the cuff with a procedural tube (refused), or decimated the source faces into
a jagged, flat-shaded shell that interpenetrated the body (refused
2026-09-25: facets were flat shading, fit was interpenetration, the rim was
fuzzy colour-classified faces).

THE METHOD, and why each part is what it is:

* SAMPLED, NOT INVENTED. Every outer vertex is a ray hit on the source
  surface, cast from the limb axis in the station plane at a fixed angle:
  the component's outer surface IS the source surface at its vertices, and
  its silhouette, ridges and lip come from where the rings are placed.
* THE BORDER IS MEASURED PER ANGLE. For each angle the garment interval is
  the longest run of garment-coloured hits (colour is the cue that SEES the
  garment on a single-material source), and each end is moved onto the top
  of the geometric step the garment makes onto the skin within a search
  window, when there is one -- so the rim is a clean line that follows the
  actual border, never a staircase of classified faces and never a plane
  guessed across it. Borders are smoothed circularly with a median.
* RINGS WHERE THE FORM IS. Ring stations are distributed by an importance
  that mixes uniform spacing with the profile's curvature across all angles,
  so ridges and the lip receive rings and flat stretches do not; the count
  is the caller's triangle budget.
* A CLOSED SHELL. At each end the outer border ring turns inward through a
  rounded lip to an inner wall a fixed thickness inside the outer surface;
  the inner wall is coarse (it is hidden) and is kept inside the outer
  surface's local MINIMUM so relief never pokes through it. The hidden skin
  (derived, reported separately) must then stay inside the inner wall.
* ONE CLEAN UV ISLAND per component: u around, v along, plus a strip for the
  lip and inner wall that samples the border ring, so the rim reads in its
  own colour when seen edge-on. Textures are TRANSFERRED texel by texel from
  the source's own maps through the source's own UVs (the driver does the
  lookup); nothing is repainted.

Everything here is in the caller's units; no millimetre constant lives here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class GarmentError(ValueError):
    """The source does not support a component here; the stage refuses."""


# --------------------------------------------------------------------------
# borders
# --------------------------------------------------------------------------

def longest_run(mask) -> tuple[int, int] | None:
    """(first, last) index of the longest run of True, or None."""
    m = np.asarray(mask, dtype=bool)
    best, cur, start = None, 0, 0
    for i, v in enumerate(m):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if best is None or cur > best[1] - best[0] + 1:
                best = (start, i)
        else:
            cur = 0
    return best


def close_gaps(mask, max_gap: int):
    """Fill runs of False no longer than `max_gap` that lie BETWEEN Trues
    (a morphological closing along one line); ends are left alone."""
    m = np.asarray(mask, dtype=bool).copy()
    idx = np.flatnonzero(m)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            m[a + 1:b] = True
    return m


def step_top(stations, radius, idx: int, outward: int, window: int, drop: float):
    """Index of the TOP of the step the garment makes onto the skin near
    `idx`, walking `outward` (+1 distal, -1 proximal) up to `window` samples;
    None when no drop of at least `drop` happens in the window.

    The top is the last sample before the radius falls by more than `drop`
    over one sample going outward -- the garment's outer edge."""
    r = np.asarray(radius, dtype=np.float64)
    n = len(r)
    lo = max(0, idx - window)
    hi = min(n - 1, idx + window)
    best, best_drop = None, drop
    for i in range(lo, hi + 1):
        j = i + outward
        if j < 0 or j >= n or not (np.isfinite(r[i]) and np.isfinite(r[j])):
            continue
        d = r[i] - r[j]
        if d > best_drop:
            best, best_drop = i, d
    return best


def circular_median(x, half: int):
    """Median filter of a periodic sequence over 2*half+1 neighbours."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if half <= 0 or n == 0:
        return x.copy()
    idx = (np.arange(n)[:, None] + np.arange(-half, half + 1)[None, :]) % n
    return np.median(x[idx], axis=1)


@dataclass
class Borders:
    proximal: np.ndarray        # station per angle
    distal: np.ndarray
    how_proximal: list          # "step" | "colour" per angle
    how_distal: list
    raw_proximal: np.ndarray
    raw_distal: np.ndarray

    def to_json(self):
        r = lambda a: [round(float(v), 3) for v in a]
        return {"proximal": r(self.proximal), "distal": r(self.distal),
                "raw_proximal": r(self.raw_proximal), "raw_distal": r(self.raw_distal),
                "proximal_from_step": sum(1 for h in self.how_proximal if h == "step"),
                "distal_from_step": sum(1 for h in self.how_distal if h == "step"),
                "angles": len(self.proximal)}


def borders(stations, garment, radius, *, min_run: float, step_window: float,
            step_drop: float, smooth_half: int, close_gap: float = 0.0) -> Borders:
    """Per-angle garment borders.

    `stations` (S,) increasing; `garment` (A, S) bool: the hit at that angle
    and station is garment-coloured; `radius` (A, S) the hit's distance from
    the axis (NaN = no hit). Gaps of at most `close_gap` inside the garment
    (a mis-classified texel run: dark gold read as "other") are closed first.
    Refuses when any angle has no garment run of at least `min_run` (a
    component cannot be sampled across a gap)."""
    s = np.asarray(stations, dtype=np.float64)
    G = np.asarray(garment, dtype=bool)
    R = np.asarray(radius, dtype=np.float64)
    if G.shape != R.shape or G.shape[1] != len(s):
        raise GarmentError("garment/radius shape does not match the stations")
    ds = float(np.median(np.diff(s)))
    win = max(1, int(round(step_window / ds)))
    gap = int(round(close_gap / ds))
    P, D, hp, hd = [], [], [], []
    for a in range(G.shape[0]):
        run = longest_run(close_gaps(G[a], gap) if gap > 0 else G[a])
        if run is None or (s[run[1]] - s[run[0]]) < min_run:
            raise GarmentError("angle %d has no garment run of %.3g along the limb" % (a, min_run))
        i0, i1 = run
        t0 = step_top(s, R[a], i0, -1, win, step_drop)
        t1 = step_top(s, R[a], i1, +1, win, step_drop)
        P.append(s[t0] if t0 is not None else s[i0])
        D.append(s[t1] if t1 is not None else s[i1])
        hp.append("step" if t0 is not None else "colour")
        hd.append("step" if t1 is not None else "colour")
    P, D = np.array(P), np.array(D)
    return Borders(circular_median(P, smooth_half), circular_median(D, smooth_half),
                   hp, hd, P, D)


# --------------------------------------------------------------------------
# rings
# --------------------------------------------------------------------------

def ring_parameters(profile_r, count: int, uniform_share: float) -> np.ndarray:
    """`count` ring positions in v in [0, 1], ends included.

    `profile_r` (A, V): radius at each angle over a FINE uniform v grid.
    Importance per v = uniform_share * 1 + (1 - uniform_share) * normalised
    max-over-angles |second difference|; rings are placed at equal steps of
    the cumulative importance, so curvature (ridges, the lip) attracts rings.
    """
    R = np.asarray(profile_r, dtype=np.float64)
    if count < 2:
        raise GarmentError("a component needs at least two rings")
    V = R.shape[1]
    v = np.linspace(0.0, 1.0, V)
    curv = np.zeros(V)
    if V >= 3:
        d2 = np.abs(R[:, 2:] - 2.0 * R[:, 1:-1] + R[:, :-2])
        d2 = np.nan_to_num(d2, nan=0.0)
        curv[1:-1] = d2.max(axis=0)
    if curv.max() > 0:
        curv = curv / curv.mean()
    imp = uniform_share + (1.0 - uniform_share) * curv
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (imp[1:] + imp[:-1]) * np.diff(v))])
    cum /= cum[-1]
    targets = np.linspace(0.0, 1.0, count)
    out = np.interp(targets, cum, v)
    out[0], out[-1] = 0.0, 1.0
    return out


def grid_quads(rings: int, cols: int, offset: int = 0) -> np.ndarray:
    """Quads of a (rings x cols) vertex grid, periodic in the column
    direction (vertex index = offset + ring * cols + col)."""
    q = []
    for i in range(rings - 1):
        for j in range(cols):
            a = offset + i * cols + j
            b = offset + i * cols + (j + 1) % cols
            c = offset + (i + 1) * cols + (j + 1) % cols
            d = offset + (i + 1) * cols + j
            q.append((a, b, c, d))
    return np.array(q, dtype=np.int64)


# --------------------------------------------------------------------------
# the closed shell
# --------------------------------------------------------------------------

def inner_radius(outer_r, thickness: float, window: int) -> np.ndarray:
    """Inner-wall radius per (ring, angle): the outer radius's local MINIMUM
    over +-`window` rings, minus `thickness` -- so relief never reaches
    through the wall."""
    R = np.asarray(outer_r, dtype=np.float64)
    n = R.shape[0]
    out = np.empty_like(R)
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        out[i] = R[lo:hi].min(axis=0) - thickness
    if np.any(out <= 0):
        raise GarmentError("thickness exceeds the local radius")
    return out


def lip_profile(steps: int) -> list[tuple[float, float]]:
    """(radial inset fraction, axial fraction) of the intermediate lip rings
    between the outer border ring (0, 0) and the inner-wall end ring (1, 0):
    a half-round that bulges OUTWARD along the limb by up to half the
    thickness, so the edge reads rounded rather than cut."""
    out = []
    for k in range(1, steps + 1):
        a = math.pi * k / (steps + 1)
        out.append(((1.0 - math.cos(a)) / 2.0, 0.5 * math.sin(a)))
    return out


# --------------------------------------------------------------------------
# texels
# --------------------------------------------------------------------------

def texel_centres(x0: int, y0: int, w: int, h: int, size: tuple[int, int]):
    """(N, 2) UV of the centres of a w x h texel block at (x0, y0) of an
    image `size` = (W, H); plus the (N, 2) integer pixel coordinates."""
    W, H = size
    xs = np.arange(x0, x0 + w)
    ys = np.arange(y0, y0 + h)
    X, Y = np.meshgrid(xs, ys)
    px = np.stack([X.ravel(), Y.ravel()], axis=1)
    uv = np.stack([(px[:, 0] + 0.5) / W, (px[:, 1] + 0.5) / H], axis=1)
    return uv, px


def grid_point(uvs_island, u, v, P):
    """Bilinear point on a periodic ring grid.

    `P` (rings, cols, 3) the vertex grid; `uvs_island` = (u0, u1, v_rings)
    where columns map to u0 + (j / cols) * (u1 - u0) (periodic; column cols
    is column 0 again) and ring i maps to v_rings[i]. Returns (N, 3) points
    and the (N,) ring-segment index used."""
    u0, u1, vr = uvs_island
    vr = np.asarray(vr, dtype=np.float64)
    rings, cols, _ = P.shape
    fu = (np.asarray(u) - u0) / (u1 - u0) * cols
    j0 = np.floor(fu).astype(np.int64)
    tu = fu - j0
    j0 = np.mod(j0, cols)
    j1 = np.mod(j0 + 1, cols)
    i0 = np.clip(np.searchsorted(vr, v, side="right") - 1, 0, rings - 2)
    tv = np.clip((np.asarray(v) - vr[i0]) / (vr[i0 + 1] - vr[i0]), 0.0, 1.0)
    a = P[i0, j0]
    b = P[i0, j1]
    c = P[i0 + 1, j1]
    d = P[i0 + 1, j0]
    tu = tu[:, None]
    tv = tv[:, None]
    pt = (1 - tv) * ((1 - tu) * a + tu * b) + tv * ((1 - tu) * d + tu * c)
    return pt, i0


def dilate_island(img, filled, iterations: int):
    """Grow filled texels outward into unfilled neighbours (mean of filled
    4-neighbours), `iterations` times: a bake gutter so mip-mapping never
    reads the background at the island's edge."""
    img = img.copy()
    filled = filled.copy()
    H, W = filled.shape
    for _ in range(iterations):
        acc = np.zeros_like(img)
        cnt = np.zeros((H, W))
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(np.roll(filled, dy, 0), dx, 1)
            shi = np.roll(np.roll(img, dy, 0), dx, 1)
            if dy == 1:
                sh[0, :] = False
            if dy == -1:
                sh[-1, :] = False
            if dx == 1:
                sh[:, 0] = False
            if dx == -1:
                sh[:, -1] = False
            acc += shi * sh[..., None]
            cnt += sh
        grow = (~filled) & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][:, None]
        filled = filled | grow
    return img, filled
