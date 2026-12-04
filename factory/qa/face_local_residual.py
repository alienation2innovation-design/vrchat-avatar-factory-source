"""DETRENDED LOCAL RESIDUAL measurements for the Relay source-fidelity gate (Codex ruling on eef38ef9, Option A).  Host only: numpy, no Blender, no Unity.

WHY.  A whole-silhouette depth statistic cannot see a 6 to 8 mm dent: the production-density carrier itself sags more than 0.34 mm over 12 to 20 percent of the silhouette, and a dent adds
under 2 percent of the pixels (docs/afgen/relay-false-green/FW-PHASE3-RESULT.md).  Two MECHANISM-SPECIFIC measurements close that gap.  They are declared here, with their physical scales,
BEFORE the fresh held-out carrier is built or measured; nothing in this module is tuned to a held-out result (see docs/afgen/relay-false-green/phase4/PHASE4-AMENDMENT-1.md for the one
design amendment made during the derivation phase, and why).

1. LOCAL DENT (signed depth residual against the matched source).  r = (candidate depth - source depth) in millimetres; positive = the candidate surface lies FARTHER from the camera than
   the source = an inward excursion.  A robust local baseline b (median of per-cell medians over a BASELINE_SIDE_MM window; a dent cannot move a median it covers less than half of) is
   subtracted: D = max(r - b, 0), so slow carrier sag is removed and only a feature smaller than the baseline window survives.  After a 3x3 median despeckle the module reports

     resid_inward_max_mm            maximum inward excursion
     resid_inward_component_mm2     area of the largest 4-connected component of the support, components below MIN_COMPONENT_MM2 ignored
     resid_local_mean_{6,8,12}mm_max_mm   worst mean of D over a square window of that physical side (windows with under half their area valid ignored)

   Every pixel radius is DERIVED from the frozen camera: pixel size = ortho_scale / height (world units) x UNIT_MM.  Nothing is expressed in pixels.

2. LOCAL FLIPPED NORMAL (rendered-normal evidence).  After a 3x3 majority despeckle a pixel is flipped when the matched source/candidate normals differ by more than FLIP_ANGLE_DEG (75 degrees: a
   negative dot product, a reversed surface, is 90 degrees or more).  resid_flip_normal_component_mm2 is the area of the largest 4-connected component of the flipped support, components below
   MIN_FLIP_COMPONENT_MM2 ignored.  Isolated raster noise (single pixels, one-pixel chains, specks below the minimum area) therefore passes.  This is RENDERED-NORMAL evidence only: geometry
   orientation (rim orientation, exterior geometry) and TRANSFERRED-NORMAL fidelity (the channel normal_angle keys) are separate gates and are not replaced or implied by it.

POPULATION.  Pixels visible in BOTH captures, OUTSIDE the frozen transition mask (inside it the candidate is allowed to differ; the guard against an oversized mask is the frozen maximum mask
area), farther than EDGE_BAND_MM from the edge of the jointly visible region (silhouette rasterisation is not a surface measurement), farther than STEP_BAND_MM from a LAYER EDGE (a depth
step steeper than SLOPE_STEP between neighbouring pixels) in either capture (an occlusion boundary displaced by one or two pixels is a depth step of tens of millimetres, and a carrier
legitimately cannot reproduce a hair strand or an ear rim to a pixel) and farther than STEP_BAND_MM from a residual CLIFF (the residual itself changes by more than RESID_SLOPE mm per mm: a
missing or spurious structure edge, never a smooth dent; the steepest declared dent flank is 0.78).

SUPPORT.  A deviation counts only where a disc of OPEN_RADIUS_MM (3 mm, half the smallest declared scale) fits inside the region above the pixel threshold (morphological opening, disc
element).  A deviation narrower than 6 mm is the carrier's ordinary approximation of a thin structure (a hair lock, a ridge), which every good carrier shows; a dent is wider.  All six
numbers are taken over this support only.

OUTPUT IS NUMERIC EVIDENCE ONLY.  The receipt reader re-derives the six numbers from the bound captures through face_fidelity.view_metrics; the limits are frozen class limits."""
from __future__ import annotations

import math
import warnings

import numpy as np

TOOL_NAME = "face_local_residual_measure"
TOOL_VERSION = "2"
UNIT_MM = 1000.0                       # world units are metres (glTF)
SCALES_MM = (6.0, 8.0, 12.0)           # Codex-ruled window scales
BASELINE_CELL_MM = 3.0                 # the baseline works on cells of this side (median of the valid pixels of a cell) ...
BASELINE_SIDE_MM = 48.0                # ... and takes the median of the cell medians over a square window of this side (16 x 16 cells; a 32 mm wide dent covers about a third of it)
MIN_CELL_VALID = 0.3                   # a baseline cell needs this fraction of its area valid
MIN_WINDOW_CELLS = 0.2                 # a baseline window needs this fraction of its cells valid, else the global median stands in
MIN_WINDOW_VALID = 0.5                 # a local-mean window counts only when this fraction of its area is valid
EDGE_BAND_MM = 1.5                     # valid-region erosion
SLOPE_STEP = 10.0                      # a depth change between neighbouring pixels steeper than this (rise over run) is a LAYER EDGE (an occlusion boundary)
STEP_BAND_MM = 3.0                     # pixels within this distance of a layer edge in EITHER capture are outside the population
RESID_SLOPE = 1.5                      # a residual that changes by more than this many mm per mm of surface is a CLIFF (a missing or spurious structure edge), not a smooth dent: twice the steepest declared dent flank (N30: 0.78)
OPEN_RADIUS_MM = 3.0                   # support radius: a disc of this radius must fit inside the deviation (half the smallest declared window scale)
MIN_COMPONENT_MM2 = 4.0                # a dent component smaller than this (2 mm x 2 mm) is ignored
FLIP_ANGLE_DEG = 75.0                  # normals further apart than this are flipped
MIN_FLIP_COMPONENT_MM2 = 6.0           # a flipped-normal component smaller than this is raster noise
UNMATCHED = 1.0e6                      # no valid pixel: the WORST value, never a refusal

METRICS = ("resid_inward_max_mm", "resid_inward_component_mm2") + tuple(f"resid_local_mean_{int(s)}mm_max_mm" for s in SCALES_MM) + ("resid_flip_normal_component_mm2",)


def declaration() -> dict:
    """The frozen definition (hashed by the declaration that is committed before any held-out measurement)."""
    return {"schema": "relay-local-residual-declaration/2", "tool": f"{TOOL_NAME}/{TOOL_VERSION}", "unit_mm": UNIT_MM, "scales_mm": list(SCALES_MM), "baseline_cell_mm": BASELINE_CELL_MM,
            "baseline_side_mm": BASELINE_SIDE_MM, "min_cell_valid": MIN_CELL_VALID, "min_window_cells": MIN_WINDOW_CELLS, "min_window_valid": MIN_WINDOW_VALID, "edge_band_mm": EDGE_BAND_MM,
            "slope_step": SLOPE_STEP, "step_band_mm": STEP_BAND_MM, "resid_slope": RESID_SLOPE, "open_radius_mm": OPEN_RADIUS_MM,
            "min_component_mm2": MIN_COMPONENT_MM2, "flip_angle_deg": FLIP_ANGLE_DEG, "min_flip_component_mm2": MIN_FLIP_COMPONENT_MM2, "despeckle": "median3 (zero padded)",
            "pixel_threshold": "UNMASKED_DEFECT_NORM x camera length_scale (0.0015 of the length scale; the existing declared depth pixel threshold)", "metrics": list(METRICS),
            "sign": "positive residual = candidate farther from the camera than the source = inward",
            "population": "joint visible, outside the transition mask, farther than edge_band_mm from the edge of the joint region, farther than step_band_mm from a layer edge (slope > slope_step) in either capture and farther than step_band_mm from a residual cliff (residual slope > resid_slope)",
            "support": "morphological opening (disc of open_radius_mm) of the region above the pixel threshold; all six numbers are taken over the support only",
            "baseline": "median over a baseline_side_mm window of per-cell medians (cells of baseline_cell_mm); global median when the window is nearly empty; bilinear to pixels"}


# ------------------------------------------------------------------ helpers (numpy only)
def _integral(a: np.ndarray) -> np.ndarray:
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    s[1:, 1:] = a.astype(np.float64).cumsum(0).cumsum(1)
    return s


def _window_sums(a: np.ndarray, w: int) -> np.ndarray:
    """Sum over every w x w window fully inside the image (output shape (H-w+1, W-w+1))."""
    s = _integral(a)
    return s[w:, w:] - s[:-w, w:] - s[w:, :-w] + s[:-w, :-w]


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    """True where the whole (2r+1)^2 neighbourhood (zero padded outside the image) is True."""
    if r <= 0:
        return m.copy()
    p = np.pad(m, r)
    return _window_sums(p, 2 * r + 1) >= (2 * r + 1) ** 2 - 0.5


def _median3(a: np.ndarray) -> np.ndarray:
    H, W = a.shape
    p = np.pad(a, 1)
    st = np.stack([p[i:i + H, j:j + W] for i in range(3) for j in range(3)])
    return np.partition(st, 4, axis=0)[4]


def _row_window(m: np.ndarray, w: int) -> np.ndarray:
    """Sum of m over the horizontal segment of half-width w (zero padded outside the image)."""
    p = np.pad(m.astype(np.int32), ((0, 0), (w, w)))
    c = np.concatenate([np.zeros((p.shape[0], 1), np.int64), p.cumsum(axis=1)], axis=1)
    return c[:, 2 * w + 1:] - c[:, :-(2 * w + 1)]


def _shift_rows(a: np.ndarray, dy: int) -> np.ndarray:
    """a shifted by dy rows (positive = down), False outside."""
    if dy == 0:
        return a
    out = np.zeros_like(a)
    if dy > 0:
        out[dy:] = a[:a.shape[0] - dy]
    else:
        out[:dy] = a[-dy:]
    return out


def disc_open(m: np.ndarray, r: int) -> np.ndarray:
    """Morphological opening of a boolean image by a DISC of radius r pixels, exact: erosion then dilation, each an intersection / union of row segments (one per row offset).  r <= 0 returns m."""
    m = np.asarray(m, bool)
    if r <= 0 or not m.any():
        return m.copy()
    widths = {dy: int(math.floor(math.sqrt(r * r - dy * dy) + 1e-9)) for dy in range(-r, r + 1)}
    full = {w: _row_window(m, w) >= 2 * w + 1 for w in set(widths.values())}
    E = np.ones_like(m)
    for dy, w in widths.items():
        E &= _shift_rows(full[w], -dy)
    if not E.any():
        return np.zeros_like(m)
    some = {w: _row_window(E, w) > 0 for w in set(widths.values())}
    out = np.zeros_like(m)
    for dy, w in widths.items():
        out |= _shift_rows(some[w], dy)
    return out & m


def _steps(depth: np.ndarray, px_mm: float) -> np.ndarray:
    """Pixels adjacent to a depth change steeper than SLOPE_STEP (rise over run) between 4-neighbours; a visible / background boundary (NaN) is not a step."""
    d = depth.astype(np.float64) * UNIT_MM
    st = np.zeros(d.shape, bool)
    with np.errstate(invalid="ignore"):
        sy = np.abs(np.diff(d, axis=0)) > SLOPE_STEP * px_mm
        sx = np.abs(np.diff(d, axis=1)) > SLOPE_STEP * px_mm
    st[:-1] |= sy
    st[1:] |= sy
    st[:, :-1] |= sx
    st[:, 1:] |= sx
    return st


def _components_px(B: np.ndarray) -> np.ndarray:
    from factory.qa.face_local_defects import components
    return components(B)[0]


def _largest_component_mm2(B: np.ndarray, px_mm: float, min_mm2: float) -> float:
    if not B.any():
        return 0.0
    areas = _components_px(B).astype(np.float64) * px_mm * px_mm
    keep = areas[areas >= min_mm2]
    return float(keep.max()) if len(keep) else 0.0


def _angle_deg(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1)))


def _round(x, nd=9) -> float:
    return round(float(x), nd)


def population(src_depth: np.ndarray, cand_depth: np.ndarray, transition_mask, px_mm: float) -> np.ndarray:
    joint = ~np.isnan(src_depth) & ~np.isnan(cand_depth)
    dom = _erode(joint, max(1, int(math.ceil(EDGE_BAND_MM / px_mm))))
    b = max(1, int(math.ceil(STEP_BAND_MM / px_mm)))
    edges = (_steps(src_depth, px_mm) | _steps(cand_depth, px_mm))
    dom &= ~(_window_sums(np.pad(edges.astype(np.int32), b), 2 * b + 1) > 0)
    if transition_mask is not None:
        dom &= ~np.asarray(transition_mask, bool)
    return dom


def baseline(res: np.ndarray, dom: np.ndarray, px_mm: float, cell_mm: float = BASELINE_CELL_MM, side_mm: float = BASELINE_SIDE_MM) -> np.ndarray:
    """Robust local baseline of the residual (mm) at every pixel.  Deterministic; the value at a pixel never uses an invalid pixel."""
    H, W = res.shape
    c = max(1, int(round(cell_mm / px_mm)))
    Hc, Wc = -(-H // c), -(-W // c)
    pad = np.full((Hc * c, Wc * c), np.nan)
    pad[:H, :W] = np.where(dom, res, np.nan)
    cells = pad.reshape(Hc, c, Wc, c).transpose(0, 2, 1, 3).reshape(Hc, Wc, c * c)
    nvalid = np.isfinite(cells).sum(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                       # all-NaN cells are expected (they are excluded below)
        med = np.nanmedian(cells, axis=-1)
    med[nvalid < MIN_CELL_VALID * c * c] = np.nan
    k = max(1, int(round(side_mm / cell_mm)))
    lo = k // 2
    hi = k - lo
    P = np.pad(med, ((lo, hi), (lo, hi)), constant_values=np.nan)
    st = np.stack([P[i:i + Hc, j:j + Wc] for i in range(k) for j in range(k)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        big = np.nanmedian(st, axis=0)
    big[np.isfinite(st).sum(0) < MIN_WINDOW_CELLS * k * k] = np.nan
    gmed = float(np.median(res[dom])) if dom.any() else 0.0
    big = np.where(np.isfinite(big), big, gmed)
    # bilinear from cell centres to pixels (separable)
    yc, xc = (np.arange(Hc) + 0.5) * c - 0.5, (np.arange(Wc) + 0.5) * c - 0.5
    tmp = np.empty((Hc, W))
    xs = np.arange(W, dtype=np.float64)
    for i in range(Hc):
        tmp[i] = np.interp(xs, xc, big[i])
    out = np.empty((H, W))
    ys = np.arange(H, dtype=np.float64)
    for j in range(W):
        out[:, j] = np.interp(ys, yc, tmp[:, j])
    return out


def _cliffs(r: np.ndarray, dom: np.ndarray, px_mm: float) -> np.ndarray:
    """Pixels adjacent to a residual change steeper than RESID_SLOPE (mm per mm of surface) between 4-neighbours that are both in the population."""
    st = np.zeros(r.shape, bool)
    sy = (np.abs(np.diff(r, axis=0)) > RESID_SLOPE * px_mm) & dom[:-1] & dom[1:]
    sx = (np.abs(np.diff(r, axis=1)) > RESID_SLOPE * px_mm) & dom[:, :-1] & dom[:, 1:]
    st[:-1] |= sy
    st[1:] |= sy
    st[:, :-1] |= sx
    st[:, 1:] |= sx
    return st


def residual(src_depth: np.ndarray, cand_depth: np.ndarray, transition_mask, px_mm: float, tau_mm: float | None = None):
    """(inward detrended residual D in mm, valid population).  D is 0 outside the population; with tau_mm it is also 0 outside the SUPPORT (the opening, by a disc of OPEN_RADIUS_MM, of D > tau_mm)."""
    dom = population(src_depth, cand_depth, transition_mask, px_mm)
    if not dom.any():
        return None, dom
    r = np.where(dom, (np.nan_to_num(cand_depth, nan=0.0).astype(np.float64) - np.nan_to_num(src_depth, nan=0.0).astype(np.float64)) * UNIT_MM, 0.0)
    b = max(1, int(math.ceil(STEP_BAND_MM / px_mm)))
    dom = dom & ~(_window_sums(np.pad(_cliffs(r, dom, px_mm).astype(np.int32), b), 2 * b + 1) > 0)
    if not dom.any():
        return None, dom
    r = np.where(dom, r, 0.0)
    D = np.where(dom, np.maximum(r - baseline(r, dom, px_mm), 0.0), 0.0)
    D = _median3(D) * dom
    if tau_mm is not None:
        D = np.where(disc_open(D > tau_mm, max(1, int(round(OPEN_RADIUS_MM / px_mm)))), D, 0.0)
    return D, dom


def measure(src: dict, cand: dict, px_world: float, length_scale: float, transition_mask=None, *, defect_norm: float = 0.0015) -> dict:
    """The six numbers for ONE matched view.  src / cand: capture arrays (depth NaN = background, unit normals).  px_world = world units per pixel (orthographic: ortho_scale / H)."""
    if not (isinstance(px_world, (int, float)) and px_world > 0 and math.isfinite(px_world)):
        raise ValueError("px_world must be a positive finite number")
    px_mm = float(px_world) * UNIT_MM
    tau = defect_norm * float(length_scale) * UNIT_MM
    D, dom = residual(src["depth"], cand["depth"], transition_mask, px_mm, tau)
    if D is None:
        return {k: UNMATCHED for k in METRICS}
    out = {"resid_inward_max_mm": _round(D.max()), "resid_inward_component_mm2": _round(_largest_component_mm2(D > 0, px_mm, MIN_COMPONENT_MM2))}
    H, W = D.shape
    for s in SCALES_MM:
        w = max(1, int(round(s / px_mm)))
        if w > min(H, W):
            out[f"resid_local_mean_{int(s)}mm_max_mm"] = 0.0
            continue
        sm, nv = _window_sums(D, w), _window_sums(dom, w)
        ok = nv >= MIN_WINDOW_VALID * w * w
        out[f"resid_local_mean_{int(s)}mm_max_mm"] = _round((sm[ok] / nv[ok]).max()) if ok.any() else 0.0
    ang = np.zeros(dom.shape)
    ang[dom] = _angle_deg(cand["normal"][dom].astype(np.float64), src["normal"][dom].astype(np.float64))
    flag = _median3((dom & (ang > FLIP_ANGLE_DEG)).astype(np.float64)) > 0.5               # the same 3x3 majority despeckle: single pixels and one-pixel chains are raster noise
    flag = disc_open(flag, max(1, int(round(OPEN_RADIUS_MM / px_mm))))                       # and the same support rule: narrower than 6 mm is an edge / thin structure, not a flipped patch
    out["resid_flip_normal_component_mm2"] = _round(_largest_component_mm2(flag, px_mm, MIN_FLIP_COMPONENT_MM2))
    return out
