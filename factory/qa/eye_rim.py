"""Host-side gates for the Relay eye rim mapping (pure numpy; judges, never authors).

Every function returns a list of problem strings (empty = PASS), the same
convention as `factory/qa/wrist_span.py`.  `measure_eye` returns the numbers the
gates judge so a report can show them next to the verdict.

The gates deliberately recompute their evidence from the CONTOUR and the packed
colour evidence masks (paint / aperture / lash).  A contour that merely equals
its own aperture mask would pass the area gates trivially; the enclosure and lash
gates therefore use the raw colour-class `paint` mask and the dark-line `lash`
mask, which are independent of the smoothing and column-fill that built the rim.

None of this proves the eye looks right: that remains Gary's visual judgement.
"""
from __future__ import annotations

import base64
import math
import zlib

import numpy as np

SCHEMA = "af-relay-eye-mapping/1"

# documented bounds
MIN_CONTOUR_SAMPLES = 64
MAX_GAP_OVER_MEDIAN = 3.0           # disconnected / open contour
MONOTONE_BACKTRACK_FRACTION = 0.01  # of the canthus-to-canthus span
MAX_TURN_DEG = 50.0                 # per 33-sample vertex; real painted rims reach ~37, sawtooth outlines exceed 90
MAX_TURN_JUMP_DEG = 45.0            # vertex-to-vertex change of turning angle (corrugation); real rims <=33
MAX_PAINT_OUTSIDE_FRACTION = 0.02   # painted sclera/iris pixels left outside the rim
AREA_RATIO_RANGE = (0.90, 1.06)     # rim area / painted aperture area
MAX_EXPOSED_FRACTION = 0.04         # rim interior that is not aperture
MAX_LASH_INSIDE_FRACTION = 0.06     # dark lash/brow pixels inside the rim / rim area (a rim that takes in the lash band is >0.5)
MIRROR_TOL_M = 5e-5                 # sides closer than this after mirroring are the same data
CLOSED_SEAM_GAP_M = 2e-4
CLOSED_SEAM_CORRUGATION = 0.15      # max |third difference| / mean segment length
REQUIRED_EYE_KEYS = ("classification", "frame", "chart", "contour", "upper", "lower", "inner_canthus", "outer_canthus", "evidence", "provenance")


# ------------------------------------------------------------------ masks

def pack_mask(mask):
    a = np.asarray(mask, bool)
    return {"shape": list(a.shape), "encoding": "zlib-base64-packbits-row-major",
            "data": base64.b64encode(zlib.compress(np.packbits(a.ravel()).tobytes(), 9)).decode("ascii")}


def unpack_mask(d):
    n = int(np.prod(d["shape"]))
    bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(d["data"])), np.uint8))[:n]
    return bits.reshape(d["shape"]).astype(bool)


def rasterize_polygon(poly_xy, chart):
    """Even-odd fill of a closed eye-local polygon on the chart pixel grid (pixel centres)."""
    n, half, res = chart["n"], chart["half_m"], chart["res_m"]
    p = (np.asarray(poly_xy, float) + half) / res - 0.5
    x0, y0 = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    out = np.zeros((n, n), bool)
    rows = np.arange(n)
    for r in range(max(int(math.floor(y0.min())), 0), min(int(math.ceil(y0.max())), n - 1) + 1):
        straddle = (y0 <= r) != (y1 <= r)
        if not straddle.any():
            continue
        t = (r - y0[straddle]) / (y1[straddle] - y0[straddle])
        xs = np.sort(x0[straddle] + t * (x1[straddle] - x0[straddle]))
        for a, b in zip(xs[0::2], xs[1::2]):
            lo, hi = int(math.ceil(a)), int(math.floor(b))
            if hi >= lo:
                out[r, max(lo, 0):min(hi, n - 1) + 1] = True
    return out


# ------------------------------------------------------------------ geometry

def segments_cross_count(poly, closed=True):
    """Number of properly crossing, non-adjacent segment pairs of a polyline."""
    p = np.asarray(poly, float)[:, :2]
    a = p[:-1] if not closed else p
    b = p[1:] if not closed else np.roll(p, -1, axis=0)
    n = len(a)

    def orient(u, v, w):
        return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])

    A, B = a[:, None, :], b[:, None, :]
    C, D = a[None, :, :], b[None, :, :]
    o1, o2, o3, o4 = orient(A, B, C), orient(A, B, D), orient(C, D, A), orient(C, D, B)
    cross = (o1 * o2 < 0) & (o3 * o4 < 0)
    i, j = np.indices((n, n))
    gap = np.abs(i - j)
    adjacent = (gap <= 1) | ((gap >= n - 1) if closed else False)
    return int(np.triu(cross & ~adjacent, 1).sum())


def turning_angles_deg(path):
    p = np.asarray(path, float)[:, :2]
    d = np.diff(p, axis=0)
    a = np.arctan2(d[:, 1], d[:, 0])
    t = np.diff(np.unwrap(a))
    return np.degrees(t)


def monotone_backtrack(path_xy, lat_sign):
    """Largest retreat (m) of the lateral coordinate along an inner->outer path."""
    t = lat_sign * np.asarray(path_xy, float)[:, 0]
    return float(np.max(np.maximum.accumulate(t) - t)), float(t.max() - t.min())


# ------------------------------------------------------------------ per-eye gates

def measure_eye(eye, side=None):
    m = {}
    c = np.asarray(eye["contour"]["xy"], float)
    up = np.asarray(eye["upper"]["xy"], float)
    lo = np.asarray(eye["lower"]["xy"], float)
    ls = eye["frame"]["lateral_sign"]
    m["contour_samples"] = int(len(c))
    ok = np.isfinite(c).all() and np.isfinite(up).all() and np.isfinite(lo).all()
    m["finite"] = bool(ok)
    if not ok or len(c) < 4:
        return m
    seg = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
    m["max_gap_over_median"] = float(seg.max() / max(np.median(seg), 1e-12))
    m["contour_self_crossings"] = segments_cross_count(c, True)
    loop = np.vstack([up, lo[::-1][1:-1]])
    m["upper_lower_loop_crossings"] = segments_cross_count(loop, True)
    for name, path in (("upper", up), ("lower", lo)):
        back, span = monotone_backtrack(path, ls)
        m[f"{name}_backtrack_mm"] = back * 1000
        m[f"{name}_span_mm"] = span * 1000
        m[f"{name}_backtrack_fraction"] = back / max(span, 1e-12)
        turn = turning_angles_deg(path)
        m[f"{name}_max_turn_deg"] = float(np.abs(turn).max())
        m[f"{name}_max_turn_jump_deg"] = float(np.abs(np.diff(turn)).max()) if len(turn) > 1 else 0.0
    m["shared_canthi_gap_mm"] = float(max(np.linalg.norm(up[0] - lo[0]), np.linalg.norm(up[-1] - lo[-1])) * 1000)
    m["upper_above_lower"] = bool(up[:, 1].mean() > lo[:, 1].mean())
    ev = eye.get("evidence") or {}
    if ev:
        chart = eye["chart"]
        inside = rasterize_polygon(c, chart)
        paint, ap, lash = (unpack_mask(ev[k]) for k in ("paint_mask", "aperture_mask", "lash_mask"))
        m["rim_area_px"] = int(inside.sum())
        m["paint_pixels"] = int(paint.sum())
        m["paint_outside_fraction"] = float((paint & ~inside).sum() / max(paint.sum(), 1))
        m["area_ratio_vs_aperture"] = float(inside.sum() / max(ap.sum(), 1))
        m["exposed_fraction"] = float((inside & ~ap).sum() / max(inside.sum(), 1))
        m["lash_inside_fraction"] = float((lash & inside).sum() / max(inside.sum(), 1))
        m["lash_pixels_inside"] = int((lash & inside).sum())
    p3 = np.asarray(eye["contour"]["xyz"], float)
    ctr = np.asarray(eye["frame"]["center"], float)
    m["max_distance_from_eye_centre_over_width"] = float(np.linalg.norm(p3 - ctr, axis=1).max() / eye["frame"]["width"])
    m["model_x_side_ok"] = bool(np.all(np.sign(p3[:, 0]) == math.copysign(1, ctr[0])))
    return m


def check_eye(eye, side):
    problems = []
    missing = [k for k in REQUIRED_EYE_KEYS if k not in eye]
    if missing:
        return [f"{side}: missing {missing}"]
    cls = eye["classification"].get("class")
    if cls != "IRREGULAR_PATCH" and cls != "TRUE_GEOMETRY":
        # TEXTURE_ONLY would need its own authored-from-nothing route; AMBIGUOUS refuses outright
        problems.append(f"{side}: classification {cls} refuses downstream rim authoring")
    m = measure_eye(eye, side)
    if not m.get("finite"):
        return problems + [f"{side}: non-finite contour/path samples"]
    if m["contour_samples"] < MIN_CONTOUR_SAMPLES:
        problems.append(f"{side}: contour has {m['contour_samples']} samples (< {MIN_CONTOUR_SAMPLES})")
    if m["max_gap_over_median"] > MAX_GAP_OVER_MEDIAN:
        problems.append(f"{side}: open/disconnected contour (max gap {m['max_gap_over_median']:.1f}x median)")
    if m["contour_self_crossings"]:
        problems.append(f"{side}: contour self-crosses ({m['contour_self_crossings']} crossings)")
    if m["upper_lower_loop_crossings"]:
        problems.append(f"{side}: upper/lower path loop self-crosses ({m['upper_lower_loop_crossings']})")
    if m["shared_canthi_gap_mm"] > 1e-3:
        problems.append(f"{side}: upper and lower paths do not share their canthi ({m['shared_canthi_gap_mm']:.3f} mm)")
    if not m["upper_above_lower"]:
        problems.append(f"{side}: upper path is not above lower path")
    for name in ("upper", "lower"):
        if m[f"{name}_backtrack_fraction"] > MONOTONE_BACKTRACK_FRACTION:
            problems.append(f"{side}: {name} path reverses direction inner->outer ({m[f'{name}_backtrack_mm']:.2f} mm backtrack, "
                            f"{100 * m[f'{name}_backtrack_fraction']:.1f}% of span)")
        if m[f"{name}_max_turn_deg"] > MAX_TURN_DEG:
            problems.append(f"{side}: {name} path turning {m[f'{name}_max_turn_deg']:.1f} deg > {MAX_TURN_DEG}")
        if m[f"{name}_max_turn_jump_deg"] > MAX_TURN_JUMP_DEG:
            problems.append(f"{side}: {name} path curvature jump {m[f'{name}_max_turn_jump_deg']:.1f} deg > {MAX_TURN_JUMP_DEG}")
    if "paint_outside_fraction" in m:
        if m["paint_outside_fraction"] > MAX_PAINT_OUTSIDE_FRACTION:
            problems.append(f"{side}: rim crosses painted sclera/iris ({100 * m['paint_outside_fraction']:.1f}% of painted pixels outside)")
        lo_, hi_ = AREA_RATIO_RANGE
        if not lo_ <= m["area_ratio_vs_aperture"] <= hi_:
            problems.append(f"{side}: rim area is {m['area_ratio_vs_aperture']:.3f}x the painted aperture (allowed {lo_}-{hi_})")
        if m["exposed_fraction"] > MAX_EXPOSED_FRACTION:
            problems.append(f"{side}: rim exposes non-aperture area ({100 * m['exposed_fraction']:.1f}% of its interior)")
        if m["lash_inside_fraction"] > MAX_LASH_INSIDE_FRACTION:
            problems.append(f"{side}: eyelash/brow pixels inside the rim ({100 * m['lash_inside_fraction']:.1f}% of its interior)")
    else:
        problems.append(f"{side}: no painted-eye evidence masks; enclosure/lash gates cannot run")
    if m["max_distance_from_eye_centre_over_width"] > 2.5:
        problems.append(f"{side}: contour lies {m['max_distance_from_eye_centre_over_width']:.1f} eye widths from its own eye (borrowed?)")
    if not m["model_x_side_ok"]:
        problems.append(f"{side}: contour points on the wrong side of the model midline")
    return problems


def _norm_lat(eye):
    ls = eye["frame"]["lateral_sign"]
    pts = np.asarray(eye["upper"]["xy"], float).copy()
    pts[:, 0] *= ls
    return pts


def check_bilateral(left, right):
    problems = []
    a, b = _norm_lat(left), _norm_lat(right)
    if a.shape == b.shape:
        d = np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))
        if d < MIRROR_TOL_M:
            problems.append(f"left/right upper paths are identical in eye-local coordinates (rms {d * 1e6:.1f} um): mirrored or borrowed")
        xa = np.asarray(left["upper"]["xyz"], float)
        xb = np.asarray(right["upper"]["xyz"], float) * np.array([-1, 1, 1])
        dm = np.sqrt(np.mean(np.sum((xa - xb) ** 2, axis=1)))
        if dm < MIRROR_TOL_M:
            problems.append(f"right upper path is the mirror of the left in model space (rms {dm * 1e6:.1f} um): borrowed")
    fa = set(left["contour"]["face"])
    fb = set(right["contour"]["face"])
    if fa & fb:
        problems.append(f"left and right contours share {len(fa & fb)} surface faces")
    return problems


def check_mapping(mapping):
    """Full gate over an `af-relay-eye-mapping/1` document."""
    problems = []
    if mapping.get("schema") != SCHEMA:
        return ["unsupported eye mapping schema"]
    eyes = mapping.get("eyes") or {}
    if set(eyes) != {"left", "right"}:
        return ["both left and right eye mappings required (non-bilateral)"]
    for side in ("left", "right"):
        problems += check_eye(eyes[side], side)
    if not problems or all("missing" not in p for p in problems):
        try:
            problems += check_bilateral(eyes["left"], eyes["right"])
        except (KeyError, ValueError) as ex:
            problems.append(f"bilateral comparison failed: {ex}")
    return problems


def eye_report(mapping):
    out = {}
    for side, eye in (mapping.get("eyes") or {}).items():
        out[side] = {"measurements": measure_eye(eye, side), "problems": check_eye(eye, side)}
    return out


# ------------------------------------------------------------------ closed seam (Blink 100%)

def _third_diff_ratio(p):
    p = np.asarray(p, float)
    if len(p) < 4:
        return 0.0
    d3 = np.diff(p, n=3, axis=0)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1).mean()
    return float(np.linalg.norm(d3, axis=1).max() / max(seg, 1e-12))


def check_closed_seam(upper_path, lower_path_at_100pct, *, gap_tol=CLOSED_SEAM_GAP_M, corrugation_tol=CLOSED_SEAM_CORRUGATION):
    """Blink at 100%: upper and lower rims must form ONE smooth shared seam.

    Both arguments are (N,3) positions of the 33 columns.  PASS needs the two
    rims to coincide within `gap_tol` metres at every column and neither rim nor
    the seam midline to be corrugated (third difference relative to segment length).
    """
    u = np.asarray(upper_path, float)
    l = np.asarray(lower_path_at_100pct, float)
    if u.shape != l.shape or u.ndim != 2 or u.shape[1] != 3 or len(u) < 5:
        return ["closed seam: upper and lower paths must be matching (N,3) arrays"]
    if not (np.isfinite(u).all() and np.isfinite(l).all()):
        return ["closed seam: non-finite positions"]
    problems = []
    gap = np.linalg.norm(u - l, axis=1)
    if gap.max() > gap_tol:
        problems.append(f"closed seam: rims differ by {gap.max() * 1000:.3f} mm at column {int(gap.argmax())} (> {gap_tol * 1000:.3f} mm)")
    mid = (u + l) / 2
    for name, p in (("upper", u), ("lower", l), ("seam midline", mid)):
        r = _third_diff_ratio(p)
        if r > corrugation_tol:
            problems.append(f"closed seam: {name} corrugated (third difference {r:.2f} x segment length > {corrugation_tol})")
    return problems
