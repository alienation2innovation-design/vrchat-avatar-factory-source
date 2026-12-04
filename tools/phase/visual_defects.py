"""Detectors for the defects Gary SEES on the trousers (shelf, pinch, bulge ledge), measured on the garment's own outline over the WHOLE transition from the billow to the rim (2026-10-24).

Why a second family beside T10/T11: T11 gates the slope of the garment's excess OVER a reference (fmax(.., 0)) and stopped at z 0.80, so it could not see an abrupt NARROWING (the garment dropping below the reference)
and it missed the 24 mm cinch at z 0.80-0.815 on f4 (slope -1.87).  These look at the garment's own half-extent profile w(z) in each plan direction (L +x, R -x, F -y, B +y):

  shelf   |dw/dz| > SHELF_SLOPE over a 10 mm step anywhere in [z_lo, z_hi], EITHER sign (a ledge out or a cinch in).  The intended design is not skinny: the limit is the repo's proposed 0.62, far above the B2 sheet's own
          slope (<= 0.3) and above the hugging body's (0.25 at the waist); a smooth balloon never reaches it, a step always does.
  pinch   w(z) dips at least PINCH_MM INSIDE the straight line between w(z - PINCH_WINDOW_M) and w(z + PINCH_WINDOW_M) (an hourglass, also on a flank that narrows monotonically).
  ledge   above z_ledge_lo, w(z) bulges at least LEDGE_MM OUTSIDE that line (the old hoop: a bulge that is not the billow; below z_ledge_lo the hip is the intended volume and is bounded by T14).
`exclude_xy` (the tail root in plan) removes the faces of the tail-port zone from the outline: the port is a different owned feature and is judged by its own checks.  The z range is derived from the garment's rim, never from a writer parameter.  No raw source or sheet is read: the outline of the final bytes is judged against a slope bound, so a writer cannot move the region that decides
its own acceptance.  An unsectioned height inside the range is UNMEASURED, never a pass.  These do not replace T14 (the sheet profile bounds the volume from above and below)."""
from __future__ import annotations

import numpy as np

from tools.phase import silhouette as SIL

SHELF_SLOPE = 0.62
PINCH_MM = 10.0
LEDGE_MM = 12.0
PINCH_WINDOW_M = 0.06
LEDGE_Z_LO = 0.80
PINCH_Z_LO = 0.74                # below this the hip is the intended volume (the sheet's hip maximum is near z 0.65): a chord test there would call the billow a pinch; the slope test and T14 govern it
Z_LO = 0.55
STEP_M = 0.005
SMOOTH_M = 0.010                 # the slope is read over this height (the 10 mm steps of T11)
DIRS = ("L", "R", "F", "B")
BODY_SLOPE_MARGIN = 0.15        # a garment may follow the body's own slope (the thigh front reaches 0.8-0.9) and at most this much steeper
EXCLUDE_R_M = 0.09              # the tail passes through the body here: faces of the tail-port zone are judged by the opening checks, not by the outline (the body itself bulges at the tail root)


def _dirs(ext):
    return {"L": ext["xmax"], "R": -ext["xmin"], "F": -ext["ymin"], "B": ext["ymax"]}


def outline_profile(V, F, z_hi, z_lo=Z_LO, step=STEP_M):
    zs = np.round(np.arange(z_lo, z_hi + 1e-9, step), 4)
    ext = SIL.slice_extents(np.asarray(V, float), np.asarray(F, np.int64), zs)
    return zs, _dirs(ext)


def _chord_deviation(w, step, window_m):
    """Signed deviation (mm) of w(z) from the straight line between w(z - window) and w(z + window): + = bulging outward of the chord, - = dipping inward.  Works on a monotone profile (a pinch or a hoop
    on a narrowing flank is not a local extremum there, it is a departure from the chord)."""
    k = max(1, int(round(window_m / step)))
    out = np.full(len(w), np.nan)
    for i in range(k, len(w) - k):
        a, c, b = w[i - k], w[i], w[i + k]
        if np.isfinite([a, b, c]).all():
            out[i] = c - (a + b) / 2.0
    return out


def transition_defects(V, F, rim_z_min, shelf_slope=SHELF_SLOPE, z_lo=Z_LO, rim_margin_m=0.005, ledge_z_lo=LEDGE_Z_LO, exclude_xy=None, exclude_r_m=EXCLUDE_R_M, body=None, body_slope_margin=BODY_SLOPE_MARGIN):
    """Shelf, pinch and ledge over [z_lo, rim_z_min - margin].  Returns one record: pass, status, and per direction the worst slope (signed, with its height), pinches and ledges (height, depth in mm)."""
    z_hi = float(rim_z_min) - rim_margin_m
    if z_hi <= z_lo + 0.05:
        return {"pass": False, "status": "UNMEASURED", "problem": "the rim (%.3f) leaves no transition range above z %.2f" % (rim_z_min, z_lo)}
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    if exclude_xy is not None:
        c = V[F][:, :, :2].mean(1)
        F = F[np.hypot(c[:, 0] - exclude_xy[0], c[:, 1] - exclude_xy[1]) > exclude_r_m]
    zs, W = outline_profile(V, F, z_hi, z_lo)
    miss = [float(z) for i, z in enumerate(zs) if not all(np.isfinite(W[k][i]) for k in DIRS)]
    h = max(1, int(round(SMOOTH_M / STEP_M)))
    # the body's own outline (the dressed parts: thighs, lower legs, torso; never arms or tail): the garment is judged beyond what the anatomy itself does
    Wb = None
    if body is not None:
        BV, BF, keep = body
        BV, BF = np.asarray(BV, float), np.asarray(BF, np.int64)
        bf = BF[np.asarray(keep)[BF].all(1)]
        if exclude_xy is not None:
            bc = BV[bf][:, :, :2].mean(1)
            bf = bf[np.hypot(bc[:, 0] - exclude_xy[0], bc[:, 1] - exclude_xy[1]) > exclude_r_m]
        Wb = outline_profile(BV, bf, z_hi, z_lo)[1]
    per, bad_slope, bad_pinch, bad_ledge = {}, [], [], []
    for k in DIRS:
        w = W[k] * 1000.0
        sl = (w[h:] - w[:-h]) / (h * STEP_M * 1000.0)                 # mm of half-extent per mm of height, signed (+ widening upward)
        if Wb is not None:
            wb = Wb[k] * 1000.0
            slb = (wb[h:] - wb[:-h]) / (h * STEP_M * 1000.0)
            lim = np.fmax(shelf_slope, np.where(np.isfinite(slb), np.abs(slb), 0.0) + body_slope_margin)
        else:
            lim = np.full(len(sl), shelf_slope)
        zmid = (zs[h:] + zs[:-h]) / 2
        okv = np.isfinite(sl)
        worst_i = int(np.nanargmax(np.abs(np.where(okv, sl, 0.0)))) if okv.any() else None
        dev = _chord_deviation(W[k] * 1000.0, STEP_M, PINCH_WINDOW_M)
        if Wb is not None:
            devb = _chord_deviation(Wb[k] * 1000.0, STEP_M, PINCH_WINDOW_M)
            dev = dev - np.where(np.isfinite(devb), devb, 0.0)                 # beyond the anatomy's own concavity / convexity
        pin = [(float(zs[i]), float(-dev[i])) for i in np.where(np.isfinite(dev) & (-dev >= PINCH_MM) & (zs >= PINCH_Z_LO))[0]]
        led = [(float(zs[i]), float(dev[i])) for i in np.where(np.isfinite(dev) & (dev >= LEDGE_MM) & (zs >= ledge_z_lo))[0]]
        over = [(float(zmid[i]), float(sl[i])) for i in np.where(okv & (np.abs(sl) > lim))[0]]
        per[k] = {"max_abs_slope": float(abs(sl[worst_i])) if worst_i is not None else None, "worst_signed_slope": float(sl[worst_i]) if worst_i is not None else None,
                  "worst_z": float(zmid[worst_i]) if worst_i is not None else None, "heights_over_limit": len(over), "pinches": pin, "ledges": led}
        bad_slope += [(k, z, s) for z, s in over]
        bad_pinch += [(k, z, d) for z, d in pin]
        bad_ledge += [(k, z, d) for z, d in led]
    ok = bool(not miss and not bad_slope and not bad_pinch and not bad_ledge)
    worst = max(((per[k]["max_abs_slope"] or 0.0, k, per[k]["worst_z"], per[k]["worst_signed_slope"]) for k in DIRS))
    return {"pass": ok, "status": ("PASS" if ok else "FAIL") if not miss else "UNMEASURED", "z_range": [float(zs[0]), float(zs[-1])], "slope_limit": shelf_slope, "max_abs_slope": worst[0], "worst_direction": worst[1],
            "worst_z": worst[2], "worst_signed_slope": worst[3], "shelf_heights": len(bad_slope), "pinches": len(bad_pinch), "ledges": len(bad_ledge), "per_direction": per, "unsectioned_heights": miss,
            "measure": "garment's own half-extent outline of the FINAL bytes, 10 mm slope in both signs, local minima (pinch) and maxima (ledge); z range from the rim"}
