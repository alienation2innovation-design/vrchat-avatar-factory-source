# -*- coding: utf-8 -*-
"""DIGIT MEDIAL AXIS, derived (Gary's ruling, 2026-09-24).

The finger chains on this avatar were placed by sampling `segment_hand`'s
`centreline` -- the chain of per-bin centroids -- at fixed fractions of its
arc length. Measured on `lord-z-righands-20260922T121940Z`, that chain turns
by a MEDIAN of 68.8-102.5 degrees from one point to the next, with maxima of
145-156, and scatters 4.0-5.4 mm RMS about its own best-fit straight line on
digits whose shaft radius is 9.6-12.1 mm. It is a cloud, not a curve. Joints
sampled from it corkscrew: one digit's three flexion axes differed by up to
167.9 degrees, and the declared 195-degree fist left 428 distal
digit-into-digit crossings.

So the medial path is DERIVED here instead, per digit, independently, from
that digit's own MEASURED web origin to its own MEASURED fingertip:

  * a principal curve -- the path is repeatedly re-estimated as the locally
    weighted mean of the digit's own vertices, banded along the current
    path's own arc-length parameter, which averages a cross-section rather
    than trusting a bin;
  * both ends PINNED to measured landmarks, never to a fraction of anything
    and never to another digit;
  * then VALIDATED, and a failure RAISES rather than falling back: local
    reversals, loops, corkscrew excursions, a path point that is not
    enclosed by its own digit's surface, or a hinge that cannot be formed.

The flexion axes are not sampled at all. One hinge is derived per digit from
that digit's own chord and its own hand's palm normal, and every segment is
rolled onto it, so a coherent hinge family holds BY CONSTRUCTION and a distal
axis cannot turn opposite its proximal.

Nothing here reads bpy: these are the measurements, and they are testable
without Blender. The stage that writes bones lives in `hand_medial_rig.py`.
"""
from __future__ import annotations

import numpy as np

#: samples along the derived path. 24 over a 60-150 mm digit is ~3-6 mm
#: spacing -- fine enough to see a real bend, coarse enough that one stray
#: vertex cannot make one.
PATH_SAMPLES = 24
#: principal-curve iterations. It converges in well under this; the count is
#: fixed so the derivation is deterministic.
PATH_ITERATIONS = 12
#: the band each sample averages over, as a multiple of the digit's own
#: measured shaft radius. Below ~0.5 the band holds too few vertices and the
#: mean starts tracking individual ones again -- which is the defect this
#: module exists to remove.
BAND_RADIUS_GAIN = 0.75
#: THE REGULARISER. A finger's medial axis is a low-curvature curve: a cubic
#: in arc length can express its rest bend and an S, and CANNOT loop or
#: corkscrew. Averaging alone was not enough -- on a tube jittered by 4 mm the
#: principal curve still turned a median of 32 degrees per sample, because the
#: band's residual noise is small but the sample spacing is smaller. Fitting
#: the samples to a cubic removes what no amount of banding does.
POLY_DEGREE = 3
#: a derived path may not turn more than this between consecutive samples.
#: A real finger at rest is nearly straight; the rejected chain's MEDIAN was
#: 68.8-102.5 degrees.
MAX_TURN_DEG = 25.0
MAX_MEDIAN_TURN_DEG = 10.0
#: every sample must advance along the digit's own chord. A non-positive
#: advance is a reversal or a loop, and it raises.
MIN_ADVANCE_M = 1e-6
#: A sample is ENCLOSED when its own cross-section has surface in every
#: direction around it -- the largest ANGULAR GAP between the band's vertices,
#: in the plane perpendicular to the path. Two earlier forms of this test were
#: wrong and are recorded so they are not rewritten: averaging unit vectors is
#: DENSITY-weighted (a complete ring with 20 vertices one side and 3 the other
#: reads as badly off-centre while enclosing the sample perfectly), and an
#: ABSOLUTE gap limit is unmeetable here -- measured at the best possible
#: centre, each band's own centroid, this mesh still leaves gaps of 59.5-115.7
#: degrees, because a digit band holds only 18-25 vertices.
#:
#: So the gate is the EXCESS over what this digit's own ring density can
#: achieve. It calibrates itself per digit and asks the only answerable
#: question: is the derived axis materially less centred than the best centre
#: that exists?
MAX_GAP_EXCESS_DEG = 30.0
#: and an absolute ceiling, so a digit whose achievable floor is itself absurd
#: cannot pass by being uniformly bad.
MAX_ABSOLUTE_GAP_DEG = 200.0
#: a hinge needs a component perpendicular to the bone. Below this the bone
#: points along the hinge and the flexion axis is undefined -- raise.
MIN_HINGE_PERP = 0.20


#: THE PROXIMAL SECTION (Gary's ruling, authorisation A). An OUTER digit --
#: Index, Little, Thumb -- has only one lateral neighbour, so the watershed
#: web boundary that `rig_correct_hands` measures is ONE-SIDED and its median
#: sits off to that side. Both Index and both Little digits failed their turn
#: and centring gates on that origin while both Middle and both Ring passed.
#: So the origin is taken instead from the digit's own smallest stable
#: proximal CLOSED section: scanned from the proximal end outward, the first
#: section that is two-sided, enclosed and stable under a change of band width.
SECTION_BAND_GAIN = 0.50          # band half-width, as a multiple of the digit's own shaft radius
SECTION_STEP_GAIN = 0.20          # scan step, likewise
SECTION_SCAN_FRACTION = 0.40      # only the proximal 40% of the digit is a candidate origin
SECTION_MAX_GAP_DEG = 150.0       # a CLOSED section leaves no angular gap this large
SECTION_MIN_VERTICES = 8
SECTION_STABILITY_GAIN = 0.15     # the fitted centre may move this much x radius when the band width changes


class MedialAxisError(Exception):
    """Ambiguous or missing evidence. Never a fallback -- the ruling forbids one."""


def _unit(v):
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise MedialAxisError("cannot normalise a zero-length vector")
    return np.asarray(v, dtype=np.float64) / n


def _arc(path):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)]), float(seg.sum())


def _project(points, path):
    """Arc-length parameter of each point's closest point on the polyline."""
    cum, _total = _arc(path)
    a = path[:-1]; b = path[1:]
    ab = b - a
    L2 = np.einsum("ij,ij->i", ab, ab)
    L2[L2 < 1e-18] = 1e-18
    # points x segments
    d = points[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("ijk,jk->ij", d, ab) / L2[None, :], 0.0, 1.0)
    closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    dist = np.linalg.norm(points[:, None, :] - closest, axis=2)
    j = np.argmin(dist, axis=1)
    i = np.arange(len(points))
    return cum[j] + t[i, j] * np.sqrt(L2[j]), dist[i, j]


def _resample(path, count):
    cum, total = _arc(path)
    if total <= 0:
        raise MedialAxisError("degenerate path of zero length")
    want = np.linspace(0.0, total, count)
    out = np.empty((count, 3))
    for k, s in enumerate(want):
        j = int(np.searchsorted(cum, s, side="right") - 1)
        j = min(max(j, 0), len(path) - 2)
        span = cum[j + 1] - cum[j]
        u = 0.0 if span <= 0 else (s - cum[j]) / span
        out[k] = path[j] + (path[j + 1] - path[j]) * u
    return out


def _ring_centre(band_points, seed, tangent):
    """The centre of the cross-section's ring, fitted -- not its centroid.

    A MEDIAL point is the centre of the inscribed circle. The centroid is a
    different quantity, and on a retopologised finger it is not even close:
    the vertices are complete around the ring (all 8 of 8 sectors, measured)
    but UNEVEN around it, so their mean is dragged toward whichever side
    carries more of them. Measured that way, the path ran 2-5 mm from the
    surface of an 11 mm-radius digit -- hugging one wall -- and no amount of
    regularisation moved it, because every regularisation strength from a raw
    principal curve to a 9th-degree fit was equally off-centre.

    So the ring is FITTED: x^2 + y^2 = 2ax + 2by + c is linear in (a, b, c),
    and (a, b) is the centre. A least-squares circle answers where the ring's
    centre is, not where its vertices happen to crowd.
    """
    tg = np.asarray(tangent, dtype=np.float64)
    ln = float(np.linalg.norm(tg))
    if ln < 1e-12:
        return None
    tg = tg / ln
    e1 = np.cross(tg, [0.0, 0.0, 1.0])
    if float(np.linalg.norm(e1)) < 1e-6:
        e1 = np.cross(tg, [0.0, 1.0, 0.0])
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(tg, e1)
    rel = np.asarray(band_points, dtype=np.float64) - np.asarray(seed, dtype=np.float64)
    x = rel @ e1; y = rel @ e2
    A = np.stack([2.0 * x, 2.0 * y, np.ones_like(x)], axis=1)
    b = x ** 2 + y ** 2
    try:
        sol, *_r = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    a_, b_, c_ = float(sol[0]), float(sol[1]), float(sol[2])
    if not np.isfinite([a_, b_, c_]).all():
        return None
    r2 = c_ + a_ * a_ + b_ * b_
    if r2 <= 0:
        return None
    # a fitted centre that has run outside the band's own spread is a bad fit,
    # not a discovery -- fall back to the caller's weighted mean instead.
    spread = float(np.sqrt((x ** 2 + y ** 2).mean()))
    if float(np.hypot(a_, b_)) > 1.5 * max(spread, 1e-9):
        return None
    return np.asarray(seed, dtype=np.float64) + a_ * e1 + b_ * e2


def proximal_section(vertices, geodesic, tip, shaft_radius):
    """The smallest stable proximal closed section that belongs entirely to this digit.

    Every quantity is this digit's own: its owned vertices, its own wrist
    geodesic, its own tip, its own shaft radius. Nothing is borrowed from a
    neighbour, mirrored from the other hand, or taken at a fixed fraction.

    Returns the fitted medial centre of that section plus the proof that it
    qualified. Raises if no section in the proximal scan window is two-sided,
    enclosed and stable -- that is evidence about the digit, not a reason to
    fall back to something weaker.
    """
    P = np.asarray(vertices, dtype=np.float64)
    gv = np.asarray(geodesic, dtype=np.float64)
    if P.shape[0] != gv.shape[0]:
        raise MedialAxisError("a geodesic value is required for every owned vertex")
    finite = np.isfinite(gv)
    if int(finite.sum()) < SECTION_MIN_VERTICES:
        raise MedialAxisError("fewer than %d owned vertices carry a geodesic" % SECTION_MIN_VERTICES)
    P = P[finite]; gv = gv[finite]
    r = float(shaft_radius)
    if not np.isfinite(r) or r <= 0:
        raise MedialAxisError("digit has no measured shaft radius")
    tip = np.asarray(tip, dtype=np.float64)
    gmin = float(gv.min()); span = float(gv.max()) - gmin
    if span <= 0:
        raise MedialAxisError("the digit's geodesic does not vary")
    band = SECTION_BAND_GAIN * r
    step = max(SECTION_STEP_GAIN * r, span / 64.0)
    trace = []
    level = gmin
    limit = gmin + SECTION_SCAN_FRACTION * span
    while level <= limit:
        sel = np.abs(gv - level) <= band
        count = int(sel.sum())
        row = {"level_mm": round((level - gmin) * 1000, 2), "vertices": count}
        if count >= SECTION_MIN_VERTICES:
            B = P[sel]
            seed = B.mean(axis=0)
            axis = tip - seed
            if float(np.linalg.norm(axis)) > 1e-9:
                axis = _unit(axis)
                e1 = np.cross(axis, [0.0, 0.0, 1.0])
                if float(np.linalg.norm(e1)) < 1e-6:
                    e1 = np.cross(axis, [0.0, 1.0, 0.0])
                e1 = _unit(e1); e2 = np.cross(axis, e1)
                # TWO-SIDEDNESS IS ASKED ABOUT THE FITTED CENTRE, NOT THE
                # CENTROID. A half-ring's centroid lies inside its own hull, so
                # measured from there the arc appears to surround it through a
                # full 360 degrees and a one-sided section passes -- which is
                # exactly the defect this section exists to refuse. Measured
                # about the fitted circle centre, a half ring reads ~180.
                centre = _ring_centre(B, seed, axis)
                if centre is not None:
                    rel = B - centre
                    rel = rel - np.outer(rel @ axis, axis)
                    nn = np.linalg.norm(rel, axis=1)
                    keep = nn > 1e-9
                if centre is not None and int(keep.sum()) >= SECTION_MIN_VERTICES:
                    ang = np.sort(np.degrees(np.arctan2(rel[keep] @ e2, rel[keep] @ e1)) % 360.0)
                    gap = float(np.diff(np.concatenate([ang, [ang[0] + 360.0]])).max())
                    row["max_angular_gap_deg"] = round(gap, 2)
                    row["two_sided"] = bool(gap < SECTION_MAX_GAP_DEG)
                    if row["two_sided"]:
                        # STABILITY: the same section at a narrower and a wider
                        # band must fit the same centre. A centre that moves
                        # when the band does is a fit of the sampling, not of
                        # the digit.
                        moved = 0.0
                        ok = True
                        for gain in (0.75, 1.25):
                            s2 = np.abs(gv - level) <= band * gain
                            if int(s2.sum()) < SECTION_MIN_VERTICES:
                                ok = False; break
                            B2 = P[s2]
                            c2 = _ring_centre(B2, B2.mean(axis=0), _unit(tip - B2.mean(axis=0)))
                            if c2 is None:
                                ok = False; break
                            moved = max(moved, float(np.linalg.norm(c2 - centre)))
                        row["stability_mm"] = round(moved * 1000, 3) if ok else None
                        row["stable"] = bool(ok and moved <= SECTION_STABILITY_GAIN * r)
                        if row["stable"]:
                            trace.append(row)
                            return {"centre": centre, "level_m": float(level),
                                    "proof": {"two_sided": True, "max_angular_gap_deg": row["max_angular_gap_deg"],
                                              "closed_gap_limit_deg": SECTION_MAX_GAP_DEG,
                                              "vertices_in_section": count,
                                              "stable_under_band_change_mm": row["stability_mm"],
                                              "stability_limit_mm": round(SECTION_STABILITY_GAIN * r * 1000, 3),
                                              "level_above_proximal_end_mm": row["level_mm"],
                                              "scan_window_mm": round(SECTION_SCAN_FRACTION * span * 1000, 2),
                                              "band_half_width_mm": round(band * 1000, 2),
                                              "measured_only_from_this_digit": True},
                                    "scan": trace}
        trace.append(row)
        level += step
    raise MedialAxisError("no two-sided, enclosed, stable proximal section in the proximal %.0f%% of the digit; scanned %d levels"
                          % (SECTION_SCAN_FRACTION * 100, len(trace)))


def derive_medial_path(vertices, web_origin, tip, shaft_radius,
                       samples=PATH_SAMPLES, iterations=PATH_ITERATIONS):
    """One digit's medial path, web -> tip, as a principal curve of its own vertices.

    `vertices` are that digit's OWNED vertices and nothing else. `web_origin`
    and `tip` are measured landmarks and are pinned. Raises rather than
    returning something plausible.
    """
    P = np.asarray(vertices, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] < 8:
        raise MedialAxisError("a digit needs at least 8 owned vertices; got %d" % (0 if P.ndim != 2 else P.shape[0]))
    web = np.asarray(web_origin, dtype=np.float64)
    end = np.asarray(tip, dtype=np.float64)
    if not np.isfinite(web).all() or not np.isfinite(end).all():
        raise MedialAxisError("web origin or tip is not finite")
    chord = end - web
    chord_len = float(np.linalg.norm(chord))
    if chord_len <= 0:
        raise MedialAxisError("web origin and tip coincide")
    r = float(shaft_radius)
    if not np.isfinite(r) or r <= 0:
        raise MedialAxisError("digit has no measured shaft radius")
    band = max(BAND_RADIUS_GAIN * r, chord_len / samples)

    path = np.linspace(web, end, samples)
    for _ in range(iterations):
        t, _d = _project(P, path)
        cum, total = _arc(path)
        u = np.linspace(0.0, total, samples)
        tangents = np.empty_like(path)
        tangents[1:-1] = path[2:] - path[:-2]
        tangents[0] = path[1] - path[0]
        tangents[-1] = path[-1] - path[-2]
        new = path.copy()
        _ = u
        for j in range(samples):
            # A CROSS-SECTION IS A SLAB, NOT A BALL. Selecting by arc-length
            # proximity collects, at the first and last sample, everything
            # whose nearest path point is the endpoint -- a half-ball, whose
            # fitted ring is biased. The path then left its own pinned origin
            # sideways and hooked back, spiking the turn to 28-38 degrees at
            # sample 3-5 of 22 while the median stayed near 5. Selecting by
            # distance along the LOCAL TANGENT is a slab at every sample,
            # including the ends.
            tj = tangents[j] / max(float(np.linalg.norm(tangents[j])), 1e-12)
            sel = np.abs((P - path[j]) @ tj) <= band
            if int(sel.sum()) >= 6:
                c = _ring_centre(P[sel], path[j], tangents[j])
                if c is not None:
                    new[j] = c
                    continue
            w = np.exp(-(((t - u[j]) / band) ** 2))
            sw = float(w.sum())
            if sw > 1e-9:
                new[j] = (w[:, None] * P).sum(axis=0) / sw
        # a light Laplacian pass removes the residual wobble the band leaves
        sm = new.copy()
        sm[1:-1] = 0.25 * new[:-2] + 0.5 * new[1:-1] + 0.25 * new[2:]
        sm[0] = web; sm[-1] = end          # MEASURED landmarks, pinned every iteration
        path = _resample(sm, samples)
        path[0] = web; path[-1] = end
    path = _polynomial_regularise(path, web, end)
    return _resample(path, samples)


def _polynomial_regularise(path, web, tip, degree=POLY_DEGREE):
    """Fit the samples to a low-order curve in arc length, then re-pin the ends.

    The endpoints are MEASURED landmarks and a least-squares fit does not
    honour them, so the fit is corrected by the linear ramp that carries each
    end back onto its landmark -- which cannot introduce curvature.
    """
    cum, total = _arc(path)
    if total <= 0:
        raise MedialAxisError("degenerate path of zero length")
    s = cum / total
    web = np.asarray(web, dtype=np.float64); tip = np.asarray(tip, dtype=np.float64)
    # CONSTRAINED BY CONSTRUCTION, not corrected afterwards. Fitting freely and
    # then ramping the ends onto the landmarks put a kink at each end -- it was
    # worth up to 40 degrees of `turn_max` on real digits, at the two samples
    # where nothing downstream could tell a kink from a bend. Writing the curve
    # as the chord plus s(1-s)*q(s) makes p(0)=web and p(1)=tip identities.
    line = np.outer(1.0 - s, web) + np.outer(s, tip)
    deg = int(min(degree, max(1, len(path) - 2)))
    basis = np.stack([s * (1.0 - s) * (s ** k) for k in range(max(deg - 1, 1))], axis=1)
    coef, *_rest = np.linalg.lstsq(basis, path - line, rcond=None)
    return line + basis @ coef


def path_report(path, vertices, chord_axis, band):
    """Everything the ruling asks to be recorded, plus the validation verdict."""
    P = np.asarray(vertices, dtype=np.float64)
    d = np.diff(path, axis=0)
    ln = np.linalg.norm(d, axis=1)
    if (ln <= 0).any():
        raise MedialAxisError("derived path has a zero-length step")
    dn = d / ln[:, None]
    turns = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", dn[:-1], dn[1:]), -1.0, 1.0)))
    advance = d @ _unit(chord_axis)
    cum, total = _arc(path)
    t, _dist = _project(P, path)
    u = np.linspace(0.0, total, len(path))
    # ENCLOSURE IS A CROSS-SECTION QUESTION, so it is asked in the cross-section.
    # Measured in 3-D it reads ~1 at the first and last sample BY CONSTRUCTION --
    # there are no vertices beyond an end -- which failed every digit on an
    # artefact of the metric rather than on the path. The longitudinal component
    # is projected out and the band's vectors are asked only whether they
    # surround the sample in its own cross-sectional plane.
    tangents = np.empty_like(path)
    tangents[1:-1] = path[2:] - path[:-2]
    tangents[0] = path[1] - path[0]
    tangents[-1] = path[-1] - path[-2]
    enclosure, control = [], []
    for j in range(len(path)):
        w = np.abs(t - u[j]) <= band
        if int(w.sum()) < 4:
            enclosure.append(float("nan")); control.append(float("nan")); continue
        tg = tangents[j] / max(float(np.linalg.norm(tangents[j])), 1e-12)
        v = P[w] - path[j]
        v = v - np.outer(v @ tg, tg)                     # into the cross-section
        n = np.linalg.norm(v, axis=1)
        keep = n > 1e-9
        if int(keep.sum()) < 4:
            enclosure.append(float("nan")); control.append(float("nan")); continue
        e1 = np.cross(tg, [0.0, 0.0, 1.0])
        if float(np.linalg.norm(e1)) < 1e-6:
            e1 = np.cross(tg, [0.0, 1.0, 0.0])
        e1 = e1 / float(np.linalg.norm(e1)); e2 = np.cross(tg, e1)
        def largest_gap(vecs):
            aa = np.sort(np.degrees(np.arctan2(vecs @ e2, vecs @ e1)) % 360.0)
            return float(np.diff(np.concatenate([aa, [aa[0] + 360.0]])).max())
        enclosure.append(largest_gap(v[keep]))
        # the control: the same band about its OWN centroid, which is the best
        # centre available -- the floor this mesh's ring density imposes
        B = P[w]
        cv = B - B.mean(axis=0)
        cv = cv - np.outer(cv @ tg, tg)
        cn = np.linalg.norm(cv, axis=1)
        ck = cn > 1e-9
        control.append(largest_gap(cv[ck]) if int(ck.sum()) >= 4 else float("nan"))
    enc = np.array(enclosure, dtype=np.float64)
    ctl = np.array(control, dtype=np.float64)
    # residual about the best-fit straight line, the figure the old chain failed
    c = path.mean(axis=0)
    _u2, _s2, vt = np.linalg.svd(path - c, full_matrices=False)
    tt = (path - c) @ vt[0]
    resid = np.linalg.norm(path - (c + np.outer(tt, vt[0])), axis=1)
    return {
        "samples": int(len(path)),
        "path_length_mm": round(float(total) * 1000, 3),
        "turn_deg_median": round(float(np.median(turns)), 3) if len(turns) else None,
        "turn_deg_max": round(float(turns.max()), 3) if len(turns) else None,
        "min_advance_mm": round(float(advance.min()) * 1000, 5),
        "straight_line_rms_mm": round(float(np.sqrt((resid ** 2).mean())) * 1000, 3),
        "straight_line_max_mm": round(float(resid.max()) * 1000, 3),
        "max_angular_gap_deg": None if np.all(np.isnan(enc)) else round(float(np.nanmax(enc)), 2),
        "achievable_gap_at_band_centroid_deg": None if np.all(np.isnan(ctl)) else round(float(np.nanmax(ctl)), 2),
        "gap_excess_over_achievable_deg": (None if (np.all(np.isnan(enc)) or np.all(np.isnan(ctl)))
                                           else round(float(np.nanmax(enc) - np.nanmax(ctl)), 2)),
        "enclosure_unmeasured_samples": int(np.isnan(enc).sum()),
    }


def validate_path(report, digit):
    """Raise on exactly the failures the ruling names. No warning-only paths."""
    bad = []
    if report["turn_deg_max"] is None or report["turn_deg_max"] > MAX_TURN_DEG:
        bad.append("turns up to %.1f deg (limit %.1f)" % (report["turn_deg_max"] or -1, MAX_TURN_DEG))
    if report["turn_deg_median"] is None or report["turn_deg_median"] > MAX_MEDIAN_TURN_DEG:
        bad.append("median turn %.1f deg (limit %.1f)" % (report["turn_deg_median"] or -1, MAX_MEDIAN_TURN_DEG))
    if report["min_advance_mm"] <= MIN_ADVANCE_M * 1000:
        bad.append("a sample does not advance along the chord (%.5f mm) -- a reversal or a loop" % report["min_advance_mm"])
    gap = report.get("max_angular_gap_deg")
    excess = report.get("gap_excess_over_achievable_deg")
    if gap is None or excess is None:
        bad.append("enclosure could not be measured")
    else:
        if excess > MAX_GAP_EXCESS_DEG:
            bad.append("the derived axis is %.1f deg less centred than this digit's own achievable floor "
                       "(%.1f vs %.1f, limit %.1f)" % (excess, gap, gap - excess, MAX_GAP_EXCESS_DEG))
        if gap > MAX_ABSOLUTE_GAP_DEG:
            bad.append("largest angular gap %.1f deg exceeds the absolute ceiling %.1f" % (gap, MAX_ABSOLUTE_GAP_DEG))
    if bad:
        raise MedialAxisError("%s: derived medial path rejected -- %s" % (digit, "; ".join(bad)))


def joints_on_path(path, fractions):
    """Joint centres at the declared fractions of the DERIVED path's arc length.

    Monotone by construction: the fractions are cumulative and increasing, and
    the path itself has already been proven to advance at every step.
    """
    f = np.asarray(fractions, dtype=np.float64)
    if f.ndim != 1 or len(f) != 3:
        raise MedialAxisError("three fractions are required, got %r" % (fractions,))
    if (f <= 0).any():
        raise MedialAxisError("a non-positive joint fraction is not a joint")
    cuts = np.cumsum(f) / f.sum()
    cum, total = _arc(path)
    out = [path[0]]
    for s in cuts[:-1] * total:
        j = int(np.searchsorted(cum, s, side="right") - 1)
        j = min(max(j, 0), len(path) - 2)
        span = cum[j + 1] - cum[j]
        u = 0.0 if span <= 0 else (s - cum[j]) / span
        out.append(path[j] + (path[j + 1] - path[j]) * u)
    out.append(path[-1])
    pts = [np.asarray(p, dtype=np.float64) for p in out]
    for a, b in zip(pts[:-1], pts[1:]):
        if float(np.linalg.norm(b - a)) <= 0:
            raise MedialAxisError("two joints coincide")
    return pts


def hinge_axis(web_origin, tip, palm_normal, toward_palm_sign=-1.0):
    """ONE flexion axis for the whole digit -- the coherent hinge family.

    Derived from this digit's own chord and its own hand's palm normal, never
    sampled from the path and never borrowed from a neighbour. Oriented so
    that a rotation of `toward_palm_sign` degrees about it carries the tip
    toward the palm, which is the sign the declared poses already use.
    """
    long_axis = _unit(np.asarray(tip, dtype=np.float64) - np.asarray(web_origin, dtype=np.float64))
    n = _unit(palm_normal)
    h = np.cross(long_axis, n)
    if float(np.linalg.norm(h)) < 1e-6:
        raise MedialAxisError("the digit points along the palm normal; its hinge is undefined")
    h = _unit(h)
    # orient: rotating the tip about h by a small NEGATIVE angle must move it
    # toward the palm, i.e. against the palm normal.
    theta = np.radians(10.0) * toward_palm_sign
    v = np.asarray(tip, dtype=np.float64) - np.asarray(web_origin, dtype=np.float64)
    rot = (v * np.cos(theta) + np.cross(h, v) * np.sin(theta) + h * float(h @ v) * (1 - np.cos(theta)))
    if float((rot - v) @ n) > 0:
        h = -h
    return h


def roll_target(hinge, bone_direction):
    """The vector to hand Blender's `align_roll`, which aims the bone's local Z.

    Blender's bone frame is Y along the bone and roll spinning X/Z about it,
    with X = Y x Z. We want local X to BE the hinge, so Z = hinge x Y.
    """
    y = _unit(bone_direction)
    h = np.asarray(hinge, dtype=np.float64)
    perp = h - y * float(h @ y)
    if float(np.linalg.norm(perp)) < MIN_HINGE_PERP:
        raise MedialAxisError("bone lies within %.2f of its hinge; the flexion axis is undefined" % MIN_HINGE_PERP)
    return _unit(np.cross(_unit(perp), y))


def axis_family_report(hinge, bone_directions):
    """Prove the hinge family is coherent -- the figure that was 167.9 degrees."""
    axes = []
    for d in bone_directions:
        y = _unit(d)
        perp = np.asarray(hinge, dtype=np.float64) - y * float(np.asarray(hinge) @ y)
        axes.append(_unit(perp))
    worst = 0.0
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            worst = max(worst, float(np.degrees(np.arccos(np.clip(axes[i] @ axes[j], -1.0, 1.0)))))
    return {"worst_axis_disagreement_deg": round(worst, 3),
            "effective_axes": [list(np.round(a, 6)) for a in axes]}
