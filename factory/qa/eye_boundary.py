"""Gates for the Relay painted-eye boundary (pure functions returning problem lists).

THE ORACLE IS NOT THE GENERATOR.  Every metric below is computed from the
VERIFIER segmentation (`relay_eye_boundary.verifier_segment`: HSV cone space,
median filter, k-means, centroid-named clusters, different pupil and apex rules)
and never from the generator's own classes, landmarks or curves.  `check_independent`
refuses a verifier that is the generator (same method / feature space / seeds /
class map).

All geometry here is LOCAL eye-frame metres (x along the eye axis, y up), on the
ORIGINAL source surface.  Thresholds are physical, fixed in advance and exported
in `THRESHOLDS`; they are not tuned to any result.

REASONING FOR THE NUMBERS
  texel      ~0.5 mm on the face (original 4096 atlas; measured per sample).
  edge       a painted edge here is anti-aliased over ~1 texel, so the position
             of an iso-level is uncertain by about +-0.5 texel = +-0.25 mm per
             method; two independent methods may differ by about 0.5 mm.
  boundary   median <= 0.35 mm (0.7 texel), p95 <= 0.6 mm, max <= 1.0 mm (2 texels).
             Bridged (pupil-fused) samples have NO visible edge and are only held
             to 1.5 mm of the verifier's own pupil-top line.
  canthus    a wedge tip amplifies a perpendicular uncertainty of 0.25 mm by
             1/tan(half-angle) ~ 4.7 for a ~12 degree half-angle -> 1.2 mm.
  hausdorff  2.4 texels = 1.2 mm.
  interior   a point is "eye interior" when it lies deeper than 1 texel (0.5 mm)
             inside the verifier's painted-eye mask; at most 2 % of a curve's
             length may be interior, outside a 1.5 mm zone at each canthus.
  enclosure  allowed disagreement = perimeter x 0.25 mm / area (the boundary-
             uncertainty band as a fraction of the eye area), computed per eye.
  curvature  measured on the DENSE (129-sample, ~0.3 mm) curve: the smallest
             radius of a real feature (the sclera bump at the lid corner) is
             ~1 mm, and the fit smooths to ~0.15 mm -> <= 50 degrees of turning
             per dense sample, <= 60 degrees jump between neighbours.
  corresp.   budget residual <= 1.0 mm (decimation error), smooth normal within
             35 degrees (facet within 60), nothing in front of the sample in the budget's own depth
             buffer by more than 0.4 mm.
"""
from __future__ import annotations

import math

import numpy as np

THRESHOLDS = {
    "boundary_median_mm": 0.35,
    "boundary_p95_mm": 0.60,
    "boundary_max_mm": 1.0,
    "bridged_max_mm": 1.5,
    "bridged_fraction_max": 0.45,
    "interior_depth_mm": 0.5,
    "interior_length_fraction_max": 0.02,
    "canthus_zone_mm": 1.5,
    "canthus_mm": 1.2,
    "hausdorff_mm": 1.2,
    "turn_deg_max": 50.0,
    "turn_jump_deg_max": 60.0,
    "sagitta_diff_mm": 0.8,
    "enclosure_tolerance_mm": 0.25,
    "enclosure_cap": 0.10,
    "residual_mm": 1.0,
    "normal_cos_min": math.cos(math.radians(35)),
    "normal_cos_face_min": math.cos(math.radians(60)),
    "layer_gap_mm": 0.4,
    "mirror_match_mm": 0.05,
}


# ------------------------------------------------------------ primitives

def _poly_dist(points, poly):
    """Distance from each point to a polyline (vectorised, segments)."""
    p = np.asarray(points, float)
    q = np.asarray(poly, float)
    a, b = q[:-1], q[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-30)
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / L2[None], 0, 1)
    c = a[None] + t[..., None] * ab[None]
    return np.sqrt(((p[:, None, :] - c) ** 2).sum(-1)).min(1)


def hausdorff(a, b):
    """Symmetric Hausdorff distance between two polylines (dense-sampled)."""
    da = _poly_dist(_densify(a), b).max()
    db = _poly_dist(_densify(b), a).max()
    return float(max(da, db))


def _densify(poly, step=2e-5):
    q = np.asarray(poly, float)
    out = [q[:1]]
    for a, b in zip(q[:-1], q[1:]):
        n = max(int(np.hypot(*(b - a)) / step), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


def resample(poly, n):
    q = np.asarray(poly, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)


def polyline_length(poly):
    q = np.asarray(poly, float)
    return float(np.hypot(*np.diff(q, axis=0).T).sum())


def turning_profile(poly):
    """Signed turning angle (deg) at each interior vertex (left turn positive), and its jumps."""
    q = np.asarray(poly, float)
    d = np.diff(q, axis=0)
    ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    t = np.degrees(np.diff(ang))
    return t, np.abs(np.diff(t))


def sagitta(poly):
    q = np.asarray(poly, float)
    a, b = q[0], q[-1]
    ab = b - a
    n = np.array([-ab[1], ab[0]]) / max(np.hypot(*ab), 1e-30)
    return float(np.abs((q - a) @ n).max())


def _raster_polygon(poly, half, res, n):
    import cv2
    pts = (np.asarray(poly, float) + half) / res - 0.5
    img = np.zeros((n, n), np.uint8)
    cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
    return img.astype(bool)


# ------------------------------------------------------------------ gates

def check_independent(gen, ver, gen_classmap=None, ver_classmap=None):
    """Refuse an oracle that is the generator (circular validation)."""
    problems = []
    for key in ("method", "feature_space", "smoothing", "seed_rule", "pupil_rule", "apex_rule"):
        if gen.get(key) is None or ver.get(key) is None:
            problems.append("independence: missing provenance key %r" % key)
        elif gen[key] == ver[key]:
            problems.append("independence: generator and verifier share %s=%r (oracle == generator)" % (key, gen[key]))
    if ver.get("seed_source") not in (None, "centroid-named", "independent"):
        problems.append("independence: verifier seeds derived from %r" % ver.get("seed_source"))
    if gen_classmap is not None and ver_classmap is not None:
        a, b = np.asarray(gen_classmap), np.asarray(ver_classmap)
        if a.shape == b.shape and np.array_equal(a, b):
            problems.append("independence: verifier class map is bit-identical to the generator's")
    return problems


def check_not_borrowed(left_local, right_local, left_prov=None, right_prov=None, tol_mm=None):
    """Left and right are measured independently: a mirrored/borrowed side is refused."""
    problems = []
    tol = (tol_mm or THRESHOLDS["mirror_match_mm"]) / 1000.0
    L, R = np.asarray(left_local, float), np.asarray(right_local, float)
    if L.shape == R.shape:
        mir = R * np.array([-1.0, 1.0])
        if np.abs(L - mir).max() < tol or np.abs(L - R).max() < tol:
            problems.append("side: one eye is a mirror/copy of the other (max diff < %.3f mm)" % (tol * 1000))
    for name, prov in (("left", left_prov), ("right", right_prov)):
        if prov is not None and prov.get("side") not in (None, name):
            problems.append("side: %s curve carries provenance of side %r" % (name, prov.get("side")))
    if left_prov is not None and right_prov is not None:
        if set(left_prov.get("source_triangles", [])) & set(right_prov.get("source_triangles", [])):
            problems.append("side: left and right share source triangles")
    return problems


def check_boundary(curves, ver, texel_mm=0.5, bridged_x=()):
    """Per-sample distance of the mapped samples to the verifier boundary of the CORRECT kind."""
    T = THRESHOLDS
    problems, metrics = [], {}
    for kind, poly in (("upper", ver["upper"]), ("lower", ver["lower"])):
        s = np.asarray(curves[kind], float)
        d_mm = _poly_dist(s, poly) * 1000.0
        br = np.zeros(len(s), bool)
        if kind == "upper":
            for a, b in bridged_x:
                br |= (s[:, 0] >= a) & (s[:, 0] <= b)
            ind = ver.get("upper_indeterminate_xrange", ())
            for a, b in ind:
                br |= (s[:, 0] >= a) & (s[:, 0] <= b)
        meas = ~br
        dm = d_mm[meas]
        m = dict(per_sample_mm=d_mm.round(4).tolist(), per_sample_texel=(d_mm / texel_mm).round(3).tolist(),
                 bridged_samples=int(br.sum()), measured_samples=int(meas.sum()),
                 median_mm=float(np.median(dm)), p95_mm=float(np.percentile(dm, 95)), max_mm=float(dm.max()),
                 median_texel=float(np.median(dm) / texel_mm), p95_texel=float(np.percentile(dm, 95) / texel_mm),
                 max_texel=float(dm.max() / texel_mm))
        if br.any():
            m["bridged_max_mm"] = float(d_mm[br].max())
            if d_mm[br].max() > T["bridged_max_mm"]:
                problems.append("%s: bridged sample %.2f mm from verifier pupil-top line (> %.1f)" % (kind, d_mm[br].max(), T["bridged_max_mm"]))
        if m["median_mm"] > T["boundary_median_mm"]:
            problems.append("%s: median boundary error %.3f mm > %.2f" % (kind, m["median_mm"], T["boundary_median_mm"]))
        if m["p95_mm"] > T["boundary_p95_mm"]:
            problems.append("%s: p95 boundary error %.3f mm > %.2f" % (kind, m["p95_mm"], T["boundary_p95_mm"]))
        if m["max_mm"] > T["boundary_max_mm"]:
            problems.append("%s: max boundary error %.3f mm > %.2f" % (kind, m["max_mm"], T["boundary_max_mm"]))
        metrics[kind] = m
    return problems, metrics


def check_bridge_share(curve_upper, bridged_x):
    problems = []
    s = np.asarray(curve_upper, float)
    if not len(bridged_x):
        return problems, 0.0
    br = np.zeros(len(s), bool)
    for a, b in bridged_x:
        br |= (s[:, 0] >= a) & (s[:, 0] <= b)
    frac = float(br.mean())
    if frac > THRESHOLDS["bridged_fraction_max"]:
        problems.append("upper: %.0f %% of the curve is bridged reconstruction (> %.0f %%)" % (100 * frac, 100 * THRESHOLDS["bridged_fraction_max"]))
    return problems, frac


def check_interior(dense, ver, tips, half, res):
    """Percentage of each curve's length that runs through verifier eye-interior pixels."""
    import cv2
    T = THRESHOLDS
    n = ver["mask"].shape[0]
    depth = cv2.distanceTransform(ver["mask"].astype(np.uint8), cv2.DIST_L2, 5) * res * 1000.0   # mm inside
    zone = T["canthus_zone_mm"] / 1000.0
    problems, metrics = [], {}
    for kind in ("upper", "lower"):
        c = _densify(dense[kind], step=2e-5)
        ci = np.clip(np.round((c[:, 0] + half) / res - 0.5).astype(int), 0, n - 1)
        cj = np.clip(np.round((c[:, 1] + half) / res - 0.5).astype(int), 0, n - 1)
        inside = depth[cj, ci] > T["interior_depth_mm"]
        dtip = np.minimum(np.hypot(c[:, 0] - tips[0][0], c[:, 1] - tips[0][1]), np.hypot(c[:, 0] - tips[1][0], c[:, 1] - tips[1][1]))
        counted = dtip > zone
        frac = float((inside & counted).sum() / max(counted.sum(), 1))
        metrics[kind] = dict(interior_length_fraction=frac, interior_length_mm=float((inside & counted).sum() * 0.02),
                             max_depth_mm=float(depth[cj, ci][counted].max()) if counted.any() else 0.0)
        if frac > T["interior_length_fraction_max"]:
            problems.append("%s: %.1f %% of the curve length crosses eye-interior pixels (> %.1f %%)" % (kind, 100 * frac, 100 * T["interior_length_fraction_max"]))
    return problems, metrics


def check_canthi(gen_tips, ver_tips):
    problems, m = [], {}
    for name, g, v in (("low_x", gen_tips[0], ver_tips[0]), ("high_x", gen_tips[1], ver_tips[1])):
        e = float(np.hypot(g[0] - v[0], g[1] - v[1]) * 1000.0)
        m[name + "_error_mm"] = e
        if e > THRESHOLDS["canthus_mm"]:
            problems.append("canthus %s: %.2f mm from verifier apex (> %.1f)" % (name, e, THRESHOLDS["canthus_mm"]))
    return problems, m


def _in_ranges(x, ranges, pad=1e-3):
    """Columns inside any range, padded by TWO TEXELS (1 mm): the x position of the steep wall of the fused
    stretch is only known to the two methods' disagreement about which dark pixels belong to the pupil."""
    m = np.zeros(len(x), bool)
    for a, b in ranges:
        m |= (x >= a - pad) & (x <= b + pad)
    return m


def check_hausdorff(curves, ver, bridged_x=()):
    """Symmetric Hausdorff distance, EXCLUDING the stretch where no edge is visible (pupil fused to the
    lid band: the generator's bridged span and the verifier's indeterminate span)."""
    problems, m = [], {}
    for kind in ("upper", "lower"):
        skip = list(bridged_x) + list(ver.get("upper_indeterminate_xrange", ())) if kind == "upper" else []
        c = _densify(curves[kind])
        v = _densify(ver[kind])
        c_ok = c[~_in_ranges(c[:, 0], skip)]
        v_ok = v[~_in_ranges(v[:, 0], skip)]
        h = max(_poly_dist(c_ok, ver[kind]).max(), _poly_dist(v_ok, curves[kind]).max()) * 1000.0
        m[kind + "_hausdorff_mm"] = float(h)
        m[kind + "_hausdorff_excluded_mm"] = float(sum(b - a for a, b in skip) * 1000.0)
        if h > THRESHOLDS["hausdorff_mm"]:
            problems.append("%s: symmetric Hausdorff %.2f mm > %.1f" % (kind, h, THRESHOLDS["hausdorff_mm"]))
    return problems, m


def check_curvature(curves, ver, dense_curves=None):
    """Turning-angle bounds WITHOUT forcing a chord; signed profile retained; shape must match."""
    problems, m = [], {}
    for kind in ("upper", "lower"):
        s = np.asarray(curves[kind], float)
        dn = np.asarray(dense_curves[kind], float) if dense_curves is not None else s
        t, jump = turning_profile(dn)
        t33, _ = turning_profile(s)
        sag_c = sagitta(s) * 1000.0
        sag_v = sagitta(resample(ver[kind], 129)) * 1000.0
        m[kind] = dict(signed_turn_deg=np.round(t, 2).tolist(), signed_turn_deg_33=np.round(t33, 2).tolist(),
                       dense_spacing_mm=float(polyline_length(dn) / (len(dn) - 1) * 1000.0), max_abs_turn_deg=float(np.abs(t).max()),
                       max_turn_jump_deg=float(jump.max()), sagitta_mm=sag_c, verifier_sagitta_mm=sag_v,
                       sign_changes=int((np.diff(np.sign(t[np.abs(t) > 0.2])) != 0).sum()))
        if np.abs(t).max() > THRESHOLDS["turn_deg_max"]:
            problems.append("%s: turning %.1f deg/sample > %.0f" % (kind, np.abs(t).max(), THRESHOLDS["turn_deg_max"]))
        if jump.max() > THRESHOLDS["turn_jump_deg_max"]:
            problems.append("%s: turning jump %.1f deg > %.0f" % (kind, jump.max(), THRESHOLDS["turn_jump_deg_max"]))
        if abs(sag_c - sag_v) > THRESHOLDS["sagitta_diff_mm"]:
            problems.append("%s: sagitta %.2f mm vs verifier %.2f mm (a chord or hull flattens/inflates the lid)" % (kind, sag_c, sag_v))
    return problems, m


def check_enclosure(curves, ver, half, res, bridged_x=()):
    """Upper+lower enclose the VERIFIER's painted-eye mask; neither side of the disagreement is large.

    Over a span where the lid edge is not visible (pupil fused to the lid band: generator-bridged or
    verifier-indeterminate) the band ABOVE the verifier's own mask top cannot be judged either way and is
    excluded from the "enclosed non-eye" count; its area is reported."""
    T = THRESHOLDS
    n = ver["mask"].shape[0]
    poly = np.vstack([curves["upper"], curves["lower"][::-1]])
    enc = _raster_polygon(poly, half, res, n)
    mask = ver["mask"].astype(bool)
    area = float(mask.sum())
    cols_x = -half + (np.arange(n) + 0.5) * res
    skip_cols = _in_ranges(cols_x, list(bridged_x) + list(ver.get("upper_indeterminate_xrange", ())))
    above = np.zeros_like(mask)
    top = np.where(mask.any(0), n - 1 - np.argmax(mask[::-1], axis=0), n)      # highest mask row per column
    for i in np.flatnonzero(skip_cols):
        above[top[i] + 1:, i] = True
    outside = float((mask & ~enc).sum() / max(area, 1))
    nonEye_px = enc & ~mask & ~above
    nonEye = float(nonEye_px.sum() / max((enc & ~above).sum(), 1))
    perim = polyline_length(curves["upper"]) + polyline_length(curves["lower"])
    allow = min(perim * T["enclosure_tolerance_mm"] / 1000.0 / (area * res * res), T["enclosure_cap"])
    m = dict(mask_outside_fraction=outside, enclosed_non_eye_fraction=nonEye, allowed_fraction=allow,
             mask_area_mm2=area * (res * 1000) ** 2, enclosed_area_mm2=float(enc.sum()) * (res * 1000) ** 2,
             unjudgeable_band_mm2=float((enc & ~mask & above).sum()) * (res * 1000) ** 2)
    problems = []
    if outside > allow:
        problems.append("enclosure: %.1f %% of the painted eye lies outside the curves (> %.1f %%)" % (100 * outside, 100 * allow))
    if nonEye > allow:
        problems.append("enclosure: %.1f %% of the enclosed area is not painted eye (> %.1f %%)" % (100 * nonEye, 100 * allow))
    return problems, m


def check_correspondence(corr):
    """Original -> budget surface correspondence validity for EVERY sample."""
    T = THRESHOLDS
    r = np.asarray(corr["residual_mm"], float)
    c = np.asarray(corr["normal_cos"], float)
    g = np.asarray(corr["layer_gap_mm"], float)
    cf = np.asarray(corr.get("normal_cos_face", np.ones_like(c)), float)
    problems = []
    bad = np.flatnonzero((r > T["residual_mm"]) | (c < T["normal_cos_min"]) | (cf < T["normal_cos_face_min"])
                         | (g > T["layer_gap_mm"]))
    for i in bad:
        why = []
        if r[i] > T["residual_mm"]:
            why.append("residual %.2f mm" % r[i])
        if c[i] < T["normal_cos_min"] or cf[i] < T["normal_cos_face_min"]:
            why.append("normal %.0f deg (facet %.0f deg)" % (math.degrees(math.acos(max(min(c[i], 1), -1))), math.degrees(math.acos(max(min(cf[i], 1), -1)))))
        if g[i] > T["layer_gap_mm"]:
            why.append("budget layer %.2f mm in front" % g[i])
        problems.append("correspondence: sample %d: %s" % (i, ", ".join(why)))
    m = dict(residual_median_mm=float(np.median(r)), residual_max_mm=float(r.max()), normal_cos_min=float(c.min()), normal_cos_face_min=float(cf.min()),
             layer_gap_max_mm=float(g.max()), bad_samples=[int(i) for i in bad], samples=int(len(r)))
    return problems, m


def eye_problems(curves, dense, ver, gen_tips, ver_tips, half, res, corr=None, texel_mm=0.5, bridged_x=(),
                 gen_prov=None, ver_prov=None, gen_classmap=None, ver_classmap=None):
    """Run every gate for one eye.  Returns dict(problems=[...], metrics={...})."""
    problems, metrics = [], {}
    if gen_prov is not None and ver_prov is not None:
        problems += check_independent(gen_prov, ver_prov, gen_classmap, ver_classmap)
    p, m = check_boundary(curves, ver, texel_mm, bridged_x)
    problems += p
    metrics["boundary"] = m
    p, f = check_bridge_share(curves["upper"], bridged_x)
    problems += p
    metrics["bridged_fraction"] = f
    p, m = check_interior(dense, ver, ver_tips, half, res)
    problems += p
    metrics["interior"] = m
    p, m = check_canthi(gen_tips, ver_tips)
    problems += p
    metrics["canthi"] = m
    p, m = check_hausdorff(dense, ver, bridged_x)
    problems += p
    metrics["hausdorff"] = m
    p, m = check_curvature(curves, ver, dense)
    problems += p
    metrics["curvature"] = m
    p, m = check_enclosure(dense, ver, half, res, bridged_x)
    problems += p
    metrics["enclosure"] = m
    if corr is not None:
        p, m = check_correspondence(corr)
        problems += p
        metrics["correspondence"] = m
    return dict(problems=problems, metrics=metrics)
