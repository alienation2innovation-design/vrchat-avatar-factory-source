"""LOCAL visual-defect checks of an authored eye (report + gate; they support visual review and NEVER grant visual approval).

The numeric gates of the eye author once passed candidates that Codex rejected on sight (610ff75a, e243db57), because every number was a MEDIAN or a MEAN: a lumpy liner, a grey tick at
a canthus, a pale ring or a blotchy closed seam are LOCAL defects.  Each check here is evaluated along the whole feature and judged on its local minimum / maximum / variation:

  liner_profile      thickness of the dark liner above the upper margin along the whole margin (min / p5 / p95 / max / range) and smoothness of its centre line (second difference);
  liner_iris         dark liner pixels inside the design iris circle (the liner must hug the lid margin, never lie over the iris);
  canthus            at both canthi: grey pixels (neither skin, liner, sclera nor iris), liner thickness excess, sharpest turn of the outline;
  lower_rim          colour continuity along the lower margin: largest jump between neighbouring samples and largest local deviation (not the mean);
  socket_halo        pale / dark outline ring around the aperture in the lid skin beyond the liner: colour distance to the surrounding skin, p99 and fraction;
  edges              10-90 % style width of the pupil edge and the iris (limbus) edge from the mean radial profile, and the visible iris size against the source;
  closed_seam        Blink 100: thickness (median / p95 / max / ratio), centre-line smoothness and colour uniformity of the dark seam, and the skin fraction of the closed lid.

All lengths are in the SOURCE mm of the eye camera (eye forward, origin = opening centroid, half 40 mm, pixel 0.1 mm); `px_mm` is the size of a pixel.  Thresholds come from the frozen
contract (thresholds.*), each justified there by a source measurement or by the frozen design value it checks.
"""
from __future__ import annotations

import numpy as np

DARK = 85.0                       # max channel below this = liner / pupil pigment (same convention as factory.qa.eye_measure)


def _lab(rgb):
    from factory.qa.eye_measure import _lab as lab
    return lab(rgb)


def _tips(ap):
    cols = np.flatnonzero(ap.any(0))
    return int(cols.min()), int(cols.max())


def liner_profile(rgb, ap, px_mm, tip_exclude_mm, sample_mm=0.3, max_mm=8.0, dark_max=DARK):
    rgb = np.asarray(rgb, float)
    dark = rgb.max(-1) < dark_max
    c0, c1 = _tips(ap)
    k0 = int(round(tip_exclude_mm / px_mm))
    step = max(1, int(round(sample_mm / px_mm)))
    th, ctr, xs, tops = [], [], [], []
    for c in range(c0 + k0, c1 - k0 + 1, step):
        col = np.flatnonzero(ap[:, c])
        if not len(col):
            continue
        top = col[0]
        k, y = 0, top - 1
        while y >= 0 and dark[y, c] and k * px_mm < max_mm:
            k += 1
            y -= 1
        th.append(k * px_mm)
        ctr.append((top - k / 2.0) * px_mm)
        xs.append(c)
        tops.append(top * px_mm)
    th, ctr = np.array(th), np.array(ctr)
    if len(th) >= 5:                                           # a vertical run across a sloped margin is longer than the liner: scale by cos(slope) to the thickness along the normal
        slope = np.gradient(np.array(tops), np.array(xs) * px_mm)
        th = th / np.sqrt(1.0 + slope ** 2)
    if len(th) < 5:
        return dict(columns=int(len(th)), min_mm=0.0, p5_mm=0.0, p95_mm=0.0, max_mm=0.0, range_mm=0.0, centreline_rms_mm=0.0, centreline_max_mm=0.0)
    d2 = ctr[:-2] - 2 * ctr[1:-1] + ctr[2:]
    return dict(columns=int(len(th)), min_mm=float(th.min()), p5_mm=float(np.percentile(th, 5)), p95_mm=float(np.percentile(th, 95)), max_mm=float(th.max()), range_mm=float(th.max() - th.min()),
                centreline_rms_mm=float(np.sqrt(np.mean(d2 ** 2))), centreline_max_mm=float(np.abs(d2).max()))


def liner_iris_overlap(rgb, ap, circle_px, pupil_ratio, px_mm, dark_max=DARK):
    """Fraction of the design iris disc (minus the pupil disc) covered by dark liner pixels."""
    rgb = np.asarray(rgb, float)
    cx, cy, r = circle_px
    yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    disc = (d <= r) & (d > 1.15 * pupil_ratio * r)
    dark = rgb.max(-1) < dark_max
    return dict(fraction=float((dark & disc).sum() / max(disc.sum(), 1)), dark_area_mm2=float((dark & disc).sum() * px_mm ** 2))


def _contour(ap):
    import cv2
    cs, _ = cv2.findContours(ap.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=len)[:, 0, :].astype(float) if cs else np.zeros((0, 2))


def canthus(rgb, ap, px_mm, window_mm, grey_chroma_max, grey_lum_min, grey_lum_max, turn_step_mm, grey_open_px=1, dark_max=DARK):
    rgb = np.asarray(rgb, float)
    c0, c1 = _tips(ap)
    pts = _contour(ap)
    out = {}
    w = window_mm / px_mm
    chroma = rgb.max(-1) - rgb.min(-1)
    lum = rgb.mean(-1)
    grey = (chroma <= grey_chroma_max) & (lum >= grey_lum_min) & (lum <= grey_lum_max)
    yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
    dark = rgb.max(-1) < dark_max
    for name, tip_x in (("left", c0), ("right", c1)):
        rows = np.flatnonzero(ap[:, tip_x])
        ty = float(rows.mean()) if len(rows) else float(ap.shape[0] / 2)
        win = np.hypot(xx - tip_x, yy - ty) <= w
        # grey pixels near the tip, outside the aperture's own bright sclera (lum <= grey_lum_max) -> ticks / halos at the corner
        from scipy import ndimage as ndi
        outside = ~ndi.binary_dilation(ap, iterations=2 * int(grey_open_px)) if grey_open_px else ~ap             # the anti-aliased rim of the aperture itself is not a tick
        g_ = ndi.binary_opening(grey & win & outside, iterations=int(grey_open_px)) if grey_open_px else (grey & win & outside)        # one-pixel anti-aliasing lines are not ticks
        n_grey = int(g_.sum())
        # sharpest turn of the outline within the window
        near = pts[np.hypot(pts[:, 0] - tip_x, pts[:, 1] - ty) <= w] if len(pts) else np.zeros((0, 2))
        turn = 0.0
        if len(pts) > 20:
            k = max(2, int(round(turn_step_mm / px_mm)))
            n = len(pts)
            idx = np.flatnonzero(np.hypot(pts[:, 0] - tip_x, pts[:, 1] - ty) <= w)
            for i in idx:
                a, b, c = pts[(i - k) % n], pts[i], pts[(i + k) % n]
                v1, v2 = b - a, c - b
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 > 1e-9 and n2 > 1e-9:
                    turn = max(turn, float(np.degrees(np.arccos(np.clip(v1 @ v2 / (n1 * n2), -1, 1)))))
        # liner excess: the largest dark run above the aperture in the columns of the window
        runs = []
        for c in range(max(int(tip_x - w), 0), min(int(tip_x + w) + 1, rgb.shape[1])):
            col = np.flatnonzero(ap[:, c])
            if not len(col):
                continue
            k, y = 0, col[0] - 1
            while y >= 0 and dark[y, c]:
                k += 1
                y -= 1
            runs.append(k * px_mm)
        out[name] = dict(grey_pixels=n_grey, max_turn_deg=turn, liner_max_mm=float(max(runs)) if runs else 0.0)
    return out


def lower_rim(rgb, ap, px_mm, tip_exclude_mm, offsets_mm=(1.2, 1.8, 2.4, 3.0), sample_mm=0.3, window_mm=3.0):
    """Colour continuity of the LID SIDE of the lower margin: CIELAB colour at each offset below the lowest aperture pixel of a column, sampled every sample_mm along the margin
    (tips excluded).  A pale ring, a grey tick or a ragged outline are jumps / deviations of this series; the largest jump between neighbours and the largest deviation from the
    running median (window_mm) are returned for the worst offset (never a mean)."""
    rgb = np.asarray(rgb, float)
    lab = _lab(rgb)
    c0, c1 = _tips(ap)
    k0 = int(round(tip_exclude_mm / px_mm))
    step = max(1, int(round(sample_mm / px_mm)))
    worst_jump, worst_dev, n_cols = 0.0, 0.0, 0
    for off in offsets_mm:
        k = max(1, int(round(off / px_mm)))
        series = []
        for c in range(c0 + k0, c1 - k0 + 1, step):
            col = np.flatnonzero(ap[:, c])
            if not len(col):
                continue
            bot = col[-1]
            if bot + k >= ap.shape[0]:
                continue
            series.append(lab[bot + k, c])
        s = np.array(series)
        if len(s) < 6:
            continue
        n_cols = max(n_cols, len(s))
        s = np.stack([np.convolve(np.pad(s[:, i], 1, mode="edge"), np.ones(3) / 3.0, mode="valid") for i in range(3)], 1)       # a step must persist for ~1 mm: single-sample raster noise is not a defect
        jump = np.linalg.norm(np.diff(s, axis=0), axis=1)
        w = max(3, int(round(window_mm / sample_mm)) | 1)
        pad = np.pad(s, ((w // 2, w // 2), (0, 0)), mode="edge")
        med = np.array([np.median(pad[i:i + w], axis=0) for i in range(len(s))])
        dev = np.linalg.norm(s - med, axis=1)
        worst_jump, worst_dev = max(worst_jump, float(jump.max())), max(worst_dev, float(dev.max()))
    return dict(columns=int(n_cols), max_jump=worst_jump, max_local_deviation=worst_dev)


def socket_halo(rgb, ap, px_mm, from_mm, to_mm, base_from_mm, base_to_mm, skin_min_channel=120.0):
    from scipy import ndimage as ndi
    rgb = np.asarray(rgb, float)
    d = ndi.distance_transform_edt(~ap) * px_mm
    ring = (d >= from_mm) & (d <= to_mm)
    base = (d >= base_from_mm) & (d <= base_to_mm) & (rgb.max(-1) >= skin_min_channel)
    if ring.sum() < 50 or base.sum() < 50:
        return dict(p99_de=0.0, fraction_over=0.0, ring_pixels=int(ring.sum()), baseline_rgb=[0, 0, 0])
    sk = np.median(rgb[base], axis=0)
    lab = _lab(rgb)
    de = np.linalg.norm(lab - _lab(sk[None, :])[0], axis=-1)
    v = de[ring]
    return dict(p99_de=float(np.percentile(v, 99)), max_de=float(v.max()), ring_pixels=int(ring.sum()), baseline_rgb=[float(x) for x in sk])


def _radial_profile(lum, cx, cy, r_lo, r_hi, ap, angles=180):
    """Mean luminance versus radius over the directions whose ray segment r_lo .. r_hi (px) lies inside the aperture; returns (r_px, prof, n_dirs)."""
    from scipy import ndimage as ndi
    rr = np.arange(r_lo, r_hi, 0.5)
    profs = []
    for a in np.linspace(0, 2 * np.pi, angles, endpoint=False):
        xs, ys = cx + rr * np.cos(a), cy + rr * np.sin(a)
        inside = ndi.map_coordinates(ap.astype(float), [ys, xs], order=0, mode="constant") > 0.5
        if inside.all():
            profs.append(ndi.map_coordinates(lum, [ys, xs], order=1, mode="nearest"))
    if not profs:
        return rr, np.zeros_like(rr), 0
    return rr, np.mean(profs, axis=0), len(profs)


def _edge_width(rr, prof, px_mm):
    """0.8 x contrast / peak slope of the mean radial profile (the 10-90 % width of a linear ramp), in mm; nan when there is no edge to measure."""
    if len(prof) < 5:
        return float("nan")
    contrast = float(prof.max() - prof.min())
    slope = float(np.abs(np.gradient(prof, rr)).max())
    return 0.8 * contrast / slope * px_mm if slope > 1e-6 and contrast > 5.0 else float("nan")


def edges(rgb, ap, circle_px, pupil_ratio, px_mm, source_iris_width_mm=None, dark_max=DARK):
    from factory.qa import eye_measure as M
    rgb = np.asarray(rgb, float)
    cx, cy, R = circle_px
    lum = rgb.mean(-1)
    rp = pupil_ratio * R
    rr, prof, n_p = _radial_profile(lum, cx, cy, 0.8 * rp, 1.3 * rp, ap)
    pupil_w = _edge_width(rr, prof, px_mm)
    rr, prof, n_l = _radial_profile(lum, cx, cy, 0.85 * R, 1.2 * R, ap)
    limb_w = _edge_width(rr, prof, px_mm)
    ip = M.iris_pupil(rgb, ap, circle_px, px_mm)
    out = dict(directions_pupil=int(n_p), directions_limbus=int(n_l), pupil_edge_mm=float(pupil_w), limbus_edge_mm=float(limb_w), visible_iris_width_mm=float(ip["iris_width_mm"]))
    if source_iris_width_mm:
        out["iris_width_error"] = float(abs(ip["iris_width_mm"] / source_iris_width_mm - 1.0))
    return out


def closed_seam(rgb, ap_open, px_mm, tip_exclude_mm, sample_mm=0.3, dark_max=DARK):
    """rgb: Blink 100 render; ap_open: the NEUTRAL aperture mask (defines the columns and the area of interest)."""
    from scipy import ndimage as ndi
    rgb = np.asarray(rgb, float)
    dark = rgb.max(-1) < dark_max
    c0, c1 = _tips(ap_open)
    ys, xs = np.nonzero(ap_open)
    box = np.zeros_like(dark)
    pad = int(round(4.0 / px_mm))
    box[max(ys.min() - pad, 0):ys.max() + pad, c0:c1 + 1] = True
    lab, n = ndi.label(dark & box)
    if not n:
        return dict(columns=0, thickness_median_mm=0.0, thickness_p95_mm=0.0, thickness_max_mm=0.0, ratio_p95_median=0.0, centreline_rms_mm=0.0, colour_std=0.0, skin_fraction=1.0)
    sizes = ndi.sum(dark & box, lab, range(1, n + 1))
    comp = lab == 1 + int(np.argmax(sizes))
    k0 = int(round(tip_exclude_mm / px_mm))
    step = max(1, int(round(sample_mm / px_mm)))
    th, ctr = [], []
    for c in range(c0 + k0, c1 - k0 + 1, step):
        col = np.flatnonzero(comp[:, c])
        th.append(len(col) * px_mm)
        ctr.append(col.mean() * px_mm if len(col) else np.nan)
    th, ctr = np.array(th), np.array(ctr)
    ok = ~np.isnan(ctr)
    c2 = ctr[ok]
    d2 = c2[:-2] - 2 * c2[1:-1] + c2[2:] if len(c2) > 3 else np.zeros(1)
    core = comp & (rgb.max(-1) < 60.0)
    colour_std = float(rgb[core].std(0).mean()) if core.sum() > 20 else 0.0
    # skin fraction of the closed lid inside the box: pixels that are neither dark nor sclera/iris coloured
    lid = box & ~dark
    warm = (rgb[..., 0] - rgb[..., 2] >= 18.0)
    skin_fraction = float((lid & warm).sum() / max(lid.sum(), 1))
    med = float(np.median(th))
    return dict(columns=int(len(th)), thickness_median_mm=med, thickness_p95_mm=float(np.percentile(th, 95)), thickness_max_mm=float(th.max()),
                ratio_p95_median=float(np.percentile(th, 95) / max(med, 1e-6)), centreline_rms_mm=float(np.sqrt(np.mean(d2 ** 2))), colour_std=colour_std, skin_fraction=skin_fraction)


def measure_all(r_neutral, ap_neutral, r_closed, circle_px, pupil_ratio, px_mm, thr, source_iris_width_mm=None):
    """Values of every local check from the two renders (neutral rgb + aperture mask, Blink 100 rgb)."""
    from factory.qa.eye_measure import largest_component
    ap_neutral = largest_component(ap_neutral)                  # specks seen through micron cracks are not the aperture
    tipx = thr["local_tip_exclude_mm"]
    dk, sm = thr["local_dark_max"], thr["local_sample_mm"]
    return dict(
        liner_profile=liner_profile(r_neutral, ap_neutral, px_mm, tipx, sm, dark_max=dk),
        liner_iris=liner_iris_overlap(r_neutral, ap_neutral, circle_px, pupil_ratio, px_mm, dark_max=dk),
        canthus=canthus(r_neutral, ap_neutral, px_mm, thr["canthus_window_mm"], thr["grey_chroma_max"], thr["grey_lum_min"], thr["grey_lum_max"], thr["turn_step_mm"], thr["grey_open_px"], dark_max=dk),
        lower_rim=lower_rim(r_neutral, ap_neutral, px_mm, tipx, tuple(thr["lower_rim_offsets_mm"]), sm, thr["lower_rim_window_mm"]),
        socket_halo=socket_halo(r_neutral, ap_neutral, px_mm, thr["halo_from_mm"], thr["halo_to_mm"], thr["halo_base_from_mm"], thr["halo_base_to_mm"], thr["halo_skin_min_channel"]),
        edges=edges(r_neutral, ap_neutral, circle_px, pupil_ratio, px_mm, source_iris_width_mm),
        closed_seam=(closed_seam(r_closed, ap_neutral, px_mm, tipx, sm, dark_max=dk) if r_closed is not None else None))


def judge(v, thr):
    """(problems, rows) from measured values and the frozen thresholds.  rows: dict(check, metric, value, limit, op, ok)."""
    rows = []

    def add(check, metric, value, limit, op):
        ok = (value >= limit) if op == ">=" else (value <= limit)
        if value != value:                       # nan: not measurable -> not ok
            ok = False
        rows.append(dict(check=check, metric=metric, value=float(value), limit=float(limit), op=op, ok=bool(ok)))
    lp = v["liner_profile"]
    add("liner_profile", "min_thickness_mm", lp["min_mm"], thr["liner_min_mm"], ">=")
    add("liner_profile", "max_thickness_mm", lp["max_mm"], thr["liner_max_mm"], "<=")
    add("liner_profile", "range_mm", lp["range_mm"], thr["liner_range_mm"], "<=")
    add("liner_profile", "centreline_rms_mm", lp["centreline_rms_mm"], thr["liner_centreline_rms_mm"], "<=")
    add("liner_profile", "centreline_max_mm", lp["centreline_max_mm"], thr["liner_centreline_max_mm"], "<=")
    add("liner_iris", "overlap_fraction", v["liner_iris"]["fraction"], thr["liner_iris_overlap_max"], "<=")
    for side in ("left", "right"):
        c = v["canthus"][side]
        add("canthus", side + "_grey_pixels", c["grey_pixels"], thr["canthus_grey_pixels_max"], "<=")
        add("canthus", side + "_max_turn_deg", c["max_turn_deg"], thr["canthus_turn_deg_max"], "<=")
        add("canthus", side + "_liner_max_mm", c["liner_max_mm"], thr["liner_max_mm"], "<=")
    lr = v["lower_rim"]
    add("lower_rim", "max_jump_de", lr["max_jump"], thr["lower_rim_jump_max"], "<=")
    add("lower_rim", "max_local_deviation_de", lr["max_local_deviation"], thr["lower_rim_deviation_max"], "<=")
    add("socket_halo", "p99_de", v["socket_halo"]["p99_de"], thr["halo_p99_de_max"], "<=")
    ed = v["edges"]
    add("edges", "pupil_edge_mm", ed["pupil_edge_mm"], thr["pupil_edge_max_mm"], "<=")
    add("edges", "limbus_edge_mm", ed["limbus_edge_mm"], thr["limbus_edge_max_mm"], "<=")
    if "iris_width_error" in ed:
        add("edges", "iris_width_error", ed["iris_width_error"], thr["iris_width_error_max"], "<=")
    cs = v["closed_seam"]
    if cs is None:
        problems = ["local check %s: %s = %.3f violates %s %.3f" % (r["check"], r["metric"], r["value"], r["op"], r["limit"]) for r in rows if not r["ok"]]
        return problems, rows
    add("closed_seam", "thickness_median_mm", cs["thickness_median_mm"], thr["seam_thickness_median_max_mm"], "<=")
    add("closed_seam", "thickness_max_mm", cs["thickness_max_mm"], thr["seam_thickness_max_mm"], "<=")
    add("closed_seam", "ratio_p95_median", cs["ratio_p95_median"], thr["seam_ratio_max"], "<=")
    add("closed_seam", "centreline_rms_mm", cs["centreline_rms_mm"], thr["seam_centreline_rms_max_mm"], "<=")
    add("closed_seam", "colour_std", cs["colour_std"], thr["seam_colour_std_max"], "<=")
    add("closed_seam", "skin_fraction", cs["skin_fraction"], thr["seam_skin_fraction_min"], ">=")
    problems = ["local check %s: %s = %.3f violates %s %.3f" % (r["check"], r["metric"], r["value"], r["op"], r["limit"]) for r in rows if not r["ok"]]
    return problems, rows


# =============================================================== SOURCE-MATCHED TARGET METRICS (v12)
# The same functions measure the ORIGINAL Meshy eye (contracts/eye/relay-eye-source-target-v1.json) and a candidate render, in the same camera / pixel grid:
# eye forward, origin = the opening centroid (the pixel centre of the image), 1 pixel = px_mm.  Local coordinates: x along the eye axis a, y up.

def _local(cols, rows, n, px_mm):
    return (np.asarray(cols, float) + 0.5 - n / 2.0) * px_mm, (n / 2.0 - np.asarray(rows, float) - 0.5) * px_mm


def aperture_geometry(ap, px_mm):
    ap = np.asarray(ap, bool)
    n = ap.shape[0]
    ys, xs = np.nonzero(ap)
    X, Y = _local(xs, ys, n, px_mm)
    area = float(len(xs) * px_mm ** 2)
    width = float((xs.max() - xs.min() + 1) * px_mm)
    cx, cy = float(X.mean()), float(Y.mean())
    cov = np.cov(np.stack([X - cx, Y - cy]))
    w, v = np.linalg.eigh(cov)
    major = v[:, 1]
    ang = float(np.degrees(np.arctan2(major[1], major[0])))
    if ang > 90:
        ang -= 180
    if ang < -90:
        ang += 180
    col_h = ap.sum(0) * px_mm
    opening = float(col_h.max())
    bbox_h = float((ys.max() - ys.min() + 1) * px_mm)
    return dict(area_mm2=area, width_mm=width, vertical_opening_mm=opening, bbox_height_mm=bbox_h, aspect=float(width / opening), aspect_bbox=float(width / bbox_h),
                axis_angle_deg=ang, centroid_mm=[cx, cy])


def _arc_points(pts, i0, direction, s_px):
    """The contour point at arc length s_px from index i0 walking in `direction` (+1 / -1)."""
    n = len(pts)
    acc, i = 0.0, i0
    for _ in range(n):
        j = (i + direction) % n
        acc += float(np.linalg.norm(pts[j] - pts[i]))
        i = j
        if acc >= s_px:
            return pts[i]
    return pts[i]


def canthus_geometry(ap, px_mm, scales_mm=(1.5, 3.0), window_mm=5.0, wedge_rgb=None, warm_min=45.0):
    """Both canthi: position (local mm), interior angle between the two rims at each scale (chords from the tip to the contour point s mm along each rim), tangent continuity
    (|angle(small) - angle(large)|), and the area of the warm / non-sclera wedge inside the aperture within window_mm of the tip."""
    from scipy import ndimage as ndi
    ap = np.asarray(ap, bool)
    n = ap.shape[0]
    pts = _contour(ap)
    out = {}
    cols = np.flatnonzero(ap.any(0))
    for name, cx in (("left", int(cols.min())), ("right", int(cols.max()))):
        rows = np.flatnonzero(ap[:, cx])
        ty = float(rows.mean())
        i0 = int(np.argmin(np.hypot(pts[:, 0] - cx, pts[:, 1] - ty)))
        tip = pts[i0]
        ang = {}
        for s in scales_mm:
            p1 = _arc_points(pts, i0, +1, s / px_mm)
            p2 = _arc_points(pts, i0, -1, s / px_mm)
            v1, v2 = p1 - tip, p2 - tip
            ang[s] = float(np.degrees(np.arccos(np.clip(v1 @ v2 / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9), -1, 1))))
        X, Y = _local([cx], [ty], n, px_mm)
        d = dict(position_mm=[float(X[0]), float(Y[0])], interior_angle_deg={("%g" % s): ang[s] for s in scales_mm},
                 tangent_continuity_deg=float(abs(ang[scales_mm[0]] - ang[scales_mm[-1]])))
        if wedge_rgb is not None:
            rgb = np.asarray(wedge_rgb, float)
            yy, xx = np.mgrid[0:n, 0:n]
            win = np.hypot(xx - cx, yy - ty) <= window_mm / px_mm
            chroma = rgb.max(-1) - rgb.min(-1)
            blue = (rgb[..., 2] > rgb[..., 0] + 25) & (rgb[..., 2] > rgb[..., 1])
            dark = rgb.max(-1) < DARK
            wedge = ap & win & (chroma >= warm_min) & ~blue & ~dark
            wedge = ndi.binary_opening(wedge, iterations=1)
            d["wedge_area_mm2"] = float(wedge.sum() * px_mm ** 2)
        out[name] = d
    return out


def band_profile(rgb, ap, px_mm, tip_exclude_mm, n_samples=21, dark_max=DARK, max_mm=30.0):
    """Thickness (mm, along the normal) of the dark upper band above the upper aperture edge at n_samples positions t in [0,1] of the aperture width (tip_exclude_mm at each end
    excluded), the local min / max, and the angle (deg) of the least-squares lines through the lower edge of the band (the aperture top) and its upper edge."""
    rgb = np.asarray(rgb, float)
    dark = rgb.max(-1) < dark_max
    c0, c1 = _tips(ap)
    k0 = int(round(tip_exclude_mm / px_mm))
    ts = np.linspace(0.0, 1.0, n_samples)
    xs_s = c0 + k0 + ts * (c1 - c0 - 2 * k0)
    cap = int(max_mm / px_mm)
    tops, ups = {}, {}
    for c in range(c0 + k0, c1 - k0 + 1):
        col = np.flatnonzero(ap[:, c])
        if not len(col):
            continue
        top = col[0]
        k, y = 0, top - 1
        while y >= 0 and dark[y, c] and k < cap:
            k += 1
            y -= 1
        tops[c], ups[c] = top, top - k
    cs = np.array(sorted(tops))
    topv = np.array([tops[c] for c in cs], float)
    upv = np.array([ups[c] for c in cs], float)
    slope = np.gradient(topv, cs * 1.0)
    th_all = (topv - upv) * px_mm / np.sqrt(1.0 + slope ** 2)
    th = np.interp(xs_s, cs, th_all)

    def fit(arr):
        return float(np.degrees(np.arctan(-np.polyfit(cs * px_mm, arr * px_mm, 1)[0])))
    pad = np.r_[th[0], th, th[-1]]
    med3 = np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)          # a single-sample dip (a light shard of the painting) is not the band
    return dict(t=[float(x) for x in ts], thickness_mm=[float(x) for x in th], thickness_median3_mm=[float(x) for x in med3], min_mm=float(th.min()), max_mm=float(th.max()), mean_mm=float(th.mean()),
                lower_edge_angle_deg=fit(topv), upper_edge_angle_deg=fit(upv))


def lower_lid_treatment(rgb, ap, px_mm, tip_exclude_mm, strip_mm=(0.3, 1.5), dark_max=DARK):
    """Dark fraction (and mean colour) of the strip just below the lower aperture edge: a black ring around the lower lid shows as a high fraction."""
    rgb = np.asarray(rgb, float)
    c0, c1 = _tips(ap)
    k0 = int(round(tip_exclude_mm / px_mm))
    a, b = int(round(strip_mm[0] / px_mm)), int(round(strip_mm[1] / px_mm))
    px, dk = [], []
    for c in range(c0 + k0, c1 - k0 + 1):
        col = np.flatnonzero(ap[:, c])
        if not len(col):
            continue
        bot = col[-1]
        if bot + b >= ap.shape[0]:
            continue
        seg = rgb[bot + a:bot + b, c]
        px.append(seg)
        dk.append((seg.max(-1) < dark_max).mean())
    seg = np.concatenate(px, 0) if px else np.zeros((1, 3))
    return dict(dark_fraction=float(np.mean(dk)) if dk else 0.0, mean_rgb=[float(x) for x in seg.mean(0)])


def iris_exposure(rgb, ap, circle_px, pupil_ratio, px_mm, dark_max=DARK):
    """Visible iris (blue + pupil) fraction of the aperture width and area, and the occlusion of the iris disc by dark band pixels (non-pupil)."""
    from factory.qa import eye_measure as M
    ip = M.iris_pupil(np.asarray(rgb, float), ap, circle_px, px_mm)
    ov = liner_iris_overlap(rgb, ap, circle_px, pupil_ratio, px_mm, dark_max)
    return dict(visible_width_mm=float(ip["iris_width_mm"]), fraction_of_aperture_width=float(ip["iris_fraction_of_aperture_width"]),
                area_fraction_of_aperture=float(ip["iris_area_fraction_of_aperture"]), occlusion_by_band=float(ov["fraction"]))


def sclera_colour(rgb, ap, circle_px, lum_min=120.0, chroma_max=45.0):
    """Median colour of the sclera-like (bright, low chroma, not blue) aperture pixels left and right of the iris."""
    rgb = np.asarray(rgb, float)
    cx, cy, r = circle_px
    yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
    lum = rgb.mean(-1)
    chroma = rgb.max(-1) - rgb.min(-1)
    blue = (rgb[..., 2] > rgb[..., 0] + 25) & (rgb[..., 2] > rgb[..., 1])
    m = ap & (lum >= lum_min) & (chroma <= chroma_max) & ~blue & (np.hypot(xx - cx, yy - cy) > 1.15 * r)
    out = {}
    for name, sel in (("left", xx < cx), ("right", xx > cx)):
        v = rgb[m & sel]
        out[name] = [float(x) for x in np.median(v, axis=0)] if len(v) > 50 else None
    return out


def target_metrics(rgb, ap, circle_px, pupil_ratio, px_mm, method):
    """Every source-matched metric of one view.  `method` carries the parameters (they are part of the hash-bound target contract)."""
    from factory.qa.eye_measure import largest_component
    ap = largest_component(ap)
    return dict(aperture=aperture_geometry(ap, px_mm),
                canthus=canthus_geometry(ap, px_mm, tuple(method["canthus_scales_mm"]), method["canthus_window_mm"], rgb, method["wedge_chroma_min"]),
                band=band_profile(rgb, ap, px_mm, method["tip_exclude_mm"], int(method["band_samples"]), method["dark_max"], method["band_max_mm"]),
                iris=iris_exposure(rgb, ap, circle_px, pupil_ratio, px_mm, method["dark_max"]),
                sclera=sclera_colour(rgb, ap, circle_px, method["sclera_lum_min"], method["sclera_chroma_max"]),
                lower_lid=lower_lid_treatment(rgb, ap, px_mm, method["tip_exclude_mm"], tuple(method["lower_strip_mm"]), method["dark_max"]))


def dark_region(rgb, ap, px_mm, dark_max, reach_mm):
    """The dark band: dark pixels connected to the aperture, within reach_mm of it (the eyebrow and other dark features further away are not the band)."""
    from scipy import ndimage as ndi
    rgb = np.asarray(rgb, float)
    dark = rgb.max(-1) < dark_max
    d = ndi.distance_transform_edt(~ap) * px_mm
    cand = (dark | ap) & (d <= reach_mm)
    lab, n = ndi.label(cand)
    if not n:
        return ap.copy()
    ids = np.unique(lab[ap])
    ids = ids[ids > 0]
    return np.isin(lab, ids)


def skin_halo(rgb, region, px_mm, from_mm, to_mm, base_from_mm, base_to_mm, skin_min_channel=120.0):
    """p99 CIELAB distance of the lid skin in the ring from_mm .. to_mm outside `region` to the surrounding skin (ring base_from .. base_to): a pale / dark outline or
    discoloration around the band shows as a large value."""
    from scipy import ndimage as ndi
    rgb = np.asarray(rgb, float)
    d = ndi.distance_transform_edt(~region) * px_mm
    ring = (d >= from_mm) & (d <= to_mm)
    base = (d >= base_from_mm) & (d <= base_to_mm) & (rgb.max(-1) >= skin_min_channel)
    if ring.sum() < 50 or base.sum() < 50:
        return dict(p99_de=0.0, ring_pixels=int(ring.sum()))
    sk = np.median(rgb[base], axis=0)
    lab = _lab(rgb)
    de = np.linalg.norm(lab - _lab(sk[None, :])[0], axis=-1)
    return dict(p99_de=float(np.percentile(de[ring], 99)), ring_pixels=int(ring.sum()), baseline_rgb=[float(x) for x in sk])


def closed_seam_taper(rgb_closed, ap_neutral, px_mm, tip_exclude_mm, n_samples, dark_max, reach_mm):
    """Blink 100: thickness profile of the dark closed stripe along the neutral aperture width, and the end thickness / median ratios at both ends (t in [0.05,0.15], [0.85,0.95])."""
    from scipy import ndimage as ndi
    rgb = np.asarray(rgb_closed, float)
    dark = rgb.max(-1) < dark_max
    c0, c1 = _tips(ap_neutral)
    ys, xs = np.nonzero(ap_neutral)
    box = np.zeros_like(dark)
    pad = int(round(reach_mm / px_mm))
    box[max(ys.min() - pad, 0):ys.max() + pad, max(c0 - pad, 0):c1 + pad + 1] = True            # the painted band reaches beyond the canthi
    lab, n = ndi.label(dark & box)
    if not n:
        return dict(thickness_mm=[0.0] * n_samples, end_ratio=dict(left=0.0, right=0.0), median_mm=0.0, region=np.zeros_like(dark))
    sizes = ndi.sum(dark & box, lab, range(1, n + 1))
    main = lab == 1 + int(np.argmax(sizes))
    # the stripe: every dark pixel connected to the main component through gaps of at most 1 mm (a streaked band splits into pieces)
    grow = ndi.binary_dilation(dark & box, iterations=max(1, int(round(1.0 / px_mm))))
    lab2, _ = ndi.label(grow)
    ids = np.unique(lab2[main])
    comp = (dark & box) & np.isin(lab2, ids[ids > 0])
    k0 = int(round(tip_exclude_mm / px_mm))
    ts = np.linspace(0.0, 1.0, n_samples)
    xs_s = (c0 + k0 + ts * (c1 - c0 - 2 * k0)).astype(int)
    th = np.array([comp[:, c].sum() * px_mm for c in xs_s])
    mid = float(np.median(th[(ts >= 0.2) & (ts <= 0.8)]))
    mid = max(mid, 1e-6)
    ends = dict(left=float(th[ts <= 0.05 + 1e-9].mean() / mid), right=float(th[ts >= 0.95 - 1e-9].mean() / mid))
    return dict(thickness_mm=[float(x) for x in th], end_ratio=ends, median_mm=mid, region=comp)


def _de(rgb_a, rgb_b):
    a = _lab(np.asarray(rgb_a, float)[None, :])[0]
    b = _lab(np.asarray(rgb_b, float)[None, :])[0]
    return float(np.linalg.norm(a - b))


def target_measure(rgb_n, ap_n, rgb_closed, circle_px, pupil_ratio, px_mm, method):
    """Everything the v12 judge needs from the neutral and the Blink 100 render of one candidate (same function family as the target contract)."""
    from factory.qa.eye_measure import largest_component
    ap_n = largest_component(ap_n)
    tm = target_metrics(rgb_n, ap_n, circle_px, pupil_ratio, px_mm, method)
    band = dark_region(rgb_n, ap_n, px_mm, method["dark_max"], 14.0)
    out = dict(metrics=tm, halo_neutral=skin_halo(rgb_n, band, px_mm, method["halo_from_mm"], method["halo_to_mm"], method["halo_base_from_mm"], method["halo_base_to_mm"]))
    if rgb_closed is not None:
        cs = closed_seam_taper(rgb_closed, ap_n, px_mm, method["tip_exclude_mm"], int(method["seam_samples"]), method["dark_max"], 14.0)
        reg = cs.pop("region")
        out["closed"] = dict(taper=cs, halo=skin_halo(rgb_closed, reg, px_mm, method["halo_from_mm"], method["halo_to_mm"], method["halo_base_from_mm"], method["halo_base_to_mm"]))
    return out


def judge_target(meas, target):
    """(problems, rows) of a candidate (target_measure output) against the source-derived target contract (dict).  Every row: dict(check, metric, value, target, tol, ok)."""
    tol = target["tolerances"]
    tm, tg = meas["metrics"], target["metrics"]
    rows = []

    def add(check, metric, value, tgt, tolerance, ok, kind):
        rows.append(dict(check=check, metric=metric, value=float(value) if value == value else float("nan"), target=(float(tgt) if tgt is not None else None), tolerance=tolerance,
                         kind=kind, ok=bool(ok) and value == value))

    def rel(check, metric, v, t, r):
        add(check, metric, v, t, r, abs(v / t - 1.0) <= r, "relative")

    def absd(check, metric, v, t, a):
        add(check, metric, v, t, a, abs(v - t) <= a, "absolute")

    def upto(check, metric, v, limit, base=None):
        add(check, metric, v, base, limit, v <= limit, "max")
    a, ta = tm["aperture"], tg["aperture"]
    rel("aperture", "aspect_bbox_width_over_height", a["aspect_bbox"], ta["aspect_bbox"], tol["aspect_rel"])
    rel("aperture", "aspect_vertical_opening", a["aspect"], ta["aspect"], tol["aspect_rel"])
    rel("aperture", "area_mm2", a["area_mm2"], ta["area_mm2"], tol["area_rel"])
    absd("aperture", "axis_angle_deg", a["axis_angle_deg"], ta["axis_angle_deg"], tol["axis_angle_deg"])
    for side in ("left", "right"):
        c, tc = tm["canthus"][side], tg["canthus"][side]
        dist = float(np.hypot(c["position_mm"][0] - tc["position_mm"][0], c["position_mm"][1] - tc["position_mm"][1]))
        upto("canthus", side + "_position_error_mm", dist, tol["canthus_position_mm"])
        for s, tl in zip(sorted(c["interior_angle_deg"], key=float), tol["canthus_angle_deg"]):
            absd("canthus", "%s_interior_angle_%smm" % (side, s), c["interior_angle_deg"][s], tc["interior_angle_deg"][s], tl)
        upto("canthus", side + "_tangent_continuity_deg", c["tangent_continuity_deg"], tc["tangent_continuity_deg"] + tol["canthus_continuity_extra_deg"], tc["tangent_continuity_deg"])
        upto("canthus", side + "_wedge_area_mm2", c["wedge_area_mm2"], tol["wedge_area_mm2"], tc["wedge_area_mm2"])
    b, tb = tm["band"], tg["band"]
    ts = np.array(tb["t"])
    src_prof = np.array(tb["thickness_median3_mm"])
    dt = tol["canthus_position_mm"] / max(tg["aperture"]["width_mm"] - 2.0 * target["method"]["tip_exclude_mm"], 1e-6)           # the position tolerance along the aperture, in units of t
    for i, t in enumerate(ts):
        if 0.1 - 1e-9 <= t <= 0.9 + 1e-9:
            tgt = float(src_prof[i])
            # the band is judged against the source profile over +- the canthus position tolerance along the aperture (a step of the painted band cannot be placed better than that)
            near = np.interp([max(t - dt, 0.0), t, min(t + dt, 1.0)], ts, src_prof)
            lo, hi = float(near.min()), float(near.max())
            limit = max(tol["band_rel"] * tgt, tol["band_abs_mm"])
            v = b["thickness_mm"][i]
            rows.append(dict(check="band", metric="thickness_t%.2f_mm" % t, value=float(v), target=tgt, tolerance=[lo - limit, hi + limit], kind="interval", ok=bool(lo - limit <= v <= hi + limit)))
    absd("band", "lower_edge_angle_deg", b["lower_edge_angle_deg"], tb["lower_edge_angle_deg"], tol["band_angle_deg"][0])
    absd("band", "upper_edge_angle_deg", b["upper_edge_angle_deg"], tb["upper_edge_angle_deg"], tol["band_angle_deg"][1])
    i_, ti = tm["iris"], tg["iris"]
    absd("iris", "fraction_of_aperture_width", i_["fraction_of_aperture_width"], ti["fraction_of_aperture_width"], tol["iris_fraction_abs"])
    absd("iris", "occlusion_by_band", i_["occlusion_by_band"], ti["occlusion_by_band"], tol["iris_occlusion_abs"])
    for side in ("left", "right"):
        if tm["sclera"].get(side) and tg["sclera"].get(side):
            upto("sclera", side + "_delta_e", _de(tm["sclera"][side], tg["sclera"][side]), tol["sclera_delta_e"])
        else:
            add("sclera", side + "_delta_e", float("nan"), None, tol["sclera_delta_e"], False, "max")
    upto("lower_lid", "dark_fraction", tm["lower_lid"]["dark_fraction"], tg["lower_lid"]["dark_fraction"] + tol["lower_dark_extra"], tg["lower_lid"]["dark_fraction"])
    upto("halo", "neutral_p99_de", meas["halo_neutral"]["p99_de"], tol["halo_p99_de"])
    if "closed" in meas:
        er, ter = meas["closed"]["taper"]["end_ratio"], target["closed_seam_end_ratio"]
        for side in ("left", "right"):
            upto("closed_seam", side + "_end_ratio", er[side], tol["seam_end_ratio_max"], ter[side])
        upto("closed_seam", "halo_p99_de", meas["closed"]["halo"]["p99_de"], tol["halo_p99_de"])
    problems = ["target check %s: %s = %.3f vs %s (tol %s)" % (r["check"], r["metric"], r["value"], r["target"], r["tolerance"]) for r in rows if not r["ok"]]
    return problems, rows


def measure_retained(r_neutral, ap_neutral, circle_px, pupil_ratio, px_mm, thr, source_iris_width_mm=None):
    """The v11 local checks that the source-matched target does not replace: grey ticks at the canthi, lower-rim colour continuity, iris / pupil edge widths."""
    from factory.qa.eye_measure import largest_component
    ap_neutral = largest_component(ap_neutral)
    tipx, dk, sm = thr["local_tip_exclude_mm"], thr["local_dark_max"], thr["local_sample_mm"]
    return dict(canthus=canthus(r_neutral, ap_neutral, px_mm, thr["canthus_window_mm"], thr["grey_chroma_max"], thr["grey_lum_min"], thr["grey_lum_max"], thr["turn_step_mm"],
                                thr["grey_open_px"], dark_max=dk),
                lower_rim=lower_rim(r_neutral, ap_neutral, px_mm, tipx, tuple(thr["lower_rim_offsets_mm"]), sm, thr["lower_rim_window_mm"]),
                edges=edges(r_neutral, ap_neutral, circle_px, pupil_ratio, px_mm, source_iris_width_mm))


def judge_retained(v, thr):
    rows = []

    def add(check, metric, value, limit):
        ok = value <= limit and value == value
        rows.append(dict(check=check, metric=metric, value=float(value), target=None, tolerance=float(limit), kind="max", ok=bool(ok)))
    for side in ("left", "right"):
        add("canthus", side + "_grey_pixels", v["canthus"][side]["grey_pixels"], thr["canthus_grey_pixels_max"])
    add("lower_rim", "max_jump_de", v["lower_rim"]["max_jump"], thr["lower_rim_jump_max"])
    add("lower_rim", "max_local_deviation_de", v["lower_rim"]["max_local_deviation"], thr["lower_rim_deviation_max"])
    add("edges", "pupil_edge_mm", v["edges"]["pupil_edge_mm"], thr["pupil_edge_max_mm"])
    add("edges", "limbus_edge_mm", v["edges"]["limbus_edge_mm"], thr["limbus_edge_max_mm"])
    if "iris_width_error" in v["edges"]:
        add("edges", "iris_width_error", v["edges"]["iris_width_error"], thr["iris_width_error_max"])
    problems = ["local check %s: %s = %.3f violates <= %.3f" % (r["check"], r["metric"], r["value"], r["tolerance"]) for r in rows if not r["ok"]]
    return problems, rows


# ------------------------------------------------------------------ v2: FULL-MASK appearance evidence (contour level, not scalar averages)
# Pure functions over images / masks.  They DERIVE masks from a render; comparing them with SOURCE masks needs a hash-bound source capture that does not exist yet
# (contracts/identity/visual/relay.json -> missing_for_operational_use), so nothing here is a verdict.

def upper_band_mask(rgb, ap, px_mm, tip_exclude_mm, max_mm=30.0, dark_max=DARK):
    """Every dark pixel in the run directly above the upper aperture edge, column by column (the full thick angled band, not its mean thickness)."""
    rgb = np.asarray(rgb, float)
    dark = rgb.max(-1) < dark_max
    out = np.zeros(ap.shape, bool)
    c0, c1 = _tips(ap)
    k0 = int(round(tip_exclude_mm / px_mm))
    cap = int(max_mm / px_mm)
    for c in range(c0 + k0, c1 - k0 + 1):
        col = np.flatnonzero(ap[:, c])
        if not len(col):
            continue
        y, k = col[0] - 1, 0
        while y >= 0 and dark[y, c] and k < cap:
            out[y, c] = True
            y -= 1
            k += 1
    return out


def lower_lid_mask(rgb, ap, px_mm, tip_exclude_mm, strip_mm=(0.3, 1.5), dark_max=DARK):
    """Dark pixels in the strip just below the lower aperture edge (a black lower-lid outline shows as a populated mask)."""
    rgb = np.asarray(rgb, float)
    dark = rgb.max(-1) < dark_max
    out = np.zeros(ap.shape, bool)
    c0, c1 = _tips(ap)
    k0 = int(round(tip_exclude_mm / px_mm))
    a, b = int(round(strip_mm[0] / px_mm)), int(round(strip_mm[1] / px_mm))
    for c in range(c0 + k0, c1 - k0 + 1):
        col = np.flatnonzero(ap[:, c])
        if not len(col):
            continue
        bot = col[-1]
        out[bot + a:bot + b, c] = dark[bot + a:bot + b, c]
    return out


def canthus_masks(ap, px_mm, window_mm=3.0):
    """Aperture pixels within window_mm (along the eye axis) of each tip: {'left_tip', 'right_tip'} (image sides; the contract names which is inner)."""
    c0, c1 = _tips(ap)
    w = int(round(window_mm / px_mm))
    left, right = np.zeros_like(ap, bool), np.zeros_like(ap, bool)
    left[:, c0:c0 + w + 1] = ap[:, c0:c0 + w + 1]
    right[:, max(c1 - w, 0):c1 + 1] = ap[:, max(c1 - w, 0):c1 + 1]
    return {"left_tip": left, "right_tip": right}


def mask_set(rgb_neutral, ap, rgb_closed, px_mm, tip_exclude_mm, inner_side, *, n_samples=21, reach_mm=8.0, dark_max=DARK):
    """All masks a region verdict needs from one neutral + one Blink-100 render; inner_side is 'left' or 'right' (image side of the inner canthus)."""
    cm = canthus_masks(ap, px_mm)
    outer = "right" if inner_side == "left" else "left"
    seam = closed_seam_taper(rgb_closed, ap, px_mm, tip_exclude_mm, n_samples, dark_max, reach_mm)
    return {"upper_band_mask": upper_band_mask(rgb_neutral, ap, px_mm, tip_exclude_mm, dark_max=dark_max),
            "lower_lid_mask": lower_lid_mask(rgb_neutral, ap, px_mm, tip_exclude_mm, dark_max=dark_max),
            "aperture_mask": np.asarray(ap, bool),
            "inner_canthus_mask": cm[inner_side + "_tip"], "outer_canthus_mask": cm[outer + "_tip"],
            "blink100_mask": np.asarray(seam["region"], bool),
            "blink100_thickness_mm": list(seam["thickness_mm"])}


def mask_evidence(candidate_masks, source_masks):
    """Per-mask {iou, area_ratio, boundary_roughness} for every mask present in both sets -- the `mask_evidence` section eye_region_verdict reads.
    A mask missing from either set is simply absent (so the verdict stays UNMEASURED)."""
    from factory.qa.face_fidelity import contour_comparison
    ev = {}
    for k, v in candidate_masks.items():
        if k.endswith("_mask") and k in source_masks:
            ev[k] = contour_comparison(v, source_masks[k])
    return ev


def seam_profile_difference(candidate_thickness_mm, source_thickness_mm):
    """Local profile comparison of the Blink-100 seam: max and p95 absolute thickness difference (mm) and the largest end-vs-middle taper difference."""
    c, s = np.asarray(candidate_thickness_mm, float), np.asarray(source_thickness_mm, float)
    if c.shape != s.shape or not len(c):
        raise ValueError("seam profiles must have equal non-zero length")
    d = np.abs(c - s)

    def taper(t):
        mid = max(float(np.median(t[len(t) // 5: -(len(t) // 5) or None])), 1e-6)
        return float(t[0] / mid), float(t[-1] / mid)
    ct, st = taper(c), taper(s)
    return {"max_abs_mm": float(d.max()), "p95_abs_mm": float(np.percentile(d, 95)),
            "taper_end_ratio_diff": [abs(ct[0] - st[0]), abs(ct[1] - st[1])]}
