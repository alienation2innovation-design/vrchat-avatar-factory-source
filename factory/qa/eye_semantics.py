"""Gates for Relay's eye SEMANTICS (eyebrow / upper lid-eyeliner / aperture / eyeball) and the Blink contract.

Pure functions returning problem lists.  Truth (Gary + Codex, screenshots 944-947): the thick black region directly
above the eyeball is the UPPER EYELID / EYELINER surface and moves with a Blink; the black strip higher on the
forehead is the EYEBROW and is stationary.  Neither may be discarded or left on the stationary face, and the
eyebrow must never enter the lid mask.

The oracle is the VERIFIER's class masks (HSV k-means, recomputed independently); thresholds are physical and
fixed in advance (`THRESHOLDS`):
  agreement  two independent segmentations place a blurred edge within ~0.5 mm of each other, so 1 - IoU of a
             class may be at most perimeter x 0.5 mm / area (capped at 0.30).
  control    a control point is probed 0.7 mm (1.4 texel) either side of the boundary along its normal.
  arch       a hidden-edge arch may not be within 0.25 mm of visibly painted sclera/iris
             (the first 0.8 mm at each anchor is exempt: that is where the lid edge meets the paint).
  blink      every lid texel (100 %) must be in the upper-lid deformation set; zero eyebrow texels in any moving set;
             a budget triangle with at least 3 lid texels AND at least 3 non-lid texels is PARTIAL and must be on the split
             plan (below 3 texels = 0.03 mm2 is rasterisation noise and is counted separately).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

CLASS = dict(face=0, eyebrow=1, upper_lid=2, sclera=3, iris=4, pupil=5)
MOVING = ("upper_lid", "lower_lid", "eyeball")

THRESHOLDS = {
    "agreement_band_mm": 0.5,
    "agreement_cap": 0.30,
    "pupil_in_lid_fraction_max": 0.10,
    "brow_lid_gap_mm_min": 1.0,
    "wing_recall_min": 0.85,
    "control_probe_mm": 0.7,
    "control_interior_depth_mm": 0.5,
    "control_apex_skip_mm": 1.2,
    "arch_paint_tol_mm": 0.25,
    "arch_end_exempt_mm": 0.8,
    "arch_turn_jump_deg": 25.0,
    "partial_eps": 0.02,
    "noise_texels": 3,
    "boundary_follow_fraction_max": 0.01,
}


# ------------------------------------------------------------ class masks

def _perimeter_mm(mask, res_m):
    import cv2
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return float(sum(cv2.arcLength(c, True) for c in cnts)) * res_m * 1000.0


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def check_class_agreement(gen, ver, res_m, classes=("eyebrow", "upper_lid", "sclera", "iris")):
    """Generator masks vs the VERIFIER's independently recomputed masks (pupil is reported, not gated)."""
    T = THRESHOLDS
    problems, m = [], {}
    px_mm2 = (res_m * 1000.0) ** 2
    for k in list(classes) + ["pupil"]:
        g, v = np.asarray(gen[k], bool), np.asarray(ver[k], bool)
        val = iou(g, v)
        area = float(max(g.sum(), v.sum()) * px_mm2)
        allow = min(_perimeter_mm(g | v, res_m) * T["agreement_band_mm"] / max(area, 1e-9), T["agreement_cap"]) if area else 0.0
        m[k] = dict(iou=val, generator_area_mm2=float(g.sum() * px_mm2), verifier_area_mm2=float(v.sum() * px_mm2), allowed_1_minus_iou=allow,
                    gated=k in classes)
        if k in classes and (1 - val) > allow:
            problems.append("agreement: %s IoU %.3f (1-IoU %.3f > allowed %.3f)" % (k, val, 1 - val, allow))
    return problems, m


def check_semantic_separation(gen, ver, res_m, hidden_span_mm=0.0):
    """Eyebrow never in the lid; pupil never lid; classes disjoint; the brow is separated from the lid by skin."""
    T = THRESHOLDS
    problems, m = [], {}
    brow, lid = np.asarray(gen["eyebrow"], bool), np.asarray(gen["upper_lid"], bool)
    px_mm2 = (res_m * 1000.0) ** 2
    both = int((brow & lid).sum())
    m["eyebrow_in_lid_px"] = both
    m["eyebrow_in_lid_mm2"] = both * px_mm2
    if both:
        problems.append("semantics: %d eyebrow texels (%.1f mm2) are inside the upper-lid mask" % (both, both * px_mm2))
    vb = np.asarray(ver["eyebrow"], bool)
    vb_in = int((vb & lid).sum())
    m["verifier_eyebrow_in_lid_px"] = vb_in
    if vb_in:
        problems.append("semantics: %d verifier-eyebrow texels lie inside the generator lid mask (eyebrow merged into lid)" % vb_in)
    names = ("eyebrow", "upper_lid", "sclera", "iris", "pupil")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ov = int((np.asarray(gen[a], bool) & np.asarray(gen[b], bool)).sum())
            if ov:
                problems.append("semantics: classes %s and %s overlap by %d texels" % (a, b, ov))
    vp = np.asarray(ver["pupil"], bool)
    if vp.any():
        frac = float((vp & lid).sum() / vp.sum())
        area = float(vp.sum() * px_mm2)
        # where the lid edge is hidden (black pupil on black lid) the two methods may differ by up to ~1 mm along the
        # whole hidden span: that band, as a share of the pupil, is the most the lid may legitimately overlap it
        allow = max(T["pupil_in_lid_fraction_max"], min(0.5, 1.0 * hidden_span_mm / max(area, 1e-9)))
        m["verifier_pupil_in_lid_fraction"] = frac
        m["pupil_in_lid_allowed"] = allow
        if frac > allow:
            problems.append("semantics: %.0f %% of the (verifier) pupil is inside the lid mask (> %.0f %% allowed): pupil mistaken for lid" % (100 * frac, 100 * allow))
    if brow.any() and lid.any():
        d = ndi.distance_transform_edt(~lid) * res_m * 1000.0
        gap = float(d[brow].min())
        m["eyebrow_to_lid_gap_mm"] = gap
        if gap < T["brow_lid_gap_mm_min"]:
            problems.append("semantics: eyebrow is only %.2f mm from the lid mask (must be separated by skin)" % gap)
    return problems, m


def check_lid_completeness(gen_lid, ver_lid, apex_cols, res_m, half):
    """Full shape incl. canthus WINGS: recall of the verifier lid, and of its parts beyond each canthus."""
    T = THRESHOLDS
    gen_lid, ver_lid = np.asarray(gen_lid, bool), np.asarray(ver_lid, bool)
    n = ver_lid.shape[1]
    xs = -half + (np.arange(n) + 0.5) * res_m
    problems, m = [], {}
    recall = float((gen_lid & ver_lid).sum() / max(ver_lid.sum(), 1))
    m["recall"] = recall
    m["precision"] = float((gen_lid & ver_lid).sum() / max(gen_lid.sum(), 1))
    for name, sel in (("low_x_wing", xs < apex_cols[0] - 0.0005), ("high_x_wing", xs > apex_cols[1] + 0.0005)):
        region = ver_lid & sel[None, :]
        mm2 = float(region.sum() * (res_m * 1000) ** 2)
        r = float((gen_lid & region).sum() / max(region.sum(), 1)) if region.any() else 1.0
        m[name] = dict(verifier_area_mm2=mm2, recall=r)
        if mm2 >= 3.0 and r < T["wing_recall_min"]:
            problems.append("lid: %s covered only %.0f %% (< %.0f %%) - canthus extension missing" % (name, 100 * r, 100 * T["wing_recall_min"]))
    allow = T["agreement_cap"]
    if recall < 1 - allow:
        problems.append("lid: only %.0f %% of the verifier lid is in the lid mask" % (100 * recall))
    return problems, m


# -------------------------------------------------------- control points

def _tangent_at(curve, p):
    c = np.asarray(curve, float)
    d = np.hypot(c[:, 0] - p[0], c[:, 1] - p[1])
    k = int(np.argmin(d))
    a, b = c[max(k - 2, 0)], c[min(k + 2, len(c) - 1)]
    t = b - a
    return t / max(np.hypot(*t), 1e-12)


def _lid(ver):
    return ver["lid"] if "lid" in ver else ver["upper_lid"]


def check_control_points(points, curve, ver, kind, half, res, apexes=()):
    """Two-sided test of every proposed control point.

    upper: lid-black above the boundary AND visible eyeball paint (sclera/iris, not pupil) below it;
    lower: visible paint above AND not-eyeball (skin / outline) below.  A point deep inside the eyeball mask
    (iris, sclera or pupil) fails outright - this is the v2 'dotted points' bug."""
    import cv2
    T = THRESHOLDS
    pts = np.asarray(points, float)
    n = _lid(ver).shape[0]
    lid = ndi.binary_dilation(_lid(ver), iterations=1)
    paint = (ver["sclera"] | ver["iris"]) & ~ver["pupil"]
    eyeball = ver["sclera"] | ver["iris"] | ver["pupil"]
    depth = cv2.distanceTransform(eyeball.astype(np.uint8), cv2.DIST_L2, 5) * res * 1000.0
    paint_d = ndi.binary_dilation(paint, iterations=1)
    d = T["control_probe_mm"] / 1000.0

    def at(mask, q):
        i = int(np.clip(round((q[0] + half) / res - 0.5), 0, n - 1))
        j = int(np.clip(round((q[1] + half) / res - 0.5), 0, n - 1))
        return bool(mask[j, i]), float(depth[j, i])

    problems, bad, skipped = [], [], 0
    for idx, p in enumerate(pts):
        if any(np.hypot(p[0] - a[0], p[1] - a[1]) < T["control_apex_skip_mm"] / 1000.0 for a in apexes):
            skipped += 1
            continue
        t = _tangent_at(curve, p)
        nrm = np.array([-t[1], t[0]])
        if nrm[1] < 0:
            nrm = -nrm
        above, below = p + nrm * d, p - nrm * d
        _, dep = at(lid, p)
        why = []
        if dep > T["control_interior_depth_mm"]:
            why.append("%.2f mm inside the eyeball" % dep)
        if kind == "upper":
            if not at(lid, above)[0]:
                why.append("no lid-black above")
            if not at(paint_d, below)[0]:
                why.append("no visible eyeball paint below")
        else:
            if not at(paint_d, above)[0]:
                why.append("no visible eyeball paint above")
            if at(eyeball, below)[0]:
                why.append("eyeball below the lower lid line")
        if why:
            bad.append(idx)
            problems.append("control point %s[%d]: %s" % (kind, idx, ", ".join(why)))
    return problems, dict(count=int(len(pts)), failing=bad, skipped_near_canthus=skipped)


def check_arch(spans_x, curve, ver, apex_info, half, res):
    """A bridged span is an ARCH: C2-quintic (never a chord), tangent-continuous, running through black only."""
    T = THRESHOLDS
    problems, m = [], dict(spans=len(spans_x))
    n = _lid(ver).shape[0]
    paint = (ver["sclera"] | ver["iris"]) & ~ver["pupil"]
    tol = max(int(round(T["arch_paint_tol_mm"] / (res * 1000))), 1)
    near_paint = ndi.binary_dilation(paint, iterations=tol)
    c = np.asarray(curve, float)
    for k, (a, b) in enumerate(spans_x):
        sel = (c[:, 0] >= a + T["arch_end_exempt_mm"] / 1000.0) & (c[:, 0] <= b - T["arch_end_exempt_mm"] / 1000.0)
        P = c[sel]
        if not len(P):
            continue
        i = np.clip(np.round((P[:, 0] + half) / res - 0.5).astype(int), 0, n - 1)
        j = np.clip(np.round((P[:, 1] + half) / res - 0.5).astype(int), 0, n - 1)
        viol = int(near_paint[j, i].sum())
        m["span_%d_painted_samples" % k] = viol
        if viol:
            problems.append("arch: span %d passes within %.2f mm of visibly painted iris/sclera at %d samples" % (k, T["arch_paint_tol_mm"], viol))
    for k, inf in enumerate(apex_info):
        if inf.get("mode") not in ("C2-quintic", "measured-edge"):
            problems.append("arch: span %d is a %s, not a tangent/curvature-continuous arch (a chord)" % (k, inf.get("mode")))
    # tangent continuity at the span ends (dense curve turning angle across the junction)
    ang = np.degrees(np.unwrap(np.arctan2(np.diff(c[:, 1]), np.diff(c[:, 0]))))
    jump = np.abs(np.diff(ang))
    worst = 0.0
    for a, b in spans_x:
        for xe in (a, b):
            k = int(np.argmin(np.abs(c[1:-1, 0] - xe)))
            worst = max(worst, float(jump[max(k - 1, 0):k + 2].max()))
    m["max_tangent_jump_deg_at_anchors"] = worst
    if worst > T["arch_turn_jump_deg"]:
        problems.append("arch: tangent jumps %.1f deg at an anchor (> %.0f)" % (worst, T["arch_turn_jump_deg"]))
    return problems, m


# ------------------------------------------------------- Blink contract

def triangle_coverage(class_px, tri_px, cls="upper_lid"):
    """Per budget triangle: total texels, lid texels, coverage fraction."""
    valid = tri_px >= 0
    ids, inv = np.unique(tri_px[valid], return_inverse=True)
    total = np.bincount(inv, minlength=len(ids))
    code = CLASS[cls]
    lid = np.bincount(inv, weights=(class_px[valid] == code).astype(float), minlength=len(ids))
    return ids, total, lid, lid / np.maximum(total, 1)


def effective_assignment(class_px, tri_px, assignment, split_plan):
    """Per-texel moving set: whole-triangle assignment, or class-based inside triangles planned for splitting."""
    out = np.full(class_px.shape, "stationary", dtype=object)
    split = set(int(t) for t in split_plan)
    by = {}
    for t, a in assignment.items():
        by.setdefault(a, []).append(int(t))
    for a, ts in by.items():
        out[np.isin(tri_px, ts)] = a
    if split:
        sm = np.isin(tri_px, list(split))
        out[sm & (class_px == CLASS["upper_lid"])] = "upper_lid"
        eb = sm & np.isin(class_px, (CLASS["sclera"], CLASS["iris"], CLASS["pupil"]))
        out[eb] = "eyeball"
        out[sm & ~(class_px == CLASS["upper_lid"]) & ~eb] = "stationary"
    out[tri_px < 0] = "stationary"
    return out


def check_blink_contract(class_px, tri_px, assignment, split_plan=(), cut_path=None, res_m=1e-4):
    """The Blink contract for a proposed surface-sample -> deformation-set assignment.

    class_px  (H,W) texel classes (CLASS codes) on the BUDGET chart;  tri_px (H,W) budget triangle id or -1.
    assignment  {triangle: 'stationary'|'upper_lid'|'lower_lid'|'eyeball'}  (missing = stationary).
    split_plan  triangles that will be split along the cut path (their texels follow the region, not the triangle).
    Requires: 100 % of lid/eyeliner texels in the upper-lid set; 0 eyebrow texels in any moving set; the upper-lid
    set's boundary follows the mapped lid boundary; every PARTIALLY covered triangle is on the split plan.
    Returns (problems, metrics); metrics include the partial-coverage list = the triangles to split."""
    T = THRESHOLDS
    class_px = np.asarray(class_px)
    tri_px = np.asarray(tri_px)
    eff = effective_assignment(class_px, tri_px, assignment, split_plan)
    lid = class_px == CLASS["upper_lid"]
    brow = class_px == CLASS["eyebrow"]
    problems = []
    n_lid = int(lid.sum())
    in_set = int((lid & (eff == "upper_lid")).sum())
    stat_all = lid & (eff == "stationary")
    on_stationary_all = int(stat_all.sum())
    noise_px = int((stat_all & np.isin(tri_px, list(noise_tris_all(class_px, tri_px)))).sum())
    on_stationary = on_stationary_all - noise_px
    wrong_moving = int((lid & ~np.isin(eff, ("upper_lid", "stationary"))).sum())
    brow_moving = int((brow & np.isin(eff, MOVING)).sum())
    ids, total, lid_px, cov = triangle_coverage(class_px, tri_px)
    k = T["noise_texels"]
    partial = [(int(t), float(c), int(n)) for t, c, n, lp in zip(ids, cov, total, lid_px) if lp >= k and (n - lp) >= k]
    planned = set(int(t) for t in split_plan)
    unplanned = [p for p in partial if p[0] not in planned]
    lid_set = eff == "upper_lid"
    sym = int((lid_set ^ lid).sum())
    follow = sym / max(n_lid, 1)
    m = dict(lid_texels=n_lid, lid_in_upper_lid_set=in_set, lid_transfer_coverage=in_set / max(n_lid, 1),
             lid_on_stationary=on_stationary, lid_noise_texels_on_stationary=noise_px, lid_in_wrong_moving_set=wrong_moving, eyebrow_in_moving_set=brow_moving,
             eyebrow_texels=int(brow.sum()), partial_triangles=[dict(triangle=t, coverage=round(c, 4), texels=n) for t, c, n in partial],
             partial_count=len(partial), unplanned_partial_count=len(unplanned), split_plan_count=len(planned),
             boundary_follow_symmetric_difference_fraction=follow, boundary_follow_area_mm2=sym * (res_m * 1000) ** 2,
             cut_path_vertices=0 if cut_path is None else int(len(cut_path)))
    if on_stationary:
        problems.append("blink: %d lid/eyeliner texels (%.1f %%) are on the stationary face - the Blink would move only part of the lid"
                        % (on_stationary, 100 * on_stationary / max(n_lid, 1)))
    if wrong_moving:
        problems.append("blink: %d lid texels are in a moving set other than the upper lid" % wrong_moving)
    if brow_moving:
        problems.append("blink: %d eyebrow texels are in a moving set" % brow_moving)
    if unplanned:
        problems.append("blink: %d budget triangles are only partially covered by the lid (e.g. %s) and are not on the split plan"
                        % (len(unplanned), ", ".join("%d:%.2f" % (t, c) for t, c, _ in unplanned[:4])))
    if follow > T["boundary_follow_fraction_max"]:
        problems.append("blink: the upper-lid set's boundary departs from the mapped lid boundary by %.1f %% of the lid area (> %.0f %%)"
                        % (100 * follow, 100 * T["boundary_follow_fraction_max"]))
    if partial and planned and (cut_path is None or len(cut_path) < 3):
        problems.append("blink: triangles are planned for splitting but no cut path is supplied")
    return problems, m


def noise_tris_all(class_px, tri_px):
    ids, total, lid_px, cov = triangle_coverage(class_px, tri_px)
    k = THRESHOLDS["noise_texels"]
    return set(int(t) for t, lp in zip(ids, lid_px) if 0 < lp < k)


def plan_lid_set(class_px, tri_px):
    """Whole-triangle plan from coverage: (almost) fully covered -> upper_lid; partial -> split plan."""
    ids, total, lid_px, cov = triangle_coverage(class_px, tri_px)
    k = THRESHOLDS["noise_texels"]
    assign = {int(t): "upper_lid" for t, lp, n in zip(ids, lid_px, total) if lp >= k and (n - lp) < k}
    split = [int(t) for t, lp, n in zip(ids, lid_px, total) if lp >= k and (n - lp) >= k]
    return assign, split


def plan_majority(class_px, tri_px):
    """The naive plan with no splitting: a triangle is upper-lid when the lid covers at least half of it."""
    ids, total, lid_px, cov = triangle_coverage(class_px, tri_px)
    return {int(t): "upper_lid" for t, c in zip(ids, cov) if c >= 0.5}, []


# --------------------------------------------------------------- aggregate

def eye_semantics_problems(gen, ver, res_m, half, apex_cols, controls=None, curves=None, spans_x=(), arch_info=(),
                           class_px=None, tri_px=None, assignment=None, split_plan=(), cut_path=None):
    problems, metrics = [], {}
    p, m = check_class_agreement(gen, ver, res_m)
    problems += p
    metrics["agreement"] = m
    hidden = sum(b - a for a, b in spans_x) * 1000.0
    p, m = check_semantic_separation(gen, ver, res_m, hidden)
    problems += p
    metrics["separation"] = m
    p, m = check_lid_completeness(gen["upper_lid"], ver["upper_lid"], apex_cols, res_m, half)
    problems += p
    metrics["lid_completeness"] = m
    if controls is not None and curves is not None:
        apexes = [(apex_cols[0], curves.get("apex_low_y", 0.0)), (apex_cols[1], curves.get("apex_high_y", 0.0))]
        for kind in ("upper", "lower"):
            p, m = check_control_points(controls[kind], curves[kind], ver, kind, half, res_m, apexes)
            problems += p
            metrics["control_%s" % kind] = m
        p, m = check_arch(spans_x, curves["upper"], ver, arch_info, half, res_m)
        problems += p
        metrics["arch"] = m
    if class_px is not None:
        p, m = check_blink_contract(class_px, tri_px, assignment or {}, split_plan, cut_path, res_m)
        problems += p
        metrics["blink"] = m
    return dict(problems=problems, metrics=metrics)
