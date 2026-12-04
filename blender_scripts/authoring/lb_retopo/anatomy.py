"""Where Lord Beeruz's anatomy actually is, measured off his own mesh.

Every threshold in this module is DERIVED from the approved master's
geometry -- a slab profile, a cross-section minimum, a gap in a sorted
axis -- and not one of them is a generic humanoid proportion. The
project has already paid once for guessing that a "face" close-up frames
a face; on this character it framed the ear tips.

The regions this produces do three jobs downstream:

* they place the density-warp bumps, so the face and the hands get
  topology and the thighs do not,
* they are the QA regions, because a single global Hausdorff number
  hides a ruined ear inside a good torso,
* they are the vertex groups a rigger will start from.
"""
from __future__ import annotations

import numpy as np


def slab_profile(points, axis=2, slabs=96):
    """Per-slab extent along the two other axes."""
    lo = points[:, axis].min()
    hi = points[:, axis].max()
    span = max(1e-9, hi - lo)
    idx = np.clip(((points[:, axis] - lo) / span * slabs).astype(np.int32),
                  0, slabs - 1)
    others = [a for a in range(3) if a != axis]
    rows = []
    for s in range(slabs):
        sel = idx == s
        n = int(sel.sum())
        row = {"slab": s, "count": n,
               "lo": float(lo + span * s / slabs),
               "hi": float(lo + span * (s + 1) / slabs),
               "frac": (s + 0.5) / slabs}
        for a in others:
            if n:
                vals = points[sel, a]
                row[f"extent_{'xyz'[a]}"] = float(vals.max() - vals.min())
            else:
                row[f"extent_{'xyz'[a]}"] = 0.0
        rows.append(row)
    return rows, float(lo), float(hi)


def grid_components(xy, cell):
    """Connected components of a 2-D point set, by grid adjacency.

    Cheap, deterministic and adequate: two points join if their cells
    touch (8-neighbourhood). ``cell`` is the resolution in metres and is
    the only tuning knob -- it is reported with the result so that a
    later reader can see what "separate" meant.
    """
    if len(xy) == 0:
        return np.zeros(0, dtype=np.int32), 0
    mn = xy.min(axis=0)
    ij = np.floor((xy - mn) / cell).astype(np.int64)
    keys = {}
    for index, (i, j) in enumerate(ij):
        keys.setdefault((int(i), int(j)), []).append(index)

    label_of_cell = {}
    labels = np.full(len(xy), -1, dtype=np.int32)
    current = 0
    for start in keys:
        if start in label_of_cell:
            continue
        stack = [start]
        label_of_cell[start] = current
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in keys and nb not in label_of_cell:
                        label_of_cell[nb] = current
                        stack.append(nb)
        current += 1
    for cellkey, members in keys.items():
        labels[members] = label_of_cell[cellkey]
    return labels, current


def axis_gaps(values, min_gap):
    """Split a 1-D sample into runs separated by gaps of >= ``min_gap``."""
    order = np.argsort(values)
    sorted_vals = values[order]
    breaks = np.nonzero(np.diff(sorted_vals) >= min_gap)[0]
    segments = []
    start = 0
    for b in list(breaks) + [len(sorted_vals) - 1]:
        end = int(b)
        seg = order[start:end + 1]
        if len(seg):
            segments.append({
                "indices": seg,
                "lo": float(sorted_vals[start]),
                "hi": float(sorted_vals[end]),
                "count": int(len(seg)),
            })
        start = end + 1
    return segments


def cross_section_components(points, triangles, plane_point,
                            plane_normal):
    """The connected contour groups a plane cuts out of a triangle soup.

    This is the honest way to ask "how many separate fingers are there".
    The cheap way -- blob-count the VERTICES that fall in a thin slab --
    answers a different question badly: on the approved master's dense
    hand a 4 mm grid bridges the 2-3 mm gaps between his partly fused
    digits and reports ONE finger, while on the sparse retopology the
    same grid finds gaps INSIDE a single finger and reports eight. Both
    numbers were wrong, in opposite directions, from the same code.

    Cutting the surface itself has no such freedom. Every triangle the
    plane crosses contributes a segment joining two of its edges, the
    edges are shared between neighbouring triangles, and a union-find
    over edge identities counts exactly the closed loops the plane made.
    """
    signed = (points - np.asarray(plane_point)) @ np.asarray(plane_normal)
    st = signed[triangles]
    positive = st > 0.0
    count = positive.sum(axis=1)
    crossed = np.nonzero((count == 1) | (count == 2))[0]
    if not len(crossed):
        return {}, crossed

    parent = {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    edges_of = ((0, 1), (1, 2), (2, 0))
    for index in crossed:
        tri = triangles[index]
        keys = []
        for i, j in edges_of:
            if positive[index, i] != positive[index, j]:
                a, b = int(tri[i]), int(tri[j])
                key = (a, b) if a < b else (b, a)
                parent.setdefault(key, key)
                keys.append(key)
        for key in keys[1:]:
            union(keys[0], key)
    groups = {}
    for key in parent:
        groups.setdefault(find(key), []).append(key)
    return groups, crossed


def cross_section_contours(points, triangles, plane_point, plane_normal):
    """How many closed contours a plane cuts out of a triangle soup.

    Unchanged in behaviour and still the canonical count. It now reads
    its groups from `cross_section_components` so there is exactly ONE
    implementation of the union-find; a second copy of this arithmetic
    living in a probe is how two instruments start disagreeing about
    the same mesh.
    """
    groups, crossed = cross_section_components(
        points, triangles, plane_point, plane_normal)
    return len(groups), len(crossed)


def cross_section_component_sizes(points, triangles, plane_point,
                                  plane_normal):
    """The same cut, with each contour's SIZE -- because a raw count of
    contours is not a count of digits on a noisy surface.

    A plane through a 977k-vertex generated master does not meet five
    clean tubes. It also clips every wrinkle, every shredded fingertip
    and every one of the 216 disconnected shells it happens to pass
    through, and each of those is a closed loop as far as the union-find
    is concerned. That is why the raw sweep on this master returns 7 to
    71 contours per plane and never 5: the number is right, and it is
    not answering the question.

    Size separates them without a threshold having to be chosen in
    advance. A finger's cross section spans centimetres; a surface
    bubble spans a fraction of a millimetre. This returns every
    component's bounding-box diagonal and cut-edge count, sorted large
    first, so the shape of the distribution is visible and the reader
    picks the cut -- rather than a constant buried in a function
    deciding how many fingers a hand has.
    """
    groups, _ = cross_section_components(
        points, triangles, plane_point, plane_normal)
    signed = (points - np.asarray(plane_point)) @ np.asarray(plane_normal)
    sizes = []
    for keys in groups.values():
        # Interpolate the crossing point on each cut edge, so the span
        # is the CONTOUR's, not the containing triangles'.
        a = np.fromiter((k[0] for k in keys), dtype=np.int64, count=len(keys))
        b = np.fromiter((k[1] for k in keys), dtype=np.int64, count=len(keys))
        sa, sb = signed[a], signed[b]
        denom = sb - sa
        safe = np.where(np.abs(denom) > 1e-30, denom, 1.0)
        t = np.where(np.abs(denom) > 1e-30, -sa / safe, 0.5)[:, None]
        cut = points[a] + (points[b] - points[a]) * t
        span = cut.max(axis=0) - cut.min(axis=0)
        sizes.append({
            "edges": len(keys),
            "diagonal": float(np.linalg.norm(span)),
            "span": [float(v) for v in span],
        })
    sizes.sort(key=lambda row: row["diagonal"], reverse=True)
    return sizes


def trace_mouth_line(points, contrast, snout, nose_z, *, x_max=0.052,
                     wing_lo=0.016, wing_hi=0.046, bins=26,
                     fit_x_max=0.038):
    """Trace the painted mouth as a curve, wings first.

    Colour clustering cannot separate this mouth from this nose, and the
    render shows why: the nose triangle, the philtrum running down from
    it, and the mouth line are ONE connected dark ridge on the albedo.
    Any blob-finder returns the whole omega as a single 173-vertex
    cluster centred between the nostrils.

    So the trace goes outside-in. Away from the midline
    (|x| in [16, 46] mm) the philtrum is not there, and the only dark
    anomaly left is the mouth's own wing; its z histogram gives the
    mouth's height directly. That height then opens a narrow z window
    across the FULL width, inside which the midline pick can only be the
    mouth, because the philtrum is above the window.

    Returns the per-bin curve plus the three points a mouth opening is
    actually built from: the two corners and the centre.
    """
    z = points[:, 2]
    x = points[:, 0]
    below = snout & (z < nose_z)
    dark = below & (contrast < 0)
    wings = dark & (np.abs(x) >= wing_lo) & (np.abs(x) <= wing_hi)
    info = {"wing_vertices": int(wings.sum())}
    if wings.sum() < 20:
        return None, info | {"traced": False, "why": "no wing anomalies"}

    # Strongest dark band in z among the wings.
    wz = z[wings]
    wc = contrast[wings]
    nbins = 40
    lo, hi = float(wz.min()), float(wz.max())
    span = max(1e-9, hi - lo)
    idx = np.clip(((wz - lo) / span * nbins).astype(np.int32), 0, nbins - 1)
    weight = np.zeros(nbins)
    for b in range(nbins):
        m = idx == b
        if m.any():
            weight[b] = float(-wc[m].sum())
    band = int(np.argmax(weight))
    band_z = float(lo + span * (band + 0.5) / nbins)
    info.update({
        "wing_band_z_m": round(band_z, 5),
        "wing_band_histogram": [round(float(w), 4) for w in weight],
        "wing_band_z_range": [round(lo, 5), round(hi, 5)],
    })

    window = below & (z > band_z - 0.013) & (z < band_z + 0.019) \
        & (np.abs(x) <= x_max) & (contrast < 0)
    idx_window = np.nonzero(window)[0]
    if len(idx_window) < 12:
        return None, info | {"traced": False, "why": "empty z window"}

    edges = np.linspace(-x_max, x_max, bins + 1)
    which = np.clip(np.digitize(x[idx_window], edges) - 1, 0, bins - 1)
    curve = []
    for b in range(bins):
        members = idx_window[which == b]
        if len(members) < 3:
            continue
        pick = members[np.argmin(contrast[members])]
        curve.append({"x": round(float(x[pick]), 5),
                      "y": round(float(points[pick, 1]), 5),
                      "z": round(float(z[pick]), 5),
                      "n": int(len(members)),
                      "contrast": round(float(contrast[pick]), 5)})
    if len(curve) < 6:
        return None, info | {"traced": False, "why": "curve too short"}

    # A robust quadratic z(x). Two bins in twenty-six sit 14 mm high --
    # the philtrum where it crosses the window at x = 0, and the whisker
    # spots out past x = 45 mm -- and a least-squares fit through raw
    # picks bends the whole mouth up to meet them. So outliers are cut
    # against the median absolute deviation before the fit, and the
    # rejected bins are reported rather than quietly dropped.
    cx = np.array([c["x"] for c in curve])
    cz = np.array([c["z"] for c in curve])
    keep = np.abs(cx) <= fit_x_max
    med = np.median(cz[keep])
    mad = float(np.median(np.abs(cz[keep] - med))) or 1e-4
    keep &= np.abs(cz - med) <= 3.5 * mad
    info["fit_points"] = int(keep.sum())
    info["fit_rejected"] = [
        {"x": round(float(a), 5), "z": round(float(b), 5)}
        for a, b, k in zip(cx, cz, keep) if not k]
    if keep.sum() >= 5:
        # An EVEN fit, z = c0 + c2*x^2, not a free quadratic. A free
        # quadratic hands the character's own left/right asymmetry to
        # the linear term, which then eats the curvature: the free fit
        # returned c2 = -0.48, a 0.4 mm drop at the mouth corner, on
        # data whose corners measure 1.8 mm below its centre. Forcing
        # symmetry recovers the real omega.
        design = np.stack([np.ones(int(keep.sum())), cx[keep] ** 2], axis=1)
        c0, c2 = np.linalg.lstsq(design, cz[keep], rcond=None)[0]
        coef = [float(c2), 0.0, float(c0)]
        residual = cz[keep] - np.polyval(coef, cx[keep])
        free = np.polyfit(cx[keep], cz[keep], 2)
        fit = {
            "z_of_x": [round(float(v), 6) for v in coef],
            "model": "even quadratic, z = c0 + c2 x^2 (mirror-symmetric)",
            "free_quadratic_for_comparison": [round(float(v), 6)
                                              for v in free],
            "z_at_centre_m": round(float(c0), 5),
            "drop_at_28mm_m": round(float(-c2 * 0.028 ** 2), 5),
            "rms_residual_m": round(float(np.sqrt((residual ** 2).mean())), 5),
            "valid_half_width_m": round(float(np.abs(cx[keep]).max()), 5),
        }
    else:
        fit = None
    info["fit"] = fit

    left = max(curve, key=lambda c: c["x"])
    right = min(curve, key=lambda c: c["x"])
    middle = min(curve, key=lambda c: abs(c["x"]))
    info.update({"traced": True, "bins_hit": len(curve)})
    return {"curve": curve, "corner_left": left, "corner_right": right,
            "centre": middle, "fit": fit,
            "half_width_m": round(float(max(left["x"], -right["x"])), 5),
            "corner_drop_m": round(
                float(middle["z"] - (left["z"] + right["z"]) / 2), 5)}, info


def find_neck(points, bounds_lo, height):
    """The narrowest horizontal slice between the shoulders and the jaw.

    Measured on the approved master this lands at the collar, which is
    what a head/body split needs.
    """
    rows, _, _ = slab_profile(points, axis=2, slabs=96)
    window = [r for r in rows
              if 0.70 <= (r["lo"] - bounds_lo) / height <= 0.90 and r["count"]]
    if not window:
        raise RuntimeError("no vertices in the neck search window")
    best = min(window, key=lambda r: r["extent_x"])
    return float(best["hi"]), {
        "neck_z_m": round(float(best["hi"]), 5),
        "neck_frac": round((best["lo"] - bounds_lo) / height, 4),
        "neck_width_x_m": round(best["extent_x"], 5),
        "searched_frac": [0.70, 0.90],
    }


def find_limb_joint(points, side, lo_abs, hi_abs, bins=40, mode="drop"):
    """Where the hand starts, measured along an outstretched arm.

    ``side`` is +1 for character-left (+X) and -1 for character-right.
    The limb is binned along X and each bin's Y-Z bounding diagonal is
    measured.

    MEASURED, and the reason ``mode`` exists: on this character the
    diagonal has NO minimum at the wrist. The arms hang in an A-pose, so
    the Y-Z box of every bin is dominated by the arm's own downward
    slope, and the profile just falls monotonically out to the fingers
    -- taking its minimum puts the "wrist" at the fingertips, which is
    what the first pass did (a 1,285-vertex hand).

    What the profile does have is a STEP. The gold cuff bulges the
    diagonal to 0.214 m and the bare wrist immediately behind the hand
    reads 0.145 m, a 63 mm drop between two adjacent 7 mm bins; nothing
    else in the arm moves by more than 20. So ``mode="drop"`` takes the
    largest single-bin fall, which lands on the cuff/hand boundary --
    the same place a rigger would put the wrist.

    THAT PARAGRAPH IS THE 0.1.0 PROXY, AND IT IS NO LONGER TRUE OF THE
    SHIPPED MASTER. Lane `w1-wrist-interface` re-ran this function
    unchanged on `5.0.0-pc-chainrepair/c15_solved.blend` and it lands
    **173.70 mm (left) and 107.79 mm (right) DISTAL of the measured
    forearm girth minimum** -- out in the hand. The cuff hem near
    ``abs(X) = 0.707`` produces no fall at all; the diagonal RISES from
    0.69 to 0.78 as the hand fans out, and the two falls this rule picks
    are the fingers tapering. `c13_arm_length` scaled the arm by
    1.327154 about the shoulder and `c16` resculpted the silhouette, so
    the step this docstring describes is gone.

    IT IS A COSTUME-TRANSITION DETECTOR, NOT AN ANATOMICAL WRIST, and it
    never was one. `docs/r14/evidence/w1-wrist-interface/summary.json`
    carries the anatomical measurement: the least-perimeter
    single-contour cross section, which on this subject sits 10.18 mm
    and 7.64 mm PROXIMAL of the cuff hem -- the opposite side from this
    rule's error.

    ITS MARGIN IS NOW REPORTED, because on this subject the answer rests
    on almost nothing. The left winner beats its runner-up by 2.99 mm of
    diagonal across candidates 93.80 mm apart; the right by 5.18 mm
    across 65.70 mm. The right's runner-up IS the left's winner, so the
    entire 65.71 mm left/right disagreement is decided by 5.18 mm.
    `runner_up_margin_m` and `runner_up_x_abs_m` are in the record now:
    a caller that wants to trust this number can see what it survived.

    Nothing here changes what the function returns on a profile with a
    real step. The 0.1.0 proxy still answers exactly as before.
    """
    x = points[:, 0] * side
    sel = (x >= lo_abs) & (x <= hi_abs)
    if sel.sum() < 50:
        return None, {"measured": False, "why": "too few vertices"}
    sub = points[sel]
    sx = x[sel]
    edges = np.linspace(lo_abs, hi_abs, bins + 1)
    idx = np.clip(np.digitize(sx, edges) - 1, 0, bins - 1)
    profile = []
    for b in range(bins):
        m = idx == b
        n = int(m.sum())
        if n < 8:
            profile.append({"bin": b, "x": float((edges[b] + edges[b + 1]) / 2),
                            "count": n, "diag": float("nan")})
            continue
        yz = sub[m][:, 1:3]
        diag = float(np.hypot(*(yz.max(axis=0) - yz.min(axis=0))))
        profile.append({"bin": b, "x": float((edges[b] + edges[b + 1]) / 2),
                        "count": n, "diag": diag})
    usable = [p for p in profile if p["count"] >= 8 and np.isfinite(p["diag"])]
    if not usable:
        return None, {"measured": False, "why": "no usable bins"}
    runner_up, runner_up_fall = None, 0.0
    skipped_gaps = 0
    if mode == "drop":
        best, fall = None, 0.0
        for prev, cur in zip(usable, usable[1:]):
            # ADJACENT BINS ONLY. `usable` drops any bin holding fewer
            # than 8 vertices, so two entries that are neighbours in this
            # LIST can be two or more bins apart in the profile -- and
            # differencing them reports a multi-bin change as a "single
            # bin fall". On the shipped master two such pairs exist on
            # the right, spanning 18.8 mm instead of 9.4 mm. Both happen
            # to be rises, so no historical answer rests on this; it is
            # fixed because it is wrong, and the count is reported so a
            # profile full of sparse bins says so rather than quietly
            # measuring something else.
            if cur["bin"] != prev["bin"] + 1:
                skipped_gaps += 1
                continue
            step = prev["diag"] - cur["diag"]
            if step > fall:
                runner_up, runner_up_fall = best, fall
                best, fall = cur, step
            elif step > runner_up_fall:
                runner_up, runner_up_fall = cur, step
        if best is None:
            best = min(usable, key=lambda p: p["diag"])
            fall = 0.0
    else:
        best = min(usable, key=lambda p: p["diag"])
        fall = 0.0
    return float(best["x"]), {
        "measured": True,
        "mode": mode,
        "what_this_detects": (
            "a COSTUME TRANSITION -- the largest fall in the Y-Z "
            "bounding diagonal. It is not an anatomical wrist and never "
            "was. On the shipped master it lands 173.70mm (left) / "
            "107.79mm (right) distal of the forearm girth minimum. For "
            "the anatomical measurement see "
            "docs/r14/evidence/w1-wrist-interface/summary.json."),
        "runner_up_x_abs_m": (round(float(runner_up["x"]), 5)
                              if runner_up else None),
        "runner_up_margin_m": (round(fall - runner_up_fall, 5)
                               if runner_up else None),
        "runner_up_distance_m": (round(abs(float(best["x"])
                                           - float(runner_up["x"])), 5)
                                 if runner_up else None),
        "non_adjacent_pairs_skipped": skipped_gaps,
        "joint_x_abs_m": round(float(best["x"]), 5),
        "joint_diag_m": round(best["diag"], 5),
        "joint_drop_m": round(float(fall), 5),
        "search_window_x": [lo_abs, hi_abs],
        "profile": [{"x": round(p["x"], 4), "n": p["count"],
                     "diag": (round(p["diag"], 5)
                              if np.isfinite(p["diag"]) else None)}
                    for p in profile],
    }
