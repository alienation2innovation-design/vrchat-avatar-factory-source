"""The SECTION 6 silhouette instrument, productionised, and READ-ONLY.

Productionised from `rescued/p3_silhouette.py`, which is the only code
in this repository that computes `bideltoid_mm` and
`deltoid_cap_depth_mm`. Its definition is carried across UNCHANGED:

    deltoid cap depth = half-width at 0.7647 stature
                        - joint separation / 2

which is `docs/r10` section 6's single PASS number and section 5.1's own
arithmetic `(bideltoid - joint separation) / 2`. `tests/unit/motion/
test_limb_silhouette_probe.py` re-derives the three committed records
(`sil_current` 598.646 / 93.873, `sil_s3` and `sil_candidate` 519.708 /
89.843) from their own rows, so productionising cannot have moved the
definition without the suite saying so.

WHY THIS INSTRUMENT AND NOT `limb_shell_probe`. The shell probe
attributes a vertex to the arm by its dominant skin weight. That is
right for the humerus and WRONG at the deltoid, whose outer surface is
shared with Shoulder and Chest, and it is unusable on an UNRIGGED
subject. Section 6 defines the test as a SILHOUETTE instead: every
surface counts, whatever drives it, and no skeleton is required.

WHAT IS NEW, and why each addition was forced by a subject the rescued
script could not read.

**It runs on a subject with no armature.** `rescued/p3_silhouette.py:33`
does `next(o for o in bpy.data.objects if o.type == "ARMATURE")` and
:35 reads `LeftUpperArm.head_local`. The approved original records
`armatures: 0`, so on that subject the rescued script raises
`StopIteration` before it measures anything. Joint separation is
therefore RESOLVED rather than assumed, and its origin is recorded:

    ARMATURE_MEASURED     the two UpperArm heads             MEASURED
    CIRCLE_FIT_DERIVED    the two coronal cap centres        DERIVED
    OPERATOR_SUPPLIED     --joint-separation-mm              DERIVED
    (none)                                                   UNRESOLVED

**UNRESOLVED is a value this module can return.** With no skeleton and
no accepted circle fit, cap depth is not zero and not the sheet's - it
is not measured, and `cap_depth_record` says so in a field a reader
cannot mistake for a number. `docs/r14/z2-shoulder-root.md` states the
rule this implements: an unmeasurable gate is a finding, not a pass.

**The stature datum is resolved, not hard-coded.** The rescued script
pins `STATURE_MM = 1741.38`, the rig's crown from
`contracts/anatomy/lord-zyvrax.json`. The approved original carries its
OWN metres and, per the render recipe, must not borrow the rig's
stature; `measure_crown_z` finds its crown from a central column so the
ears - which stand 158.9 mm above the crown and have already moved a
gate limit across FAIL/PASS once - cannot become the datum.

**The sole datum is the subject's own bbox minimum.** The rigged builds
stand on z = 0; the approved original is centred on the origin and its
sole is at z = -0.950973. Nothing here assumes either.

**The circle fit of `docs/r10` section 3b is implemented here** so the
master's own coronal cap can be fitted by the SAME procedure that was
run on the sheet. Two circle fits from two different implementations
are not comparable, and comparability is the whole point of the job.

READ-ONLY IS A PROPERTY OF THIS FILE, NOT A HABIT. There is no call to
`wm.save_mainfile`, `wm.save_as_mainfile` or `wm.save_homefile` in this
module, and the test suite greps for all three. The subject blends this
runs against are listed under `next_stage_must_not_overwrite` in their
own VERSION.json, are not reproducible, and exist in exactly two copies.

    blender --background --python limb_silhouette_probe.py -- \
        --src <file.blend> --job silhouette --out sil.json

The exit code never carries a verdict. A non-zero exit means the probe
crashed; it never means "the number was bad".
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:                                              # pragma: no cover
    import bpy
except Exception:                                 # pragma: no cover
    bpy = None

# ---------------------------------------------------------------------
# The spec's own constants. Carried verbatim from rescued/p3_silhouette
# and docs/r10 section 6; changing any of them silently invalidates
# every measured number this campaign already holds.
# ---------------------------------------------------------------------

#: docs/r10 section 6, in order: (height / stature, station, target
#: half-width in mm at the rig's 1741.38 mm stature).
SPEC_SILHOUETTE_ROWS: tuple[tuple[float, str, float], ...] = (
    (0.8267, "acromion", 199.0),
    (0.8000, "deltoid rising", 247.0),
    (0.7647, "deltoid crest", 267.0),
    (0.7025, "mid humerus", 275.0),
    (0.6411, "elbow", 282.0),
    (0.6135, "forearm belly", 296.0),
    (0.4908, "wrist", 337.0),
    (0.4202, "knuckles", 337.0),
    (0.3635, "fingertip", 275.0),
)

#: Half-thickness of the slab a row samples, in mm.
BAND_MM = 6.0

#: The station whose half-width the PASS number is taken at.
CREST_STATION = "deltoid crest"

SPEC_CAP_DEPTH_MM = 97.0
SPEC_BIDELTOID_MM = 534.0

#: docs/r10 section 3b, measured on the concept sheet at 2.67083 mm/px.
SHEET_CIRCLE_FIT: dict = {
    "source": "docs/r10 section 3b, concept sheet front orthographic",
    "points": 24,
    "centre_px": (114.64, 337.44),
    "radius_px": 40.21,
    "mm_per_px": 2.67083,
    "radius_mm": 107.4,
    "rms_residual_px": 0.62,
    "max_residual_px": 1.45,
}

#: docs/r10 section 5.3. A tube has all three at 1.00.
SPEC_STATION_RATIOS: dict = {
    "deltoid_over_supracondylar": 1.75,
    "biceps_over_supracondylar": 1.45,
    "forearm_belly_over_wrist": 1.85,
}

#: The rig's crown, ears excluded — contracts/anatomy/lord-zyvrax.json.
#: Passed EXPLICITLY when reproducing the rescued script's records; it
#: is not a default, because the approved original is not the rig.
RIG_STATURE_MM = 1741.38

JOINT_SEPARATION_ORIGINS = (
    "ARMATURE_MEASURED",
    "CIRCLE_FIT_DERIVED",
    "OPERATOR_SUPPLIED",
)

#: Which origins may drive a gate. Mirrors factory.limbref.contracts'
#: rule that a DERIVED value is reported and never gate-eligible.
GATE_ELIGIBLE_ORIGINS = frozenset({"ARMATURE_MEASURED"})


class SilhouetteProbeError(RuntimeError):
    """The probe could not measure what it was asked for."""


# ---------------------------------------------------------------------
# Pure geometry. Everything below takes plain sequences of floats and
# imports without bpy, so it is unit tested off-Blender.
# ---------------------------------------------------------------------


def half_width_rows(points, sole_z, stature_mm,
                    rows=SPEC_SILHOUETTE_ROWS, band_mm=BAND_MM):
    """The section 6 table: max |x| in a +/-`band_mm` slab per row.

    `points` is any iterable of (x, y, z) in METRES. The maximum is
    taken over EVERY point in the slab, which is the definition — the
    silhouette does not care which bone drives a surface, and at the
    deltoid that is the only reason the measurement works at all.
    """
    pts = [(p[0], p[2]) for p in points]
    out = []
    for frac, name, target in rows:
        z = sole_z + (frac * stature_mm) / 1000.0
        half = 0.0
        n = 0
        for x, pz in pts:
            if abs((pz - z) * 1000.0) <= band_mm:
                half = max(half, abs(x))
                n += 1
        out.append({
            "height_over_stature": frac,
            "station": name,
            "z_m": round(z, 5),
            "samples": n,
            "half_width_mm": round(half * 1000, 3),
            "spec_half_width_mm": target,
            "ratio_to_spec": (round((half * 1000) / target, 4)
                              if target else None),
        })
    return out


def crest_row(rows, station=CREST_STATION):
    for row in rows:
        if row["station"] == station:
            return row
    raise SilhouetteProbeError(
        f"no {station!r} row; the cap-depth definition is anchored to "
        f"that station and cannot be taken at another one")


def bideltoid_mm(crest_half_width_mm):
    """Surface to surface, which is twice the half-width by definition."""
    return round(crest_half_width_mm * 2, 3)


def deltoid_cap_depth_mm(crest_half_width_mm, joint_separation_mm):
    """`docs/r10` section 6's single PASS number, unchanged.

    Equivalent to section 5.1's `(bideltoid - joint separation) / 2`,
    because bideltoid is exactly twice the half-width. The test suite
    asserts the two forms agree to floating point.
    """
    return round(crest_half_width_mm - joint_separation_mm / 2.0, 3)


def joint_separation(value_mm=None, origin=None, note=None):
    """A joint separation WITH its provenance, or an honest absence."""
    if value_mm is None:
        return {"value_mm": None, "origin": None, "confidence": "ABSENT",
                "gate_eligible": False,
                "note": note or "no skeleton and no accepted circle fit"}
    if origin not in JOINT_SEPARATION_ORIGINS:
        raise SilhouetteProbeError(
            f"joint separation origin {origin!r} is not one of "
            f"{JOINT_SEPARATION_ORIGINS}; an unlabelled provenance is "
            f"how a DERIVED value becomes a REFERENCE_PIXEL")
    return {
        "value_mm": round(float(value_mm), 4),
        "origin": origin,
        "confidence": ("MEASURED" if origin == "ARMATURE_MEASURED"
                       else "DERIVED"),
        "gate_eligible": origin in GATE_ELIGIBLE_ORIGINS,
        "note": note,
    }


#: The pose this module measures in. It poses nothing, so every number it
#: produces is a REST measurement.
POSE = "rest"

#: The pose every committed `sil_*` record was measured in. They say so
#: themselves — `sil_current.json#/pose` is `"hang"` — and for a long time
#: nothing downstream read it.
COMMITTED_P3_POSE = "hang"


def compare_poses(a_pose, b_pose):
    """May two silhouette records be compared as if both were rest form?

    NO, WHEN THE POSES DIFFER, AND THIS IS NOT A SMALL EFFECT. Every
    committed `sil_*` record was measured in a HANG pose; this module
    measures at REST. On the shipped master that is 299.323 mm of crest
    half-width against 274.138 — **50.370 mm of bideltoid**, and in the
    direction of this campaign's own failure mode, so a pose difference
    reads exactly like the defect being chased.

    Nothing caught it for two reasons worth keeping in view. The records
    carried `pose` honestly all along; no consumer read it. And the test
    that re-derives those records re-derives them FROM THEIR OWN ROWS,
    which is arithmetic on a crest half-width and a joint separation and
    is identical in any pose.

    Gary's ruling of 2026-09-03 allows three ways to compare across a
    known pose difference — normalise for it where defensible, compare
    sections insensitive to it, or label the comparison POSE_CONFOUNDED —
    and forbids a fourth: **anatomy is never certified or rejected from a
    pose-confounded comparison.** This function refuses to let the fourth
    happen silently.
    """
    def _token(pose):
        # A whitespace-only label is truthy and would survive an `or`
        # fallback, then split to nothing. Caught by this module's own
        # test, which is the argument for having written it.
        words = (pose or "").strip().lower().split()
        return words[0] if words else "unknown"

    a, b = _token(a_pose), _token(b_pose)
    if "unknown" in (a, b):
        return {"comparable": False, "verdict": "POSE_UNKNOWN",
                "a_pose": a_pose, "b_pose": b_pose,
                "why": ("a record without a declared pose cannot be "
                        "compared; an unlabelled number is not a rest "
                        "number by default")}
    if a != b:
        return {"comparable": False, "verdict": "POSE_CONFOUNDED",
                "a_pose": a, "b_pose": b,
                "why": (f"{a!r} against {b!r}: the difference measures the "
                        f"pose as well as the shape. On the shipped master "
                        f"hang-versus-rest is 50.370 mm of bideltoid. "
                        f"Normalise, use pose-insensitive sections, or "
                        f"report POSE_CONFOUNDED — never certify or reject "
                        f"anatomy from this comparison")}
    return {"comparable": True, "verdict": "SAME_POSE",
            "a_pose": a, "b_pose": b,
            "why": f"both records are {a!r}"}


def cap_depth_record(rows, joint_sep, station=CREST_STATION):
    """Bideltoid and cap depth, or UNRESOLVED with the reason.

    A subject with no skeleton still has a bideltoid — that is a pure
    silhouette width. It does NOT have a cap depth, because the
    definition subtracts a joint separation nothing measured. Returning
    0.0 there would report "no cap" for a shoulder nobody looked at.
    """
    crest = crest_row(rows, station)
    rec = {
        "station": station,
        "crest_half_width_mm": crest["half_width_mm"],
        "bideltoid_mm": bideltoid_mm(crest["half_width_mm"]),
        "spec_bideltoid_mm": SPEC_BIDELTOID_MM,
        "spec_cap_depth_mm": SPEC_CAP_DEPTH_MM,
        "joint_separation": joint_sep,
    }
    if joint_sep.get("value_mm") is None:
        rec["deltoid_cap_depth_mm"] = None
        rec["deltoid_cap_depth_state"] = "UNRESOLVED"
        rec["why_unresolved"] = (
            "cap depth = crest half-width - joint separation / 2, and "
            "no joint separation was measured on this subject. An "
            "unmeasurable gate is a finding, not a pass.")
    else:
        rec["deltoid_cap_depth_mm"] = deltoid_cap_depth_mm(
            crest["half_width_mm"], joint_sep["value_mm"])
        rec["deltoid_cap_depth_state"] = (
            "MEASURED" if joint_sep["gate_eligible"] else "DERIVED")
        rec["gate_eligible"] = joint_sep["gate_eligible"]
    return rec


def fit_circle(points):
    """Least-squares circle through >= 3 points, with its residuals.

    The algebraic (Kasa) fit: minimise sum (x^2 + y^2 + D x + E y + F)^2,
    then centre = (-D/2, -E/2) and r = sqrt(cx^2 + cy^2 - F). Residuals
    are reported as the GEOMETRIC distance error |d - r|, not the
    algebraic one, because `docs/r10` section 3b quotes 0.62 px rms and
    1.45 px max and those are distances.
    """
    pts = [(float(a), float(b)) for a, b in points]
    n = len(pts)
    if n < 3:
        raise SilhouetteProbeError(
            f"a circle fit needs at least 3 points, got {n}")
    sx = sy = sxx = syy = sxy = sz = szx = szy = 0.0
    for x, y in pts:
        z = x * x + y * y
        sx += x
        sy += y
        sxx += x * x
        syy += y * y
        sxy += x * y
        sz += z
        szx += z * x
        szy += z * y
    a = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, float(n)]]
    b = [-szx, -szy, -sz]
    d, e, f = _solve3(a, b)
    cx, cy = -d / 2.0, -e / 2.0
    inner = cx * cx + cy * cy - f
    if inner <= 0:
        raise SilhouetteProbeError(
            "the circle fit is degenerate: the points are collinear or "
            "span too little curvature to define a radius")
    r = math.sqrt(inner)
    res = [abs(math.hypot(x - cx, y - cy) - r) for x, y in pts]
    return {
        "n": n,
        "centre": (cx, cy),
        "radius": r,
        "rms_residual": math.sqrt(sum(v * v for v in res) / n),
        "max_residual": max(res),
    }


def _solve3(a, b):
    """Gaussian elimination with partial pivoting on a 3x3."""
    m = [list(row) + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-18:
            raise SilhouetteProbeError(
                "the circle-fit normal equations are singular")
        m[col], m[piv] = m[piv], m[col]
        for r in range(3):
            if r == col:
                continue
            factor = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= factor * m[col][c]
    return tuple(m[i][3] / m[i][i] for i in range(3))


def lateral_contour(points, z_lo, z_hi, samples, side_sign,
                    band_mm=BAND_MM):
    """`samples` points of one side's coronal silhouette contour.

    For each of `samples` evenly spaced heights in [z_lo, z_hi], the
    contour point is the signed-outermost x in a +/-`band_mm` slab.
    That is exactly what an alpha silhouette's outer edge is at
    infinite resolution, which is why it is comparable with a fit run
    on a rendered mask — and why it carries no anti-aliasing.

    `side_sign` is +1 for the character's LEFT (+X is the character's
    left, the project's convention) and -1 for the right.
    """
    if samples < 3:
        raise SilhouetteProbeError("a contour needs at least 3 samples")
    pts = [(p[0], p[2]) for p in points]
    out = []
    for i in range(samples):
        z = z_lo + (z_hi - z_lo) * i / (samples - 1)
        best = None
        n = 0
        for x, pz in pts:
            if abs((pz - z) * 1000.0) <= band_mm:
                n += 1
                v = x * side_sign
                if best is None or v > best:
                    best = v
        if best is None:
            raise SilhouetteProbeError(
                f"no geometry within {band_mm} mm of z={z:.5f} m; the "
                f"contour span does not lie on the subject")
        out.append({"z_m": z, "x_m": best * side_sign,
                    "outer_m": best, "samples": n})
    return out


def contour_circle_fit(contour):
    """Fit `lateral_contour` output, in the (outer, z) plane, in mm.

    The fitted plane is the coronal one and the units are millimetres,
    so the radius is directly comparable with the sheet's 107.4 mm.
    """
    pts = [(c["outer_m"] * 1000.0, c["z_m"] * 1000.0) for c in contour]
    fit = fit_circle(pts)
    return {
        "n_points": fit["n"],
        "centre_mm": [round(fit["centre"][0], 4),
                      round(fit["centre"][1], 4)],
        "radius_mm": round(fit["radius"], 4),
        "rms_residual_mm": round(fit["rms_residual"], 4),
        "max_residual_mm": round(fit["max_residual"], 4),
        "sheet_radius_mm": SHEET_CIRCLE_FIT["radius_mm"],
        "delta_vs_sheet_mm": round(
            fit["radius"] - SHEET_CIRCLE_FIT["radius_mm"], 4),
        "sheet_rms_residual_mm": round(
            SHEET_CIRCLE_FIT["rms_residual_px"]
            * SHEET_CIRCLE_FIT["mm_per_px"], 4),
        "sheet_max_residual_mm": round(
            SHEET_CIRCLE_FIT["max_residual_px"]
            * SHEET_CIRCLE_FIT["mm_per_px"], 4),
    }


def measure_crown_z(points, column_half_width_m=0.05):
    """The crown, EARS EXCLUDED, as the top of a central column.

    On this character the ears stand 158.9 mm above the crown and are
    lateral. `p1_separator.json` once recorded the "shoulder superior"
    landmark AT the ear tips, and the resulting stature ratio moved a
    gate limit from FAIL to PASS. The datum is therefore taken from a
    narrow column about x = 0, and the ear tips are reported beside it
    so the exclusion is visible rather than assumed.
    """
    top = None
    n = 0
    for p in points:
        if abs(p[0]) <= column_half_width_m:
            n += 1
            if top is None or p[2] > top:
                top = p[2]
    if top is None:
        raise SilhouetteProbeError(
            "no geometry in the central column; the crown datum cannot "
            "be measured this way on this subject")
    return {"crown_z_m": top, "column_half_width_m": column_half_width_m,
            "samples": n}


def normalise(v):
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-12:
        raise SilhouetteProbeError("cannot normalise a zero vector")
    return tuple(c / n for c in v)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def arm_frame(shoulder, distal, side_sign):
    """An orthonormal frame on the arm's OWN axis.

    `u` runs shoulder -> distal. `ant` is the component of the
    character's forward (-Y) perpendicular to `u`. `lat` completes the
    frame and is flipped so it points AWAY from the midline, so
    "lateral" and "medial" are anatomical on both sides rather than
    picture-relative.
    """
    u = normalise(_sub(distal, shoulder))
    fwd = (0.0, -1.0, 0.0)
    ant = _sub(fwd, tuple(c * _dot(fwd, u) for c in u))
    ant = normalise(ant)
    lat = normalise(_cross(ant, u))
    if lat[0] * side_sign < 0:
        lat = tuple(-c for c in lat)
    return {"u": u, "ant": ant, "lat": lat}


def station_extents(points, shoulder, distal, s_values, frame,
                    half_thickness_m=0.0025, capture_radius_m=0.15,
                    link_m=0.012):
    """Per-station anterior/posterior/lateral/medial extents, in metres.

    Extents are measured FROM THE AXIS, which is the quantity
    `docs/r10` section 5.3 tabulates ("perpendicular to that axis, from
    the axis to the shell").

    The slab is restricted twice, and both restrictions are reported.
    First to `capture_radius_m` of the axis, because in an A-pose a
    plane cut near s = 0 also crosses the torso. Then to the connected
    cluster containing the point nearest the axis, grid-linked at
    `link_m`, so a slab that still catches a second body does not
    inflate the extent. `cluster_points` versus `slab_points` is the
    number a reader uses to see how much was rejected.
    """
    axis = _sub(distal, shoulder)
    length = math.sqrt(_dot(axis, axis))
    u, ant, lat = frame["u"], frame["ant"], frame["lat"]
    rows = []
    for s in s_values:
        origin = tuple(shoulder[i] + u[i] * (s * length) for i in range(3))
        slab = []
        for p in points:
            d = _sub(p, origin)
            along = _dot(d, u)
            if abs(along) > half_thickness_m:
                continue
            a = _dot(d, ant)
            l = _dot(d, lat)
            if math.hypot(a, l) > capture_radius_m:
                continue
            slab.append((a, l))
        row = {"s": round(s, 4),
               "station_mm": round(s * length * 1000, 3),
               "slab_points": len(slab)}
        if not slab:
            row.update({"state": "EMPTY", "anterior_mm": None,
                        "posterior_mm": None, "lateral_mm": None,
                        "medial_mm": None, "cluster_points": 0})
            rows.append(row)
            continue
        keep = _connected_cluster(slab, link_m)
        row["cluster_points"] = len(keep)
        row["state"] = "MEASURED"
        row["anterior_mm"] = round(max(0.0, max(a for a, _ in keep)) * 1000, 3)
        row["posterior_mm"] = round(max(0.0, -min(a for a, _ in keep)) * 1000, 3)
        row["lateral_mm"] = round(max(0.0, max(l for _, l in keep)) * 1000, 3)
        row["medial_mm"] = round(max(0.0, -min(l for _, l in keep)) * 1000, 3)
        row["hull_area_mm2"] = round(convex_hull_area(keep) * 1e6, 3)
        rows.append(row)
    return rows


def _connected_cluster(pts2d, link_m):
    """The grid-connected cluster containing the point nearest (0, 0)."""
    cell = link_m
    grid: dict = {}
    for i, (a, l) in enumerate(pts2d):
        grid.setdefault((int(math.floor(a / cell)),
                         int(math.floor(l / cell))), []).append(i)
    seed = min(range(len(pts2d)),
               key=lambda i: math.hypot(pts2d[i][0], pts2d[i][1]))
    start = (int(math.floor(pts2d[seed][0] / cell)),
             int(math.floor(pts2d[seed][1] / cell)))
    seen = {start}
    stack = [start]
    out = []
    while stack:
        cx, cy = stack.pop()
        out.extend(grid.get((cx, cy), ()))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nxt = (cx + dx, cy + dy)
                if nxt in grid and nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    return [pts2d[i] for i in out]


def cluster_count(pts2d, link_m):
    """How many grid-connected clusters a cross-section falls into.

    This is the MEASURED separability fact the render recipe demands
    before any per-digit length is quoted: a length taken across a
    fusion is not a digit.
    """
    cell = link_m
    grid: dict = {}
    for i, (a, l) in enumerate(pts2d):
        grid.setdefault((int(math.floor(a / cell)),
                         int(math.floor(l / cell))), []).append(i)
    seen: set = set()
    clusters = []
    for key in list(grid):
        if key in seen:
            continue
        seen.add(key)
        stack = [key]
        members = []
        while stack:
            cx, cy = stack.pop()
            members.extend(grid.get((cx, cy), ()))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nxt = (cx + dx, cy + dy)
                    if nxt in grid and nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
        clusters.append(len(members))
    clusters.sort(reverse=True)
    return {"clusters": len(clusters), "sizes": clusters[:8],
            "link_m": link_m, "points": len(pts2d)}


def convex_hull_area(pts2d):
    """Monotone-chain hull area. Zero for fewer than three points."""
    pts = sorted(set((round(a, 9), round(b, 9)) for a, b in pts2d))
    if len(pts) < 3:
        return 0.0

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2:
                o, q = out[-2], out[-1]
                cross = ((q[0] - o[0]) * (p[1] - o[1])
                         - (q[1] - o[1]) * (p[0] - o[0]))
                if cross <= 0:
                    out.pop()
                else:
                    break
            out.append(p)
        return out

    hull = half(pts)[:-1] + half(pts[::-1])[:-1]
    if len(hull) < 3:
        return 0.0
    area = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def station_ratios(rows):
    """The three ratios of `docs/r10` section 5.3, on lateral extent.

    A tube has all three at 1.00. Reported with the s each ratio was
    taken at, and `None` where a station could not be measured, because
    a ratio quoted over an OCCLUDED station is the armband's ratio.
    """
    by_s = {round(r["s"], 2): r for r in rows}

    def lat(s):
        row = by_s.get(s)
        if row is None or row.get("lateral_mm") is None:
            return None
        return row["lateral_mm"]

    def ratio(a, b):
        na, nb = lat(a), lat(b)
        if na is None or nb is None or nb == 0:
            return None
        return round(na / nb, 4)

    return {
        "deltoid_over_supracondylar": {
            "measured": ratio(0.00, 0.40), "spec": 1.75,
            "stations": [0.00, 0.40]},
        "biceps_over_supracondylar": {
            "measured": ratio(0.20, 0.40), "spec": 1.45,
            "stations": [0.20, 0.40]},
        "forearm_belly_over_wrist": {
            "measured": ratio(0.55, 1.00), "spec": 1.85,
            "stations": [0.55, 1.00]},
        "a_tube_reads": 1.00,
    }


def line_through(points):
    """The least-squares 3D line through a set of points: (origin, dir).

    Used to recover the arm's OWN axis from its own cross-section
    centroids, which is the only route available on a subject with no
    skeleton. The direction is the dominant principal axis, obtained by
    power iteration on the 3x3 scatter matrix — small, dependency-free
    and exact enough for a line that is then reported with its own
    residual.
    """
    pts = [tuple(float(c) for c in p) for p in points]
    n = len(pts)
    if n < 2:
        raise SilhouetteProbeError("a line needs at least 2 points")
    cen = tuple(sum(p[i] for p in pts) / n for i in range(3))
    cov = [[0.0] * 3 for _ in range(3)]
    for p in pts:
        d = [p[i] - cen[i] for i in range(3)]
        for i in range(3):
            for j in range(3):
                cov[i][j] += d[i] * d[j]
    v = [1.0, 1.0, 1.0]
    for _ in range(200):
        w = [sum(cov[i][j] * v[j] for j in range(3)) for i in range(3)]
        norm = math.sqrt(sum(c * c for c in w))
        if norm < 1e-18:
            raise SilhouetteProbeError("degenerate scatter; no axis")
        v = [c / norm for c in w]
    direction = normalise(tuple(v))
    residuals = []
    for p in pts:
        d = _sub(p, cen)
        along = _dot(d, direction)
        perp = tuple(d[i] - direction[i] * along for i in range(3))
        residuals.append(math.sqrt(_dot(perp, perp)))
    return {
        "origin": cen,
        "direction": direction,
        "n": n,
        "rms_residual_mm": round(
            math.sqrt(sum(r * r for r in residuals) / n) * 1000, 4),
        "max_residual_mm": round(max(residuals) * 1000, 4),
    }


def principal_axes(points):
    """The three principal axes of a point cloud, largest first.

    Power iteration with deflation on the 3x3 scatter matrix. Used for
    the HAND, whose plane cannot be taken from a skeleton on this
    subject: the longest axis is wrist -> fingertip, the second runs
    across the MCP row, and the third — the thinnest — is the palm
    plane normal. That is the measured palm frame the render recipe's
    `hand_dorsal_l` needs and the master cannot otherwise supply.
    """
    pts = [tuple(float(c) for c in p) for p in points]
    n = len(pts)
    if n < 3:
        raise SilhouetteProbeError("principal axes need >= 3 points")
    cen = tuple(sum(p[i] for p in pts) / n for i in range(3))
    cov = [[0.0] * 3 for _ in range(3)]
    for p in pts:
        d = [p[i] - cen[i] for i in range(3)]
        for i in range(3):
            for j in range(3):
                cov[i][j] += d[i] * d[j]
    axes = []
    values = []
    work = [row[:] for row in cov]
    for k in range(3):
        v = [1.0, 0.7, 0.3]
        for _ in range(300):
            w = [sum(work[i][j] * v[j] for j in range(3))
                 for i in range(3)]
            norm = math.sqrt(sum(c * c for c in w))
            if norm < 1e-20:
                break
            v = [c / norm for c in w]
        vec = tuple(v)
        lam = sum(vec[i] * sum(work[i][j] * vec[j] for j in range(3))
                  for i in range(3))
        axes.append(normalise(vec))
        values.append(lam / max(1, n - 1))
        for i in range(3):
            for j in range(3):
                work[i][j] -= lam * vec[i] * vec[j]
    return {"centroid": cen, "axes": tuple(axes),
            "variances": tuple(values)}


def signed_offsets(points, origin, normal):
    """Mean signed distance of a cloud from a plane, per side.

    The palm is CONCAVE and the dorsum CONVEX, so the two faces of a
    hand are distinguishable by how far their surface sits from the
    fitted plane. Reported as evidence for a palmar/dorsal assignment
    rather than the assignment being asserted.
    """
    pos, neg = [], []
    for p in points:
        d = _dot(_sub(p, origin), normal)
        (pos if d >= 0 else neg).append(d)
    return {
        "positive_n": len(pos), "negative_n": len(neg),
        "positive_mean_mm": (round(sum(pos) / len(pos) * 1000, 3)
                             if pos else None),
        "negative_mean_mm": (round(sum(neg) / len(neg) * 1000, 3)
                             if neg else None),
        "positive_max_mm": (round(max(pos) * 1000, 3) if pos else None),
        "negative_max_mm": (round(min(neg) * 1000, 3) if neg else None),
    }


def walk_axis(points, distal, direction, distances,
              half_thickness_m=0.0025, capture_radius_m=0.16,
              link_m=0.012):
    """Cross-sections along an axis, indexed by DISTANCE FROM THE HAND.

    Indexing from the distal anchor rather than from a shoulder is
    deliberate. On a subject with no skeleton the glenohumeral joint is
    exactly the landmark that cannot be measured, so a profile
    parameterised from it would be built on the one number this lane
    does not have. The hand extremity is a bbox fact.

    `direction` points PROXIMALLY, from the hand toward the torso.
    """
    rows = []
    for d in distances:
        origin = tuple(distal[i] + direction[i] * d for i in range(3))
        slab = []
        for p in points:
            v = _sub(p, origin)
            if abs(_dot(v, direction)) > half_thickness_m:
                continue
            slab.append(v)
        if not slab:
            rows.append({"d_m": round(d, 4), "state": "EMPTY",
                         "slab_points": 0, "cluster_points": 0,
                         "hull_area_mm2": None, "max_radius_mm": None})
            continue
        # a local 2D basis perpendicular to the axis
        ref = (0.0, 0.0, 1.0)
        if abs(_dot(ref, direction)) > 0.9:
            ref = (0.0, 1.0, 0.0)
        e1 = normalise(_sub(ref, tuple(c * _dot(ref, direction)
                                       for c in direction)))
        e2 = normalise(_cross(direction, e1))
        flat = [(_dot(v, e1), _dot(v, e2)) for v in slab
                if math.hypot(_dot(v, e1), _dot(v, e2)) <= capture_radius_m]
        if not flat:
            rows.append({"d_m": round(d, 4), "state": "OUT_OF_CAPTURE",
                         "slab_points": len(slab), "cluster_points": 0,
                         "hull_area_mm2": None, "max_radius_mm": None})
            continue
        keep = _connected_cluster(flat, link_m)
        ma = sum(a for a, _ in keep) / len(keep)
        mb = sum(b for _, b in keep) / len(keep)
        rows.append({
            "d_m": round(d, 4),
            "state": "MEASURED",
            "slab_points": len(slab),
            "cluster_points": len(keep),
            "hull_area_mm2": round(convex_hull_area(keep) * 1e6, 3),
            "max_radius_mm": round(
                max(math.hypot(a, b) for a, b in keep) * 1000, 3),
            "mean_radius_mm": round(
                sum(math.hypot(a, b) for a, b in keep)
                / len(keep) * 1000, 3),
            "centroid": tuple(origin[i] + e1[i] * ma + e2[i] * mb
                              for i in range(3)),
            "clusters_in_slab": cluster_count(flat, link_m)["clusters"],
        })
    return rows


def find_torso_merge(rows, jump_factor=3.0):
    """The first station whose cluster swallows a second body.

    Walking proximally the cross-section is the arm until the plane
    reaches the shoulder, where the connected cluster suddenly includes
    the torso. That jump is the end of the measurable arm and it is
    detected rather than assumed, because on an A-posed subject the
    height at which it happens depends on the abduction.

    `jump_factor` is a factor on the running median of the last five
    measured stations, not a millimetre threshold, so it does not
    encode any particular arm's size.
    """
    measured = [r for r in rows if r["state"] == "MEASURED"]
    for i, row in enumerate(measured):
        if i < 5:
            continue
        window = sorted(r["hull_area_mm2"] for r in measured[i - 5:i])
        median = window[len(window) // 2]
        if median > 0 and row["hull_area_mm2"] > jump_factor * median:
            return {"d_m": row["d_m"], "index": i,
                    "hull_area_mm2": row["hull_area_mm2"],
                    "median_of_previous_five_mm2": median,
                    "jump_factor": jump_factor}
    return None


def find_capture_saturation(rows, capture_radius_m, touch=0.98):
    """The first station whose cross-section reaches the capture disc.

    A cross-section bounded by the arm's own surface has a maximum
    radius strictly inside the capture radius. One that TOUCHES the
    capture radius is no longer bounded by the arm — the connected
    cluster has run into the torso and the disc, not the anatomy, is
    what is being measured. That is a categorical fact about the
    measurement, not a size threshold, which is why it is used as the
    proximal end of the arm in preference to `find_torso_merge`'s
    jump factor.

    `find_torso_merge` is still reported beside it. On the approved
    original it does NOT fire at its declared factor of 3.0 — the
    largest step is 2.35x — and the honest record of that is to report
    the miss rather than to lower the factor until it fires.
    """
    limit = capture_radius_m * 1000.0 * touch
    for row in rows:
        if row["state"] != "MEASURED":
            continue
        if row.get("max_radius_mm") is not None \
                and row["max_radius_mm"] >= limit:
            return {"d_m": row["d_m"],
                    "max_radius_mm": row["max_radius_mm"],
                    "capture_radius_mm": capture_radius_m * 1000.0,
                    "touch_fraction": touch,
                    "why": "the connected cross-section reached the "
                           "capture disc, so it is no longer bounded "
                           "by the arm's own surface"}
    return None


def deepest_constriction(rows, lo_d, hi_d, key="max_radius_mm"):
    """The most prominent narrowing in a window, by TOPOGRAPHIC
    PROMINENCE — the pose-invariant form of the section 5.3 question.

    `docs/r10` section 5.3: "the supracondylar minimum at s = 0.40 is
    load-bearing. The arm must be visibly narrowest just above the
    elbow. That single constriction is what makes the deltoid and the
    forearm read as separate masses instead of one sausage."

    A ratio between two named `s` stations needs a skeleton to place
    them. Prominence does not: for every interior station, take the
    highest point on each side and subtract the station's own value
    from the LOWER of those two. The deepest such well is the arm's
    one real constriction, wherever it sits. A tube has none, and
    reports a prominence at or near zero.
    """
    band = [r for r in rows
            if r["state"] == "MEASURED" and r.get(key) is not None
            and lo_d - 1e-9 <= r["d_m"] <= hi_d + 1e-9]
    if len(band) < 3:
        return None
    best = None
    for i in range(1, len(band) - 1):
        left = max(r[key] for r in band[:i])
        right = max(r[key] for r in band[i + 1:])
        # Prominence is non-negative BY DEFINITION: a "peak" lower
        # than the point itself is not a peak, and a monotone profile
        # — a tube — must report exactly 0.0 rather than a negative
        # number that reads like a small well.
        raw = min(left, right) - band[i][key]
        prominence = max(0.0, raw)
        if best is None or prominence > best["prominence"]:
            best = {"d_m": band[i]["d_m"], "value": band[i][key],
                    "left_peak": left, "right_peak": right,
                    "raw_prominence": round(raw, 4),
                    "prominence": round(prominence, 4)}
    if best is None:
        return None
    best["key"] = key
    best["window_d_m"] = [lo_d, hi_d]
    best["prominence_over_value"] = (
        round(best["prominence"] / best["value"], 4)
        if best["value"] else None)
    return best


def local_extremum(rows, lo_d, hi_d, key="hull_area_mm2", mode="min"):
    """The extremum of one profile quantity inside a distance window."""
    band = [r for r in rows
            if r["state"] == "MEASURED" and r.get(key) is not None
            and lo_d - 1e-9 <= r["d_m"] <= hi_d + 1e-9]
    if not band:
        return None
    pick = min(band, key=lambda r: r[key]) if mode == "min" \
        else max(band, key=lambda r: r[key])
    return dict(pick, window_d_m=[lo_d, hi_d], mode=mode, key=key)


#: Stations that sit under welded jewellery on the approved original.
#: `docs/r10` section 5.3 states the occlusion and the render recipe
#: repeats it: the measured extent there is the ARMBAND or the CUFF,
#: and unlike the sheet there is no relief to subtract because the
#: surface beneath may not exist.
OCCLUDED_STATION_SPANS: tuple[tuple[float, float, str], ...] = (
    (0.15, 0.30, "armband, welded into the single shell"),
    (0.75, 1.00, "wrist cuff, welded into the single shell"),
)


def mark_occluded(rows, spans=OCCLUDED_STATION_SPANS):
    """Relabel occluded stations OCCLUDED, keeping the raw number.

    The value is not deleted — a reader may want to see what the
    jewellery measures — but `state` stops it being read as skin, and
    `station_ratios` refuses to build a ratio on it.
    """
    for row in rows:
        for lo, hi, why in spans:
            if lo - 1e-9 <= row["s"] <= hi + 1e-9:
                row["state"] = "OCCLUDED"
                row["occluded_by"] = why
                row["raw_lateral_mm"] = row.get("lateral_mm")
                row["lateral_mm"] = None
                row["medial_mm"] = None
                row["anterior_mm"] = None
                row["posterior_mm"] = None
                break
    return rows


# ---------------------------------------------------------------------
# The same measurement, on a 2D sheet.
#
# THIS IS WHY THE CIRCLE FIT LIVES IN ONE FUNCTION. `docs/r10` section
# 3b fitted the sheet's contour; the render recipe asks for the same
# fit on the master's contour. Two fits from two implementations are
# not comparable, and comparability is the entire job. `fit_circle` is
# therefore shared: the mesh path and the pixel path differ only in how
# they obtain the contour points.
#
# A pixel measurement on the sheet is a REFERENCE_PIXEL reading. The
# millimetres it converts to are DERIVED, because `mm_per_px` runs
# through the RIG's stature — `factory.limbref.views.SHEET_DATUM` says
# so in its own `stature_source`, and that distinction is not this
# module's to soften.
# ---------------------------------------------------------------------


def binary_mask(image, threshold):
    """Subject / backdrop, by luminance, on an (H, W, C) uint8 array.

    `docs/r10` section 3 records the sheet's threshold sensitivity as
    luminance 60..120 changing bideltoid by 196-200 px. The threshold
    is therefore an ARGUMENT and every reported number is swept across
    that range, rather than one value being picked and the sensitivity
    quietly dropped.
    """
    rows = []
    for row in image:
        out = []
        for px in row:
            r, g, b = float(px[0]), float(px[1]), float(px[2])
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            out.append(luma > threshold)
        rows.append(out)
    return rows


def pixel_outer_x(mask, y, midline_x, side_sign, x_window=None):
    """The outermost subject column on one side of a figure's midline.

    `side_sign` is +1 for the viewer's right of the midline and -1 for
    the viewer's left. `x_window` bounds the search so a neighbouring
    turnaround figure cannot become this figure's arm.
    """
    row = mask[y]
    lo, hi = (0, len(row) - 1) if x_window is None else x_window
    best = None
    for x in range(lo, hi + 1):
        if not row[x]:
            continue
        d = (x - midline_x) * side_sign
        if d <= 0:
            continue
        if best is None or d > best[0]:
            best = (d, x)
    if best is None:
        return None
    return {"x": best[1], "half_width_px": best[0]}


def pixel_lateral_contour(mask, y_lo, y_hi, samples, midline_x,
                          side_sign, x_window=None):
    """`samples` contour points between two IMAGE ROWS, inclusive."""
    if samples < 3:
        raise SilhouetteProbeError("a contour needs at least 3 samples")
    out = []
    for i in range(samples):
        y = int(round(y_lo + (y_hi - y_lo) * i / (samples - 1)))
        hit = pixel_outer_x(mask, y, midline_x, side_sign, x_window)
        if hit is None:
            raise SilhouetteProbeError(
                f"no subject pixel on row {y} within {x_window}; the "
                f"contour span does not lie on the figure")
        out.append({"y": y, "x": hit["x"],
                    "half_width_px": hit["half_width_px"]})
    return out


def superior_and_lateral_contour(mask, y_range, x_range, side_sign):
    """The shoulder's contour ARC — superior run and lateral run both.

    THIS IS THE CORRECTION TO A ROW-WISE SAMPLER, and it is the
    difference between reproducing `docs/r10` section 3b and only
    appearing to. Section 3b fitted "24 points on the deltoid's
    SUPERIOR AND LATERAL contour". A sampler that takes one outermost
    x per row cannot place a single point on the superior run, because
    that run is near-horizontal: many columns share one row. Fitted
    row-wise the same shoulder returns a flatter circle with a much
    larger residual, and the two 24-point sets are simply not the same
    24 points.

    So the contour is built from BOTH sweeps and joined at the corner:
    the topmost subject row per column, walked from the medial end
    outward, then the outermost subject column per row, walked
    downward. `resample_by_arc_length` then places the 24 points along
    the joined arc, which is what "24 points on the contour" means.
    """
    y0, y1 = y_range
    x0, x1 = x_range
    superior = []
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            if mask[y][x]:
                superior.append((float(x), float(y)))
                break
    lateral = []
    for y in range(y0, y1 + 1):
        hit = None
        rng = range(x0, x1 + 1) if side_sign < 0 else range(x1, x0 - 1, -1)
        for x in rng:
            if mask[y][x]:
                hit = (float(x), float(y))
                break
        if hit is not None:
            lateral.append(hit)
    if not superior or not lateral:
        raise SilhouetteProbeError(
            "no subject inside the contour window; the span does not "
            "lie on the figure")
    # Walk the superior run from the MEDIAL end outward.
    superior.sort(key=lambda p: p[0] * side_sign)
    corner_x = lateral[0][0]
    superior = [p for p in superior
                if (p[0] - corner_x) * side_sign <= 0]
    if superior:
        last_y = superior[-1][1]
        joined = superior + [p for p in lateral if p[1] > last_y]
    else:
        joined = list(lateral)
    dedup = []
    for p in joined:
        if not dedup or (abs(p[0] - dedup[-1][0]) > 1e-9
                         or abs(p[1] - dedup[-1][1]) > 1e-9):
            dedup.append(p)
    return {"points": dedup, "superior_n": len(superior),
            "lateral_n": len(lateral), "corner_x": corner_x,
            "y_range": [y0, y1], "x_range": [x0, x1]}


def resample_by_arc_length(points, n):
    """`n` points evenly spaced along a polyline's own arc length."""
    if len(points) < 2:
        raise SilhouetteProbeError("an arc needs at least 2 points")
    if n < 3:
        raise SilhouetteProbeError("a circle fit needs at least 3 points")
    cum = [0.0]
    for i in range(1, len(points)):
        cum.append(cum[-1] + math.dist(points[i - 1], points[i]))
    total = cum[-1]
    if total <= 0:
        raise SilhouetteProbeError("the contour has zero length")
    out = []
    j = 0
    for k in range(n):
        target = total * k / (n - 1)
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        span = cum[j + 1] - cum[j]
        t = 0.0 if span <= 0 else (target - cum[j]) / span
        out.append((points[j][0] + (points[j + 1][0] - points[j][0]) * t,
                    points[j][1] + (points[j + 1][1] - points[j][1]) * t))
    return {"points": out, "arc_length": total, "n": n}


def arc_circle_fit(mask, y_range, x_range, side_sign, samples,
                   mm_per_px):
    """Section 3b's procedure end to end, on any binary silhouette."""
    contour = superior_and_lateral_contour(mask, y_range, x_range,
                                           side_sign)
    arc = resample_by_arc_length(contour["points"], samples)
    fit = pixel_circle_fit([{"x": x, "y": y} for x, y in arc["points"]],
                           mm_per_px)
    fit["arc_length_px"] = round(arc["arc_length"], 4)
    fit["contour_superior_points"] = contour["superior_n"]
    fit["contour_lateral_points"] = contour["lateral_n"]
    fit["contour_points_total"] = len(contour["points"])
    fit["sampled"] = [[round(x, 3), round(y, 3)]
                      for x, y in arc["points"]]
    fit["rms_residual_mm"] = round(fit["rms_residual_px"] * mm_per_px, 4)
    fit["max_residual_mm"] = round(fit["max_residual_px"] * mm_per_px, 4)
    fit["quoted_rms_residual_px"] = SHEET_CIRCLE_FIT["rms_residual_px"]
    fit["quoted_max_residual_px"] = SHEET_CIRCLE_FIT["max_residual_px"]
    return fit


def pixel_circle_fit(contour, mm_per_px):
    """The section 3b fit, in pixels, converted through the sheet scale.

    The fitted plane is (x, y) in image pixels. Image y runs DOWNWARD,
    which flips the sign of the centre's y but changes no radius and no
    residual, so the fit is directly comparable with section 3b's
    quoted centre (114.64, 337.44) px.
    """
    fit = fit_circle([(c["x"], c["y"]) for c in contour])
    return {
        "n_points": fit["n"],
        "centre_px": [round(fit["centre"][0], 4),
                      round(fit["centre"][1], 4)],
        "radius_px": round(fit["radius"], 4),
        "rms_residual_px": round(fit["rms_residual"], 4),
        "max_residual_px": round(fit["max_residual"], 4),
        "mm_per_px": mm_per_px,
        "radius_mm": round(fit["radius"] * mm_per_px, 4),
        "quoted_radius_px": SHEET_CIRCLE_FIT["radius_px"],
        "quoted_radius_mm": SHEET_CIRCLE_FIT["radius_mm"],
        "delta_vs_quoted_px": round(
            fit["radius"] - SHEET_CIRCLE_FIT["radius_px"], 4),
    }


# ---------------------------------------------------------------------
# Blender driver. Everything above this line imports without bpy.
# ---------------------------------------------------------------------

S_VALUES = tuple(round(i * 0.05, 2) for i in range(21))


def _points_from_scene(exclude_types=("ARMATURE",)):  # pragma: no cover
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    pts = []
    read = []
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ob.matrix_world
        for v in me.vertices:
            w = mw @ v.co
            pts.append((w.x, w.y, w.z))
        read.append({"object": ob.name, "vertices": len(me.vertices)})
        ev.to_mesh_clear()
    return pts, read


def _armature_joint_separation():                 # pragma: no cover
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        return joint_separation(
            note="the subject has no armature; rescued/p3_silhouette.py "
                 "raises StopIteration here")
    bones = arms[0].data.bones
    if not all(f"{s}UpperArm" in bones for s in ("Left", "Right")):
        return joint_separation(
            note=f"{arms[0].name} has no Left/RightUpperArm pair")
    a = bones["LeftUpperArm"].head_local
    b = bones["RightUpperArm"].head_local
    d = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * 1000.0
    return joint_separation(d, "ARMATURE_MEASURED",
                            note=f"{arms[0].name} Left/RightUpperArm.head_local")


def _preconditions(src, expect_sha=None):         # pragma: no cover
    import hashlib
    rec = {"path": str(src)}
    h = hashlib.sha256()
    with open(src, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    rec["sha256"] = h.hexdigest()
    rec["expected_sha256"] = expect_sha
    rec["blend_bytes_match"] = (expect_sha is None
                                or rec["sha256"] == expect_sha)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    rec["mesh_objects"] = [o.name for o in meshes]
    rec["armatures"] = len(arms)
    rec["no_armature"] = len(arms) == 0
    if len(meshes) == 1:
        m = meshes[0]
        rec["single_mesh_object"] = bool(
            not m.modifiers and not (m.data.shape_keys
                                     and m.data.shape_keys.key_blocks))
        rec["transform_is_identity"] = (
            tuple(round(v, 9) for v in m.location) == (0, 0, 0)
            and tuple(round(v, 9) for v in m.scale) == (1, 1, 1))
    else:
        rec["single_mesh_object"] = False
        rec["transform_is_identity"] = None
    rec["nothing_is_written_to_the_subject"] = True
    return rec


def _distal_anchor(points, side_sign, z_mid, tol_m=0.03):  # pragma: no cover
    """The hand extremity: the |x|-maximising cluster below mid-height."""
    below = [p for p in points if p[2] < z_mid]
    if not below:
        raise SilhouetteProbeError("nothing below mid-height")
    peak = max(p[0] * side_sign for p in below)
    cluster = [p for p in below if p[0] * side_sign >= peak - tol_m]
    n = len(cluster)
    return (tuple(sum(p[i] for p in cluster) / n for i in range(3)),
            {"peak_x_m": round(peak * side_sign, 5), "cluster_points": n,
             "tolerance_m": tol_m})


def _near_axis(points, origin, direction, radius_m, span_m):
    """Points within `radius_m` of the ray, cheaply, once."""
    out = []
    for p in points:
        v = _sub(p, origin)
        along = _dot(v, direction)
        if along < -0.05 or along > span_m:
            continue
        perp = tuple(v[i] - direction[i] * along for i in range(3))
        if _dot(perp, perp) <= radius_m * radius_m:
            out.append(p)
    return out


def _arm_profile(points, side_sign, sole, top, stature_mm,
                 step_m=0.01, span_m=0.70):     # pragma: no cover
    """Recon + station profile for one arm, with no skeleton at all."""
    z_mid = (sole + top) / 2.0
    distal, anchor_note = _distal_anchor(points, side_sign, z_mid)
    guess = (0.15 * side_sign, 0.0,
             sole + 0.8267 * stature_mm / 1000.0)
    seed_dir = normalise(_sub(guess, distal))
    near = _near_axis(points, distal, seed_dir, 0.26, span_m)
    ds = [round(step_m * i, 4) for i in range(1, int(span_m / step_m) + 1)]
    seed_rows = walk_axis(near, distal, seed_dir, ds)
    centroids = [r["centroid"] for r in seed_rows
                 if r["state"] == "MEASURED" and 0.06 <= r["d_m"] <= 0.34]
    axis = line_through(centroids)
    direction = axis["direction"]
    if _dot(direction, seed_dir) < 0:
        direction = tuple(-c for c in direction)
    near2 = _near_axis(points, distal, direction, 0.26, span_m)
    rows = walk_axis(near2, distal, direction, ds)
    # AN ARM HAS AN ELBOW, so one straight axis may not represent it,
    # and every station proximal to the fitting window is otherwise an
    # unlabelled EXTRAPOLATION. The angle between a distal fit and a
    # proximal fit is that assumption turned into a measurement: if it
    # is small the single axis is sound, and if it is not, the
    # upper-arm stations are reported NOT_COMPARABLE rather than
    # quoted.
    distal_c = [r["centroid"] for r in rows
                if r["state"] == "MEASURED" and 0.06 <= r["d_m"] <= 0.34]
    proximal_c = [r["centroid"] for r in rows
                  if r["state"] == "MEASURED" and 0.38 <= r["d_m"] <= 0.58]
    segments = None
    if len(distal_c) >= 3 and len(proximal_c) >= 3:
        d_fit = line_through(distal_c)
        p_fit = line_through(proximal_c)
        dd, pp = d_fit["direction"], p_fit["direction"]
        if _dot(dd, pp) < 0:
            pp = tuple(-c for c in pp)
        angle = math.degrees(math.acos(
            min(1.0, max(-1.0, _dot(dd, pp)))))
        segments = {
            "distal_window_d_m": [0.06, 0.34],
            "proximal_window_d_m": [0.38, 0.58],
            "distal_rms_residual_mm": d_fit["rms_residual_mm"],
            "proximal_rms_residual_mm": p_fit["rms_residual_mm"],
            "angle_between_segments_deg": round(angle, 4),
            "single_axis_is_an_extrapolation_beyond_d_m": 0.34,
            "why": "the profile's axis is fitted on the distal window "
                   "only. Every station proximal to it is measured "
                   "about an extrapolated line, and this angle says "
                   "how far that line has left the arm.",
        }
    jump = find_torso_merge(rows)
    saturation = find_capture_saturation(rows, 0.16)
    merge = saturation or jump
    rec = {
        "side": "L" if side_sign > 0 else "R",
        "distal_anchor_m": [round(c, 5) for c in distal],
        "distal_anchor_note": anchor_note,
        "seed_direction": [round(c, 6) for c in seed_dir],
        "axis": {"direction": [round(c, 6) for c in direction],
                 "fitted_from_centroids": axis["n"],
                 "rms_residual_mm": axis["rms_residual_mm"],
                 "max_residual_mm": axis["max_residual_mm"],
                 "window_d_m": [0.06, 0.34]},
        "abduction_from_vertical_deg": round(
            math.degrees(math.acos(min(1.0, max(-1.0, abs(direction[2]))))),
            4),
        "axis_segments": segments,
        "torso_merge": merge,
        "torso_merge_by_capture_saturation": saturation,
        "torso_merge_by_area_jump": jump,
        "torso_merge_detectors_agree": (
            None if (saturation is None or jump is None)
            else abs(saturation["d_m"] - jump["d_m"]) <= 0.02),
        "landmarks": {
            "cuff_or_distal_maximum": local_extremum(
                rows, 0.05, 0.15, "max_radius_mm", "max"),
            "distal_forearm_minimum": local_extremum(
                rows, 0.15, 0.24, "hull_area_mm2", "min"),
            "forearm_belly_maximum": local_extremum(
                rows, 0.24, 0.33, "hull_area_mm2", "max"),
            "mid_arm_minimum": local_extremum(
                rows, 0.30, 0.40, "hull_area_mm2", "min"),
            "constriction_distal_forearm_to_merge": deepest_constriction(
                rows, 0.19,
                (merge["d_m"] - 0.01) if merge else rows[-1]["d_m"]),
            "constriction_note": (
                "THE POSE-INVARIANT FORM OF section 5.3's supracondylar "
                "requirement. A tube reports a prominence at or near "
                "zero over the whole span between the distal forearm "
                "and the shoulder."),
            "note_2": "windows are in metres from the distal anchor and "
                    "are stated so a reader can see what was searched. "
                    "Named for what the profile shows, NOT asserted to "
                    "be the anatomical landmark of the same name: on a "
                    "welded shell the wrist maximum is the CUFF.",
        },
        "profile": [{k: v for k, v in r.items() if k != "centroid"}
                    for r in rows],
    }
    if merge is None:
        rec["arm_axis_length_mm"] = None
        rec["stations"] = None
        rec["ratios"] = None
        rec["why_no_stations"] = (
            "no torso merge was detected, so the proximal end of the "
            "arm is not located and `s` cannot be defined. Reported "
            "rather than defaulted to the last station walked.")
        return rec
    length = merge["d_m"]
    shoulder = tuple(distal[i] + direction[i] * length for i in range(3))
    frame = arm_frame(shoulder, distal, side_sign)
    stations = station_extents(near2, shoulder, distal, S_VALUES, frame)
    rec["arm_axis_length_mm"] = round(length * 1000, 3)
    rec["shoulder_anchor_m"] = [round(c, 5) for c in shoulder]
    rec["shoulder_anchor_origin"] = (
        "TORSO_MERGE — the station at which the arm's connected "
        "cross-section swallows the torso. It is a SHELL landmark, not "
        "a glenohumeral joint, and it is not interchangeable with "
        "`UpperArm.head` on a rigged build.")
    rec["stations_raw"] = [dict(r) for r in stations]
    rec["ratios_raw"] = station_ratios(stations)
    rec["stations"] = mark_occluded([dict(r) for r in stations])
    rec["ratios"] = station_ratios(rec["stations"])
    rec["spec_ratios"] = SPEC_STATION_RATIOS
    return rec


def profile_validity(rows):
    """Is this profile measurable at all on this mesh?

    A convex hull is UNDEFINED for fewer than three non-collinear
    points, so a station that reports `hull_area_mm2 == 0` while
    holding vertices is degenerate — the slab is thinner than the
    mesh's own vertex spacing. That is a fact about the instrument
    meeting the subject, not a tuned threshold, and it is the
    difference between an instrument that fails loudly and one that
    returns a plausible number from three vertices.
    """
    measured = [r for r in rows if r["state"] == "MEASURED"]
    degenerate = [r for r in measured
                  if r.get("hull_area_mm2") == 0
                  and (r.get("cluster_points") or 0) > 0]
    total = len(measured)
    return {
        "stations_measured": total,
        "stations_degenerate": len(degenerate),
        "degenerate_fraction": (round(len(degenerate) / total, 4)
                                if total else None),
        "comparable": bool(total) and not degenerate,
        "why": "a station whose convex hull is undefined has fewer "
               "than three distinct points in the slab; the slab is "
               "thinner than this mesh's vertex spacing and the "
               "cross-section is not being measured.",
    }


# ---------------------------------------------------------------------
# Rendering. Read-only: a camera and a world are ADDED to the loaded
# scene in memory and the file is never written back.
# ---------------------------------------------------------------------


def look_at_matrix(eye, target, up_hint):         # pragma: no cover
    """Camera matrix looking from `eye` at `target`, `up_hint` up."""
    from mathutils import Matrix, Vector
    f = normalise(_sub(target, eye))
    z = tuple(-c for c in f)
    x = _cross(up_hint, z)
    if math.sqrt(_dot(x, x)) < 1e-9:
        raise SilhouetteProbeError(
            "the up hint is parallel to the view direction; the "
            "camera roll is undefined and would be arbitrary")
    x = normalise(x)
    y = _cross(z, x)
    m = Matrix.Identity(4)
    for r in range(3):
        m[r][0], m[r][1], m[r][2] = x[r], y[r], z[r]
        m[r][3] = eye[r]
    return m, Vector(eye)


def _setup_render(scene, resolution, samples):    # pragma: no cover
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 0
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    world = bpy.data.worlds.new("limbref_flat_white")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs[1].default_value = 1.0
    scene.world = world


def _render_view(scene, view, out_dir):           # pragma: no cover
    import hashlib
    cam_data = bpy.data.cameras.new(view["id"])
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = view["ortho_scale"]
    # A DEPTH SLAB, not a decoration. An orthographic camera aimed at
    # a hand hanging beside a thigh renders the thigh: the palmar face
    # points MEDIALLY, so the whole torso sits between the camera and
    # the subject, and the first pass of this lane produced a
    # "hand_palmar_l" that is a picture of the robe. Worse, a silhouette
    # taken from an unclipped limb view is the limb UNIONED with
    # whatever is behind it, which is not a limb silhouette at all.
    # `clip_slab_m` renders only a slab of that thickness centred on
    # the view's own target, and every frame records the slab it used.
    stand_off = view.get("stand_off_m", 5.0)
    slab = view.get("clip_slab_m")
    if slab:
        cam_data.clip_start = max(1e-3, stand_off - slab / 2.0)
        cam_data.clip_end = stand_off + slab / 2.0
    else:
        cam_data.clip_start = 0.01
        cam_data.clip_end = 100.0
    cam = bpy.data.objects.new(view["id"], cam_data)
    scene.collection.objects.link(cam)
    eye = tuple(view["target"][i] - view["forward"][i] * stand_off
                for i in range(3))
    matrix, _ = look_at_matrix(eye, view["target"], view["up"])
    cam.matrix_world = matrix
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = \
        view["resolution"]
    path = Path(out_dir) / f"{view['id']}.png"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    scene.collection.objects.unlink(cam)
    data = path.read_bytes()
    return {
        "view_id": view["id"],
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "resolution": list(view["resolution"]),
        "ortho_scale_m": view["ortho_scale"],
        "ortho_scale_governs": ("y" if view["resolution"][1]
                                >= view["resolution"][0] else "x"),
        "mm_per_px": round(
            view["ortho_scale"] * 1000.0
            / max(view["resolution"]), 6),
        "camera_matrix": [[round(matrix[r][c], 8) for c in range(4)]
                          for r in range(4)],
        "stand_off_m": stand_off,
        "clip_slab_m": slab,
        "clip_start_m": round(cam_data.clip_start, 6),
        "clip_end_m": round(cam_data.clip_end, 6),
        "target_m": [round(c, 6) for c in view["target"]],
        "forward": [round(c, 6) for c in view["forward"]],
        "up": [round(c, 6) for c in view["up"]],
        "regions": view.get("regions", []),
        "authority": view.get("authority",
                              "DERIVED_EVIDENCE — a generated view of "
                              "the approved original, recorded BELOW "
                              "the sheet and the master themselves"),
        "note": view.get("note"),
    }


def measure_sheet(image, datum, rows, midline_x, side_sign,
                  x_window, thresholds, span_rows, samples=24):
    """Re-measure the concept sheet's own arm, in its own pixels.

    HOST-SIDE. Needs no Blender, and deliberately does not get any:
    this is the third leg of the three-way comparison and it must be
    an INDEPENDENT re-measurement rather than a transcription of
    `docs/r10`'s numbers, or the comparison has two measured sides and
    one quoted one.

    Every quantity is swept across `thresholds`, because section 3
    records the sheet's own threshold sensitivity (luminance 60..120
    moving bideltoid across 196-200 px) and a single value would hide
    it.
    """
    out = {"datum": dict(datum), "midline_x": midline_x,
           "side_sign": side_sign, "x_window": list(x_window),
           "span_rows": list(span_rows), "samples": samples,
           "by_threshold": []}
    for threshold in thresholds:
        mask = binary_mask(image, threshold)
        row_out = []
        for name, (frac, y) in rows.items():
            hit = pixel_outer_x(mask, y, midline_x, side_sign, x_window)
            row_out.append({
                "landmark": name, "y": y,
                "height_over_stature": frac,
                "half_width_px": (None if hit is None
                                  else round(hit["half_width_px"], 3)),
                "half_width_mm": (None if hit is None else round(
                    hit["half_width_px"] * datum["mm_per_px"], 3)),
            })
        joint = next(r for r in row_out
                     if r["landmark"] == "shoulder_joint")
        contour = pixel_lateral_contour(
            mask, span_rows[0], span_rows[1], samples, midline_x,
            side_sign, x_window)
        out["by_threshold"].append({
            "luminance_threshold": threshold,
            "rows": row_out,
            "bideltoid_px": round(joint["half_width_px"] * 2, 3),
            "bideltoid_mm": round(joint["half_width_mm"] * 2, 3),
            "quoted_bideltoid_px": 200,
            "quoted_bideltoid_mm": 534.2,
            "circle_fit_row_wise": pixel_circle_fit(
                contour, datum["mm_per_px"]),
            "circle_fit_arc": arc_circle_fit(
                mask, span_rows, x_window, side_sign, samples,
                datum["mm_per_px"]),
            "contour_row_wise": contour,
        })
    return out


def _hand_frame(points, distal, arm_dir, side_sign,
                radius_m=0.13):                   # pragma: no cover
    """The hand's own three axes, and which face is which."""
    cloud = [p for p in points
             if math.dist(p, distal) <= radius_m]
    if len(cloud) < 100:
        raise SilhouetteProbeError(
            f"only {len(cloud)} vertices within {radius_m} m of the "
            f"distal anchor; the hand frame is not measurable")
    pca = principal_axes(cloud)
    long_axis, across, normal = pca["axes"]
    # `arm_dir` points PROXIMALLY, so the hand's long axis is oriented
    # to point DISTALLY, wrist -> fingertip.
    if _dot(long_axis, arm_dir) > 0:
        long_axis = tuple(-c for c in long_axis)
    offsets = signed_offsets(cloud, pca["centroid"], normal)
    # Medial is toward the midline. In an A-pose rest hand the palm
    # faces medially; that is the ASSUMPTION, and the concavity
    # evidence is reported beside it rather than instead of it.
    medial = -side_sign
    if normal[0] * medial < 0:
        normal = tuple(-c for c in normal)
        across = _cross(normal, long_axis)
        offsets = signed_offsets(cloud, pca["centroid"], normal)
    return {
        "cloud_points": len(cloud),
        "radius_m": radius_m,
        "centroid_m": [round(c, 5) for c in pca["centroid"]],
        "long_axis": [round(c, 6) for c in long_axis],
        "across_axis": [round(c, 6) for c in normalise(across)],
        "palmar_normal": [round(c, 6) for c in normal],
        "variances_m2": [round(v, 9) for v in pca["variances"]],
        "signed_offsets_about_the_palmar_normal": offsets,
        "palmar_assignment": (
            "DERIVED. The +normal face is the one pointing MEDIALLY, "
            "and a rest hand in an A-pose carries its palm medially. "
            "The concavity evidence is reported beside it. This lane "
            "does not confirm a palmar face by eye — that is Gary's."),
        "centroid": pca["centroid"],
        "normal": normal,
        "long": long_axis,
        "across_v": normalise(across),
    }


def digit_separability(points, hand, distal, link_values,
                       step_m=0.005, span_m=0.16):   # pragma: no cover
    """How many DISTINCT bodies a hand cross-section falls into.

    The render recipe requires this before any per-digit length is
    quoted: "a length taken across a fusion is not a digit". The cut
    planes are perpendicular to the HAND's own long axis rather than
    the arm's, because the digits splay away from the arm axis and a
    plane square to the forearm slices them obliquely or misses them.

    Swept across several link distances rather than run at one,
    because "separate" is a function of the gap you are willing to
    call a gap, and the honest report is the whole sweep.
    """
    origin = tuple(hand["centroid"])
    axis = tuple(hand["long"])          # wrist -> fingertip
    rows = []
    n = int(span_m / step_m)
    for i in range(-n // 2, n // 2 + 1):
        d = round(i * step_m, 4)
        centre = tuple(origin[j] + axis[j] * d for j in range(3))
        e1 = tuple(hand["across_v"])
        e2 = tuple(hand["normal"])
        flat = []
        for p in points:
            v = _sub(p, centre)
            if abs(_dot(v, axis)) > step_m / 2.0:
                continue
            a, b = _dot(v, e1), _dot(v, e2)
            if math.hypot(a, b) <= 0.14:
                flat.append((a, b))
        row = {"d_m": d, "points": len(flat)}
        if len(flat) >= 3:
            for link in link_values:
                cc = cluster_count(flat, link)
                row[f"clusters_at_{int(link * 1000)}mm"] = cc["clusters"]
                row[f"sizes_at_{int(link * 1000)}mm"] = cc["sizes"][:6]
        rows.append(row)
    return {
        "axis": [round(c, 6) for c in axis],
        "step_m": step_m,
        "link_values_m": list(link_values),
        "capture_radius_m": 0.14,
        "rows": rows,
        "max_clusters": {
            f"at_{int(link * 1000)}mm": max(
                (r.get(f"clusters_at_{int(link * 1000)}mm") or 0)
                for r in rows)
            for link in link_values
        },
        "what_it_does_not_say": (
            "a cluster count is a count of separate SURFACES in one "
            "plane. It is not a digit count: a splayed thumb can be "
            "absent from a plane the fingers cross, and two digits "
            "touching at one station are separate at another. The "
            "profile is the evidence; the digit count is not asserted "
            "here."),
    }


def _build_views(arm, hand, sole, top, side_sign,
                 span_mm):                        # pragma: no cover
    """The recipe's views, framed on the recon's OWN spans."""
    distal = tuple(arm["distal_anchor_m"])
    direction = tuple(arm["axis"]["direction"])          # proximal
    length = arm["arm_axis_length_mm"] / 1000.0
    shoulder = tuple(distal[i] + direction[i] * length for i in range(3))
    frame = arm_frame(shoulder, distal, side_sign)
    u, ant, lat = frame["u"], frame["ant"], frame["lat"]
    mid = tuple((shoulder[i] + distal[i]) / 2.0 for i in range(3))
    side = "L" if side_sign > 0 else "R"
    arm_scale = 1.15 * length
    views = [
        {"id": f"arm_anterior_{side.lower()}", "target": mid,
         "forward": tuple(-c for c in ant), "up": tuple(-c for c in u),
         "ortho_scale": arm_scale, "resolution": (1024, 2560),
         "regions": ["deltoid", "upper_arm", "elbow", "forearm"]},
        {"id": f"arm_posterior_{side.lower()}", "target": mid,
         "forward": ant, "up": tuple(-c for c in u),
         "ortho_scale": arm_scale, "resolution": (1024, 2560),
         "regions": ["deltoid", "upper_arm", "elbow", "forearm"]},
        {"id": f"arm_lateral_{side.lower()}", "target": mid,
         "forward": tuple(-c for c in lat), "up": tuple(-c for c in u),
         "ortho_scale": arm_scale, "resolution": (1024, 2560),
         "regions": ["deltoid", "upper_arm", "elbow", "forearm"]},
    ]
    if side == "L":
        elbow_d = span_mm["elbow_d_m"]
        wrist_d = span_mm["wrist_d_m"]
        fore_mid = tuple(
            distal[i] + direction[i] * (elbow_d + wrist_d) / 2.0
            for i in range(3))
        fore_scale = 1.25 * abs(elbow_d - wrist_d)
        views += [
            {"id": "forearm_dorsal_l", "target": fore_mid,
             "forward": ant, "up": tuple(-c for c in u),
             "ortho_scale": fore_scale, "resolution": (1536, 1536),
             "regions": ["forearm"]},
            {"id": "forearm_lateral_l", "target": fore_mid,
             "forward": tuple(-c for c in lat), "up": tuple(-c for c in u),
             "ortho_scale": fore_scale, "resolution": (1536, 1536),
             "regions": ["forearm"]},
        ]
        hand_scale = 1.30 * span_mm["wrist_to_fingertip_m"]
        hc = hand["centroid"]
        hn = hand["normal"]
        hl = hand["long"]
        views += [
            {"id": "hand_palmar_l", "target": hc,
             "forward": tuple(-c for c in hn), "up": hl,
             "ortho_scale": hand_scale, "resolution": (2048, 2048),
             "regions": ["palm"], "stand_off_m": 0.40,
             "clip_slab_m": 0.30,
             "note": "the face measured to point MEDIALLY. The palmar "
                     "assignment is DERIVED — see hand_frame. Rendered "
                     "through a 0.30 m depth slab because the torso "
                     "sits between this camera and the hand."},
            {"id": "hand_dorsal_l", "target": hc,
             "forward": hn, "up": hl,
             "ortho_scale": hand_scale, "resolution": (2048, 2048),
             "regions": ["palm", "index", "middle", "little"],
             "stand_off_m": 0.40, "clip_slab_m": 0.30,
             "note": "the opposite face. Its unclipped first pass had "
                     "the robe directly behind the hand, which unions "
                     "into the alpha and is not a hand silhouette."},
            {"id": "hand_lateral_l", "target": hc,
             "forward": hand["across_v"], "up": hl,
             "ortho_scale": hand_scale, "resolution": (2048, 2048),
             "regions": ["palm", "index", "middle", "little", "thumb"],
             "stand_off_m": 0.40, "clip_slab_m": 0.30,
             "note": "does NOT settle thumb opposition; the master's "
                     "thumb is in its own rest position and nothing "
                     "may pose it."},
        ]
        views += [
            {"id": "shoulder_coronal_l", "target": shoulder,
             "forward": (0.0, 1.0, 0.0), "up": (0.0, 0.0, 1.0),
             "ortho_scale": 0.60, "resolution": (2048, 2048),
             "regions": ["shoulder", "deltoid"],
             "note": "WORLD coronal, deliberately: it must be the same "
                     "projection docs/r10 section 3b used on the sheet, "
                     "or the two circle fits are not comparable."},
            {"id": "axilla_apose_l",
             "target": tuple(shoulder[i] - direction[i] * 0.10
                             for i in range(3)),
             "forward": (0.0, 1.0, 0.0), "up": (0.0, 0.0, 1.0),
             "ortho_scale": 0.35, "resolution": (1536, 1536),
             "regions": ["axilla"],
             "authority": "DIAGNOSTIC ONLY, reported and never "
                          "authoritative",
             "note": "the master's A-pose abducts the arm further than "
                     "the sheet's hang, so this is the shape of an "
                     "axilla at an abduction nobody designed."},
        ]
    return views


def _sheet_job(args):                             # pragma: no cover
    """The host-side sheet re-measurement. No Blender is touched."""
    import hashlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from factory.limbref import views as limbviews
    from factory.rc1 import pngio

    data = args.src.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    image = pngio.read_png(args.src)
    datum = limbviews.SHEET_DATUM
    rows = limbviews.ANATOMICAL_ROWS
    lo, hi = limbviews.LIMB_BAND
    midline = limbviews.FIGURE_MIDLINE_X["front"]
    # The character's RIGHT arm is viewer-LEFT of the midline. It is
    # the arm docs/r10 section 3b fitted, and views.LIMB_VIEWS calls
    # it the cleanest limb view on the sheet.
    crop = limbviews.LIMB_VIEWS[
        limbviews.LimbViewId.SHEET_FRONT_ARM_R]["crop"]
    # `crop` is half-open [x0, x1); `pixel_outer_x` scans inclusive.
    window = (int(crop["x0"]), int(crop["x1"]) - 1)
    rec = {
        "probe": "limb_silhouette_probe",
        "job": "sheet",
        "label": args.label or "sheet_primary",
        "source": str(args.src),
        "sha256": digest,
        "expected_sha256": args.expect_sha256,
        "sheet_bytes_match": (args.expect_sha256 is None
                              or digest == args.expect_sha256),
        "image_shape": list(image.shape),
        "arm": "the character's RIGHT arm, viewer-left of the midline "
               "— the arm docs/r10 section 3b fitted",
        "measured": measure_sheet(
            image, datum, rows, midline, -1, window,
            (60, 80, 100, 120),
            (rows["acromion"][1], rows["mid_humerus_band"][1])),
        "limb_band": [lo, hi],
        "quoted": SHEET_CIRCLE_FIT,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print("WROTE", args.out)


def _alpha_job(args):                             # pragma: no cover
    """Derive every frame's alpha mask, index it, and fit the cap.

    HOST-SIDE and deliberately separate from the render. The alpha
    silhouette IS the measurement, and it is written through
    `factory.rc1.pngio.write_png` so identical pixels give identical
    bytes — a render nobody can hash is a picture, not evidence.
    """
    import hashlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import numpy as np
    from factory.rc1 import pngio

    manifest = json.loads(args.src.read_text(encoding="utf-8"))
    out_dir = args.render_dir or Path(manifest["frames"][0]["path"]).parent
    index = {
        "probe": "limb_silhouette_probe",
        "job": "alpha",
        "schema": "af-limbref-render-index/1",
        "subject": manifest["source"],
        "subject_sha256": manifest["subject_sha256"],
        "blender": manifest["blender"],
        "recipe_version": manifest["recipe_version"],
        "render_settings": manifest["render_settings"],
        "authority": "DERIVED_EVIDENCE. A generated view of the "
                     "approved original is evidence derived from it, "
                     "never new artistic authority, and is recorded "
                     "BELOW the concept sheet and the master.",
        "frames": [],
    }
    for frame in manifest["frames"]:
        path = Path(frame["path"])
        image = pngio.read_png(path)
        alpha = pngio.alpha_channel(image)
        row = dict(frame)
        if alpha is None:
            row["alpha"] = None
            row["alpha_state"] = "ABSENT — the render carries no alpha"
            index["frames"].append(row)
            continue
        # `pngio.alpha_channel` returns a NORMALISED float array in
        # [0, 1] while `pngio.read_png` returns uint8 in [0, 255]. A
        # single `> 127` over both silently produced an EMPTY mask for
        # every frame, and an empty mask is a silhouette that says the
        # subject is not there. The scale is resolved from the data.
        raw = np.asarray(alpha, dtype=float)
        if raw.size and raw.max() <= 1.0:
            raw = raw * 255.0
        binary = (raw > 127).astype(np.uint8) * 255
        apath = path.with_suffix(".alpha.png")
        pngio.write_png(apath, binary)
        data = apath.read_bytes()
        coverage = float((binary > 0).mean())
        row["alpha"] = {
            "path": str(apath),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "subject_pixel_fraction": round(coverage, 6),
            "written_by": "factory.rc1.pngio.write_png",
        }
        row["alpha_state"] = ("EMPTY — the camera frames no subject"
                              if coverage == 0 else "MEASURED")
        index["frames"].append(row)

    # The headline fit, on the one view the recipe names for it.
    coronal = next((f for f in index["frames"]
                    if f["view_id"] == "shoulder_coronal_l"), None)
    if coronal and coronal.get("alpha"):
        alpha = pngio.read_png(Path(coronal["alpha"]["path"]))
        arr = np.asarray(alpha)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        mask = (arr > 127).tolist()
        h, w = arr.shape
        scale = coronal["ortho_scale_m"] / max(w, h)      # metres/px
        tz = coronal["target_m"][2]
        tx = coronal["target_m"][0]

        def row_of(z):
            return int(round(h / 2.0 - (z - tz) / scale))

        def col_of(x):
            return int(round(w / 2.0 + (x - tx) / scale))

        z_lo = args.span_z[0]
        z_hi = args.span_z[1]
        y_top, y_bot = row_of(z_hi), row_of(z_lo)
        x0 = max(0, col_of(args.span_x[0]))
        x1 = min(w - 1, col_of(args.span_x[1]))
        fit = arc_circle_fit(mask, (y_top, y_bot), (x0, x1), +1, 24,
                             scale * 1000.0)
        row_fit = pixel_circle_fit(
            pixel_lateral_contour(mask, y_top, y_bot, 24,
                                  midline_x=float(col_of(0.0)),
                                  side_sign=+1, x_window=(x0, x1)),
            scale * 1000.0)
        index["deltoid_circle_fit_on_the_master_alpha"] = {
            "view": "shoulder_coronal_l",
            "alpha_sha256": coronal["alpha"]["sha256"],
            "mm_per_px": round(scale * 1000.0, 6),
            "span_world_z_m": [z_lo, z_hi],
            "span_pixel_rows": [y_top, y_bot],
            "span_pixel_cols": [x0, x1],
            "arc_sampled": fit,
            "row_wise": row_fit,
            "sheet_quoted": SHEET_CIRCLE_FIT,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print("WROTE", args.out)


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(description="section 6 silhouette probe")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--job", default="silhouette",
                    choices=("silhouette", "profile", "render", "sheet",
                             "alpha"))
    ap.add_argument("--span-z", nargs=2, type=float,
                    default=(0.271790, 0.487970),
                    help="world z bounds of the contour span, metres")
    ap.add_argument("--span-x", nargs=2, type=float,
                    default=(0.150, 0.500),
                    help="world x bounds of the contour window, metres")
    ap.add_argument("--render-dir", type=Path, default=None)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--only-view", default=None,
                    help="render one view id, for timing")
    ap.add_argument("--label", default=None)
    ap.add_argument("--stature-mm", type=float, default=None,
                    help="omit to MEASURE the subject's own crown")
    ap.add_argument("--expect-sha256", default=None)
    ap.add_argument("--joint-separation-mm", type=float, default=None)
    ap.add_argument("--contour-span", nargs=2, type=float,
                    default=(0.7025, 0.8267),
                    help="stature fractions bounding the deltoid "
                         "contour the circle is fitted to")
    ap.add_argument("--contour-samples", type=int, default=24)
    args = ap.parse_args(_probe_argv(argv))

    if args.job == "sheet":
        return _sheet_job(args)
    if args.job == "alpha":
        return _alpha_job(args)

    if bpy is None:
        raise SystemExit("REFUSED: this driver needs Blender; the "
                         "measurement functions import without it")
    bpy.ops.wm.open_mainfile(filepath=str(args.src), load_ui=False)
    pre = _preconditions(args.src, args.expect_sha256)
    points, read = _points_from_scene()

    sole = min(p[2] for p in points)
    top = max(p[2] for p in points)
    crown = measure_crown_z(points)
    if args.stature_mm is not None:
        stature_mm = args.stature_mm
        stature_origin = "OPERATOR_SUPPLIED"
    else:
        stature_mm = (crown["crown_z_m"] - sole) * 1000.0
        stature_origin = "MEASURED_CROWN_CENTRAL_COLUMN"

    if args.job == "render":
        import time
        arms = [_arm_profile(points, sign, sole, top, stature_mm)
                for sign in (1, -1)]
        hands = {}
        views = []
        for arm, sign in zip(arms, (1, -1)):
            if arm.get("arm_axis_length_mm") is None:
                continue
            hand = _hand_frame(points, tuple(arm["distal_anchor_m"]),
                               tuple(arm["axis"]["direction"]), sign)
            hands[arm["side"]] = hand
            if arm["side"] == "L":
                hand["digit_separability"] = digit_separability(
                    points, hand, tuple(arm["distal_anchor_m"]),
                    (0.002, 0.004, 0.008))
            lm = arm["landmarks"]
            spans = {
                "wrist_d_m": lm["distal_forearm_minimum"]["d_m"],
                "elbow_d_m": lm["mid_arm_minimum"]["d_m"],
                "wrist_to_fingertip_m":
                    lm["distal_forearm_minimum"]["d_m"],
            }
            views += _build_views(arm, hand, sole, top, sign, spans)
        if args.only_view:
            views = [v for v in views if v["id"] == args.only_view]
        out_dir = args.render_dir or args.out.parent / "renders"
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        _setup_render(bpy.context.scene, (1024, 1024), args.samples)
        frames = []
        for view in views:
            t0 = time.time()
            frame = _render_view(bpy.context.scene, view, out_dir)
            frame["render_seconds"] = round(time.time() - t0, 2)
            frames.append(frame)
            print("RENDERED", frame["view_id"], frame["render_seconds"], "s")
        rec = {
            "probe": "limb_silhouette_probe",
            "job": "render",
            "schema": "af-limbref-render-manifest/1",
            "label": args.label or args.src.stem,
            "source": str(args.src),
            "subject_sha256": pre["sha256"],
            "blender": bpy.app.version_string,
            "preconditions": pre,
            "recipe_version": "af-limbref-render-recipe-0.1.0",
            "render_settings": {
                "engine": "CYCLES", "device": "CPU",
                "samples": args.samples, "denoise": False,
                "film_transparent": True, "view_transform": "Standard",
                "look": "None", "exposure": 0.0,
                "world": "uniform white, strength 1.0, no HDRI",
                "colour_depth": 8, "png_compression": 0,
            },
            "recon": {
                "arms": [{k: v for k, v in a.items()
                          if k not in ("profile",)} for a in arms],
                "hands": {s: {k: v for k, v in h.items()
                              if k in ("cloud_points", "radius_m",
                                       "centroid_m", "long_axis",
                                       "across_axis", "palmar_normal",
                                       "variances_m2",
                                       "signed_offsets_about_the_"
                                       "palmar_normal",
                                       "palmar_assignment",
                                       "digit_separability")}
                          for s, h in hands.items()},
            },
            "frames": frames,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print("WROTE", args.out)
        return

    if args.job == "profile":
        rec = {
            "probe": "limb_silhouette_probe",
            "job": "profile",
            "label": args.label or args.src.stem,
            "source": str(args.src),
            "blender": bpy.app.version_string,
            "preconditions": pre,
            "read": read,
            "pose": "REST — nothing in this module poses anything",
            "sole_z_m": round(sole, 5),
            "mesh_top_z_m": round(top, 5),
            "stature_datum_mm": round(stature_mm, 3),
            "stature_origin": stature_origin,
            "arms": [_arm_profile(points, sign, sole, top, stature_mm)
                     for sign in (1, -1)],
        }
        left, right = rec["arms"]
        if (left["abduction_from_vertical_deg"] is not None
                and right["abduction_from_vertical_deg"] is not None):
            delta = abs(left["abduction_from_vertical_deg"]
                        - right["abduction_from_vertical_deg"])
            rec["abduction_asymmetry_deg"] = round(delta, 4)
            rec["abduction_asymmetry_over_3_deg"] = delta > 3.0
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print("WROTE", args.out)
        return

    rows = half_width_rows(points, sole, stature_mm)
    if args.joint_separation_mm is not None:
        jsep = joint_separation(args.joint_separation_mm,
                                "OPERATOR_SUPPLIED",
                                note="--joint-separation-mm")
    else:
        jsep = _armature_joint_separation()

    z_lo = sole + args.contour_span[0] * stature_mm / 1000.0
    z_hi = sole + args.contour_span[1] * stature_mm / 1000.0
    fits = {}
    for side, sign in (("L", 1), ("R", -1)):
        contour = lateral_contour(points, z_lo, z_hi,
                                  args.contour_samples, sign)
        fit = contour_circle_fit(contour)
        fit["span_stature_fraction"] = list(args.contour_span)
        fit["span_z_m"] = [round(z_lo, 5), round(z_hi, 5)]
        fit["contour"] = [{"z_m": round(c["z_m"], 5),
                           "outer_mm": round(c["outer_m"] * 1000, 3)}
                          for c in contour]
        fits[side] = fit

    if jsep["value_mm"] is None:
        derived = abs(fits["L"]["centre_mm"][0]) + abs(fits["R"]["centre_mm"][0])
        jsep = joint_separation(
            derived, "CIRCLE_FIT_DERIVED",
            note="distance between the two coronal cap centres of "
                 "curvature; docs/r10 section 3b's second route to the "
                 "glenohumeral joint. DERIVED, so not gate-eligible.")

    rec = {
        "probe": "limb_silhouette_probe",
        "productionised_from": "rescued/p3_silhouette.py",
        "label": args.label or args.src.stem,
        "source": str(args.src),
        "blender": bpy.app.version_string,
        "preconditions": pre,
        "read": read,
        "pose": "REST — nothing in this module poses anything",
        "sole_z_m": round(sole, 5),
        "mesh_top_z_m": round(top, 5),
        "crown": {"z_m": round(crown["crown_z_m"], 5),
                  "column_half_width_m": crown["column_half_width_m"],
                  "samples": crown["samples"],
                  "ears_above_crown_mm": round(
                      (top - crown["crown_z_m"]) * 1000, 3)},
        "stature_datum_mm": round(stature_mm, 3),
        "stature_origin": stature_origin,
        "rows": rows,
        "cap": cap_depth_record(rows, jsep),
        "circle_fit": fits,
        "sheet_circle_fit": SHEET_CIRCLE_FIT,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print("WROTE", args.out)


def _probe_argv(argv):                            # pragma: no cover
    """Arguments, whether Blender or a plain interpreter is the host.

    Under `blender --background --python x.py -- ...` the probe's own
    arguments follow `--`; under `python x.py ...` they are simply
    `sys.argv[1:]`. Returning `[]` in the second case is how the sheet
    job — which needs no Blender at all — failed with "the following
    arguments are required" while looking like a usage error.
    """
    if argv is not None:
        return argv
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return [] if bpy is not None else sys.argv[1:]


if __name__ == "__main__":                        # pragma: no cover
    main()
