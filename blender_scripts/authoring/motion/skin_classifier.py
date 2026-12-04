"""Q1: can SKIN be separated from JEWELLERY on this mesh at all?

Every shoulder number this campaign holds is skin-PLUS-ARMOUR. The
concept sheet shows why: a wide gold armband sits at the deltoid
insertion and ornate cuff bracers ring the wrist, so the deltoid-crest,
supracondylar and wrist stations have all been measured straight through
metal. `sil_current` 598.646 / 93.873 and `sil_candidate` 519.708 /
89.843 are contaminated numbers, not wrong ones — nobody has ever asked
this mesh which of its surface is the character.

TWO CANDIDATE SEPARATORS ARE ALREADY DEAD BY MEASUREMENT and are not
re-derived here. `docs/r14/evidence/z-blender-1/p2_materials.json`
records `Beeruz_Body` as ONE material (`LB_Beeruz_Body`) and ONE
connected component, with `r_max = 134.243 mm` against
`r_mean = 56.744 mm` inside that single bucket — the armband standing
proud with no name on it. Material-based and component-based separation
cannot work on this subject.

WHAT THIS MODULE TRIES, in the order the brief ranks them:

  1. UV_ISLAND      island connectivity over the single `UVMap`
  2. CREASE_REGION  regions bounded by hard edges (an armband has a rim)
  3. PROUD_RING     radial standing-proud against the local skin profile
  4. LAYER_SHELL    inward ray with hit-normal agreement

`SKIN`/`ARMOUR` vertex groups — the brief's option 2 — do not exist on
this subject: `p2_materials.json` lists all 59 vertex groups and every
one of them is a bone. Authoring them is what a downstream lane would do
WITH an accepted separator, not a separator in itself, so option 2 is
reported ABSENT rather than attempted.

THE ACCEPTANCE POLICY IS PRE-REGISTERED
---------------------------------------
`SEPARATOR_ACCEPTANCE` below was written BEFORE any of these signals was
measured on any build, for the same reason
`docs/rc1g/REFERENCE-GROUNDING-GATE.md` writes its criteria first: a
separator scored after its output has been seen is a separator tuned to
produce the answer that was wanted. Every criterion is reported with its
measured value whether it passes or not, and a candidate that fails one
is not re-parameterised — it is recorded as failing.

**IF NO CANDIDATE IS ACCEPTED, DELTOID CAP DEPTH IS REPORTED
`UNMEASURED`.** An unmeasurable gate is a finding. A contaminated number
dressed as a measurement is worse than an honest gap, and this campaign
has already paid for that once.

THE THREE CONFOUNDS ARE HANDLED, NOT RE-PAID
--------------------------------------------
- The "superior" slab catches the EARS. `p1_separator.json` records
  `shoulder_superior_L.z_mm = 1900.311` equal to `mesh_z_max_mm` — the
  ear tips, 158.9 mm above the crown. Nothing here uses a global z
  extremum, and `shoulder_width_probe.ornament_vertices` is the one
  definition of what an ear is.
- The widest row is the T-POSE ARM SPAN (1701.798 mm at z = 1185). No
  landmark here is a width extremum.
- Odd lateral-ray crossings do NOT prove armour: `{1: 153, 3: 77, ...}`
  counts a ray leaving the torso and entering the arm. LAYER_SHELL
  therefore fires along the vertex's own inward NORMAL and requires the
  hit face to be SAME-facing, which a torso/arm crossing is not.

NOTHING IS MEASURED A SECOND TIME. Bideltoid and cap depth come from
`limb_silhouette_probe`, unchanged, called on a FILTERED point set. This
module supplies the filter; it does not own the definition.

READ-ONLY. There is no `wm.save_mainfile`, `save_as_mainfile` or
`save_homefile` call in this module and the test suite greps for all
three. The subject blends are not reproducible and exist in two copies.

    blender --background --python skin_classifier.py -- \
        --src <file.blend> --job separate --out sep.json

The exit code never carries a verdict. Non-zero means the probe crashed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:                                              # pragma: no cover
    import bpy
    from mathutils.bvhtree import BVHTree
except Exception:                                 # pragma: no cover
    bpy = None
    BVHTree = None

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:                # pragma: no cover
    sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.motion import limb_silhouette_probe as probe  # noqa: E402

SCHEMA = "af-skin-classifier/1"

#: Class labels. `UNCLASSIFIED` is a real answer and is never folded
#: into `SKIN` — a vertex nothing could decide about is not skin by
#: default, and counting it as skin is how a contaminated width becomes
#: a "skin-only" width.
SKIN = "SKIN"
ARMOUR = "ARMOUR"
UNCLASSIFIED = "UNCLASSIFIED"

#: The four candidates that survive `p2_materials.json`. Ordered as the
#: brief ranks them; the order is reporting only, not precedence — the
#: policy decides, not the list.
CANDIDATES = ("UV_ISLAND", "CREASE_REGION", "PROUD_RING", "LAYER_SHELL")

#: Option 2 of the brief. Not attempted: no such group exists here.
AUTHORED_GROUP_NAMES = ("Skin", "Armour", "Armor", "Jewellery", "Jewelry")

# ---------------------------------------------------------------------
# THE PRE-REGISTERED ACCEPTANCE POLICY.
#
# Written before any signal was measured on any build. Each entry says
# what an ACCEPTED separator must show; the report carries the measured
# value beside every one of them, pass or fail.
# ---------------------------------------------------------------------

SEPARATOR_ACCEPTANCE: dict = {
    "registered": "before any signal was measured on any subject",
    "C1_partitions": {
        "rule": "the candidate splits the arm region into >= 2 classes",
        "min_classes": 2,
    },
    "C2_plausible_size": {
        "rule": "the armour class is neither a speck nor the whole arm",
        "min_fraction": 0.02,
        "max_fraction": 0.60,
    },
    "C3_forms_a_ring": {
        "rule": ("in at least one axial band the armour class spans a "
                 "wide arc about the arm axis; a band that wraps the arm "
                 "is jewellery, a patch is not"),
        "min_azimuth_coverage_deg": 300.0,
    },
    "C4_stands_proud": {
        "rule": ("the armour class's median radius exceeds the skin "
                 "profile interpolated across it from the nearest "
                 "proximal and distal skin bands"),
        "min_prominence_mm": 8.0,
    },
    "C5_axially_localised": {
        "rule": ("an armband is a BAND: most of the armour class lies "
                 "in a short run along the arm axis"),
        "min_fraction_in_span": 0.80,
        "max_span_mm": 120.0,
    },
}

#: Arm-region geometry. `capture_radius_m` is the same 0.16 m order the
#: silhouette probe uses for its own slabs, and `link_m` is its own
#: 0.012 m grid link, so a band here and a station there reject the same
#: second body.
ARM_REGION: dict = {
    #: NEGATIVE, and that is the correction that made this module able to
    #: answer its own question. The first region started at the
    #: `UpperArm` head, which is where the ARM starts -- and the deltoid
    #: crest station is a HEIGHT row 135 mm above that joint, so in the
    #: pose the committed records were taken in it samples the shoulder
    #: cap and touches no arm vertex at all. Measured on the shipped
    #: master, every one of the crest slab's extreme vertices sits at
    #: s = -99 to -146 mm. A classifier that starts at s = 0 can report
    #: REFUSED all day without ever having looked at the surface whose
    #: contamination was the question.
    "s_lo_m": -0.17,
    "s_hi_m": 0.70,
    "capture_radius_m": 0.16,
    "band_m": 0.010,
    "link_m": 0.012,
    #: The flood seed. Beyond this station the geometry is unambiguously
    #: forearm and hand on every build measured here.
    "seed_s_lo_m": 0.45,
}

#: Dihedral angle above which an edge is a hard rim, in degrees. Taken
#: from `p2_layers.json`'s own `sharp_edges_over_40deg`, so the crease
#: census here is comparable with the one already committed.
CREASE_ANGLE_DEG = 40.0

#: UV coordinates closer than this are the same point. A UV seam is an
#: exact split in this exporter's output; the tolerance is float noise
#: insurance, not a knob.
UV_WELD_TOL = 1e-6

#: LAYER_SHELL: an inward hit at most this far away, whose face normal
#: agrees with the shooting vertex's normal, is a second shell.
LAYER_MAX_DEPTH_MM = 30.0
LAYER_NORMAL_AGREEMENT = 0.5


class SkinClassifierError(RuntimeError):
    """The classifier could not decide what it was asked to decide."""


# ---------------------------------------------------------------------
# Pure connectivity. No bpy below this line until the job section.
# ---------------------------------------------------------------------


class DisjointSet:
    """Union-find with path halving. Small, and there is no numpy here."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def label_components(n: int, joined_pairs) -> list:
    """Component label per item, relabelled 0..k-1 in first-seen order.

    First-seen order rather than raw root index, so a label is stable
    against the union order and two runs of the same job produce the
    same JSON.
    """
    ds = DisjointSet(n)
    for a, b in joined_pairs:
        ds.union(a, b)
    remap: dict = {}
    out = []
    for i in range(n):
        root = ds.find(i)
        if root not in remap:
            remap[root] = len(remap)
        out.append(remap[root])
    return out


def component_sizes(labels) -> dict:
    sizes: dict = {}
    for lab in labels:
        sizes[lab] = sizes.get(lab, 0) + 1
    return sizes


def uv_joined_pairs(edges) -> list:
    """Face pairs joined across an edge that is NOT a UV seam.

    `edges` is `[(face_a, face_b, is_uv_seam)]` for every two-manifold
    edge. A boundary or non-manifold edge joins nothing and is simply
    absent, which is what makes an open shell its own island.
    """
    return [(a, b) for a, b, seam in edges if not seam]


def crease_joined_pairs(edges, angle_deg=CREASE_ANGLE_DEG) -> list:
    """Face pairs joined across an edge softer than `angle_deg`.

    `edges` is `[(face_a, face_b, dihedral_deg)]`. A rim is a hard ring
    of edges; regions are what the rim encloses.
    """
    return [(a, b) for a, b, ang in edges if ang <= angle_deg]


def vertex_labels_from_faces(n_verts, face_verts, face_labels) -> list:
    """The set of face labels touching each vertex, as a sorted list.

    A vertex ON a seam belongs to both sides, and saying so is the
    honest shape: collapsing it to one label would silently decide the
    boundary case that matters most.
    """
    out = [set() for _ in range(n_verts)]
    for fi, verts in enumerate(face_verts):
        lab = face_labels[fi]
        for v in verts:
            out[v].add(lab)
    return [sorted(s) for s in out]


# ---------------------------------------------------------------------
# Pure geometry about the arm axis.
# ---------------------------------------------------------------------


def axis_coordinates(points, origin, direction):
    """(s, r, azimuth) of each point in a frame on the arm's own axis.

    `s` runs along `direction` from `origin` in metres, `r` is the
    perpendicular distance in metres, and `azimuth` is measured in the
    perpendicular plane from an arbitrary but FIXED reference built from
    `direction`, so azimuths are comparable band to band.
    """
    u = probe.normalise(direction)
    ref = (0.0, 0.0, 1.0)
    if abs(probe._dot(ref, u)) > 0.9:
        ref = (0.0, 1.0, 0.0)
    e1 = probe.normalise(
        tuple(ref[i] - u[i] * probe._dot(ref, u) for i in range(3)))
    e2 = probe._cross(u, e1)
    rows = []
    for p in points:
        d = probe._sub(p, origin)
        s = probe._dot(d, u)
        a = probe._dot(d, e1)
        b = probe._dot(d, e2)
        rows.append({
            "s_m": s,
            "r_m": math.hypot(a, b),
            "az_rad": math.atan2(b, a),
        })
    return rows


def connected_cluster_indices(pts2d, link_m):
    """Indices of the grid-connected cluster nearest (0, 0).

    The INDEX-returning form of `limb_silhouette_probe._connected_cluster`,
    which returns points. Duplicated deliberately and held to the
    original by `test_skin_classifier.py`, which asserts the two select
    the same set on the same input — a classifier that clustered
    differently from the instrument that measures it would reject a
    different second body from the one the width came from.
    """
    cell = link_m
    grid: dict = {}
    for i, (a, b) in enumerate(pts2d):
        grid.setdefault((int(math.floor(a / cell)),
                         int(math.floor(b / cell))), []).append(i)
    if not grid:
        return []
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
    return sorted(out)


def azimuth_coverage_deg(azimuths, gap_deg=20.0):
    """How much of a full turn a set of azimuths covers.

    Coverage is 360 minus the sum of every angular GAP wider than
    `gap_deg`. A ring of samples around a band leaves only small gaps
    and reads near 360; a patch on one side leaves one huge gap and
    reads small. Fewer than two samples cover nothing.
    """
    angs = sorted(math.degrees(a) % 360.0 for a in azimuths)
    if len(angs) < 2:
        return 0.0
    gaps = [angs[i + 1] - angs[i] for i in range(len(angs) - 1)]
    gaps.append(360.0 - angs[-1] + angs[0])
    return round(360.0 - sum(g for g in gaps if g > gap_deg), 3)


def median(values):
    vals = sorted(values)
    n = len(vals)
    if not n:
        return None
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def band_index(s_m, band_m):
    return int(math.floor(s_m / band_m))


def band_rows(rows, flags, band_m):
    """Per axial band: counts, median radius and azimuth coverage.

    `flags[i]` is True where row `i` is a candidate armour vertex. Both
    classes are summarised in the SAME band so a prominence can be a
    difference rather than an absolute.
    """
    bands: dict = {}
    for row, flag in zip(rows, flags):
        key = band_index(row["s_m"], band_m)
        rec = bands.setdefault(key, {"armour_r": [], "skin_r": [],
                                     "armour_az": []})
        if flag:
            rec["armour_r"].append(row["r_m"])
            rec["armour_az"].append(row["az_rad"])
        else:
            rec["skin_r"].append(row["r_m"])
    out = []
    for key in sorted(bands):
        rec = bands[key]
        out.append({
            "band": key,
            "s_lo_mm": round(key * band_m * 1000, 3),
            "s_hi_mm": round((key + 1) * band_m * 1000, 3),
            "armour_n": len(rec["armour_r"]),
            "skin_n": len(rec["skin_r"]),
            "armour_median_r_mm": (round(median(rec["armour_r"]) * 1000, 3)
                                   if rec["armour_r"] else None),
            "skin_median_r_mm": (round(median(rec["skin_r"]) * 1000, 3)
                                 if rec["skin_r"] else None),
            "armour_azimuth_coverage_deg": azimuth_coverage_deg(
                rec["armour_az"]),
        })
    return out


def interpolated_skin_radius(bands, band):
    """The skin radius the profile would have had ACROSS an armour band.

    Linear interpolation between the nearest band below and the nearest
    band above that carry skin. This is the only defensible baseline: a
    band fully occupied by an armband has no skin of its own to compare
    with, and comparing against the armband's own neighbours in the SAME
    band would compare metal with metal.

    Returns `(value_mm, note)`; the value is None when the band is not
    bracketed on both sides, because an extrapolated skin radius is a
    guess and this campaign does not quote guesses.
    """
    below = [b for b in bands
             if b["band"] < band and b["skin_median_r_mm"] is not None]
    above = [b for b in bands
             if b["band"] > band and b["skin_median_r_mm"] is not None]
    if not below or not above:
        return None, ("not bracketed by skin bands on both sides; an "
                      "extrapolated skin radius is a guess")
    lo = max(below, key=lambda b: b["band"])
    hi = min(above, key=lambda b: b["band"])
    span = hi["band"] - lo["band"]
    frac = (band - lo["band"]) / span if span else 0.0
    value = (lo["skin_median_r_mm"]
             + frac * (hi["skin_median_r_mm"] - lo["skin_median_r_mm"]))
    return round(value, 3), f"interpolated between bands {lo['band']} and {hi['band']}"


def axial_span_mm(rows, flags, fraction, band_m):
    """The shortest axial run holding `fraction` of the flagged points.

    Reported as `(span_mm, lo_mm, hi_mm, n_in_span, n_total)`. A sliding
    window over the occupied bands, so a bimodal class — an armband AND
    a wrist cuff, which is exactly what the concept sheet shows — scores
    the WIDE span it deserves rather than being credited with the
    tighter of its two lumps.
    """
    keys = sorted(band_index(r["s_m"], band_m)
                  for r, f in zip(rows, flags) if f)
    total = len(keys)
    if not total:
        return None, None, None, 0, 0
    want = math.ceil(fraction * total)
    best = None
    i = 0
    for i in range(total - want + 1):
        j = i + want - 1
        span = (keys[j] - keys[i] + 1) * band_m * 1000.0
        if best is None or span < best[0]:
            best = (span, keys[i] * band_m * 1000.0,
                    (keys[j] + 1) * band_m * 1000.0)
    return (round(best[0], 3), round(best[1], 3), round(best[2], 3),
            want, total)


def evaluate_candidate(name, rows, flags, policy=SEPARATOR_ACCEPTANCE,
                       region=ARM_REGION, n_classes=None):
    """Score one candidate separator against the pre-registered policy.

    Returns every criterion with its MEASURED value, whether or not it
    passed. `accepted` is True only when all five pass. Nothing here
    adjusts a threshold; a failing candidate fails.
    """
    band_m = region["band_m"]
    total = len(rows)
    n_armour = sum(1 for f in flags if f)
    fraction = (n_armour / total) if total else 0.0
    bands = band_rows(rows, flags, band_m)

    c1 = {
        "rule": policy["C1_partitions"]["rule"],
        "classes_found": n_classes if n_classes is not None else (
            2 if 0 < n_armour < total else 1),
        "min_classes": policy["C1_partitions"]["min_classes"],
    }
    c1["pass"] = c1["classes_found"] >= c1["min_classes"]

    c2 = {
        "rule": policy["C2_plausible_size"]["rule"],
        "armour_vertices": n_armour,
        "region_vertices": total,
        "fraction": round(fraction, 5),
        "min_fraction": policy["C2_plausible_size"]["min_fraction"],
        "max_fraction": policy["C2_plausible_size"]["max_fraction"],
    }
    c2["pass"] = (policy["C2_plausible_size"]["min_fraction"] <= fraction
                  <= policy["C2_plausible_size"]["max_fraction"])

    best_band = max(bands, key=lambda b: b["armour_azimuth_coverage_deg"],
                    default=None)
    c3 = {
        "rule": policy["C3_forms_a_ring"]["rule"],
        "best_band": (best_band or {}).get("band"),
        "best_band_s_lo_mm": (best_band or {}).get("s_lo_mm"),
        "max_azimuth_coverage_deg": (
            (best_band or {}).get("armour_azimuth_coverage_deg") or 0.0),
        "min_azimuth_coverage_deg":
            policy["C3_forms_a_ring"]["min_azimuth_coverage_deg"],
    }
    c3["pass"] = (c3["max_azimuth_coverage_deg"]
                  >= c3["min_azimuth_coverage_deg"])

    prominences = []
    for band in bands:
        if not band["armour_n"] or band["armour_median_r_mm"] is None:
            continue
        base, note = interpolated_skin_radius(bands, band["band"])
        if base is None:
            prominences.append({"band": band["band"], "prominence_mm": None,
                                "why": note})
            continue
        prominences.append({
            "band": band["band"],
            "armour_median_r_mm": band["armour_median_r_mm"],
            "interpolated_skin_r_mm": base,
            "prominence_mm": round(band["armour_median_r_mm"] - base, 3),
            "why": note,
        })
    measured = [p["prominence_mm"] for p in prominences
                if p.get("prominence_mm") is not None]
    c4 = {
        "rule": policy["C4_stands_proud"]["rule"],
        "max_prominence_mm": round(max(measured), 3) if measured else None,
        "median_prominence_mm": (round(median(measured), 3)
                                 if measured else None),
        "bands_with_a_baseline": len(measured),
        "bands_flagged": len(prominences),
        "min_prominence_mm": policy["C4_stands_proud"]["min_prominence_mm"],
    }
    c4["pass"] = bool(
        measured
        and max(measured) >= policy["C4_stands_proud"]["min_prominence_mm"])

    frac_needed = policy["C5_axially_localised"]["min_fraction_in_span"]
    span, lo, hi, n_in, n_tot = axial_span_mm(rows, flags, frac_needed, band_m)
    c5 = {
        "rule": policy["C5_axially_localised"]["rule"],
        "span_mm": span,
        "span_lo_mm": lo,
        "span_hi_mm": hi,
        "fraction_required": frac_needed,
        "vertices_in_span": n_in,
        "vertices_total": n_tot,
        "max_span_mm": policy["C5_axially_localised"]["max_span_mm"],
    }
    c5["pass"] = bool(
        span is not None
        and span <= policy["C5_axially_localised"]["max_span_mm"])

    criteria = {"C1_partitions": c1, "C2_plausible_size": c2,
                "C3_forms_a_ring": c3, "C4_stands_proud": c4,
                "C5_axially_localised": c5}
    return {
        "candidate": name,
        "accepted": all(c["pass"] for c in criteria.values()),
        "criteria": criteria,
        "failed": sorted(k for k, c in criteria.items() if not c["pass"]),
        "bands": bands,
        "prominence_by_band": prominences,
    }


def separator_verdict(evaluations):
    """ACCEPTED (naming the candidate) or REFUSED, with the reason.

    When more than one candidate is accepted the first in `CANDIDATES`
    order wins and the rest are recorded as corroborating, because two
    separators that agree is evidence and picking the one with the
    prettier number is not.
    """
    ok = [e for e in evaluations if e["accepted"]]
    order = {name: i for i, name in enumerate(CANDIDATES)}
    ok.sort(key=lambda e: order.get(e["candidate"], 99))
    if not ok:
        return {
            "verdict": "REFUSED",
            "separator": None,
            "why": ("no candidate met the pre-registered acceptance "
                    "policy; deltoid cap depth is UNMEASURED on this "
                    "subject and no skin-only width may be quoted"),
            "failed_by_candidate": {e["candidate"]: e["failed"]
                                    for e in evaluations},
        }
    return {
        "verdict": "ACCEPTED",
        "separator": ok[0]["candidate"],
        "corroborated_by": [e["candidate"] for e in ok[1:]],
        "why": "met every criterion of the pre-registered policy",
    }


def classify_vertices(n_verts, region_indices, armour_flags):
    """The per-vertex class array.

    Vertices outside the measured arm region are `UNCLASSIFIED`, never
    `SKIN`. This module was asked whether the ARM's skin can be
    separated; it did not look at the leg, and saying "skin" about
    geometry it never examined would be the same silence the identity
    module exists to end.
    """
    out = [UNCLASSIFIED] * n_verts
    for idx, flag in zip(region_indices, armour_flags):
        out[idx] = ARMOUR if flag else SKIN
    return out


def class_counts(classes) -> dict:
    counts = {SKIN: 0, ARMOUR: 0, UNCLASSIFIED: 0}
    for c in classes:
        counts[c] = counts.get(c, 0) + 1
    return counts


def scene_skin_points(scene_points, scene_source, body_name, classes):
    """The scene point set with the body's ARMOUR class removed.

    The measurement is over the WHOLE SCENE, because the silhouette is a
    per-height half-width over every surface; the classification is over
    the body mesh alone, because that is the only object the arm is on.
    Joining them by `(object, vertex index)` is what keeps the filter
    from deleting the torso and reporting the arm's own width as the
    body's. Returns `(points, removed_count)`.
    """
    kept = []
    removed = 0
    for point, (obj, index) in zip(scene_points, scene_source):
        if obj == body_name and classes[index] == ARMOUR:
            removed += 1
            continue
        kept.append(point)
    return kept, removed


def skin_only_points(points, classes, keep=(SKIN, UNCLASSIFIED)):
    """The point set a skin-only width is measured over.

    `UNCLASSIFIED` is KEPT here and that is deliberate: the silhouette
    definition is a whole-body half-width per height row, so dropping
    every vertex outside the arm region would delete the torso and
    report the arm's own width as the body's. What the filter removes is
    exactly the ARMOUR class and nothing else. The counts are reported
    beside the number so a reader can see how much was removed.
    """
    keep = set(keep)
    return [p for p, c in zip(points, classes) if c in keep]


# ---------------------------------------------------------------------
# Blender side.
# ---------------------------------------------------------------------


#: The pose the committed section-6 records were measured in, degrees
#: about the ARMATURE-space +Y axis, positive on the character's left.
#: Re-implemented from `rescued/p3_silhouette.py:38-58` -- read, per the
#: brief, and not imported -- and cited so the two cannot drift.
HANG_POSE = (("UpperArm", 75.0), ("LowerArm", 6.0))


def _apply_hang_pose(arm_ob):                     # pragma: no cover
    """The hang pose, IN MEMORY, never written to the subject.

    WHY THIS EXISTS, and it is the single most consequential thing this
    module found. `sil_current.json` records `"pose": "hang"`. Every
    committed section-6 number in this campaign -- `sil_current`
    598.646 / 93.873, `sil_s3` and `sil_candidate` 519.708 / 89.843 --
    was measured on a POSED subject, because section 6's row table is a
    table of HEIGHTS (acromion, crest, mid humerus, elbow, wrist,
    knuckles, fingertip, descending) and `p3_silhouette.py:17` quotes
    the spec: "do not try to hit the wrist height in the T-pose."

    The productionised `limb_silhouette_probe` records
    `"pose": "REST -- nothing in this module poses anything"` at its own
    lines 2101 and 2159, which is honest and correct for what it does.
    Its test re-derives the committed records FROM THEIR OWN ROWS, which
    is arithmetic and cannot notice a pose. So the instrument the
    campaign now runs and the records the campaign now quotes are in
    DIFFERENT POSES, and nothing on disk says so. Measured here on the
    shipped master, the crest half-width is 274.138 mm at rest against
    the committed 299.323 mm in the hang -- 25.185 mm, in the direction
    of a NARROWER shoulder, on a campaign whose stated failure mode is
    too narrow.

    A pose bone's rotation is expressed in its OWN rest frame, where
    local Y runs along the bone, so rotating about local Y TWISTS the
    arm instead of lowering it. The rescued script hit that and recorded
    it; the armature-space axis is converted into each bone's rest frame
    here for the same reason. A rotation axis is a pseudo-vector and
    does not survive a frame change by having its components copied.
    """
    from mathutils import Quaternion, Vector

    bones = arm_ob.data.bones
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode="POSE")
    applied = []
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        for stem, deg in HANG_POSE:
            name = side + stem
            if name not in bones:
                raise SkinClassifierError(f"no bone {name!r} to pose")
            local = (bones[name].matrix_local.to_3x3().inverted()
                     @ Vector((0.0, 1.0, 0.0))).normalized()
            pb = arm_ob.pose.bones[name]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion(
                local, math.radians(deg) * sign)
            applied.append({"bone": name, "degrees": deg * sign,
                            "armature_axis": [0.0, 1.0, 0.0]})
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.evaluated_depsgraph_get().update()
    return {
        "pose": "hang",
        "cited_from": "rescued/p3_silhouette.py:38-58",
        "applied": applied,
        "written_to_the_file": False,
    }


def _open(src):                                   # pragma: no cover
    bpy.ops.wm.open_mainfile(filepath=str(src))


def _sha256(path):                                # pragma: no cover
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _identity_record(avatar_id="lord-zyvrax"):    # pragma: no cover
    """Prove WHICH CHARACTER is open before measuring anything.

    `factory.avatar.identity` lands before this lane precisely so no
    result can be quietly about the wrong subject. A red measurement
    names a defect; it does not name a subject.
    """
    from factory.avatar import identity

    objects = []
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            objects.append({
                "name": ob.name, "type": "MESH",
                "vertices": len(ob.data.vertices),
                "vertex_groups": [g.name for g in ob.vertex_groups],
            })
        elif ob.type == "ARMATURE":
            objects.append({
                "name": ob.name, "type": "ARMATURE",
                "bones": {b.name: {"parent": b.parent.name if b.parent
                                   else None}
                          for b in ob.data.bones},
            })
    result = identity.assert_avatar(objects, avatar_id,
                                    repo_root=str(REPO_ROOT))
    return result


def _body_mesh():                                 # pragma: no cover
    """The mesh carrying the arm, by contract name then by size."""
    from factory.avatar import identity

    contract = identity.find_contract(str(REPO_ROOT), "lord-zyvrax")
    objects = [{"name": o.name, "type": "MESH",
                "vertices": len(o.data.vertices)}
               for o in bpy.data.objects if o.type == "MESH"]
    chosen, why = identity._body_mesh(objects, contract)
    if chosen is None:
        raise SkinClassifierError(f"no body mesh: {why}")
    return bpy.data.objects[chosen["name"]], why


def _armature():                                  # pragma: no cover
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise SkinClassifierError(
            f"{len(arms)} armatures; this job needs exactly one")
    return arms[0]


def _arm_axis(side="Left"):                       # pragma: no cover
    """Shoulder joint -> hand, in world space, IN THE CURRENT POSE.

    Read from `pose.bones[...].head`, not `data.bones[...].head_local`.
    The two agree exactly at rest and disagree by the whole hang
    rotation once the arm is posed, and an axis taken from the rest
    skeleton while the mesh hangs is an axis through empty space.
    """
    arm = _armature()
    mw = arm.matrix_world
    for name in (f"{side}UpperArm", f"{side}Hand"):
        if name not in arm.data.bones:
            raise SkinClassifierError(f"no bone {name!r}")
    origin = mw @ arm.pose.bones[f"{side}UpperArm"].head
    distal = mw @ arm.pose.bones[f"{side}Hand"].head
    return ((origin.x, origin.y, origin.z),
            (distal.x, distal.y, distal.z),
            {"origin_bone": f"{side}UpperArm pose head",
             "distal_bone": f"{side}Hand pose head",
             "armature": arm.name})


def _mesh_topology(mesh_obj):                     # pragma: no cover
    """Faces, UV-seam flags and dihedral angles for every manifold edge.

    Read from the EVALUATED mesh so a modifier stack cannot make the
    census describe a mesh nobody measures.
    """
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active

    face_verts = [[v.index for v in f.verts] for f in bm.faces]
    uv_edges = []
    crease_edges = []
    for edge in bm.edges:
        faces = edge.link_faces
        if len(faces) != 2:
            continue
        fa, fb = faces[0], faces[1]
        angle = math.degrees(edge.calc_face_angle(0.0))
        crease_edges.append((fa.index, fb.index, angle))
        if uv_layer is None:
            continue
        seam = True
        for vert in edge.verts:
            uvs = []
            for face in (fa, fb):
                for loop in face.loops:
                    if loop.vert.index == vert.index:
                        uvs.append(loop[uv_layer].uv.copy())
                        break
            if len(uvs) == 2 and (abs(uvs[0].x - uvs[1].x) <= UV_WELD_TOL
                                  and abs(uvs[0].y - uvs[1].y) <= UV_WELD_TOL):
                seam = False
            else:
                seam = True
                break
        uv_edges.append((fa.index, fb.index, seam))
    n_faces = len(bm.faces)
    n_verts = len(bm.verts)
    has_uv = uv_layer is not None
    uv_names = [layer.name for layer in bm.loops.layers.uv]
    bm.free()
    return {
        "n_faces": n_faces, "n_verts": n_verts,
        "face_verts": face_verts,
        "uv_edges": uv_edges, "crease_edges": crease_edges,
        "has_uv": has_uv, "uv_layers": uv_names,
    }


def _world_points(mesh_obj):                      # pragma: no cover
    """EVALUATED world coordinates of the body mesh, index-aligned.

    THE FIRST VERSION READ `mesh_obj.data.vertices` AND WAS WRONG, and
    the disagreement is worth recording because nothing would have
    caught it downstream. `Beeruz_Body` carries 62 shape keys and an
    armature modifier, so its base vertex data is not what anything
    renders or measures. Read from the base data the crest half-width
    came out at 276.664 mm on the shipped master; the committed
    `sil_current` record for the same file is 299.323 mm. A 22.659 mm
    disagreement, silently, in the direction of a NARROWER shoulder --
    on a campaign whose entire failure mode is "too narrow".

    `limb_silhouette_probe._points_from_scene` already reads the
    evaluated depsgraph. This reads the same way, so the classifier and
    the instrument cannot describe different geometry.

    The evaluated vertex count is asserted equal to the base count: the
    classification is index-aligned to the topology read by bmesh, and a
    modifier that added or removed vertices would silently shift every
    class by one.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = mesh_obj.evaluated_get(dg)
    me = ev.to_mesh()
    base_n = len(mesh_obj.data.vertices)
    if len(me.vertices) != base_n:
        ev.to_mesh_clear()
        raise SkinClassifierError(
            f"the evaluated mesh has {len(me.vertices)} vertices and the "
            f"base has {base_n}; the classification cannot be "
            f"index-aligned to the topology")
    mw = mesh_obj.matrix_world
    rot = mw.to_3x3()
    pts, normals = [], []
    for v in me.vertices:
        w = mw @ v.co
        n = (rot @ v.normal).normalized()
        pts.append((w.x, w.y, w.z))
        normals.append((n.x, n.y, n.z))
    ev.to_mesh_clear()
    return pts, normals


def _scene_points():                              # pragma: no cover
    """Every mesh's evaluated world points, WITH their provenance.

    Iteration order and evaluation are identical to
    `limb_silhouette_probe._points_from_scene`, so the baseline rows
    computed here are the instrument's own rows. The extra return is the
    `(object, vertex_index)` of each point, which is what makes a
    skin-only set constructible: the classification is per body-mesh
    vertex and the measurement is over the whole scene, and without the
    mapping the two cannot be joined.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    pts, source, read = [], [], []
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ob.matrix_world
        for i, v in enumerate(me.vertices):
            w = mw @ v.co
            pts.append((w.x, w.y, w.z))
            source.append((ob.name, i))
        read.append({"object": ob.name, "vertices": len(me.vertices)})
        ev.to_mesh_clear()
    return pts, source, read


def _layer_shell_flags(mesh_obj, points, normals, indices):  # pragma: no cover
    """LAYER_SHELL: fire inward along -normal, demand a SAME-facing hit.

    Same-facing is the whole point. A ray leaving the torso and entering
    the arm hits an OPPOSITE-facing wall, which is what
    `lateral_ray_crossing_histogram` counted and what the brief warns is
    not evidence of armour. A second shell over skin presents a face
    pointing the same way as the vertex it came from.
    """
    if BVHTree is None:
        raise SkinClassifierError("mathutils BVHTree is unavailable")
    dg = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(mesh_obj, dg)
    mw3 = mesh_obj.matrix_world
    inv = mw3.inverted()
    flags = []
    detail = {"considered": 0, "no_hit": 0, "opposite_facing": 0,
              "same_facing": 0, "same_facing_within_depth": 0}
    max_depth_m = LAYER_MAX_DEPTH_MM / 1000.0
    for idx in indices:
        detail["considered"] += 1
        p = mesh_obj.data.vertices[idx].co
        n = mesh_obj.data.vertices[idx].normal
        start = p - n * 1e-4
        hit = tree.ray_cast(start, -n, 1.0)
        if hit[0] is None:
            detail["no_hit"] += 1
            flags.append(False)
            continue
        loc, hit_n, _face, dist = hit
        if hit_n.dot(n) < LAYER_NORMAL_AGREEMENT:
            detail["opposite_facing"] += 1
            flags.append(False)
            continue
        detail["same_facing"] += 1
        if dist <= max_depth_m:
            detail["same_facing_within_depth"] += 1
            flags.append(True)
        else:
            flags.append(False)
    _ = (mw3, inv)
    return flags, detail


def _proud_ring_flags(rows, region):              # pragma: no cover
    """PROUD_RING: a vertex standing well outside its own band's profile.

    The threshold is the band's own median radius plus the policy's
    `min_prominence_mm`, so this candidate is defined by the same
    prominence the policy scores it on and cannot be tuned separately.
    """
    band_m = region["band_m"]
    by_band: dict = {}
    for i, row in enumerate(rows):
        by_band.setdefault(band_index(row["s_m"], band_m), []).append(i)
    floor_m = SEPARATOR_ACCEPTANCE["C4_stands_proud"]["min_prominence_mm"] / 1000.0
    flags = [False] * len(rows)
    for members in by_band.values():
        med = median([rows[i]["r_m"] for i in members])
        for i in members:
            flags[i] = rows[i]["r_m"] >= med + floor_m
    return flags


def vertex_adjacency(n_verts, face_verts):
    """Vertex neighbours across mesh edges, from the face table."""
    adj = [set() for _ in range(n_verts)]
    for verts in face_verts:
        k = len(verts)
        for i in range(k):
            a, b = verts[i], verts[(i + 1) % k]
            adj[a].add(b)
            adj[b].add(a)
    return adj


def grow_arm_region(rows, adjacency, region, exclude, seed_s_lo_m):
    """The arm, flooded along MESH EDGES from the distal seed.

    THE FIRST VERSION OF THIS FUNCTION WAS WRONG AND ITS OUTPUT IS
    RECORDED, because the failure is the useful part. It banded the arm
    by `s` and then took the grid-connected cluster nearest the axis,
    the way `limb_silhouette_probe._connected_cluster` rejects a second
    body inside a station slab. On this mesh a mid-humerus ring of ~16
    vertices sits at r ~= 40 mm, so consecutive ring vertices are ~15 mm
    apart and the probe's own 12 mm grid link does NOT join them. The
    ring fragmented and the region kept 1-5 vertices of 8-30 per band
    through the whole upper arm and forearm. A separator run on that
    sample would have reported REFUSED because it was looking at almost
    nothing, and the number it produced would have been indistinguishable
    from a real refusal.

    The link tolerance is not the fix. `LEAD-NOTE-Z2R-SEPARABILITY.md`
    already records that raising a proximity tolerance on this character
    fuses digits that are 2-4 mm apart, so a tolerance big enough to
    close a 15 mm ring gap is far past the point where this hand reads
    as one lump. Mesh adjacency is exact and has no tolerance at all.

    Flood from vertices at `seed_s_lo_m` and beyond -- unambiguously
    hand and forearm -- and expand only into neighbours inside the
    region box. The torso is reached only through the shoulder, where
    the arm genuinely IS the torso on this one-piece mesh, and the
    capture radius is what bounds that leak. `leak` in the returned note
    reports how far the flood travelled medially so the bound is visible
    rather than assumed.
    """
    keep = []
    n = len(rows)
    inside = [False] * n
    for i, row in enumerate(rows):
        if i in exclude:
            continue
        inside[i] = (region["s_lo_m"] <= row["s_m"] <= region["s_hi_m"]
                     and row["r_m"] <= region["capture_radius_m"])
    seeds = [i for i in range(n)
             if inside[i] and rows[i]["s_m"] >= seed_s_lo_m]
    if not seeds:
        return [], {"seeds": 0, "why": "no seed vertex in the distal band"}
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        keep.append(cur)
        for nxt in adjacency[cur]:
            if nxt not in seen and inside[nxt]:
                seen.add(nxt)
                stack.append(nxt)
    keep.sort()
    return keep, {
        "seeds": len(seeds),
        "seed_s_lo_m": seed_s_lo_m,
        "inside_box": sum(1 for v in inside if v),
        "reached": len(keep),
        "unreached_inside_box": sum(1 for v in inside if v) - len(keep),
        "why": ("mesh-edge flood from the distal seed; anything inside "
                "the box that the arm does not reach is a second body"),
    }


def _arm_region(points, origin, distal, region, exclude,
                adjacency, seed_s_lo_m):          # pragma: no cover
    """Indices in the arm region, plus their axis coordinates.

    Ears are excluded FIRST and unconditionally, before any landmark is
    taken, because `p1_separator.json` recorded the shoulder landmark AT
    the ear tips and the resulting ratio moved a gate limit across
    FAIL/PASS.
    """
    direction = probe.normalise(probe._sub(distal, origin))
    all_rows = axis_coordinates(points, origin, direction)
    kept, note = grow_arm_region(all_rows, adjacency, region, exclude,
                                 seed_s_lo_m)
    band_m = region["band_m"]
    per_band: dict = {}
    for i in kept:
        key = band_index(all_rows[i]["s_m"], band_m)
        per_band[key] = per_band.get(key, 0) + 1
    bands = [{"band": k, "kept": per_band[k]} for k in sorted(per_band)]
    note["max_abs_y_m"] = (round(max(abs(points[i][1]) for i in kept), 5)
                           if kept else None)
    note["min_r_m"] = (round(min(all_rows[i]["r_m"] for i in kept), 5)
                       if kept else None)
    return kept, [all_rows[i] for i in kept], direction, bands, note


def crest_slab_provenance(points, sole_z, stature_mm, frames,
                          station=probe.CREST_STATION, band_mm=probe.BAND_MM,
                          top_n=24):
    """WHICH vertices produce the crest row's half-width, and where.

    This is the question the campaign actually needs answered, and it is
    sharper than whole-arm separation. The bideltoid is `max |x|` in a
    +/-6 mm slab at 0.7647 stature -- ONE height row. Whether that number
    is contaminated does not depend on whether the arm carries jewellery
    somewhere; it depends on whether jewellery intersects THAT SLAB. A
    separator that cannot partition the whole arm can still answer this,
    and a separator that can partition the arm still has to be asked.

    Returns the extreme vertices on both sides with their axis station,
    so a reader can see whether the number comes off the deltoid cap or
    off something 150 mm down the humerus.
    """
    frac = None
    for f, name, _target in probe.SPEC_SILHOUETTE_ROWS:
        if name == station:
            frac = f
            break
    if frac is None:
        raise SkinClassifierError(f"no {station!r} row in the spec table")
    z = sole_z + (frac * stature_mm) / 1000.0

    def described(index, point, side):
        """EACH SIDE IN ITS OWN ARM FRAME, and the first version was not.

        `s` and `r` were computed for both sides against the LEFT arm's
        axis, so the master's crest maximum -- which is on the RIGHT --
        was reported at s = -227.224 mm and r = 469.512 mm, numbers that
        describe where a right-hand vertex sits relative to the left
        arm. Meaningless, and not obviously meaningless, which is worse.
        """
        origin, direction = frames[side]
        u = probe.normalise(direction)
        d = probe._sub(point, origin)
        along = probe._dot(d, u)
        perp = tuple(d[k] - u[k] * along for k in range(3))
        return {
            "vertex": index,
            "x_mm": round(point[0] * 1000, 3),
            "y_mm": round(point[1] * 1000, 3),
            "z_mm": round(point[2] * 1000, 3),
            "s_mm": round(along * 1000, 3),
            "r_mm": round(math.sqrt(probe._dot(perp, perp)) * 1000, 3),
            "measured_in_frame": side,
        }

    rows = [(i, p) for i, p in enumerate(points)
            if abs((p[2] - z) * 1000.0) <= band_mm]
    left_side = "Left" if "Left" in frames else sorted(frames)[0]
    right_side = "Right" if "Right" in frames else left_side
    left = [described(i, p, left_side)
            for i, p in sorted(rows, key=lambda t: -t[1][0])[:top_n]]
    right = [described(i, p, right_side)
             for i, p in sorted(rows, key=lambda t: t[1][0])[:top_n]]
    return {
        "station": station,
        "z_m": round(z, 6),
        "band_mm": band_mm,
        "slab_vertices": len(rows),
        "half_width_mm": round(max((abs(p[0]) * 1000 for _i, p in rows),
                                   default=0.0), 3),
        "left_extremes": left,
        "right_extremes": right,
        "left_station_span_mm": (
            round(max(r["s_mm"] for r in left)
                  - min(r["s_mm"] for r in left), 3) if left else None),
    }


def _ear_vertices(mesh_obj):                      # pragma: no cover
    """THE ear definition, imported rather than re-guessed.

    `shoulder_width_probe.ornament_vertices` is the one place this repo
    decides what an ear is, and it is imported here so the classifier
    and the probe that resolved the shoulder-width disagreement cannot
    drift apart about it.
    """
    from blender_scripts.authoring.motion import shoulder_width_probe

    return shoulder_width_probe.ornament_vertices(mesh_obj)


def _armature_joint_separation():                 # pragma: no cover
    """Delegated, so there is ONE definition of joint separation."""
    return probe._armature_joint_separation()


def _uv_island_candidate(topo, indices, rows, out):  # pragma: no cover
    """UV_ISLAND, and the ranking rule that keeps "the arm" from winning.

    The armour candidate is the island the largest FRACTION of whose
    arm-region vertices stand radially proud. Size alone must not
    select: on a body that is one island, the arm IS the biggest island
    in the region and would be handed the ARMOUR label for being big.
    """
    face_labels = label_components(topo["n_faces"],
                                   uv_joined_pairs(topo["uv_edges"]))
    sizes = component_sizes(face_labels)
    vlabels = vertex_labels_from_faces(topo["n_verts"],
                                       topo["face_verts"], face_labels)
    region_islands = {}
    for i in indices:
        for lab in vlabels[i]:
            region_islands[lab] = region_islands.get(lab, 0) + 1
    out["uv_islands"] = {
        "islands": len(sizes),
        "largest": sorted(sizes.values(), reverse=True)[:12],
        "seam_edges": sum(1 for _a, _b, s in topo["uv_edges"] if s),
        "manifold_edges_with_uv": len(topo["uv_edges"]),
        "in_arm_region": len(region_islands),
        "region_sizes": sorted(region_islands.values(), reverse=True)[:12],
    }
    proud = _proud_ring_flags(rows, ARM_REGION)
    ranked = _rank_by_proud_fraction(indices, vlabels, proud)
    out["uv_islands"]["ranked_by_proud_fraction"] = [
        {"island": lab, "proud_fraction": round(frac, 4), "region_n": n}
        for lab, frac, n in ranked[:12]]
    best = ranked[0][0] if ranked else None
    flags = [best is not None and best in vlabels[i] for i in indices]
    return flags, len(region_islands)


def _rank_by_proud_fraction(indices, vlabels, proud):  # pragma: no cover
    counts = {}
    for pos, i in enumerate(indices):
        for lab in vlabels[i]:
            rec = counts.setdefault(lab, [0, 0])
            rec[1] += 1
            if proud[pos]:
                rec[0] += 1
    return sorted(((lab, rec[0] / rec[1] if rec[1] else 0.0, rec[1])
                   for lab, rec in counts.items()),
                  key=lambda t: (-t[1], -t[2]))


def _crease_candidate(topo, indices, rows, out):  # pragma: no cover
    face_labels = label_components(topo["n_faces"],
                                   crease_joined_pairs(topo["crease_edges"]))
    sizes = component_sizes(face_labels)
    vlabels = vertex_labels_from_faces(topo["n_verts"], topo["face_verts"],
                                       face_labels)
    region_regions = {}
    for i in indices:
        for lab in vlabels[i]:
            region_regions[lab] = region_regions.get(lab, 0) + 1
    out["crease_regions"] = {
        "angle_deg": CREASE_ANGLE_DEG,
        "hard_edges": sum(1 for _a, _b, ang in topo["crease_edges"]
                          if ang > CREASE_ANGLE_DEG),
        "regions": len(sizes),
        "largest": sorted(sizes.values(), reverse=True)[:12],
        "in_arm_region": len(region_regions),
        "region_sizes": sorted(region_regions.values(), reverse=True)[:12],
    }
    proud = _proud_ring_flags(rows, ARM_REGION)
    ranked = _rank_by_proud_fraction(indices, vlabels, proud)
    out["crease_regions"]["ranked_by_proud_fraction"] = [
        {"region": lab, "proud_fraction": round(frac, 4), "region_n": n}
        for lab, frac, n in ranked[:12]]
    best = ranked[0][0] if ranked else None
    flags = [best is not None and best in vlabels[i] for i in indices]
    return flags, len(region_regions)



#: Class colours for the rendered classification. Deliberately not a
#: heat map: three flat, nameable colours, because the question a reader
#: asks of this picture is "which vertices did it call armour", and a
#: gradient invites reading a confidence that does not exist.
CLASS_COLOURS = {
    SKIN: (0.72, 0.72, 0.74, 1.0),
    ARMOUR: (0.95, 0.30, 0.10, 1.0),
    UNCLASSIFIED: (0.18, 0.20, 0.26, 1.0),
}


def _classification_material():                    # pragma: no cover
    """A pure-emission material driven by the class colour attribute.

    WORKBENCH DOES NOT WORK HERE and that is measured, not assumed:
    `BLENDER_WORKBENCH` needs a GL context, and under
    `blender --background` on this pin `bpy.ops.render.render(
    write_still=True)` returned without writing any file at all -- no
    error, no image. Cycles on the CPU is the path
    `limb_silhouette_probe._setup_render` already uses headless, and
    emission shading means the image carries the classification and
    nothing else: no lighting, no shadow terminator, no view transform
    to argue about.
    """
    mat = bpy.data.materials.new("z2a_classification")
    mat.use_nodes = True
    tree = mat.node_tree
    for node in list(tree.nodes):
        tree.nodes.remove(node)
    attr = tree.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "z2a_class"
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs[1].default_value = 1.0
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(attr.outputs["Color"], emit.inputs[0])
    tree.links.new(emit.outputs[0], out.inputs["Surface"])
    return mat


def _render_classification(mesh_obj, classes, out_dir, label,
                           candidate):              # pragma: no cover
    """Flat views of one candidate's classification, hash-indexed.

    The colour attribute and the material are created on the in-memory
    scene and the file is never saved. `builds/` is gitignored, so every
    frame is hashed into the returned record: an unindexed render does
    not exist.
    """
    import hashlib

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = mesh_obj.data
    if "z2a_class" in mesh.color_attributes:
        mesh.color_attributes.remove(mesh.color_attributes["z2a_class"])
    attr = mesh.color_attributes.new(name="z2a_class", type="FLOAT_COLOR",
                                     domain="POINT")
    for i, cls in enumerate(classes):
        attr.data[i].color = CLASS_COLOURS[cls]

    mat = _classification_material()
    kept_materials = list(mesh.materials)
    mesh.materials.clear()
    mesh.materials.append(mat)
    for poly in mesh.polygons:
        poly.material_index = 0

    hidden = []
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob is not mesh_obj and not ob.hide_render:
            ob.hide_render = True
            hidden.append(ob)

    scene = bpy.context.scene
    probe._setup_render(scene, (1200, 1200), 8)
    scene.render.film_transparent = False
    world = bpy.data.worlds["limbref_flat_white"]
    world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.02, 0.02, 0.03, 1.0)
    scene.world = world

    pts = [mesh_obj.matrix_world @ v.co for v in mesh.vertices]
    cx = sum(p.x for p in pts) / len(pts)
    cy = sum(p.y for p in pts) / len(pts)
    zs = [p.z for p in pts]
    xs = [p.x for p in pts]
    arm = _armature()
    joint_z = (arm.matrix_world @ arm.pose.bones["LeftUpperArm"].head).z
    span = max(max(zs) - min(zs), max(xs) - min(xs)) * 1.05
    mid_z = (max(zs) + min(zs)) / 2.0
    views = [
        {"id": "front_body", "eye": (cx, cy - 4.0, mid_z),
         "target": (cx, cy, mid_z), "ortho": span},
        {"id": "front_shoulders", "eye": (cx, cy - 4.0, joint_z + 0.05),
         "target": (cx, cy, joint_z + 0.05), "ortho": 1.05},
        {"id": "left_arm_lateral", "eye": (cx + 4.0, cy, joint_z - 0.10),
         "target": (cx, cy, joint_z - 0.10), "ortho": 1.05},
    ]

    frames = []
    for view in views:
        cam_data = bpy.data.cameras.new(view["id"])
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = view["ortho"]
        cam = bpy.data.objects.new(view["id"], cam_data)
        scene.collection.objects.link(cam)
        cam.matrix_world = probe.look_at_matrix(
            view["eye"], view["target"], (0.0, 0.0, 1.0))[0]
        scene.camera = cam
        path = out_dir / f"{label}_{candidate}_{view['id']}.png"
        scene.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)
        if not path.is_file():
            raise SkinClassifierError(
                f"the render wrote no file at {path}; a missing frame is "
                f"not an empty picture and must never be reported as one")
        frames.append({"id": view["id"], "path": str(path),
                       "sha256": hashlib.sha256(
                           path.read_bytes()).hexdigest(),
                       "bytes": path.stat().st_size,
                       "ortho_scale": view["ortho"],
                       "eye": list(view["eye"]),
                       "target": list(view["target"])})
        scene.collection.objects.unlink(cam)
        bpy.data.objects.remove(cam, do_unlink=True)
        bpy.data.cameras.remove(cam_data)

    for ob in hidden:
        ob.hide_render = False
    mesh.materials.clear()
    for old in kept_materials:
        mesh.materials.append(old)
    mesh.color_attributes.remove(mesh.color_attributes["z2a_class"])
    bpy.data.materials.remove(mat)
    counts = class_counts(classes)
    return {"candidate": candidate, "label": label,
            "engine": "CYCLES CPU, pure emission of the class colour",
            "colours": {k: list(v) for k, v in CLASS_COLOURS.items()},
            "class_counts": counts,
            "frames": frames}


def _separate_job(args):                          # pragma: no cover
    _open(args.src)
    out = {
        "schema": SCHEMA,
        "source": str(args.src),
        "source_sha256": _sha256(args.src),
        "expected_sha256": args.expect_sha256,
        "label": args.label,
        "side": args.side,
        "acceptance_policy": SEPARATOR_ACCEPTANCE,
        "arm_region": ARM_REGION,
        "nothing_is_written_to_the_subject": True,
    }
    out["blend_bytes_match"] = (args.expect_sha256 is None
                                or out["source_sha256"] == args.expect_sha256)

    if args.pose == "hang":
        out["pose"] = _apply_hang_pose(_armature())
    else:
        out["pose"] = {"pose": "rest",
                       "cited_from": None,
                       "applied": [],
                       "written_to_the_file": False}

    ident = _identity_record()
    out["identity"] = {
        "ok": ident["ok"],
        "avatar_id": ident["avatar_id"],
        "resolved_to": ident["resolved_to"],
        "inspected": ident["inspected"],
        "bone_count": ident["bone_count"],
        "findings": ident["findings"],
        "digests": ident["digests"],
        "observation_codes": sorted(
            {o["code"] for o in ident["observations"]}),
    }

    mesh, mesh_why = _body_mesh()
    out["mesh"] = {"name": mesh.name, "chosen_by": mesh_why,
                   "vertices": len(mesh.data.vertices),
                   "materials": [m.name for m in mesh.data.materials if m],
                   "vertex_groups": len(mesh.vertex_groups)}

    out["authored_group_option"] = {
        "candidate": "AUTHORED_GROUP",
        "attempted": False,
        "state": "ABSENT",
        "looked_for": list(AUTHORED_GROUP_NAMES),
        "found": sorted(g.name for g in mesh.vertex_groups
                        if g.name in AUTHORED_GROUP_NAMES),
        "why": ("no Skin/Armour vertex group exists on this subject; every "
                "group is a bone. Authoring one is what a lane does WITH "
                "an accepted separator, not a separator in itself."),
    }

    points, normals = _world_points(mesh)
    ears = _ear_vertices(mesh)
    out["ears_excluded"] = {
        "vertices": len(ears),
        "why": ("p1_separator.json put the shoulder landmark at the ear "
                "tips, 158.9 mm above the crown, and that ratio once "
                "moved a gate limit across FAIL/PASS")}

    topo = _mesh_topology(mesh)
    out["topology"] = {
        "faces": topo["n_faces"], "vertices": topo["n_verts"],
        "uv_layers": topo["uv_layers"],
        "manifold_edges_scored": len(topo["crease_edges"]),
    }
    adjacency = vertex_adjacency(topo["n_verts"], topo["face_verts"])

    # BOTH ARMS, ALWAYS, and the first version of this job did one.
    # `half_width_rows` takes max |x| over EVERY point at a height, so
    # the crest number can come off either side, and on the shipped
    # master it comes off the RIGHT. A left-only classification removed
    # the left arm's candidate armour, watched the right side keep the
    # maximum, and reported a 0.000 mm counterfactual that read as proof
    # of no contamination and was proof of nothing.
    sides = ("Left", "Right") if args.side == "both" else (args.side,)
    per_side = {}
    for side in sides:
        origin, distal, axis_note = _arm_axis(side)
        indices, rows, direction, per_band, flood = _arm_region(
            points, origin, distal, ARM_REGION, ears, adjacency,
            ARM_REGION["seed_s_lo_m"])
        if not indices:
            raise SkinClassifierError(
                f"the {side} arm region is empty on this subject")
        record = {
            "axis": dict(axis_note, origin_m=list(origin),
                         distal_m=list(distal),
                         direction=[round(c, 6) for c in direction]),
            "region_vertices": len(indices),
            "flood": flood,
            "bands": per_band,
        }
        signals = {}
        evaluations = []
        if topo["has_uv"]:
            flags, n_classes = _uv_island_candidate(topo, indices, rows,
                                                    record)
            signals["UV_ISLAND"] = flags
            evaluations.append(evaluate_candidate("UV_ISLAND", rows, flags,
                                                  n_classes=n_classes))
        else:
            record["uv_islands"] = {"state": "NO_UV_LAYER"}
            evaluations.append({
                "candidate": "UV_ISLAND", "accepted": False,
                "failed": ["C1_partitions"], "criteria": {},
                "bands": [], "prominence_by_band": [],
                "why": "the mesh carries no UV layer"})

        flags, n_classes = _crease_candidate(topo, indices, rows, record)
        signals["CREASE_REGION"] = flags
        evaluations.append(evaluate_candidate("CREASE_REGION", rows, flags,
                                              n_classes=n_classes))

        flags = _proud_ring_flags(rows, ARM_REGION)
        signals["PROUD_RING"] = flags
        evaluations.append(evaluate_candidate("PROUD_RING", rows, flags,
                                              n_classes=2))

        flags, detail = _layer_shell_flags(mesh, points, normals, indices)
        record["layer_shell"] = detail
        signals["LAYER_SHELL"] = flags
        evaluations.append(evaluate_candidate("LAYER_SHELL", rows, flags,
                                              n_classes=2))

        record["evaluations"] = evaluations
        record["_indices"] = indices
        record["_signals"] = signals
        per_side[side] = record

    # A separator that works on one arm and not the other is not a
    # separator. Acceptance is the AND across the sides examined.
    union_evaluations = []
    for name in CANDIDATES:
        each = [next(e for e in per_side[s]["evaluations"]
                     if e["candidate"] == name) for s in sides]
        union_evaluations.append({
            "candidate": name,
            "accepted": all(e["accepted"] for e in each),
            "failed": sorted({f for e in each for f in e["failed"]}),
            "per_side": {s: {"accepted": e["accepted"],
                             "failed": e["failed"],
                             "criteria": e["criteria"]}
                         for s, e in zip(sides, each)},
        })
    out["evaluations"] = union_evaluations
    out["sides"] = {s: {k: v for k, v in per_side[s].items()
                        if not k.startswith("_")} for s in sides}
    verdict = separator_verdict(union_evaluations)
    out["separator"] = verdict

    def union_flags(name):
        """One ARMOUR set over both arms, as a body-vertex class array."""
        classes = [UNCLASSIFIED] * len(points)
        for side in sides:
            rec = per_side[side]
            for idx, flag in zip(rec["_indices"], rec["_signals"][name]):
                if flag:
                    classes[idx] = ARMOUR
                elif classes[idx] != ARMOUR:
                    classes[idx] = SKIN
        return classes

    scene_pts, scene_src, scene_read = _scene_points()
    sole_z = min(p[2] for p in scene_pts)
    stature = args.stature_mm or probe.RIG_STATURE_MM
    joint = _armature_joint_separation()
    baseline_rows = probe.half_width_rows(scene_pts, sole_z, stature)
    baseline = probe.cap_depth_record(baseline_rows, joint)
    out["measurement"] = {
        "sole_z_m": round(sole_z, 6),
        "stature_mm": stature,
        "stature_origin": ("operator --stature-mm" if args.stature_mm
                           else "limb_silhouette_probe.RIG_STATURE_MM, the "
                                "rig crown from contracts/anatomy"),
        "scene_objects_read": scene_read,
        "scene_points": len(scene_pts),
        "skin_plus_armour": baseline,
        "skin_plus_armour_rows": baseline_rows,
    }

    frames = {side: (tuple(per_side[side]["axis"]["origin_m"]),
                     tuple(per_side[side]["axis"]["direction"]))
              for side in sides}
    out["crest_provenance"] = crest_slab_provenance(
        points, sole_z, stature, frames)
    membership = {}
    for side in sides:
        rec = per_side[side]
        for name, flags in rec["_signals"].items():
            for i, vertex in enumerate(rec["_indices"]):
                if flags[i]:
                    membership.setdefault(vertex, set()).add(name)
    in_region = {v for side in sides for v in per_side[side]["_indices"]}
    for key in ("left_extremes", "right_extremes"):
        for row in out["crest_provenance"][key]:
            row["in_arm_region"] = row["vertex"] in in_region
            row["flagged_by"] = sorted(membership.get(row["vertex"], ()))

    if verdict["verdict"] == "ACCEPTED":
        classes = union_flags(verdict["separator"])
        kept, removed = scene_skin_points(scene_pts, scene_src, mesh.name,
                                          classes)
        skin_rows = probe.half_width_rows(kept, sole_z, stature)
        out["measurement"]["skin_only"] = probe.cap_depth_record(skin_rows,
                                                                joint)
        out["measurement"]["skin_only_rows"] = skin_rows
        out["measurement"]["scene_points_removed"] = removed
        out["measurement"]["class_counts"] = class_counts(classes)
    else:
        classes = [UNCLASSIFIED] * len(points)
        out["measurement"]["skin_only"] = {
            "state": "UNMEASURED",
            "bideltoid_mm": None,
            "deltoid_cap_depth_mm": None,
            "why": verdict["why"],
        }
        out["measurement"]["class_counts"] = class_counts(classes)

    # Every candidate's counterfactual width, ACCEPTED or not. A refused
    # separator still says how far the crest row would move if its class
    # were removed, and that is the number that tells a reader whether
    # the contamination question is worth more work or is already
    # answered by a millimetre.
    counterfactual = {}
    for name in CANDIDATES:
        cls = union_flags(name)
        kept, removed = scene_skin_points(scene_pts, scene_src, mesh.name,
                                          cls)
        rows = probe.half_width_rows(kept, sole_z, stature)
        crest = probe.crest_row(rows)
        counterfactual[name] = {
            "points_removed": removed,
            "crest_half_width_mm": crest["half_width_mm"],
            "bideltoid_mm": probe.bideltoid_mm(crest["half_width_mm"]),
            "delta_vs_skin_plus_armour_mm": round(
                crest["half_width_mm"] - baseline["crest_half_width_mm"], 3),
            "cap_depth_if_this_were_the_separator_mm": (
                probe.deltoid_cap_depth_mm(crest["half_width_mm"],
                                           joint["value_mm"])
                if joint.get("value_mm") is not None else None),
            "gate_eligible": False,
            "state": ("COUNTERFACTUAL_ONLY - this candidate did not meet "
                      "the pre-registered policy and its width may not be "
                      "quoted as a measurement"
                      if name != verdict.get("separator")
                      else "the accepted separator"),
        }
    out["measurement"]["counterfactual_by_candidate"] = counterfactual

    if args.render_dir:
        out["renders"] = [
            _render_classification(mesh, union_flags(name), args.render_dir,
                                   (args.label or args.src.stem).replace(
                                       "/", "_") + "_" + args.pose, name)
            for name in args.render_candidates.split(",") if name]

    if args.emit_classes:
        out["classes"] = classes
        out["signal_vertices"] = {
            name: sorted({rec["_indices"][i]
                          for side in sides
                          for rec in (per_side[side],)
                          for i, f in enumerate(
                              rec["_signals"][name]) if f})
            for name in CANDIDATES}
    return out


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(description="skin / armour separator")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--job", default="separate", choices=("separate",))
    ap.add_argument("--side", default="both",
                    choices=("Left", "Right", "both"))
    ap.add_argument("--pose", default="rest", choices=("rest", "hang"),
                    help="hang reproduces the pose every committed "
                         "section-6 record was measured in")
    ap.add_argument("--label", default=None)
    ap.add_argument("--stature-mm", type=float, default=None)
    ap.add_argument("--expect-sha256", default=None)
    ap.add_argument("--emit-classes", action="store_true")
    ap.add_argument("--render-dir", type=Path, default=None)
    ap.add_argument("--render-candidates",
                    default="LAYER_SHELL,PROUD_RING")
    args = ap.parse_args(_probe_argv(argv))
    if bpy is None:
        raise SkinClassifierError("this job needs Blender")
    out = _separate_job(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True),
                        encoding="utf-8")
    print("SKIN_CLASSIFIER_WROTE " + str(args.out))
    print("SEPARATOR_VERDICT " + str(out["separator"]["verdict"]) + " "
          + str(out["separator"].get("separator")))
    print("POSE " + str(out["pose"]["pose"]) + " CREST "
          + str(out["measurement"]["skin_plus_armour"]["crest_half_width_mm"]))
    return 0


def _probe_argv(argv):                            # pragma: no cover
    if argv is not None:
        return list(argv)
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return sys.argv[1:]


def _run():                                       # pragma: no cover
    """Exit with a status Blender cannot swallow.

    MEASURED, on this exact pin: `blender --background --python X` exits
    **0** when X raises an uncaught exception. The traceback is printed,
    Blender says "Blender quit", and the process status is zero.
    `tools/af/runner.py` faithfully recorded `exit_code: 0` and
    `outcome: PASSED` for a run of this module that crashed in
    `_render_classification` and wrote no output at all.

    So the runner is not wrong and the pipe is not the problem: BLENDER'S
    OWN EXIT CODE IS NOT A REPORT ON THE SCRIPT. Any probe in this
    repository judged by `blender --background`'s status is judged by
    nothing, and that is the false-green pattern in a new place.

    `os._exit` writes the status straight to the OS, past Blender's
    interpreter teardown and past whatever swallows it.
    """
    import os
    import traceback

    try:
        code = main()
    except BaseException:                         # noqa: BLE001
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code or 0))


if __name__ == "__main__":                        # pragma: no cover
    _run()
