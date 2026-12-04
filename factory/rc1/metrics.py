"""AF-RC1 COMPARATOR — the deterministic visual metrics.

This is the module the engine's credibility rests on. If it cannot say
WHICH region is wrong, autonomous correction is not safe to attempt,
and the mission's own hard gate says to stop.

FOUR METRIC FAMILIES, NO FIFTH BLENDED ONE

  SILHOUETTE   IoU, Dice, symmetric boundary distance (mean / p95 /
               max) and a sampled radial contour deviation.
  LANDMARK     mean normalised error, a high percentile, and the max
               over a named critical set.
  PROPORTION   target-vs-observed ratio error over `contracts`
               measurement records, basis-checked on every pair.
  REGIONAL     all of the above resolved per `contracts.Region`.

There is deliberately NO single similarity score. A blended number is
exactly what the old loop already produced informally — "it looks
off" — and it is what makes a failure unattributable. `roll_up` exists
but refuses to run without an explicit caller-supplied weighting, so a
roll-up can never be mistaken for an authored gate.

HOW REGIONAL ATTRIBUTION WORKS, AND WHAT IT CANNOT DO

Each region defines a ZONE: its own rasterised mask, dilated. Error is
counted only inside that zone, and normalised by the region's OWN
characteristic length (sqrt of its area), not by the whole silhouette.
That normalisation is the reason a 5-pixel error on a 1 200-pixel
muzzle outranks the same 5 pixels on a 21 000-pixel ear — without it,
every small feature would be permanently invisible next to the ears.

The honest limit: a zone is built from the candidate, so a region that
is grossly MISLOCATED drags its own measuring window with it.
`region_zones` therefore accepts a second set of zones derived from
where the target says the region ought to be and takes the union, so
such a region is measured in both places. When neither side has enough
boundary evidence inside a zone, the region's verdict is UNKNOWN — an
unmeasurable region must never read as passing.

DEPENDENCIES

numpy only, at the pin recorded in `contracts.GATE_DEPENDENCIES`.
Distance transforms, rasterisation, morphology and contour extraction
are implemented in `factory.rc1.silhouette` rather than imported from
SciPy/OpenCV/scikit-image: none of those is installed, and a gate may
not depend on an unpinned third-party numeric behaviour.

THRESHOLDS

None here are production. Every default is EXPERIMENTAL and names the
evidence it needs to advance; the dry run produces the distributions.
"""

from __future__ import annotations

import math

import numpy as np

from factory.rc1 import pngio
from factory.rc1 import silhouette as sil
from factory.rc1.contracts import (
    Basis,
    Confidence,
    RC1Error,
    Region,
    REGION_ORDER,
    ThresholdState,
    algorithm,
    require_comparable,
    usable,
)

METRICS_VERSION = "rc1-metrics-0.1.0"

#: Default zone dilation, as a fraction of the frame width. A zone has
#: to be wide enough to contain the disagreement between two
#: silhouettes but narrow enough not to swallow its neighbours.
#: EXPERIMENTAL: the dry run's region-separation matrix is the evidence
#: that decides it.
DEFAULT_ZONE_FRACTION = 0.02

#: Minimum boundary pixels that must fall inside a zone before its
#: metrics are trusted. Below this the region reports UNKNOWN rather
#: than a number computed from a handful of pixels.
MIN_ZONE_BOUNDARY_POINTS = 12

EXPERIMENTAL_PARAMETERS = {
    "zone_fraction": {
        "value": DEFAULT_ZONE_FRACTION,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "the dry-run region-separation matrix: the "
                           "zone must be wide enough that a "
                           "single-region ablation is fully contained "
                           "and narrow enough that it does not raise "
                           "a neighbour's error above its own",
    },
    "min_zone_boundary_points": {
        "value": MIN_ZONE_BOUNDARY_POINTS,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "the observed boundary-point counts per "
                           "region across the dry-run corpus at the "
                           "raster size actually used",
    },
}


class MetricsError(RC1Error):
    """A metric could not be computed meaningfully."""


# ---------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------


def subject_mask(luma: np.ndarray, *, background: float,
                 tolerance: float = 0.02,
                 keep_largest: bool = True) -> np.ndarray:
    """The subject silhouette in a render with a known FLAT backdrop.

    `background` is mandatory. Inferring it from a corner pixel would
    silently mis-segment any framing where the subject reaches the
    edge, and a mis-segmented mask fails a gate for the wrong reason.

    Prefer `subject_mask_from_alpha` for this project's own renders.
    Blender's Workbench paints a vertical GRADIENT behind the subject
    rather than a flat colour — measured at 0.377 luma at the top of
    the frame and 0.427 at the bottom — so no single threshold
    separates it cleanly. This function is for genuinely flat
    backdrops only.
    """
    mask = sil.mask_from_luma(luma, background, tolerance)
    if keep_largest and mask.any():
        mask = sil.largest_component(mask)
    return mask


def subject_mask_from_alpha(image: np.ndarray, *,
                            threshold: float = 0.5,
                            keep_largest: bool = True) -> np.ndarray:
    """The subject silhouette from a transparent-film render's alpha.

    Exact and assumption-free: alpha says what the renderer covered,
    with no dependence on shading, theme, or a backdrop that turns out
    to be a gradient. This is how AF-RC1 reads its own renders.
    """
    alpha = pngio.alpha_channel(image)
    if alpha is None:
        raise MetricsError(
            "this image has no alpha channel; render with a "
            "transparent film (RGBA) so the silhouette is exact, or "
            "use subject_mask with a genuinely flat backdrop")
    mask = alpha >= threshold
    if keep_largest and mask.any():
        mask = sil.largest_component(mask)
    return mask


# ---------------------------------------------------------------------
# Silhouette
# ---------------------------------------------------------------------


def _percentile(values: np.ndarray, q: float) -> float:
    """Deterministic percentile: linear interpolation on the sorted
    array, which numpy computes identically on every platform."""
    return float(np.percentile(values, q, method="linear"))


def silhouette_metrics(mask_a: np.ndarray, mask_b: np.ndarray, *,
                       contour_rays: int = 180) -> dict:
    """Shape agreement between a target mask (a) and a candidate (b).

    Both masks must already be in the SAME raster frame; comparing
    masks framed differently measures framing, not shape.
    """
    left = np.asarray(mask_a, dtype=bool)
    right = np.asarray(mask_b, dtype=bool)
    if left.shape != right.shape:
        raise MetricsError(
            f"masks are in different frames: {left.shape} vs "
            f"{right.shape}; rasterise both through one frame")
    record = {
        "algorithm": algorithm("silhouette_metrics", "1.0.0", {
            "contour_rays": contour_rays,
            "silhouette_module": sil.SILHOUETTE_VERSION,
        }),
        "target_area_px": int(np.count_nonzero(left)),
        "candidate_area_px": int(np.count_nonzero(right)),
        "iou": sil.iou(left, right),
        "dice": sil.dice(left, right),
    }
    if not left.any() or not right.any():
        record["confidence"] = Confidence.UNKNOWN.value
        record["note"] = ("one side has no subject pixels; shape "
                          "agreement is undefined")
        return record

    distances = sil.symmetric_boundary_distances(left, right)
    scale = math.sqrt(float(np.count_nonzero(left)))
    record.update({
        "boundary_mean_px": float(distances.mean()),
        "boundary_p95_px": _percentile(distances, 95.0),
        "boundary_max_px": float(distances.max()),
        # normalised by the target's own characteristic length, so the
        # number is comparable across raster sizes and subjects
        "boundary_mean_norm": float(distances.mean()) / scale,
        "boundary_p95_norm": _percentile(distances, 95.0) / scale,
        "characteristic_length_px": scale,
    })

    ys, xs = np.nonzero(left)
    centre = (float(ys.mean()), float(xs.mean()))
    ca = sil.contour_samples(left, contour_rays, centre)
    cb = sil.contour_samples(right, contour_rays, centre)
    both = ~np.isnan(ca) & ~np.isnan(cb)
    if int(both.sum()) < contour_rays // 4:
        record["contour_confidence"] = Confidence.UNKNOWN.value
    else:
        deviation = np.abs(ca[both] - cb[both])
        signed = (cb[both] - ca[both])
        record.update({
            "contour_rays_compared": int(both.sum()),
            "contour_mean_px": float(deviation.mean()),
            "contour_p95_px": _percentile(deviation, 95.0),
            "contour_max_px": float(deviation.max()),
            # signed mean says whether the candidate is systematically
            # too big or too small — a magnitude alone cannot direct a
            # correction
            "contour_signed_mean_px": float(signed.mean()),
            "contour_confidence": Confidence.MEASURED.value,
        })
    record["confidence"] = Confidence.MEASURED.value
    return record


# ---------------------------------------------------------------------
# Landmarks
# ---------------------------------------------------------------------


def landmark_metrics(points_a, points_b, *, scale: float,
                     names=None, critical=()) -> dict:
    """Positional error between two corresponding landmark sets.

    `scale` is the normalising length (e.g. the subject's height in
    the same units as the points) and must be positive: a "normalised"
    error divided by an unstated scale is not comparable to anything.
    """
    a = np.asarray(points_a, dtype=np.float64)
    b = np.asarray(points_b, dtype=np.float64)
    if a.shape != b.shape:
        raise MetricsError(
            f"landmark sets differ in shape: {a.shape} vs {b.shape}")
    if a.ndim != 2 or len(a) == 0:
        raise MetricsError("expected a non-empty (N, D) landmark set")
    if not (scale > 0.0) or not math.isfinite(scale):
        raise MetricsError(
            f"landmark scale must be a positive finite length, got "
            f"{scale!r}")
    names = list(names) if names is not None else \
        [f"landmark_{i:03d}" for i in range(len(a))]
    if len(names) != len(a):
        raise MetricsError(
            f"{len(names)} names for {len(a)} landmarks")

    errors = np.sqrt(((a - b) ** 2).sum(axis=1)) / scale
    per_landmark = {name: float(value)
                    for name, value in zip(names, errors)}
    critical = [name for name in critical]
    unknown = [name for name in critical if name not in per_landmark]
    if unknown:
        raise MetricsError(
            f"critical landmark(s) {unknown} are not in the set")
    record = {
        "algorithm": algorithm("landmark_metrics", "1.0.0",
                               {"scale": float(scale)}),
        "count": int(len(a)),
        "scale": float(scale),
        "mean_norm": float(errors.mean()),
        "p90_norm": _percentile(errors, 90.0),
        "max_norm": float(errors.max()),
        "worst": names[int(np.argmax(errors))],
        "per_landmark": dict(sorted(per_landmark.items())),
        "confidence": Confidence.MEASURED.value,
    }
    if critical:
        values = np.array([per_landmark[name] for name in critical])
        record["critical"] = sorted(critical)
        record["critical_max_norm"] = float(values.max())
        record["critical_worst"] = critical[int(np.argmax(values))]
    return record


# ---------------------------------------------------------------------
# Proportions
# ---------------------------------------------------------------------


def proportion_metrics(target_records, observed_records) -> dict:
    """Ratio error between target and observed measurement records.

    Both sides are `contracts.measurement(...)` records keyed by name.
    Every pair goes through `require_comparable`, so an image-space
    target can never be silently differenced against a world-space
    observation. A target whose confidence is UNKNOWN is reported as
    skipped, never scored as agreement.
    """
    targets = {record["name"]: record for record in target_records}
    observed = {record["name"]: record for record in observed_records}

    compared, skipped, mismatched = {}, {}, {}
    for name in sorted(targets):
        target = targets[name]
        if name not in observed:
            skipped[name] = "no observation"
            continue
        actual = observed[name]
        if not usable(target):
            skipped[name] = "target confidence is UNKNOWN"
            continue
        if not usable(actual):
            skipped[name] = "observation confidence is UNKNOWN"
            continue
        try:
            require_comparable(Basis(target["basis"]),
                               Basis(actual["basis"]),
                               f"proportion error for {name!r}")
        except RC1Error as error:
            mismatched[name] = str(error)
            continue
        want = float(target["value"])
        got = float(actual["value"])
        if want == 0.0:
            skipped[name] = "target value is zero; ratio undefined"
            continue
        compared[name] = {
            "target": want,
            "observed": got,
            "absolute_error": got - want,
            # signed, so a correction knows which way to move
            "relative_error": (got - want) / abs(want),
            "basis": target["basis"],
            "confidence": min(target["confidence"],
                              actual["confidence"]),
        }

    record = {
        "algorithm": algorithm("proportion_metrics", "1.0.0", {}),
        "compared": compared,
        "skipped": dict(sorted(skipped.items())),
        "basis_mismatched": dict(sorted(mismatched.items())),
        "count_compared": len(compared),
    }
    if compared:
        errors = np.array([abs(entry["relative_error"])
                           for entry in compared.values()])
        worst = max(compared, key=lambda k: abs(
            compared[k]["relative_error"]))
        record.update({
            "mean_abs_relative_error": float(errors.mean()),
            "max_abs_relative_error": float(errors.max()),
            "worst": worst,
            "confidence": Confidence.MEASURED.value,
        })
    else:
        record["confidence"] = Confidence.UNKNOWN.value
    return record


# ---------------------------------------------------------------------
# Regional
# ---------------------------------------------------------------------


def region_zones(region_masks, *, frame_size: int,
                 zone_fraction: float = DEFAULT_ZONE_FRACTION,
                 target_masks=None) -> dict:
    """Turn per-region masks into the windows error is attributed in.

    `region_masks` come from the candidate. `target_masks`, when
    supplied, come from where the target says each region ought to be;
    the zone is the UNION, so a grossly mislocated region is still
    measured in the place it should have been.
    """
    radius = zone_fraction * frame_size
    zones = {}
    for region in REGION_ORDER:
        mask = region_masks.get(region)
        zone = None
        if mask is not None and np.any(mask):
            zone = sil.dilate(np.asarray(mask, dtype=bool), radius)
        if target_masks:
            other = target_masks.get(region)
            if other is not None and np.any(other):
                grown = sil.dilate(np.asarray(other, dtype=bool),
                                   radius)
                zone = grown if zone is None else (zone | grown)
        if zone is not None:
            zones[region] = zone
    return zones


def regional_metrics(mask_a: np.ndarray, mask_b: np.ndarray,
                     region_masks, *,
                     zone_fraction: float = DEFAULT_ZONE_FRACTION,
                     target_region_masks=None,
                     min_boundary_points: int =
                     MIN_ZONE_BOUNDARY_POINTS) -> dict:
    """Attribute silhouette disagreement to anatomical regions.

    `mask_a` is the target silhouette, `mask_b` the candidate, both in
    one frame. `region_masks` maps `Region` to the candidate's own
    per-region mask.

    Per region the result carries, in the zone:
      area_ratio           candidate area / target area (signed
                           direction: > 1 too big, < 1 too small)
      iou                  agreement inside the zone
      boundary_mean_norm   mean boundary distance, normalised by the
                           REGION's own characteristic length
      boundary_p95_norm    the same at the 95th percentile
      confidence           MEASURED, or UNKNOWN when the zone holds too
                           little boundary evidence to judge

    The per-region normalisation is deliberate: without it a small
    feature could never outrank a large one, and "the ears are wrong"
    would be the answer to every question.
    """
    left = np.asarray(mask_a, dtype=bool)
    right = np.asarray(mask_b, dtype=bool)
    if left.shape != right.shape:
        raise MetricsError(
            f"masks are in different frames: {left.shape} vs "
            f"{right.shape}")
    frame_size = int(max(left.shape))
    zones = region_zones(region_masks, frame_size=frame_size,
                         zone_fraction=zone_fraction,
                         target_masks=target_region_masks)

    boundary_a = sil.boundary_mask(left)
    boundary_b = sil.boundary_mask(right)
    points_a_all = sil.boundary_points(left)
    points_b_all = sil.boundary_points(right)

    regions: dict = {}
    for region in REGION_ORDER:
        key = region.value
        zone = zones.get(region)
        if zone is None:
            regions[key] = {
                "confidence": Confidence.UNKNOWN.value,
                "reason": "the candidate has no geometry in this "
                          "region and the target supplied no zone",
            }
            continue
        area_a = int(np.count_nonzero(left & zone))
        area_b = int(np.count_nonzero(right & zone))
        entry = {
            "zone_area_px": int(np.count_nonzero(zone)),
            "target_area_px": area_a,
            "candidate_area_px": area_b,
        }
        count_a = int(np.count_nonzero(boundary_a & zone))
        count_b = int(np.count_nonzero(boundary_b & zone))
        entry["boundary_points"] = {"target": count_a,
                                    "candidate": count_b}
        if (count_a < min_boundary_points
                or count_b < min_boundary_points
                or area_a == 0):
            entry["confidence"] = Confidence.UNKNOWN.value
            entry["reason"] = (
                f"only {count_a}/{count_b} boundary pixels inside the "
                f"zone (minimum {min_boundary_points}); too little "
                f"evidence to judge this region")
            regions[key] = entry
            continue

        entry["area_ratio"] = area_b / area_a
        entry["iou"] = sil.iou(left & zone, right & zone)
        scale = math.sqrt(float(area_a))
        inside_a = points_a_all[
            zone[points_a_all[:, 0].astype(int),
                 points_a_all[:, 1].astype(int)]]
        inside_b = points_b_all[
            zone[points_b_all[:, 0].astype(int),
                 points_b_all[:, 1].astype(int)]]
        distances = np.concatenate([
            sil._nearest(inside_a, points_b_all),
            sil._nearest(inside_b, points_a_all),
        ])
        entry.update({
            "boundary_mean_px": float(distances.mean()),
            "boundary_p95_px": _percentile(distances, 95.0),
            "boundary_max_px": float(distances.max()),
            "boundary_mean_norm": float(distances.mean()) / scale,
            "boundary_p95_norm": _percentile(distances, 95.0) / scale,
            "characteristic_length_px": scale,
            "confidence": Confidence.MEASURED.value,
        })
        regions[key] = entry

    return {
        "algorithm": algorithm("regional_metrics", "1.0.0", {
            "zone_fraction": zone_fraction,
            "min_boundary_points": min_boundary_points,
            "silhouette_module": sil.SILHOUETTE_VERSION,
        }),
        "frame_size": frame_size,
        "regions": regions,
        "measured_regions": sorted(
            key for key, entry in regions.items()
            if entry.get("confidence") == Confidence.MEASURED.value),
        "unknown_regions": sorted(
            key for key, entry in regions.items()
            if entry.get("confidence") == Confidence.UNKNOWN.value),
    }


# ---------------------------------------------------------------------
# Depth — the interior dimension a silhouette cannot see
# ---------------------------------------------------------------------


def depth_metrics(depth_a: np.ndarray, depth_b: np.ndarray, *,
                  scale: float, zone: np.ndarray | None = None
                  ) -> dict:
    """Surface-depth disagreement between two CANDIDATE geometries.

    `scale` normalises the numbers (use the subject's depth extent in
    the same units). `zone` restricts the comparison to one region.

    Reported both unsigned (how wrong) and SIGNED (which way): a
    correction task needs the direction, and "the chin is 22 mm too far
    back" is actionable where "the chin is 22 mm out" is not.

    Coverage is reported separately from magnitude. Pixels one side
    covers and the other does not are a real difference — a receded
    chin both moves and uncovers — and averaging over the intersection
    alone would hide it.

    THIS IS NOT REFERENCE AGREEMENT. Depth requires geometry on both
    sides. A reference image has none, so this family may only be used
    candidate-versus-candidate; presenting it as agreement with the art
    direction would be a category error.
    """
    a = np.asarray(depth_a, dtype=np.float64)
    b = np.asarray(depth_b, dtype=np.float64)
    if a.shape != b.shape:
        raise MetricsError(
            f"depth maps are in different frames: {a.shape} vs "
            f"{b.shape}")
    if not (scale > 0.0) or not math.isfinite(scale):
        raise MetricsError(
            f"depth scale must be a positive finite length, got "
            f"{scale!r}")
    cover_a = np.isfinite(a)
    cover_b = np.isfinite(b)
    if zone is not None:
        zone = np.asarray(zone, dtype=bool)
        cover_a = cover_a & zone
        cover_b = cover_b & zone
    both = cover_a & cover_b
    record = {
        "algorithm": algorithm("depth_metrics", "1.0.0",
                               {"scale": float(scale)}),
        "scale": float(scale),
        "covered_target_px": int(np.count_nonzero(cover_a)),
        "covered_candidate_px": int(np.count_nonzero(cover_b)),
        "covered_both_px": int(np.count_nonzero(both)),
        "coverage_only_target_px":
            int(np.count_nonzero(cover_a & ~cover_b)),
        "coverage_only_candidate_px":
            int(np.count_nonzero(cover_b & ~cover_a)),
        "comparison": "candidate-vs-candidate only; depth is not "
                      "reference agreement",
    }
    count = int(np.count_nonzero(both))
    if count < MIN_ZONE_BOUNDARY_POINTS:
        record["confidence"] = Confidence.UNKNOWN.value
        record["reason"] = (
            f"only {count} pixels are covered by both surfaces; too "
            f"little overlap to compare depth")
        return record
    signed = (b[both] - a[both]) / scale
    unsigned = np.abs(signed)
    record.update({
        "depth_mean_norm": float(unsigned.mean()),
        "depth_p95_norm": _percentile(unsigned, 95.0),
        "depth_max_norm": float(unsigned.max()),
        "depth_signed_mean_norm": float(signed.mean()),
        "confidence": Confidence.MEASURED.value,
    })
    return record


def regional_depth_metrics(depth_a: np.ndarray, depth_b: np.ndarray,
                           region_masks, *, scale: float,
                           zone_fraction: float =
                           DEFAULT_ZONE_FRACTION,
                           target_region_masks=None) -> dict:
    """`depth_metrics` resolved per region, in each region's zone.

    This is what makes an INTERIOR defect attributable. In a front
    view a receded chin leaves the outline untouched, so every
    silhouette family reports agreement; the chin's depth zone does
    not.
    """
    a = np.asarray(depth_a, dtype=np.float64)
    frame_size = int(max(a.shape))
    zones = region_zones(region_masks, frame_size=frame_size,
                         zone_fraction=zone_fraction,
                         target_masks=target_region_masks)
    regions = {}
    for region in REGION_ORDER:
        zone = zones.get(region)
        if zone is None:
            regions[region.value] = {
                "confidence": Confidence.UNKNOWN.value,
                "reason": "no geometry in this region on either side",
            }
            continue
        regions[region.value] = depth_metrics(depth_a, depth_b,
                                              scale=scale, zone=zone)
    return {
        "algorithm": algorithm("regional_depth_metrics", "1.0.0", {
            "zone_fraction": zone_fraction,
            "scale": float(scale),
            "silhouette_module": sil.SILHOUETTE_VERSION,
        }),
        "frame_size": frame_size,
        "regions": regions,
        "measured_regions": sorted(
            key for key, entry in regions.items()
            if entry.get("confidence") == Confidence.MEASURED.value),
        "unknown_regions": sorted(
            key for key, entry in regions.items()
            if entry.get("confidence") == Confidence.UNKNOWN.value),
        "comparison": "candidate-vs-candidate only",
    }


# ---------------------------------------------------------------------
# Explicit roll-up (never implicit)
# ---------------------------------------------------------------------


def roll_up(regional: dict, weighting, *, metric: str =
            "boundary_mean_norm") -> dict:
    """Combine regional numbers into one figure — ONLY with an
    explicit weighting the caller names and owns.

    There is no default weighting on purpose. A blended similarity
    score with an unstated weighting is indistinguishable from an
    authored gate, and hiding one inside the comparator is exactly the
    failure this engine is meant to remove.
    """
    if not weighting:
        raise MetricsError(
            "roll_up requires an explicit per-region weighting; "
            "AF-RC1 has no default aggregate score")
    weights = {Region(k).value: float(v) for k, v in
               dict(weighting).items()}
    total, used, ignored = 0.0, 0.0, []
    for key, weight in sorted(weights.items()):
        entry = regional["regions"].get(key, {})
        if entry.get("confidence") != Confidence.MEASURED.value:
            ignored.append(key)
            continue
        if metric not in entry:
            ignored.append(key)
            continue
        total += weight * float(entry[metric])
        used += weight
    if used == 0.0:
        raise MetricsError(
            "no weighted region carried a MEASURED value for "
            f"{metric!r}; a roll-up over nothing is not a score")
    return {
        "algorithm": algorithm("roll_up", "1.0.0",
                               {"metric": metric,
                                "weighting": weights}),
        "metric": metric,
        "value": total / used,
        "weight_used": used,
        "ignored_regions": sorted(ignored),
        "caller_supplied_weighting": True,
    }
