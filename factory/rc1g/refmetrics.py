"""AF-RC1G REFERENCE COMPARATOR — candidate measured against the SHEET.

AF-RC1's comparator (`factory.rc1.metrics`) compares a candidate to
another CANDIDATE. This one compares a candidate to the concept
sheet. That is a different problem and it removes things:

  - there is no reference geometry, so there is no reference depth
    map, and no reference normal map;
  - the reference is a stylised painting, so its "camera" is a fit
    with a residual, not a fact;
  - large parts of the reference are NOT anatomy — gold hoops, a
    tiara, a collar, a lit joint, a smoke plume — and measuring them
    would confidently demand the wrong correction.

Everything below is built so those three facts stay visible in the
output rather than being averaged away.

WHAT THIS MODULE MEASURES

  LANDMARK    normalised point error between reference landmarks and
              the SAME landmarks projected from the candidate through
              the calibrated camera. Mean / p90 / max / a named
              critical subset, resolved per region against each
              region's OWN characteristic length.
  SILHOUETTE  IoU, Dice, symmetric boundary distance, radial contour
              deviation and named CRITICAL ARCS, between the
              reference subject mask and the candidate's render mask,
              with the silhouette lane's `excluded` and `uncertain`
              masks genuinely subtracted.
  RATIOS      dimensionless reference-vs-candidate proportions. The
              most transferable evidence here: a ratio survives an
              imperfect camera, where an absolute position does not.
  REGIONAL    all of the above resolved per `contracts.Region`, plus
              an explicit statement of WHICH REGIONS EACH VIEW CAN
              AND CANNOT SEE.

THE ONE THING THIS MODULE REFUSES TO DO

    A SILHOUETTE NEVER DETECTS AN INTERIOR FEATURE.

AF-RC1 measured this and it is not a matter of taste: in a front view
a receded chin, shrunken eyes and a swollen cranium leave the outline
untouched, and every silhouette family correctly reports agreement.
Those are exactly the defects the last two heads were rejected for.

So a region's verdict here is driven by INTERIOR evidence — landmarks
that are not silhouette-derivable, and ratios built from them. A
region with no interior evidence in a view is reported UNKNOWN with
its boundary numbers filed under `boundary_only`. It is never
reported as agreeing. `audit_no_aggregate` exists so a caller can
prove mechanically that no PASS and no blended score leaked in.

THE ANISOTROPY TRAP, AND WHY EVERY COORDINATE IS RE-SCALED

`contracts.to_normalised` divides x by the crop WIDTH and y by the
crop HEIGHT. The crops are not square (SHEET_FRONT is 170x182,
SHEET_CLOSEUP is 425x460), so a Euclidean distance taken directly in
(u, v) is stretched along one axis, and every ratio mixing a
horizontal span with a vertical one is wrong by the crop's aspect.
The error is small enough to look plausible and large enough to move
a proportion — the worst possible size.

Every measurement here therefore goes through `to_isotropic`, which
returns coordinates in units of ONE CROP HEIGHT (x = u * width/height,
y = v). Distances and ratios in that space are true image
proportions. Nothing in this module measures in raw (u, v).

DEPTH

`factory.rc1.metrics.depth_metrics` is labelled candidate-vs-candidate
only and that labelling is left exactly as it is — a flat painting has
no depth map. Reference-grounded depth here is limited to
DIMENSIONLESS RATIOS read inside a view that actually shows
front-to-back extent (PROFILE, or THREE_QUARTER at reduced
confidence). `reference_depth_evidence` refuses a front-only view set
rather than inferring 3-D depth from one flat painting.

RIGHTS

Unchanged and enforced upstream. Beeruz is OWNED_ORIGINAL,
`exact_reproduction=false`, commercial NOT cleared, protected-character
constraint ACTIVE. Nothing here treats a higher similarity score as
permission for anything, and the EXCLUDED_FROM_DESIGN_TARGET graffiti
image is not reachable from any code path in this module: the only
inputs are landmark records, masks and a `metric_input` naming its
own evidence.
"""

from __future__ import annotations

import math

import numpy as np

from factory.rc1 import metrics as rc1_metrics
from factory.rc1 import silhouette as sil
from factory.rc1.contracts import (
    Basis,
    Confidence,
    Region,
    REGION_ORDER,
    ThresholdState,
    ViewRole,
    algorithm,
    digest,
    measurement,
)
from factory.rc1g.contracts import (
    LANDMARKS,
    METRIC_INPUT_FIELDS,
    POSITIONABLE,
    Origin,
    RC1GError,
    SILHOUETTE_DERIVABLE,
    ViewId,
    landmark_region,
    landmark_side,
    mirror_of,
    weakest_origin,
)
from factory.rc1g import views as rc1g_views

REFMETRICS_VERSION = "rc1g-refmetrics-0.1.0"


class RefMetricsError(RC1GError):
    """A reference comparison could not be computed meaningfully."""


# ---------------------------------------------------------------------
# Experimental parameters — none of these is a production threshold
# ---------------------------------------------------------------------

#: Minimum compared landmark pairs before a region's landmark family
#: is trusted. One pair is a coordinate, not a measurement of a region.
MIN_REGION_LANDMARKS = 1

#: A region's own characteristic length is floored at this fraction of
#: the global scale. Without a floor, a region whose two reference
#: landmarks happen to sit close together divides by almost nothing
#: and becomes the loudest region in every report.
MIN_REGION_EXTENT_FRACTION = 0.05

#: How much better the MIRRORED pairing must be before the comparator
#: raises SUSPECTED_MIRROR. A global left/right swap is the single
#: most dangerous annotation defect, because every metric it feeds is
#: symmetric and would report improvement while the head deformed
#: backwards.
MIRROR_SUSPICION_RATIO = 1.5

#: Boundary pixels required inside a zone before its numbers are
#: trusted. Inherited from AF-RC1 so the two comparators do not
#: disagree about what "too little evidence" means.
MIN_ZONE_BOUNDARY_POINTS = rc1_metrics.MIN_ZONE_BOUNDARY_POINTS

#: Zone dilation, as a fraction of the frame. Also inherited.
DEFAULT_ZONE_FRACTION = rc1_metrics.DEFAULT_ZONE_FRACTION

#: Radius, in pixels, by which an exclusion mask is grown before
#: boundary points are dropped. Cutting a hole in a mask creates a rim
#: of boundary pixels that is an artefact of the cut, not a
#: disagreement; one pixel of growth removes it.
IGNORE_RIM_RADIUS = 1.0

EXPERIMENTAL_PARAMETERS = {
    "min_region_landmarks": {
        "value": MIN_REGION_LANDMARKS,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "how many landmarks each region actually "
                           "survives annotation with, per view, once "
                           "the reference landmark set is frozen",
    },
    "min_region_extent_fraction": {
        "value": MIN_REGION_EXTENT_FRACTION,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "the observed per-region reference extents "
                           "on the real annotation set; the floor must "
                           "sit below every genuine region extent and "
                           "above a degenerate one",
    },
    "mirror_suspicion_ratio": {
        "value": MIRROR_SUSPICION_RATIO,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "the distribution of straight-vs-mirrored "
                           "error on correctly annotated views; the "
                           "ratio must sit above the worst honest "
                           "asymmetry and below a real global mirror",
    },
    "ignore_rim_radius": {
        "value": IGNORE_RIM_RADIUS,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "whether one pixel of growth removes the "
                           "whole cut rim at the raster sizes the "
                           "silhouette lane actually writes",
    },
    "zone_fraction": {
        "value": DEFAULT_ZONE_FRACTION,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "inherited from AF-RC1 metrics; the "
                           "region-separation matrix is the evidence",
    },
    "min_zone_boundary_points": {
        "value": MIN_ZONE_BOUNDARY_POINTS,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "inherited from AF-RC1 metrics",
    },
}


# ---------------------------------------------------------------------
# What a silhouette cannot see — AF-RC1's finding, carried forward
# ---------------------------------------------------------------------

#: Recorded so that a reader of a silhouette-only region cannot
#: mistake agreement for correctness. This is a NOTE attached to
#: output, never a substitute for evidence: which regions are actually
#: blind in a given view is DERIVED from the landmarks that view
#: carries, in `region_visibility`.
SILHOUETTE_BLINDNESS = {
    "finding": "AF-RC1 measured that in a front view a receded chin, "
               "shrunken eyes and a swollen cranium leave the outline "
               "untouched, and every silhouette family reports "
               "agreement.",
    "consequence": "silhouette agreement is evidence about the "
                   "OUTLINE only. For an interior region it is not "
                   "evidence of anything, and this module reports "
                   "such a region UNKNOWN rather than agreeing.",
    "source": "af-rc1 dry run, region-separation matrix",
}


# ---------------------------------------------------------------------
# Isotropic image space — the fix for the crop-aspect trap
# ---------------------------------------------------------------------


def view_aspect(view: ViewId) -> float:
    """crop width / crop height for a view. Always > 0."""
    box = rc1g_views.view_crop(ViewId(view))
    return float(box["width"]) / float(box["height"])


def to_isotropic(view: ViewId, u: float, v: float) -> tuple:
    """Crop-normalised (u, v) -> isotropic coordinates.

    Units are ONE CROP HEIGHT on both axes, so a Euclidean distance
    and any ratio taken in this space is a true image proportion. In
    raw (u, v) it is not, because u was divided by the crop width and
    v by the crop height.
    """
    return float(u) * view_aspect(view), float(v)


ISOTROPIC_UNITS = ("one crop height on both axes; x = u * "
                   "crop_width / crop_height, y = v")


# ---------------------------------------------------------------------
# Candidate points — a PROJECTION, not an annotation
# ---------------------------------------------------------------------

#: `contracts.landmark` builds an ANNOTATION of the reference sheet
#: and rightly refuses a coordinate outside the crop. A candidate
#: point is a different object: it is the output of projecting head
#: geometry through the fitted camera, and it may legitimately land
#: outside the frame — that is a measurable disagreement, not a bad
#: annotation. So it gets its own builder here rather than a
#: loosening of the frozen contract.
CANDIDATE_POINT_SOURCE = "PROJECTION"


def candidate_point(landmark_id: str, view: ViewId, *, u: float,
                    v: float, method: str,
                    confidence: Confidence = Confidence.MEASURED
                    ) -> dict:
    """One landmark projected from the candidate into a view.

    Uses the frozen vocabulary (an id outside it is refused), records
    whether the point landed inside the view's own frame, and refuses
    a non-finite coordinate outright — a NaN here would silently
    poison every downstream mean.
    """
    region = landmark_region(landmark_id)
    side = landmark_side(landmark_id)
    view = ViewId(view)
    confidence = Confidence(confidence)
    if not method:
        raise RefMetricsError(
            f"{landmark_id!r} records no method; a projected point "
            f"that cannot say which camera produced it is not "
            f"evidence")
    if confidence is Confidence.UNKNOWN:
        raise RefMetricsError(
            f"{landmark_id!r} is UNKNOWN but carries a coordinate; "
            f"omit the point instead")
    u = float(u)
    v = float(v)
    if not (math.isfinite(u) and math.isfinite(v)):
        raise RefMetricsError(
            f"{landmark_id!r} projected to a non-finite coordinate "
            f"({u!r}, {v!r})")
    in_frame = 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0
    record = {
        "id": landmark_id,
        "view": view.value,
        "region": region.value,
        "side": side.value,
        "u": u,
        "v": v,
        "in_frame": in_frame,
        "confidence": confidence.value,
        "method": method,
        "source": CANDIDATE_POINT_SOURCE,
    }
    if not in_frame:
        record["note"] = ("projected outside the view's own crop; the "
                          "error is real and is measured, but the "
                          "camera fit should be checked first")
    return record


def _index(records) -> dict:
    """Landmark records keyed by id, refusing a duplicate."""
    out: dict = {}
    for record in records:
        key = record["id"]
        if key in out:
            raise RefMetricsError(
                f"landmark {key!r} appears twice in one set; a "
                f"duplicated annotation silently weights one point "
                f"double")
        if key not in LANDMARKS:
            raise RefMetricsError(
                f"{key!r} is not in the AF-RC1G landmark vocabulary")
        out[key] = record
    return out


def _positioned(record) -> bool:
    return (record.get("u") is not None
            and record.get("v") is not None
            and record.get("confidence") != Confidence.UNKNOWN.value)


#: The visibilities a reference annotation may carry a coordinate in,
#: as the plain strings a serialised record holds.
_POSITIONABLE_VALUES = frozenset(v.value for v in POSITIONABLE)


def _reason_unusable(record, kind: str) -> str:
    """Why a landmark dropped out of the comparison.

    Visibility is reported ahead of confidence, because "I cannot see
    it" and "I can see it but am unsure where" are different facts and
    only the first tells a reader that the VIEW is the limitation.
    """
    if record is None:
        return f"no {kind} record"
    visibility = record.get("visibility")
    confidence = record.get("confidence")
    if visibility is not None and visibility not in \
            _POSITIONABLE_VALUES:
        return f"{kind} is {visibility} ({confidence})"
    if confidence == Confidence.UNKNOWN.value:
        return f"{kind} confidence is UNKNOWN"
    return f"{kind} carries no coordinate"


# ---------------------------------------------------------------------
# Evidence binding
# ---------------------------------------------------------------------


def require_metric_input(metric_input, view: ViewId | None = None
                         ) -> dict:
    """Every public metric here demands one of these.

    `contracts.metric_input` already refuses an incomplete set; this
    additionally refuses one that names a DIFFERENT view than the
    measurement is being taken in, which is the mistake that produces
    clean-looking numbers about the wrong picture.
    """
    if not isinstance(metric_input, dict):
        raise RC1GError(
            "a measurement must be handed a contracts.metric_input "
            "record naming its view, camera, landmarks, mask and "
            "render")
    missing = [k for k in METRIC_INPUT_FIELDS
               if not metric_input.get(k)]
    if missing or not metric_input.get("digest"):
        raise RC1GError(
            f"metric input is missing "
            f"{missing or ['digest']}; a measurement that cannot name "
            f"the evidence it used is not evidence")
    if view is not None and metric_input["view"] != ViewId(view).value:
        raise RC1GError(
            f"metric input names view {metric_input['view']!r} but "
            f"the measurement is being taken in "
            f"{ViewId(view).value!r}")
    return metric_input


def _percentile(values: np.ndarray, q: float) -> float:
    """Linear-interpolated percentile — identical to the one AF-RC1
    uses, so the two comparators cannot disagree about p95."""
    return float(np.percentile(values, q, method="linear"))


# ---------------------------------------------------------------------
# Scale
# ---------------------------------------------------------------------

#: Spans tried, in order, to obtain the length a landmark error is
#: normalised by. Head height first: it is the span most likely to
#: survive annotation in every view, including the profile, where
#: `skull_side.*` does not exist at all.
SCALE_SPANS = (
    ("head_height", "crown.C", "chin_bottom.C"),
    ("skull_width", "skull_side.L", "skull_side.R"),
    ("crown_to_neck", "crown.C", "neck_junction.L"),
)


def reference_scale(reference_records, view: ViewId) -> dict:
    """The normalising length for this view, in isotropic units.

    Returns an UNKNOWN record rather than a fabricated number when no
    span survived: a "normalised" error divided by an invented scale
    is not comparable to anything, and would look like a small number.
    """
    view = ViewId(view)
    index = _index(reference_records)
    tried = []
    for name, first, second in SCALE_SPANS:
        a = index.get(first)
        b = index.get(second)
        if a is None or b is None or not _positioned(a) \
                or not _positioned(b):
            tried.append({"span": name,
                          "why_not": f"{first} / {second} not both "
                                     f"measured in this view"})
            continue
        ax, ay = to_isotropic(view, a["u"], a["v"])
        bx, by = to_isotropic(view, b["u"], b["v"])
        length = math.hypot(ax - bx, ay - by)
        if length <= 0.0:
            tried.append({"span": name,
                          "why_not": "the two points coincide"})
            continue
        return {
            "value": float(length),
            "span": name,
            "landmarks": [first, second],
            "units": ISOTROPIC_UNITS,
            "origin": Origin.REFERENCE_PIXEL.value,
            "confidence": Confidence.MEASURED.value,
            "spans_tried": tried,
        }
    return {
        "value": None,
        "span": None,
        "units": ISOTROPIC_UNITS,
        "confidence": Confidence.UNKNOWN.value,
        "reason": "no scale span survived in this view; a normalised "
                  "landmark error has no meaning without one",
        "spans_tried": tried,
    }


# ---------------------------------------------------------------------
# LANDMARK family
# ---------------------------------------------------------------------


def paired_points(reference_records, candidate_records,
                  view: ViewId) -> dict:
    """Match reference annotations to candidate projections.

    A pair is formed only when BOTH sides carry a usable coordinate.
    Everything else is recorded with the reason it dropped out, so a
    thin comparison cannot be mistaken for a clean one.
    """
    view = ViewId(view)
    reference = _index(reference_records)
    candidate = _index(candidate_records)
    for name, records in (("reference", reference),
                          ("candidate", candidate)):
        for key, record in records.items():
            if record.get("view") != view.value:
                raise RefMetricsError(
                    f"{name} landmark {key!r} was recorded in view "
                    f"{record.get('view')!r} but is being compared in "
                    f"{view.value!r}; a coordinate is meaningless "
                    f"without its view")
    names, ref_xy, cand_xy = [], [], []
    unpaired: dict = {}
    for key in sorted(set(reference) | set(candidate)):
        a = reference.get(key)
        b = candidate.get(key)
        if a is not None and b is not None and _positioned(a) \
                and _positioned(b):
            names.append(key)
            ref_xy.append(to_isotropic(view, a["u"], a["v"]))
            cand_xy.append(to_isotropic(view, b["u"], b["v"]))
            continue
        if a is None or not _positioned(a):
            unpaired[key] = _reason_unusable(a, "reference")
        else:
            unpaired[key] = _reason_unusable(b, "candidate")
    return {
        "view": view.value,
        "names": names,
        "reference": np.asarray(ref_xy,
                                dtype=np.float64).reshape(-1, 2),
        "candidate": np.asarray(cand_xy,
                                dtype=np.float64).reshape(-1, 2),
        "unpaired": dict(sorted(unpaired.items())),
        "units": ISOTROPIC_UNITS,
    }


def _region_extent(points: np.ndarray) -> float:
    """A region's own characteristic length: the largest distance
    between two of its reference landmarks."""
    if len(points) < 2:
        return 0.0
    block = points[:, None, :] - points[None, :, :]
    return float(np.sqrt((block ** 2).sum(axis=2)).max())


def landmark_agreement(reference_records, candidate_records, *,
                       view: ViewId, metric_input,
                       scale=None, critical=()) -> dict:
    """Normalised point error, globally and per region.

    Global numbers come straight from `factory.rc1.metrics
    .landmark_metrics`, so the two comparators cannot drift apart on
    what "mean normalised error" means.

    Per-region numbers are normalised by the REGION's OWN
    characteristic length, which is what stops the ears — much the
    largest region — becoming the default culprit for every defect.
    A region with fewer than two reference landmarks has no extent of
    its own and falls back to the global scale, and says so.
    """
    view = ViewId(view)
    require_metric_input(metric_input, view)
    pairs = paired_points(reference_records, candidate_records, view)
    scale_record = (reference_scale(reference_records, view)
                    if scale is None
                    else {"value": float(scale), "span": "caller",
                          "units": ISOTROPIC_UNITS,
                          "confidence": Confidence.MEASURED.value,
                          "origin": Origin.DERIVED.value})
    base = {
        "family": "landmark",
        "algorithm": algorithm("reference_landmark_agreement",
                               "1.0.0",
                               {"refmetrics": REFMETRICS_VERSION,
                                "rc1_metrics":
                                    rc1_metrics.METRICS_VERSION,
                                "min_region_extent_fraction":
                                    MIN_REGION_EXTENT_FRACTION}),
        "view": view.value,
        "input": metric_input,
        "units": ISOTROPIC_UNITS,
        "scale": scale_record,
        "compared": list(pairs["names"]),
        "unpaired": pairs["unpaired"],
        "count_compared": len(pairs["names"]),
    }
    if scale_record.get("confidence") == Confidence.UNKNOWN.value:
        base["confidence"] = Confidence.UNKNOWN.value
        base["reason"] = scale_record["reason"]
        base["regions"] = _all_regions_unknown(
            "no normalising scale in this view")
        return base
    if not pairs["names"]:
        base["confidence"] = Confidence.UNKNOWN.value
        base["reason"] = ("no landmark was measurable on both the "
                          "reference and the candidate in this view")
        base["regions"] = _all_regions_unknown(
            "no landmark pair survived in this view")
        return base

    length = float(scale_record["value"])
    usable_critical = [name for name in critical
                       if name in pairs["names"]]
    dropped_critical = sorted(set(critical) - set(usable_critical))
    global_record = rc1_metrics.landmark_metrics(
        pairs["reference"], pairs["candidate"], scale=length,
        names=pairs["names"], critical=usable_critical)
    base["global"] = global_record
    if dropped_critical:
        base["critical_unmeasurable"] = dropped_critical
    base["confidence"] = Confidence.MEASURED.value

    # --- per region, against each region's own length ---------------
    by_region: dict = {}
    for idx, name in enumerate(pairs["names"]):
        by_region.setdefault(landmark_region(name).value,
                             []).append(idx)
    regions: dict = {}
    for region in REGION_ORDER:
        key = region.value
        indices = by_region.get(key)
        if not indices or len(indices) < MIN_REGION_LANDMARKS:
            regions[key] = {
                "confidence": Confidence.UNKNOWN.value,
                "reason": "no landmark of this region was measurable "
                          "on both sides in this view",
                "compared": [],
                "interior_landmarks": [],
            }
            continue
        ref = pairs["reference"][indices]
        cand = pairs["candidate"][indices]
        names = [pairs["names"][i] for i in indices]
        extent = _region_extent(ref)
        floor = MIN_REGION_EXTENT_FRACTION * length
        if extent >= floor:
            region_length, normalisation = extent, "region_extent"
        elif extent > 0.0:
            region_length, normalisation = floor, "region_extent_floor"
        else:
            region_length, normalisation = length, "global_scale"
        errors = np.sqrt(((ref - cand) ** 2).sum(axis=1)) \
            / region_length
        interior = [n for n in names if n not in SILHOUETTE_DERIVABLE]
        entry = {
            "compared": names,
            "count": len(names),
            "characteristic_length": float(region_length),
            "normalisation": normalisation,
            "mean_norm": float(errors.mean()),
            "p90_norm": _percentile(errors, 90.0),
            "max_norm": float(errors.max()),
            "worst": names[int(np.argmax(errors))],
            "per_landmark": {n: float(e)
                             for n, e in zip(names, errors)},
            "interior_landmarks": interior,
            "boundary_landmarks": [n for n in names
                                   if n in SILHOUETTE_DERIVABLE],
            "confidence": Confidence.MEASURED.value,
        }
        if not interior:
            entry["note"] = (
                "every landmark measurable here is silhouette-"
                "derivable, so this region has NO interior landmark "
                "evidence in this view")
        regions[key] = entry
    base["regions"] = regions
    base["measured_regions"] = sorted(
        k for k, e in regions.items()
        if e.get("confidence") == Confidence.MEASURED.value)
    base["unknown_regions"] = sorted(
        k for k, e in regions.items()
        if e.get("confidence") == Confidence.UNKNOWN.value)
    return base


def _all_regions_unknown(reason: str) -> dict:
    return {region.value: {"confidence": Confidence.UNKNOWN.value,
                           "reason": reason,
                           "compared": [],
                           "interior_landmarks": []}
            for region in REGION_ORDER}


# ---------------------------------------------------------------------
# The mirror check — the defect that would not announce itself
# ---------------------------------------------------------------------


def mirror_check(reference_records, candidate_records, *,
                 view: ViewId, metric_input) -> dict:
    """Is the candidate's landmark set globally left/right swapped?

    A mirrored annotation or a mirrored projection is the single most
    dangerous defect this campaign can carry: every metric it feeds is
    symmetric, so a mirrored correction still "improves" the score
    while the head deforms backwards. It has to be tested for
    explicitly, because it will not show up as a bad number.

    The test: re-pair every sided landmark with its mirror partner and
    compare the total error. If the swapped pairing fits materially
    better, the straight pairing is suspect.
    """
    view = ViewId(view)
    require_metric_input(metric_input, view)
    pairs = paired_points(reference_records, candidate_records, view)
    names = pairs["names"]
    record = {
        "algorithm": algorithm("mirror_check", "1.0.0",
                               {"ratio": MIRROR_SUSPICION_RATIO}),
        "view": view.value,
        "input": metric_input,
        "convention": "sides are ANATOMICAL: the character's left is "
                      "+X and appears on the VIEWER's right in a "
                      "frontal view",
    }
    lookup = {name: i for i, name in enumerate(names)}
    swappable = []
    for name in names:
        other = mirror_of(name)
        if other is not None and other in lookup:
            swappable.append(name)
    if not swappable:
        record["confidence"] = Confidence.UNKNOWN.value
        record["reason"] = ("no bilateral landmark pair is measurable "
                            "on both sides in this view, so a global "
                            "mirror cannot be detected here")
        record["verdict"] = "UNDETECTABLE"
        return record
    ref = pairs["reference"]
    cand = pairs["candidate"]
    straight, swapped = [], []
    for name in swappable:
        i = lookup[name]
        j = lookup[mirror_of(name)]
        straight.append(float(np.hypot(*(ref[i] - cand[i]))))
        swapped.append(float(np.hypot(*(ref[i] - cand[j]))))
    straight_mean = float(np.mean(straight))
    swapped_mean = float(np.mean(swapped))
    record.update({
        "bilateral_pairs": sorted(swappable),
        "straight_mean": straight_mean,
        "swapped_mean": swapped_mean,
        "confidence": Confidence.MEASURED.value,
    })
    if swapped_mean <= 0.0:
        record["verdict"] = "SUSPECTED_MIRROR"
        record["note"] = ("the mirrored pairing is exact; the "
                          "candidate's sides are swapped")
        return record
    ratio = straight_mean / swapped_mean
    record["straight_over_swapped"] = ratio
    if ratio >= MIRROR_SUSPICION_RATIO:
        record["verdict"] = "SUSPECTED_MIRROR"
        record["note"] = (
            f"the mirrored pairing fits {ratio:.2f}x better than the "
            f"straight one. Check the anatomical side convention "
            f"before trusting any correction from this view.")
    else:
        record["verdict"] = "NO_MIRROR_DETECTED"
    return record


# ---------------------------------------------------------------------
# RATIOS — the evidence that survives an imperfect camera
# ---------------------------------------------------------------------

_HEAD_W = ("x", "skull_side.L", "skull_side.R")
_HEAD_H = ("y", "crown.C", "chin_bottom.C")
_MUZZLE_W = ("x", "muzzle_side.L", "muzzle_side.R")
_JAW_W = ("x", "jaw_side.L", "jaw_side.R")

#: name -> numerator span / denominator span / region / meaning.
#: A span is (kind, landmark_a, landmark_b) where kind is
#:   "x"  horizontal extent, isotropic
#:   "y"  vertical extent, isotropic
#:   "d"  Euclidean distance, isotropic
#: All in-plane. Front-to-back spans live in DEPTH_RATIOS.
RATIO_DEFINITIONS: dict = {
    "head_width_over_head_height": {
        "numerator": _HEAD_W, "denominator": _HEAD_H,
        "region": Region.CRANIUM,
        "what": "overall skull proportion; a swollen cranium moves "
                "this even when the outline is otherwise plausible",
    },
    "cranial_height_over_head_height": {
        "numerator": ("y", "crown.C", "nose_root.C"),
        "denominator": _HEAD_H, "region": Region.CRANIUM,
        "what": "how much of the head is braincase above the face",
    },
    "brow_width_over_head_width": {
        "numerator": ("x", "brow_peak.L", "brow_peak.R"),
        "denominator": _HEAD_W, "region": Region.BROW,
        "what": "brow ridge span",
    },
    "eye_width_over_head_width_l": {
        "numerator": ("x", "canthus_inner.L", "canthus_outer.L"),
        "denominator": _HEAD_W, "region": Region.EYES,
        "what": "aperture width, character's left",
    },
    "eye_width_over_head_width_r": {
        "numerator": ("x", "canthus_inner.R", "canthus_outer.R"),
        "denominator": _HEAD_W, "region": Region.EYES,
        "what": "aperture width, character's right",
    },
    "eye_height_over_eye_width_l": {
        "numerator": ("y", "eye_apex_upper.L", "eye_apex_lower.L"),
        "denominator": ("x", "canthus_inner.L", "canthus_outer.L"),
        "region": Region.EYES,
        "what": "aperture shape, character's left; shrunken eyes "
                "move this and leave the silhouette untouched",
    },
    "eye_height_over_eye_width_r": {
        "numerator": ("y", "eye_apex_upper.R", "eye_apex_lower.R"),
        "denominator": ("x", "canthus_inner.R", "canthus_outer.R"),
        "region": Region.EYES,
        "what": "aperture shape, character's right",
    },
    "eye_spacing_over_head_width": {
        "numerator": ("x", "canthus_inner.L", "canthus_inner.R"),
        "denominator": _HEAD_W, "region": Region.EYES,
        "what": "intercanthal span",
    },
    "nose_width_over_muzzle_width": {
        "numerator": ("x", "nose_side.L", "nose_side.R"),
        "denominator": _MUZZLE_W, "region": Region.NOSE,
        "what": "nose pad against the muzzle mass it sits on",
    },
    "nose_height_over_head_height": {
        "numerator": ("y", "nose_root.C", "nose_tip.C"),
        "denominator": _HEAD_H, "region": Region.NOSE,
        "what": "bridge length",
    },
    "muzzle_width_over_head_width": {
        "numerator": _MUZZLE_W, "denominator": _HEAD_W,
        "region": Region.MUZZLE,
        "what": "muzzle mass across the face",
    },
    "muzzle_height_over_head_height": {
        "numerator": ("y", "muzzle_upper.C", "muzzle_lower.C"),
        "denominator": _HEAD_H, "region": Region.MUZZLE,
        "what": "muzzle depth down the face",
    },
    "whisker_pad_span_over_head_width": {
        "numerator": ("x", "whisker_pad_centre.L",
                      "whisker_pad_centre.R"),
        "denominator": _HEAD_W, "region": Region.WHISKER_PADS,
        "what": "how far apart the pads sit",
    },
    "mouth_width_over_muzzle_width": {
        "numerator": ("x", "mouth_corner.L", "mouth_corner.R"),
        "denominator": _MUZZLE_W, "region": Region.MOUTH,
        "what": "mouth span across the muzzle",
    },
    "jaw_width_over_head_width": {
        "numerator": _JAW_W, "denominator": _HEAD_W,
        "region": Region.JAW,
        "what": "jaw against the skull",
    },
    "jaw_angle_width_over_head_width": {
        "numerator": ("x", "jaw_angle.L", "jaw_angle.R"),
        "denominator": _HEAD_W, "region": Region.JAW,
        "what": "gonial span; a box-like head widens this",
    },
    "chin_height_over_jaw_width": {
        "numerator": ("y", "mouth_lower.C", "chin_bottom.C"),
        "denominator": _JAW_W, "region": Region.CHIN,
        "what": "chin drop against jaw width — the chin/jaw ratio",
    },
    "chin_height_over_head_height": {
        "numerator": ("y", "mouth_lower.C", "chin_bottom.C"),
        "denominator": _HEAD_H, "region": Region.CHIN,
        "what": "chin drop down the face",
    },
    "ear_height_over_head_height_l": {
        "numerator": ("y", "ear_tip.L", "ear_root_front.L"),
        "denominator": _HEAD_H, "region": Region.EARS,
        "what": "ear height, character's left",
    },
    "ear_height_over_head_height_r": {
        "numerator": ("y", "ear_tip.R", "ear_root_front.R"),
        "denominator": _HEAD_H, "region": Region.EARS,
        "what": "ear height, character's right",
    },
    "ear_span_over_head_width": {
        "numerator": ("x", "ear_side.L", "ear_side.R"),
        "denominator": _HEAD_W, "region": Region.EARS,
        "what": "how far the ears sit outboard",
    },
    "ear_root_span_over_head_width": {
        "numerator": ("x", "ear_root_front.L", "ear_root_front.R"),
        "denominator": _HEAD_W, "region": Region.EARS,
        "what": "where the ears are planted on the skull",
    },
    "neck_width_over_head_width": {
        "numerator": ("x", "neck_junction.L", "neck_junction.R"),
        "denominator": _HEAD_W, "region": Region.NECK,
        "what": "neck against the skull",
    },
}

#: Front-to-back ratios. These need a view that actually SHOWS depth,
#: so they are kept out of RATIO_DEFINITIONS and gated on the view's
#: role in `reference_depth_evidence`.
DEPTH_RATIOS: dict = {
    "skull_depth_over_head_height": {
        "numerator": ("x", "occiput.C", "nose_tip.C"),
        "denominator": _HEAD_H, "region": Region.CRANIUM,
        "what": "front-to-back skull extent; the rear_front question "
                "rests on this",
    },
    "chin_projection_over_skull_depth": {
        "numerator": ("x", "chin_front.C", "occiput.C"),
        "denominator": ("x", "occiput.C", "nose_tip.C"),
        "region": Region.CHIN,
        "what": "how far the chin carries forward within the skull's "
                "own depth; a receded chin is invisible in front and "
                "obvious here",
    },
    "muzzle_projection_over_skull_depth": {
        "numerator": ("x", "nose_tip.C", "forehead_centre.C"),
        "denominator": ("x", "occiput.C", "nose_tip.C"),
        "region": Region.MUZZLE,
        "what": "muzzle carry-forward within the skull's own depth",
    },
}

#: Views whose reference geometry can support a depth ratio at all,
#: and at what confidence. A FRONT view carries no front-to-back
#: extent; asking it for depth is a category error, not a low-
#: confidence measurement.
DEPTH_CAPABLE_VIEWS = {
    ViewRole.PROFILE: Confidence.MEASURED,
    ViewRole.THREE_QUARTER: Confidence.ESTIMATED,
}


def _span_value(kind: str, a, b, view: ViewId):
    ax, ay = to_isotropic(view, a["u"], a["v"])
    bx, by = to_isotropic(view, b["u"], b["v"])
    if kind == "x":
        return abs(ax - bx)
    if kind == "y":
        return abs(ay - by)
    if kind == "d":
        return math.hypot(ax - bx, ay - by)
    raise RefMetricsError(f"unknown span kind {kind!r}")


def ratio_values(records, view: ViewId, *, definitions=None) -> dict:
    """Evaluate every ratio definition against one landmark set.

    Returns `{name: value}` for those that could be computed and
    `{name: reason}` for those that could not. A missing landmark is
    reported, never substituted.
    """
    view = ViewId(view)
    definitions = (RATIO_DEFINITIONS if definitions is None
                   else definitions)
    index = _index(records)
    values, unavailable = {}, {}
    for name in sorted(definitions):
        spec = definitions[name]
        parts = {}
        missing = []
        for role in ("numerator", "denominator"):
            kind, first, second = spec[role]
            a, b = index.get(first), index.get(second)
            absent = [key for key, record in ((first, a), (second, b))
                      if record is None or not _positioned(record)]
            if absent:
                missing.extend(absent)
                continue
            parts[role] = _span_value(kind, a, b, view)
        if missing:
            unavailable[name] = (
                f"needs {sorted(set(missing))}, not measurable in "
                f"this view")
            continue
        if parts["denominator"] <= 0.0:
            unavailable[name] = ("the denominator span is zero; the "
                                 "ratio is undefined")
            continue
        values[name] = parts["numerator"] / parts["denominator"]
    return {"view": view.value, "values": values,
            "unavailable": dict(sorted(unavailable.items())),
            "units": "dimensionless"}


def _ratio_measurements(evaluated: dict, definitions: dict,
                        view: ViewId, *, source: str,
                        provenance: str, origin: Origin) -> list:
    role = rc1g_views.view_role(view)
    out = []
    for name in sorted(definitions):
        if name in evaluated["values"]:
            record = measurement(
                name, float(evaluated["values"][name]), Basis.RATIO,
                Confidence.MEASURED, source, provenance, view=role)
        else:
            record = measurement(
                name, None, Basis.RATIO, Confidence.UNKNOWN, source,
                provenance, view=role,
                note=evaluated["unavailable"].get(
                    name, "not evaluated"))
        record["origin"] = origin.value
        record["region"] = definitions[name]["region"].value
        out.append(record)
    return out


def ratio_agreement(reference_records, candidate_records, *,
                    view: ViewId, metric_input,
                    definitions=None) -> dict:
    """Reference-vs-candidate dimensionless proportions.

    Delegates the comparison itself to
    `factory.rc1.metrics.proportion_metrics`, which basis-checks every
    pair and reports an UNKNOWN target as skipped rather than as
    agreement. Both sides are built as `contracts.measurement` records
    in `Basis.RATIO`, so an image-space number can never be silently
    differenced against a world-space one.
    """
    view = ViewId(view)
    require_metric_input(metric_input, view)
    definitions = (RATIO_DEFINITIONS if definitions is None
                   else definitions)
    reference = ratio_values(reference_records, view,
                             definitions=definitions)
    candidate = ratio_values(candidate_records, view,
                             definitions=definitions)
    short_input = metric_input["digest"][:16]
    target_records = _ratio_measurements(
        reference, definitions, view,
        source=f"reference landmarks {metric_input['landmarks_digest']}",
        provenance="read from the PRIMARY concept sheet crop and "
                   "converted to isotropic crop-height units",
        origin=Origin.REFERENCE_PIXEL)
    observed_records = _ratio_measurements(
        candidate, definitions, view,
        source=f"candidate render {metric_input['render_digest']}",
        provenance=f"projected through camera "
                   f"{metric_input['camera_digest']} "
                   f"(metric input {short_input})",
        origin=Origin.DERIVED)
    comparison = rc1_metrics.proportion_metrics(target_records,
                                                observed_records)
    regions: dict = {}
    for region in REGION_ORDER:
        names = sorted(n for n, spec in definitions.items()
                       if spec["region"] is region)
        compared = {n: comparison["compared"][n] for n in names
                    if n in comparison["compared"]}
        if not compared:
            regions[region.value] = {
                "confidence": Confidence.UNKNOWN.value,
                "reason": "no ratio for this region was measurable on "
                          "both sides in this view",
                "ratios": names,
                "compared": [],
            }
            continue
        errors = {n: abs(e["relative_error"])
                  for n, e in compared.items()}
        worst = max(errors, key=lambda k: errors[k])
        regions[region.value] = {
            "ratios": names,
            "compared": sorted(compared),
            "per_ratio": {n: compared[n] for n in sorted(compared)},
            "mean_abs_relative_error":
                float(np.mean(list(errors.values()))),
            "max_abs_relative_error": float(max(errors.values())),
            "worst": worst,
            "confidence": Confidence.MEASURED.value,
        }
    return {
        "family": "ratios",
        "algorithm": algorithm("reference_ratio_agreement", "1.0.0", {
            "refmetrics": REFMETRICS_VERSION,
            "rc1_metrics": rc1_metrics.METRICS_VERSION,
            "definitions": sorted(definitions),
        }),
        "view": view.value,
        "input": metric_input,
        "basis": Basis.RATIO.value,
        "origin_of_targets": Origin.REFERENCE_PIXEL.value,
        "reference": reference,
        "candidate": candidate,
        "comparison": comparison,
        "regions": regions,
        "measured_regions": sorted(
            k for k, e in regions.items()
            if e.get("confidence") == Confidence.MEASURED.value),
        "unknown_regions": sorted(
            k for k, e in regions.items()
            if e.get("confidence") == Confidence.UNKNOWN.value),
        "confidence": comparison["confidence"],
        "note": "dimensionless ratios survive an imperfect camera "
                "where an absolute position does not; this is the "
                "most transferable evidence in the module",
    }


# ---------------------------------------------------------------------
# SILHOUETTE family — boundary evidence, and only boundary evidence
# ---------------------------------------------------------------------


def _as_bool(mask, name: str, shape=None) -> np.ndarray:
    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2:
        raise RefMetricsError(f"{name} must be a 2-D mask, got shape "
                              f"{array.shape}")
    if shape is not None and array.shape != shape:
        raise RefMetricsError(
            f"{name} is {array.shape} but the frame is {shape}; "
            f"masks framed differently measure framing, not shape")
    return array


def ignore_mask(shape, excluded=None, uncertain=None) -> dict:
    """Combine the silhouette lane's `excluded` and `uncertain` masks.

    These are INPUTS, not decoration. Pixels under a gold hoop, the
    tiara, the collar, the joint or the smoke plume are not anatomy,
    and a comparator that measures them will confidently demand the
    ears be reshaped to match an earring.
    """
    ignore = np.zeros(shape, dtype=bool)
    used = []
    if excluded is not None:
        ignore |= _as_bool(excluded, "excluded mask", shape)
        used.append("excluded")
    if uncertain is not None:
        ignore |= _as_bool(uncertain, "uncertain mask", shape)
        used.append("uncertain")
    return {"mask": ignore, "kinds": used,
            "ignored_px": int(np.count_nonzero(ignore))}


def _filtered_boundary(mask: np.ndarray, rim: np.ndarray | None
                       ) -> np.ndarray:
    """Boundary points of `mask`, minus those created by the cut.

    Subtracting an exclusion region from a mask leaves a rim of new
    boundary pixels that is an artefact of the subtraction. Counting
    it would mean measuring the shape of the earring after all.
    """
    points = sil.boundary_points(mask)
    if rim is None or len(points) == 0:
        return points
    ys = points[:, 0].astype(int)
    xs = points[:, 1].astype(int)
    return points[~rim[ys, xs]]


def _ray_bins(mask: np.ndarray, count: int, centre) -> np.ndarray:
    """Which radial bins contain any True pixel of `mask`.

    Mirrors the binning in `factory.rc1.silhouette.contour_samples`
    exactly, so a bin flagged here is the same bin sampled there.
    """
    out = np.zeros(count, dtype=bool)
    array = np.asarray(mask, dtype=bool)
    if not array.any():
        return out
    ys, xs = np.nonzero(array)
    angle = np.arctan2(ys - centre[0], xs - centre[1])
    bins = np.floor((angle + math.pi) / (2.0 * math.pi) * count)
    out[np.clip(bins.astype(np.int64), 0, count - 1)] = True
    return out


def silhouette_agreement(reference_mask, candidate_mask, *,
                         view: ViewId, metric_input,
                         excluded=None, uncertain=None,
                         contour_rays: int = 180) -> dict:
    """Outline agreement between the reference subject and the render.

    Both masks must already be in ONE raster frame — comparing masks
    framed differently measures framing, not shape.

    What this result IS: evidence about the outline.
    What it is NOT: evidence about anything inside the outline. See
    `SILHOUETTE_BLINDNESS`.
    """
    view = ViewId(view)
    require_metric_input(metric_input, view)
    left = _as_bool(reference_mask, "reference mask")
    right = _as_bool(candidate_mask, "candidate mask", left.shape)
    ignore = ignore_mask(left.shape, excluded, uncertain)
    valid = ~ignore["mask"]
    ref = left & valid
    cand = right & valid
    rim = (sil.dilate(ignore["mask"], IGNORE_RIM_RADIUS)
           if ignore["kinds"] else None)

    record = {
        "family": "silhouette",
        "algorithm": algorithm("reference_silhouette_agreement",
                               "1.0.0", {
                                   "refmetrics": REFMETRICS_VERSION,
                                   "silhouette_module":
                                       sil.SILHOUETTE_VERSION,
                                   "contour_rays": contour_rays,
                                   "ignore_rim_radius":
                                       IGNORE_RIM_RADIUS,
                               }),
        "view": view.value,
        "input": metric_input,
        "frame": [int(left.shape[0]), int(left.shape[1])],
        "exclusion": {
            "kinds_applied": ignore["kinds"],
            "ignored_px": ignore["ignored_px"],
            "reference_subject_px_ignored":
                int(np.count_nonzero(left & ignore["mask"])),
            "candidate_px_ignored":
                int(np.count_nonzero(right & ignore["mask"])),
            "policy": "excluded and uncertain pixels are subtracted "
                      "from both masks and their cut rim is dropped "
                      "from every boundary distance",
        },
        "reference_area_px": int(np.count_nonzero(ref)),
        "candidate_area_px": int(np.count_nonzero(cand)),
        "detects": "the OUTLINE only",
        "cannot_detect": SILHOUETTE_BLINDNESS,
    }
    if not ref.any() or not cand.any():
        record["confidence"] = Confidence.UNKNOWN.value
        record["reason"] = ("one side has no subject pixels left "
                            "after exclusion; outline agreement is "
                            "undefined")
        return record

    record["iou"] = sil.iou(ref, cand)
    record["dice"] = sil.dice(ref, cand)
    points_ref = _filtered_boundary(ref, rim)
    points_cand = _filtered_boundary(cand, rim)
    record["boundary_points"] = {"reference": int(len(points_ref)),
                                 "candidate": int(len(points_cand))}
    if (len(points_ref) < MIN_ZONE_BOUNDARY_POINTS
            or len(points_cand) < MIN_ZONE_BOUNDARY_POINTS):
        record["confidence"] = Confidence.UNKNOWN.value
        record["reason"] = (
            f"only {len(points_ref)}/{len(points_cand)} boundary "
            f"pixels survive exclusion (minimum "
            f"{MIN_ZONE_BOUNDARY_POINTS}); too little outline to "
            f"judge")
        return record

    distances = np.concatenate([sil._nearest(points_ref, points_cand),
                                sil._nearest(points_cand, points_ref)])
    scale = math.sqrt(float(np.count_nonzero(ref)))
    record.update({
        "boundary_mean_px": float(distances.mean()),
        "boundary_p95_px": _percentile(distances, 95.0),
        "boundary_max_px": float(distances.max()),
        "boundary_mean_norm": float(distances.mean()) / scale,
        "boundary_p95_norm": _percentile(distances, 95.0) / scale,
        "characteristic_length_px": scale,
        "confidence": Confidence.MEASURED.value,
    })

    ys, xs = np.nonzero(ref)
    centre = (float(ys.mean()), float(xs.mean()))
    profile_ref = sil.contour_samples(ref, contour_rays, centre)
    profile_cand = sil.contour_samples(cand, contour_rays, centre)
    blocked = (_ray_bins(ignore["mask"], contour_rays, centre)
               if ignore["kinds"]
               else np.zeros(contour_rays, dtype=bool))
    both = (~np.isnan(profile_ref) & ~np.isnan(profile_cand)
            & ~blocked)
    record["contour_rays_blocked_by_exclusion"] = int(blocked.sum())
    if int(both.sum()) < contour_rays // 4:
        record["contour_confidence"] = Confidence.UNKNOWN.value
        record["contour_reason"] = (
            f"only {int(both.sum())} of {contour_rays} rays are "
            f"usable on both sides and clear of the exclusion masks")
    else:
        deviation = np.abs(profile_ref[both] - profile_cand[both])
        signed = profile_cand[both] - profile_ref[both]
        record.update({
            "contour_rays_compared": int(both.sum()),
            "contour_mean_px": float(deviation.mean()),
            "contour_p95_px": _percentile(deviation, 95.0),
            "contour_max_px": float(deviation.max()),
            "contour_signed_mean_px": float(signed.mean()),
            "contour_confidence": Confidence.MEASURED.value,
        })
    return record


# --- regional boundary attribution -----------------------------------

#: The named arcs the brief calls out, each bound to the region whose
#: zone defines it. An arc is not a separate algorithm — it is the
#: region's own boundary evidence, named so a report can point at it.
CRITICAL_ARCS: dict = {
    "ear_outline": {
        "region": Region.EARS,
        "what": "the outer arc of both ears; the arc most corrupted "
                "by the gold hoops, so its exclusion coverage matters "
                "more than its number",
    },
    "jaw_line": {
        "region": Region.JAW,
        "what": "the lower lateral outline from the gonial corner "
                "forward",
    },
    "muzzle_profile": {
        "region": Region.MUZZLE,
        "what": "the muzzle's outline; in a FRONT view most of the "
                "muzzle is interior and this arc sees very little "
                "of it",
    },
    "chin": {
        "region": Region.CHIN,
        "what": "the chin arc. In a front view chin PROJECTION is "
                "invisible here — a receded chin leaves this arc "
                "untouched",
    },
    "head_neck_transition": {
        "region": Region.NECK,
        "what": "where the head outline meets the neck",
    },
}


def regional_silhouette(reference_mask, candidate_mask, *,
                        view: ViewId, metric_input,
                        candidate_region_masks,
                        reference_region_masks=None,
                        excluded=None, uncertain=None,
                        zone_fraction: float = DEFAULT_ZONE_FRACTION,
                        min_boundary_points: int =
                        MIN_ZONE_BOUNDARY_POINTS) -> dict:
    """Attribute outline disagreement to regions, honouring exclusion.

    The zone construction is AF-RC1's own `metrics.region_zones` — the
    union of the candidate's region mask and where the reference says
    the region ought to be, each dilated — so a grossly mislocated
    region is still measured in the place it should have been.

    The per-region normalisation is AF-RC1's too: a region's boundary
    error is divided by that REGION's characteristic length, not by
    the whole silhouette's. Without it a 5-pixel error on a
    1 200-pixel muzzle could never outrank the same 5 pixels on a
    21 000-pixel ear, and "the ears are wrong" becomes the answer to
    every question.

    What this adds over AF-RC1: boundary pixels lying in the excluded
    or uncertain masks, and the rim created by cutting them out, are
    dropped instead of being measured as anatomy.
    """
    view = ViewId(view)
    require_metric_input(metric_input, view)
    left = _as_bool(reference_mask, "reference mask")
    right = _as_bool(candidate_mask, "candidate mask", left.shape)
    ignore = ignore_mask(left.shape, excluded, uncertain)
    valid = ~ignore["mask"]
    ref = left & valid
    cand = right & valid
    rim = (sil.dilate(ignore["mask"], IGNORE_RIM_RADIUS)
           if ignore["kinds"] else None)

    frame_size = int(max(left.shape))
    zones = rc1_metrics.region_zones(
        {Region(k): _as_bool(m, f"candidate region mask {k}",
                             left.shape)
         for k, m in dict(candidate_region_masks).items()},
        frame_size=frame_size, zone_fraction=zone_fraction,
        target_masks=(
            {Region(k): _as_bool(m, f"reference region mask {k}",
                                 left.shape)
             for k, m in dict(reference_region_masks).items()}
            if reference_region_masks else None))

    points_ref = _filtered_boundary(ref, rim)
    points_cand = _filtered_boundary(cand, rim)

    regions: dict = {}
    for region in REGION_ORDER:
        key = region.value
        zone = zones.get(region)
        if zone is None:
            regions[key] = {
                "confidence": Confidence.UNKNOWN.value,
                "reason": "neither the candidate nor the reference "
                          "supplied a mask for this region",
            }
            continue
        area_ref = int(np.count_nonzero(ref & zone))
        area_cand = int(np.count_nonzero(cand & zone))
        entry = {
            "zone_area_px": int(np.count_nonzero(zone)),
            "reference_area_px": area_ref,
            "candidate_area_px": area_cand,
            "ignored_px_in_zone":
                int(np.count_nonzero(ignore["mask"] & zone)),
        }
        inside_ref = _points_in(points_ref, zone)
        inside_cand = _points_in(points_cand, zone)
        entry["boundary_points"] = {"reference": len(inside_ref),
                                    "candidate": len(inside_cand)}
        if (len(inside_ref) < min_boundary_points
                or len(inside_cand) < min_boundary_points
                or area_ref == 0):
            entry["confidence"] = Confidence.UNKNOWN.value
            entry["reason"] = (
                f"only {len(inside_ref)}/{len(inside_cand)} boundary "
                f"pixels survive inside the zone (minimum "
                f"{min_boundary_points}); too little evidence to "
                f"judge this region")
            regions[key] = entry
            continue
        entry["area_ratio"] = area_cand / area_ref
        entry["iou"] = sil.iou(ref & zone, cand & zone)
        scale = math.sqrt(float(area_ref))
        distances = np.concatenate([
            sil._nearest(inside_ref, points_cand),
            sil._nearest(inside_cand, points_ref),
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

    arcs = {}
    for name, spec in sorted(CRITICAL_ARCS.items()):
        entry = dict(regions.get(spec["region"].value, {}))
        entry["region"] = spec["region"].value
        entry["what"] = spec["what"]
        entry["evidence"] = "BOUNDARY_ONLY"
        arcs[name] = entry

    return {
        "family": "silhouette_regional",
        "algorithm": algorithm("reference_regional_silhouette",
                               "1.0.0", {
                                   "refmetrics": REFMETRICS_VERSION,
                                   "rc1_metrics":
                                       rc1_metrics.METRICS_VERSION,
                                   "silhouette_module":
                                       sil.SILHOUETTE_VERSION,
                                   "zone_fraction": zone_fraction,
                                   "min_boundary_points":
                                       min_boundary_points,
                                   "ignore_rim_radius":
                                       IGNORE_RIM_RADIUS,
                               }),
        "view": view.value,
        "input": metric_input,
        "frame_size": frame_size,
        "exclusion": {"kinds_applied": ignore["kinds"],
                      "ignored_px": ignore["ignored_px"]},
        "regions": regions,
        "critical_arcs": arcs,
        "measured_regions": sorted(
            k for k, e in regions.items()
            if e.get("confidence") == Confidence.MEASURED.value),
        "unknown_regions": sorted(
            k for k, e in regions.items()
            if e.get("confidence") == Confidence.UNKNOWN.value),
        "evidence_class": "BOUNDARY_ONLY",
        "cannot_detect": SILHOUETTE_BLINDNESS,
    }


def _points_in(points: np.ndarray, zone: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    ys = points[:, 0].astype(int)
    xs = points[:, 1].astype(int)
    return points[zone[ys, xs]]


# ---------------------------------------------------------------------
# Reference-grounded depth — only where a view actually shows it
# ---------------------------------------------------------------------

DEPTH_POLICY = {
    "candidate_vs_candidate": "factory.rc1.metrics.depth_metrics and "
                              "regional_depth_metrics are labelled "
                              "candidate-vs-candidate only. That "
                              "labelling is correct and is left "
                              "exactly as it is: a flat painting has "
                              "no depth map, so a depth-map "
                              "comparison against the reference does "
                              "not exist.",
    "reference_grounded": "reference depth evidence here is limited "
                          "to DIMENSIONLESS RATIOS read inside a view "
                          "that genuinely carries front-to-back "
                          "extent. Exact 3-D depth is never inferred "
                          "from one flat view.",
    "if_no_depth_view": "if no PROFILE or THREE_QUARTER view survived "
                        "camera calibration, the honest answer is "
                        "that reference depth is UNAVAILABLE.",
}


def reference_depth_evidence(reference_records, candidate_records, *,
                             view: ViewId, metric_input) -> dict:
    """Front-to-back ratios, but only from a view that shows depth.

    A FRONT view is refused outright rather than measured at low
    confidence: a frontal painting does not carry front-to-back
    extent at all, so a number taken from it would not be uncertain,
    it would be meaningless.
    """
    view = ViewId(view)
    require_metric_input(metric_input, view)
    role = rc1g_views.view_role(view)
    base = {
        "family": "reference_depth",
        "algorithm": algorithm("reference_depth_evidence", "1.0.0", {
            "refmetrics": REFMETRICS_VERSION,
            "ratios": sorted(DEPTH_RATIOS),
        }),
        "view": view.value,
        "view_role": role.value,
        "input": metric_input,
        "policy": DEPTH_POLICY,
    }
    if role not in DEPTH_CAPABLE_VIEWS:
        base.update({
            "available": False,
            "confidence": Confidence.UNKNOWN.value,
            "reason": (
                f"{view.value} is a {role.value} view and carries no "
                f"front-to-back extent. Reference depth needs a "
                f"PROFILE or THREE_QUARTER view; inferring 3-D depth "
                f"from one flat frontal painting is not a low-"
                f"confidence measurement, it is a category error."),
            "regions": {r.value: {"confidence":
                                  Confidence.UNKNOWN.value,
                                  "reason": "no depth-capable view"}
                        for r in REGION_ORDER},
        })
        return base

    ceiling = DEPTH_CAPABLE_VIEWS[role]
    comparison = ratio_agreement(reference_records, candidate_records,
                                 view=view, metric_input=metric_input,
                                 definitions=DEPTH_RATIOS)
    base.update({
        "available": bool(comparison["comparison"]["count_compared"]),
        "confidence_ceiling": ceiling.value,
        "comparison": comparison["comparison"],
        "reference": comparison["reference"],
        "candidate": comparison["candidate"],
        "regions": comparison["regions"],
        "origin": weakest_origin([Origin.REFERENCE_PIXEL,
                                  Origin.DERIVED]).value,
    })
    if not base["available"]:
        base["confidence"] = Confidence.UNKNOWN.value
        base["reason"] = ("the depth-carrying landmarks "
                          "(occiput.C, nose_tip.C, chin_front.C) were "
                          "not measurable on both sides in this view")
        return base
    # a THREE_QUARTER view is foreshortened by an unknown yaw, so its
    # depth ratios can never be better than ESTIMATED
    base["confidence"] = ceiling.value
    if ceiling is Confidence.ESTIMATED:
        base["note"] = ("a three-quarter view foreshortens the "
                        "front-to-back axis by an amount only the "
                        "camera fit knows; these ratios are "
                        "ESTIMATED, never MEASURED")
    for entry in base["regions"].values():
        if entry.get("confidence") == Confidence.MEASURED.value:
            entry["confidence"] = ceiling.value
    return base


# ---------------------------------------------------------------------
# What each view can and cannot see — the most useful output here
# ---------------------------------------------------------------------

#: A region's evidence class in a view.
SEES_INTERIOR = "INTERIOR"
SEES_BOUNDARY_ONLY = "BOUNDARY_ONLY"
SEES_NOTHING = "NONE"


def region_visibility(reference_records, candidate_records, *,
                      view: ViewId) -> dict:
    """Per region, what evidence this view actually carries.

    DERIVED from the landmark records supplied, not authored: a
    region has INTERIOR evidence when at least one landmark that is
    NOT silhouette-derivable is measurable on both sides, or when a
    ratio built only from such landmarks is. Otherwise the view sees
    the region's outline at best.

    This is the statement the gate after this one depends on. A
    region reported BOUNDARY_ONLY may still have a perfect silhouette
    and be completely wrong inside — that is precisely how the last
    two heads were rejected.
    """
    view = ViewId(view)
    pairs = paired_points(reference_records, candidate_records, view)
    measurable = set(pairs["names"])
    reference_ratios = ratio_values(reference_records, view)["values"]
    candidate_ratios = ratio_values(candidate_records, view)["values"]
    both_ratios = set(reference_ratios) & set(candidate_ratios)

    out: dict = {}
    for region in REGION_ORDER:
        key = region.value
        in_region = sorted(
            n for n in measurable if landmark_region(n) is region)
        interior = [n for n in in_region
                    if n not in SILHOUETTE_DERIVABLE]
        boundary = [n for n in in_region if n in SILHOUETTE_DERIVABLE]
        ratios = sorted(n for n in both_ratios
                        if RATIO_DEFINITIONS[n]["region"] is region)
        interior_ratios = [
            n for n in ratios
            if any(point not in SILHOUETTE_DERIVABLE
                   for role in ("numerator", "denominator")
                   for point in RATIO_DEFINITIONS[n][role][1:])]
        if interior or interior_ratios:
            sees = SEES_INTERIOR
            note = ("interior anatomy is measurable here through "
                    "landmarks and/or ratios")
        elif boundary or ratios:
            sees = SEES_BOUNDARY_ONLY
            note = ("only silhouette-derivable evidence survives "
                    "here. Outline agreement in this region is NOT "
                    "evidence that its interior is right.")
        else:
            sees = SEES_NOTHING
            note = "no landmark or ratio of this region survived here"
        out[key] = {
            "sees": sees,
            "interior_landmarks": interior,
            "boundary_landmarks": boundary,
            "ratios": ratios,
            "interior_ratios": sorted(interior_ratios),
            "note": note,
        }
    return {
        "algorithm": algorithm("region_visibility", "1.0.0",
                               {"refmetrics": REFMETRICS_VERSION}),
        "view": view.value,
        "view_role": rc1g_views.view_role(view).value,
        "regions": out,
        "interior_regions": sorted(
            k for k, e in out.items() if e["sees"] == SEES_INTERIOR),
        "boundary_only_regions": sorted(
            k for k, e in out.items()
            if e["sees"] == SEES_BOUNDARY_ONLY),
        "blind_regions": sorted(
            k for k, e in out.items() if e["sees"] == SEES_NOTHING),
        "rule": "a region with no interior evidence is reported "
                "UNKNOWN, never as agreeing",
    }


def region_evidence(*, visibility: dict, landmark_family: dict,
                    ratio_family: dict,
                    silhouette_regional: dict | None = None,
                    depth_family: dict | None = None) -> dict:
    """Resolve every region to the evidence that actually supports it.

    THE RULE, stated once and enforced here:

        a region with no interior evidence in this view is UNKNOWN.
        Its boundary numbers are still reported, under
        `boundary_only`, where they cannot be mistaken for agreement.

    No verdict, no PASS, no score. Nothing in AF-RC1G has a calibrated
    visual threshold yet, so this reports what was measured and how
    far it reaches, and leaves the judgement to the gate.
    """
    out: dict = {}
    for region in REGION_ORDER:
        key = region.value
        sight = visibility["regions"][key]
        landmark_entry = landmark_family.get("regions", {}).get(key,
                                                                {})
        ratio_entry = ratio_family.get("regions", {}).get(key, {})
        boundary_entry = ((silhouette_regional or {})
                          .get("regions", {}).get(key))
        depth_entry = ((depth_family or {})
                       .get("regions", {}).get(key))
        entry = {
            "sees": sight["sees"],
            "interior_landmarks": sight["interior_landmarks"],
            "interior_ratios": sight["interior_ratios"],
            "landmark": landmark_entry or None,
            "ratios": ratio_entry or None,
            "boundary_only": boundary_entry,
            "depth": depth_entry,
        }
        interior_measured = (
            (landmark_entry.get("confidence")
             == Confidence.MEASURED.value
             and landmark_entry.get("interior_landmarks"))
            or (ratio_entry.get("confidence")
                == Confidence.MEASURED.value
                and sight["interior_ratios"])
            or (depth_entry or {}).get("confidence") in
            (Confidence.MEASURED.value, Confidence.ESTIMATED.value))
        if interior_measured:
            entry["confidence"] = Confidence.MEASURED.value
            entry["evidence"] = "INTERIOR"
        else:
            entry["confidence"] = Confidence.UNKNOWN.value
            entry["evidence"] = ("BOUNDARY_ONLY" if boundary_entry
                                 else "NONE")
            entry["reason"] = (
                "this view carries no interior evidence for "
                f"{key}; its outline may agree perfectly and its "
                "interior still be wrong, so the region is UNKNOWN, "
                "not agreeing")
        out[key] = entry
    return {
        "algorithm": algorithm("region_evidence", "1.0.0",
                               {"refmetrics": REFMETRICS_VERSION}),
        "regions": out,
        "measured_regions": sorted(
            k for k, e in out.items()
            if e["confidence"] == Confidence.MEASURED.value),
        "unknown_regions": sorted(
            k for k, e in out.items()
            if e["confidence"] == Confidence.UNKNOWN.value),
        "rule": "no interior evidence => UNKNOWN, never PASS",
    }


# ---------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------


def compare_view(*, view: ViewId, metric_input, reference_landmarks,
                 candidate_landmarks, reference_mask=None,
                 candidate_mask=None, excluded=None, uncertain=None,
                 candidate_region_masks=None,
                 reference_region_masks=None, critical=(),
                 scale=None, contour_rays: int = 180) -> dict:
    """One view's complete reference comparison.

    Masks are optional: the landmark and ratio families are the
    primary tools and stand on their own. Silhouette families run only
    when both masks are supplied, and their absence is recorded rather
    than treated as agreement.

    The returned record carries a `digest` over everything except the
    digest field itself, so repeatability is checkable in one
    comparison.
    """
    view = ViewId(view)
    require_metric_input(metric_input, view)
    visibility = region_visibility(reference_landmarks,
                                   candidate_landmarks, view=view)
    landmark_family = landmark_agreement(
        reference_landmarks, candidate_landmarks, view=view,
        metric_input=metric_input, scale=scale, critical=critical)
    ratio_family = ratio_agreement(
        reference_landmarks, candidate_landmarks, view=view,
        metric_input=metric_input)
    mirror = mirror_check(reference_landmarks, candidate_landmarks,
                          view=view, metric_input=metric_input)
    depth_family = reference_depth_evidence(
        reference_landmarks, candidate_landmarks, view=view,
        metric_input=metric_input)

    silhouette_family = None
    regional = None
    if reference_mask is not None and candidate_mask is not None:
        silhouette_family = silhouette_agreement(
            reference_mask, candidate_mask, view=view,
            metric_input=metric_input, excluded=excluded,
            uncertain=uncertain, contour_rays=contour_rays)
        if candidate_region_masks:
            regional = regional_silhouette(
                reference_mask, candidate_mask, view=view,
                metric_input=metric_input,
                candidate_region_masks=candidate_region_masks,
                reference_region_masks=reference_region_masks,
                excluded=excluded, uncertain=uncertain)

    evidence = region_evidence(
        visibility=visibility, landmark_family=landmark_family,
        ratio_family=ratio_family, silhouette_regional=regional,
        depth_family=depth_family)

    record = {
        "refmetrics_version": REFMETRICS_VERSION,
        "algorithm": algorithm("compare_view", "1.0.0", {
            "refmetrics": REFMETRICS_VERSION,
            "rc1_metrics": rc1_metrics.METRICS_VERSION,
            "silhouette_module": sil.SILHOUETTE_VERSION,
        }),
        "view": view.value,
        "view_role": rc1g_views.view_role(view).value,
        "input": metric_input,
        "units": ISOTROPIC_UNITS,
        "visibility": visibility,
        "landmark": landmark_family,
        "ratios": ratio_family,
        "mirror_check": mirror,
        "reference_depth": depth_family,
        "silhouette": silhouette_family,
        "silhouette_regional": regional,
        "region_evidence": evidence,
        "aggregate": AGGREGATE_POLICY,
    }
    if silhouette_family is None:
        record["silhouette_absent_reason"] = (
            "no reference and/or candidate mask was supplied; the "
            "absence of a silhouette comparison is not agreement")
    record["digest"] = digest(record)
    return record


# ---------------------------------------------------------------------
# No hidden aggregate — provable, not promised
# ---------------------------------------------------------------------

AGGREGATE_POLICY = {
    "rule": "there is no blended similarity score and no PASS. A "
            "roll-up exists only through weighted_rollup, which "
            "refuses to run without a weighting the caller names and "
            "owns.",
    "why": "a blended number with an unstated weighting is "
           "indistinguishable from an authored gate, and hiding one "
           "inside the comparator is exactly the failure this engine "
           "exists to remove.",
}

#: Key names that would constitute a hidden aggregate. Checked
#: mechanically rather than asserted in a docstring.
FORBIDDEN_AGGREGATE_KEYS = frozenset({
    "score", "overall", "similarity", "total_score", "match_score",
    "aggregate_score", "fitness", "grade", "pass",
})


def audit_no_aggregate(record) -> list:
    """Paths in a result that would be a hidden aggregate or verdict.

    Returns [] for a clean record. Checks key NAMES and any value that
    is literally "PASS" — a comparator with no calibrated threshold
    must not be able to emit one.
    """
    found = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                where = f"{path}.{key}" if path else str(key)
                if str(key).lower() in FORBIDDEN_AGGREGATE_KEYS:
                    found.append(where)
                walk(value, where)
        elif isinstance(node, (list, tuple)):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]")
        elif isinstance(node, str) and node == "PASS":
            found.append(f"{path} == 'PASS'")

    walk(record, "")
    return sorted(found)


def weighted_rollup(regional_record, weighting, *,
                    metric: str = "boundary_mean_norm") -> dict:
    """Combine regional numbers — ONLY with an explicit weighting.

    Delegates to `factory.rc1.metrics.roll_up`, which refuses an empty
    weighting, so AF-RC1 and AF-RC1G cannot end up with two different
    notions of what a roll-up is allowed to be.
    """
    result = rc1_metrics.roll_up(regional_record, weighting,
                                 metric=metric)
    result["refmetrics"] = REFMETRICS_VERSION
    result["caller_named_weighting"] = True
    return result
