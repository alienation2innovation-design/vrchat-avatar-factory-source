"""AF-RC1G reference comparator — tests against SYNTHETIC fixtures.

Every fixture here is built in code. Nothing in this file reads the
concept sheet, the frozen landmark set, the reference masks or a
calibrated camera, because none of those exists yet — the sibling
lanes are producing them right now. The engine has to be provably
correct BEFORE the real data lands, or the first thing that data
meets is an untested instrument.

The synthetic head is a plausible near-frontal face laid out by hand
in crop-normalised coordinates, with the project's anatomical side
convention honoured: the character's LEFT (.L, +X) sits at the LARGER
u, i.e. on the VIEWER's right. Getting that backwards would make the
mirror test pass while asserting the wrong thing, so it is asserted
directly.

What each test is actually defending is written above it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from factory.rc1.contracts import Confidence, Region
from factory.rc1g import refmetrics as rm
from factory.rc1g import views as rc1g_views
from factory.rc1g.contracts import (
    RC1GError,
    SILHOUETTE_DERIVABLE,
    Side,
    ViewId,
    Visibility,
    landmark,
    metric_input,
    mirror_of,
    viewer_side_of,
)

FRONT = ViewId.SHEET_CLOSEUP
PROFILE = ViewId.SHEET_PROFILE
THREE_QUARTER = ViewId.SHEET_THREE_QUARTER


# ---------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------

#: A near-frontal synthetic head in crop-normalised (u, v).
#: u right, v DOWN. The character's left (.L) is at the larger u.
FRONT_POINTS: dict = {
    "crown.C": (0.500, 0.100),
    "forehead_centre.C": (0.500, 0.220),
    "skull_side.L": (0.740, 0.300),
    "skull_side.R": (0.260, 0.300),
    "brow_inner.L": (0.545, 0.330),
    "brow_inner.R": (0.455, 0.330),
    "brow_peak.L": (0.635, 0.300),
    "brow_peak.R": (0.365, 0.300),
    "canthus_inner.L": (0.555, 0.385),
    "canthus_inner.R": (0.445, 0.385),
    "canthus_outer.L": (0.665, 0.375),
    "canthus_outer.R": (0.335, 0.375),
    "eye_apex_upper.L": (0.610, 0.355),
    "eye_apex_upper.R": (0.390, 0.355),
    "eye_apex_lower.L": (0.610, 0.405),
    "eye_apex_lower.R": (0.390, 0.405),
    "eye_centre.L": (0.610, 0.380),
    "eye_centre.R": (0.390, 0.380),
    "nose_root.C": (0.500, 0.360),
    "nose_bridge.C": (0.500, 0.440),
    "nose_tip.C": (0.500, 0.520),
    "nose_side.L": (0.545, 0.515),
    "nose_side.R": (0.455, 0.515),
    "muzzle_side.L": (0.645, 0.545),
    "muzzle_side.R": (0.355, 0.545),
    "muzzle_upper.C": (0.500, 0.470),
    "muzzle_lower.C": (0.500, 0.630),
    "whisker_pad_centre.L": (0.600, 0.560),
    "whisker_pad_centre.R": (0.400, 0.560),
    "mouth_corner.L": (0.585, 0.600),
    "mouth_corner.R": (0.415, 0.600),
    "mouth_upper.C": (0.500, 0.585),
    "mouth_lower.C": (0.500, 0.615),
    "jaw_angle.L": (0.715, 0.545),
    "jaw_angle.R": (0.285, 0.545),
    "jaw_side.L": (0.695, 0.600),
    "jaw_side.R": (0.305, 0.600),
    "chin_bottom.C": (0.500, 0.720),
    "ear_tip.L": (0.860, 0.060),
    "ear_tip.R": (0.140, 0.060),
    "ear_root_front.L": (0.700, 0.220),
    "ear_root_front.R": (0.300, 0.220),
    "ear_root_rear.L": (0.780, 0.260),
    "ear_root_rear.R": (0.220, 0.260),
    "ear_side.L": (0.880, 0.180),
    "ear_side.R": (0.120, 0.180),
    "ear_inner.L": (0.780, 0.150),
    "ear_inner.R": (0.220, 0.150),
    "neck_junction.L": (0.660, 0.800),
    "neck_junction.R": (0.340, 0.800),
}

#: `occiput.C` and `chin_front.C` are profile-only. In a frontal view
#: they are genuinely OCCLUDED, and the fixture says so rather than
#: quietly omitting them — an occluded point and an unannotated point
#: are different facts.
FRONT_OCCLUDED = ("occiput.C", "chin_front.C")

#: The character's LEFT profile, facing the viewer's RIGHT. Only the
#: landmarks a profile actually carries. This is the only fixture with
#: front-to-back extent, which is the whole point of it.
PROFILE_POINTS: dict = {
    "crown.C": (0.480, 0.100),
    "forehead_centre.C": (0.620, 0.230),
    "occiput.C": (0.180, 0.330),
    "nose_root.C": (0.660, 0.350),
    "nose_bridge.C": (0.720, 0.440),
    "nose_tip.C": (0.780, 0.520),
    "muzzle_upper.C": (0.700, 0.470),
    "muzzle_lower.C": (0.720, 0.630),
    "mouth_upper.C": (0.735, 0.585),
    "mouth_lower.C": (0.730, 0.615),
    "chin_front.C": (0.700, 0.680),
    "chin_bottom.C": (0.660, 0.720),
    "ear_tip.L": (0.320, 0.060),
    "ear_root_front.L": (0.420, 0.220),
    "ear_root_rear.L": (0.300, 0.260),
    "ear_side.L": (0.360, 0.180),
    "ear_inner.L": (0.360, 0.150),
    "neck_junction.L": (0.400, 0.800),
}


def reference_set(points: dict, view: ViewId = FRONT,
                  occluded=()) -> list:
    """Reference annotations, built through the FROZEN contract."""
    records = [
        landmark(key, view, u=u, v=v,
                 method="synthetic fixture; hand-laid layout, not a "
                        "reading of any image")
        for key, (u, v) in sorted(points.items())
    ]
    records += [
        landmark(key, view, visibility=Visibility.OCCLUDED,
                 confidence=Confidence.UNKNOWN,
                 method="synthetic fixture; profile-only landmark, "
                        "not visible in this view")
        for key in sorted(occluded)
    ]
    return records


def candidate_set(points: dict, view: ViewId = FRONT) -> list:
    """Candidate projections, built through refmetrics' own builder."""
    return [
        rm.candidate_point(key, view, u=u, v=v,
                           method="synthetic fixture; stands in for a "
                                  "projection through a calibrated "
                                  "camera")
        for key, (u, v) in sorted(points.items())
    ]


def an_input(view: ViewId = FRONT, **overrides) -> dict:
    fields = {
        "camera_digest": "c" * 64,
        "landmarks_digest": "1" * 64,
        "mask_digest": "m" * 64,
        "render_digest": "r" * 64,
    }
    fields.update(overrides)
    return metric_input(view, **fields)


def translate(points: dict, du: float, dv: float) -> dict:
    return {k: (u + du, v + dv) for k, (u, v) in points.items()}


def scale_about(points: dict, factor: float, centre, keys=None
                ) -> dict:
    """Uniform scale about `centre`. Uniform in (u, v) IS uniform in
    isotropic space, because x = u * aspect is linear."""
    cu, cv = centre
    out = dict(points)
    for key in (points if keys is None else keys):
        u, v = points[key]
        out[key] = (cu + factor * (u - cu), cv + factor * (v - cv))
    return out


def swap_sides(points: dict) -> dict:
    """Mirror the SET: every .L value moves to its .R id and back.

    This is what a global anatomical-side error actually looks like —
    the coordinates are all still present and plausible, they are just
    attached to the wrong side.
    """
    out = {}
    for key, value in points.items():
        other = mirror_of(key)
        out[other if other is not None else key] = value
    return out


# --- masks -----------------------------------------------------------

FRAME = (120, 120)


def rect_mask(shape, r0, r1, c0, c1) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[r0:r1, c0:c1] = True
    return mask


def head_masks():
    """A rectangular 'head' with two 'ear' bumps, in one 200x200
    frame, plus the per-region masks that attribute error to them."""
    shape = (200, 200)
    cranium = rect_mask(shape, 60, 160, 60, 140)
    ear_l = rect_mask(shape, 30, 60, 120, 140)
    ear_r = rect_mask(shape, 30, 60, 60, 80)
    return shape, cranium, ear_l, ear_r


# ---------------------------------------------------------------------
# The side convention, asserted rather than assumed
# ---------------------------------------------------------------------


def test_fixture_honours_the_anatomical_side_convention():
    """If the fixture had .L on the viewer's left, every mirror and
    region test below would pass while asserting the wrong thing."""
    assert viewer_side_of(Side.LEFT, FRONT) == "viewer-right"
    for key, (u, _) in FRONT_POINTS.items():
        other = mirror_of(key)
        if other is None or key.endswith(".R"):
            continue
        assert u > FRONT_POINTS[other][0], (
            f"{key} (character's left) must sit at a LARGER u than "
            f"{other}; the character faces the viewer")


# ---------------------------------------------------------------------
# The crop-aspect trap
# ---------------------------------------------------------------------


def test_isotropic_conversion_undoes_the_crop_aspect():
    """`to_normalised` divides x by the crop WIDTH and y by the crop
    HEIGHT. The crops are not square, so a distance taken in raw
    (u, v) is stretched. Every measurement in this module goes through
    `to_isotropic` instead, and this is the proof it does something."""
    box = rc1g_views.view_crop(FRONT)
    assert box["width"] != box["height"], (
        "this test is only meaningful on a non-square crop")
    aspect = rm.view_aspect(FRONT)
    assert aspect == pytest.approx(box["width"] / box["height"])
    x, y = rm.to_isotropic(FRONT, 0.25, 0.25)
    assert x == pytest.approx(0.25 * aspect)
    assert y == pytest.approx(0.25)
    assert x != pytest.approx(y), (
        "an equal step in u and v is NOT an equal step in the image")


def test_horizontal_error_is_measured_in_true_image_units():
    """A purely horizontal displacement must be scaled by the crop
    aspect. Skipping that is a silent proportion error of about 8% on
    SHEET_CLOSEUP — small enough to look plausible, large enough to
    move a correction."""
    aspect = rm.view_aspect(FRONT)
    du = 0.01
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(translate(FRONT_POINTS, du, 0.0))
    result = rm.landmark_agreement(reference, candidate, view=FRONT,
                                   metric_input=an_input())
    scale = result["scale"]["value"]
    assert result["global"]["mean_norm"] == pytest.approx(
        du * aspect / scale)
    assert result["global"]["mean_norm"] != pytest.approx(du / scale)


# ---------------------------------------------------------------------
# Scale
# ---------------------------------------------------------------------


def test_scale_is_the_head_height_span_and_is_named():
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    record = rm.reference_scale(reference, FRONT)
    assert record["span"] == "head_height"
    assert record["landmarks"] == ["crown.C", "chin_bottom.C"]
    # crown and chin_bottom share a u, so the span is purely vertical
    assert record["value"] == pytest.approx(0.720 - 0.100)
    assert record["confidence"] == Confidence.MEASURED.value


def test_missing_scale_span_reports_unknown_and_never_invents_one():
    """A 'normalised' error divided by an invented scale is not
    comparable to anything, and would look like a small number."""
    thin = {k: v for k, v in FRONT_POINTS.items()
            if k in ("nose_tip.C", "nose_root.C")}
    record = rm.reference_scale(reference_set(thin), FRONT)
    assert record["value"] is None
    assert record["confidence"] == Confidence.UNKNOWN.value
    assert record["spans_tried"]

    result = rm.landmark_agreement(
        reference_set(thin), candidate_set(thin), view=FRONT,
        metric_input=an_input())
    assert result["confidence"] == Confidence.UNKNOWN.value
    assert all(entry["confidence"] == Confidence.UNKNOWN.value
               for entry in result["regions"].values())


# ---------------------------------------------------------------------
# LANDMARK — a known translation produces the predicted error
# ---------------------------------------------------------------------


def test_known_translation_produces_the_predicted_landmark_error():
    du, dv = 0.010, -0.004
    aspect = rm.view_aspect(FRONT)
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(translate(FRONT_POINTS, du, dv))
    result = rm.landmark_agreement(
        reference, candidate, view=FRONT, metric_input=an_input(),
        critical=("nose_tip.C", "chin_bottom.C"))

    scale = result["scale"]["value"]
    predicted = math.hypot(du * aspect, dv) / scale
    assert result["global"]["mean_norm"] == pytest.approx(predicted)
    assert result["global"]["p90_norm"] == pytest.approx(predicted)
    assert result["global"]["max_norm"] == pytest.approx(predicted)
    assert result["global"]["critical_max_norm"] == pytest.approx(
        predicted)
    assert result["count_compared"] == len(FRONT_POINTS)
    # the two profile-only landmarks are OCCLUDED here and must be
    # reported as unpaired, with a reason — never scored as agreement
    assert set(result["unpaired"]) == set(FRONT_OCCLUDED)
    for reason in result["unpaired"].values():
        assert "OCCLUDED" in reason


def test_a_perfect_candidate_scores_zero_and_no_pass():
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(FRONT_POINTS)
    result = rm.landmark_agreement(reference, candidate, view=FRONT,
                                   metric_input=an_input())
    assert result["global"]["max_norm"] == pytest.approx(0.0)
    assert rm.audit_no_aggregate(result) == []


def test_critical_landmark_that_cannot_be_measured_is_named():
    """A critical landmark that dropped out must be reported, not
    silently removed from the critical set."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(FRONT_POINTS)
    result = rm.landmark_agreement(
        reference, candidate, view=FRONT, metric_input=an_input(),
        critical=("nose_tip.C", "chin_front.C"))
    assert result["critical_unmeasurable"] == ["chin_front.C"]
    assert result["global"]["critical"] == ["nose_tip.C"]


# ---------------------------------------------------------------------
# RATIOS — a known uniform scale produces the predicted ratio error
# ---------------------------------------------------------------------


def test_a_uniform_scale_leaves_every_ratio_untouched():
    """Dimensionless ratios are the evidence that survives an
    imperfect camera. A camera fitted 12% too small is a camera
    error, not a head error, and the ratio family must say so."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    scaled = scale_about(FRONT_POINTS, 1.12, (0.5, 0.4))
    result = rm.ratio_agreement(reference, candidate_set(scaled),
                                view=FRONT, metric_input=an_input())
    compared = result["comparison"]["compared"]
    assert len(compared) >= 15
    for name, entry in compared.items():
        assert entry["relative_error"] == pytest.approx(0.0, abs=1e-9), (
            f"{name} moved under a uniform scale; the ratio family is "
            f"not scale invariant")

    # ... while the landmark family, which measures POSITION, does move
    landmarks = rm.landmark_agreement(reference, candidate_set(scaled),
                                      view=FRONT,
                                      metric_input=an_input())
    assert landmarks["global"]["mean_norm"] > 0.01


def test_a_known_feature_scale_produces_the_predicted_ratio_error():
    """Grow both eye apertures by exactly 20% about their own centres.
    The predicted answers are exact, not approximate:
      eye width / head width      +20%
      eye height / eye width       0% (shape is unchanged)
      intercanthal / head width   -20% (the inner corners moved out)
    """
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    grown = dict(FRONT_POINTS)
    for side in ("L", "R"):
        keys = [k for k in FRONT_POINTS
                if k.endswith(f".{side}")
                and rm.landmark_region(k) is Region.EYES]
        grown = scale_about(grown, 1.20,
                            FRONT_POINTS[f"eye_centre.{side}"],
                            keys=keys)
    result = rm.ratio_agreement(reference, candidate_set(grown),
                                view=FRONT, metric_input=an_input())
    compared = result["comparison"]["compared"]
    for side in ("l", "r"):
        assert compared[f"eye_width_over_head_width_{side}"][
            "relative_error"] == pytest.approx(0.20, abs=1e-9)
        assert compared[f"eye_height_over_eye_width_{side}"][
            "relative_error"] == pytest.approx(0.0, abs=1e-9)
    assert compared["eye_spacing_over_head_width"][
        "relative_error"] == pytest.approx(-0.20, abs=1e-9)
    # and it is attributed to the eyes, not smeared over the head
    assert result["regions"]["eyes"]["max_abs_relative_error"] == \
        pytest.approx(0.20, abs=1e-9)
    assert result["regions"]["cranium"][
        "max_abs_relative_error"] == pytest.approx(0.0, abs=1e-9)
    assert result["regions"]["ears"][
        "max_abs_relative_error"] == pytest.approx(0.0, abs=1e-9)


def test_a_ratio_needing_an_absent_landmark_is_unavailable_not_zero():
    thin = {k: v for k, v in FRONT_POINTS.items()
            if not k.startswith("muzzle_")}
    evaluated = rm.ratio_values(reference_set(thin), FRONT)
    assert "muzzle_width_over_head_width" in evaluated["unavailable"]
    assert "muzzle_width_over_head_width" not in evaluated["values"]
    assert "muzzle_side.L" in \
        evaluated["unavailable"]["muzzle_width_over_head_width"]


# ---------------------------------------------------------------------
# REGION ATTRIBUTION — the property AF-RC1 established, preserved
# ---------------------------------------------------------------------


def test_a_region_perturbation_raises_that_region_and_not_its_neighbours():
    """AF-RC1's dry run got a worst margin of 3.80x with the ears
    never falsely blamed. That property has to survive here, and the
    per-region normalisation by each region's OWN characteristic
    length is what makes it survive: without it the ears, much the
    largest region, become the answer to every question.

    Setup: a small global registration error on EVERY landmark, plus a
    real 0.02 displacement on the eyes alone.
    """
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    moved = translate(FRONT_POINTS, 0.0005, 0.0005)
    for key in FRONT_POINTS:
        if rm.landmark_region(key) is Region.EYES:
            u, v = moved[key]
            moved[key] = (u, v + 0.020)
    result = rm.landmark_agreement(reference, candidate_set(moved),
                                   view=FRONT,
                                   metric_input=an_input())
    errors = {key: entry["mean_norm"]
              for key, entry in result["regions"].items()
              if entry["confidence"] == Confidence.MEASURED.value}
    ranked = sorted(errors, key=lambda k: errors[k], reverse=True)

    assert ranked[0] == "eyes", f"blamed {ranked[0]}, not the eyes"
    margin = errors["eyes"] / errors[ranked[1]]
    assert margin >= 3.0, (
        f"only a {margin:.2f}x margin over {ranked[1]}; AF-RC1's "
        f"dry run held 3.80x and that must not regress")
    assert "ears" not in ranked[:2], (
        "the ears are the largest region and must not become the "
        "default culprit")
    # the eyes are normalised by their own extent, not the head's
    assert result["regions"]["eyes"]["normalisation"] == \
        "region_extent"


def test_a_single_landmark_region_falls_back_to_the_global_scale():
    """`chin` carries only `chin_bottom.C` in a frontal view, so it has
    no extent of its own. The fallback is stated in the output rather
    than left to be inferred from a suspiciously small number."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    result = rm.landmark_agreement(
        reference, candidate_set(translate(FRONT_POINTS, 0.001, 0.0)),
        view=FRONT, metric_input=an_input())
    chin = result["regions"]["chin"]
    assert chin["compared"] == ["chin_bottom.C"]
    assert chin["normalisation"] == "global_scale"
    assert chin["characteristic_length"] == pytest.approx(
        result["scale"]["value"])


def test_regional_silhouette_attributes_an_outline_defect_to_its_region():
    """The silhouette family's own attribution, with AF-RC1's zone
    construction and per-region normalisation reused directly."""
    shape, cranium, ear_l, ear_r = head_masks()
    reference = cranium | ear_l | ear_r
    taller_ear = rect_mask(shape, 20, 60, 120, 140)
    candidate = cranium | taller_ear | ear_r
    result = rm.regional_silhouette(
        reference, candidate, view=FRONT, metric_input=an_input(),
        candidate_region_masks={Region.CRANIUM: cranium,
                                Region.EARS: taller_ear | ear_r},
        reference_region_masks={Region.CRANIUM: cranium,
                                Region.EARS: ear_l | ear_r})
    ears = result["regions"]["ears"]
    skull = result["regions"]["cranium"]
    assert ears["confidence"] == Confidence.MEASURED.value
    assert skull["confidence"] == Confidence.MEASURED.value
    assert ears["boundary_mean_norm"] > skull["boundary_mean_norm"]
    assert skull["boundary_mean_norm"] == pytest.approx(0.0)
    assert ears["area_ratio"] > 1.0, "the ear grew; say which way"
    assert result["critical_arcs"]["ear_outline"]["evidence"] == \
        "BOUNDARY_ONLY"


# ---------------------------------------------------------------------
# SILHOUETTE — ideal case, and the exclusion masks
# ---------------------------------------------------------------------


def test_identical_masks_give_the_ideal_silhouette_result():
    mask = rect_mask(FRAME, 20, 100, 20, 100)
    result = rm.silhouette_agreement(mask, mask.copy(), view=FRONT,
                                     metric_input=an_input())
    assert result["confidence"] == Confidence.MEASURED.value
    assert result["iou"] == 1.0
    assert result["dice"] == 1.0
    assert result["boundary_mean_px"] == pytest.approx(0.0)
    assert result["boundary_max_px"] == pytest.approx(0.0)
    assert result["contour_mean_px"] == pytest.approx(0.0)
    assert result["contour_signed_mean_px"] == pytest.approx(0.0)


def test_excluded_pixels_are_genuinely_ignored():
    """A comparator that measures earrings will confidently demand the
    ears be reshaped. The difference here lies entirely under the
    exclusion mask, so the honest answer is 'no measurable
    disagreement' — and the control proves the difference was real."""
    reference = rect_mask(FRAME, 20, 100, 20, 100)
    candidate = reference.copy()
    candidate[30:40, 70:80] = False          # a real 100-px difference
    excluded = rect_mask(FRAME, 28, 42, 68, 82)

    control = rm.silhouette_agreement(reference, candidate,
                                      view=FRONT,
                                      metric_input=an_input())
    assert control["iou"] < 1.0
    assert control["boundary_mean_px"] > 0.0

    masked = rm.silhouette_agreement(reference, candidate, view=FRONT,
                                     metric_input=an_input(),
                                     excluded=excluded)
    assert masked["iou"] == 1.0
    assert masked["dice"] == 1.0
    assert masked["boundary_mean_px"] == pytest.approx(0.0)
    assert masked["boundary_max_px"] == pytest.approx(0.0)
    assert masked["exclusion"]["kinds_applied"] == ["excluded"]
    assert masked["exclusion"]["ignored_px"] == 14 * 14
    assert masked["exclusion"]["reference_subject_px_ignored"] > 0
    assert masked["contour_rays_blocked_by_exclusion"] > 0


def test_uncertain_pixels_are_ignored_the_same_way():
    reference = rect_mask(FRAME, 20, 100, 20, 100)
    candidate = reference.copy()
    candidate[30:40, 70:80] = False
    uncertain = rect_mask(FRAME, 28, 42, 68, 82)
    result = rm.silhouette_agreement(reference, candidate, view=FRONT,
                                     metric_input=an_input(),
                                     uncertain=uncertain)
    assert result["iou"] == 1.0
    assert result["exclusion"]["kinds_applied"] == ["uncertain"]


def test_the_cut_rim_is_not_measured_as_a_disagreement():
    """Subtracting an exclusion region leaves a rim of new boundary
    pixels. Counting it would mean measuring the shape of the earring
    after all, so the rim is dropped — and the numbers must be
    identical to the same pair with nothing to exclude."""
    reference = rect_mask(FRAME, 20, 100, 20, 100)
    candidate = reference.copy()
    excluded = rect_mask(FRAME, 30, 45, 70, 85)
    clean = rm.silhouette_agreement(reference, candidate, view=FRONT,
                                    metric_input=an_input())
    cut = rm.silhouette_agreement(reference, candidate, view=FRONT,
                                  metric_input=an_input(),
                                  excluded=excluded)
    assert cut["boundary_mean_px"] == pytest.approx(
        clean["boundary_mean_px"])
    assert cut["boundary_max_px"] == pytest.approx(
        clean["boundary_max_px"])
    assert cut["boundary_points"]["reference"] == \
        clean["boundary_points"]["reference"]


def test_a_silhouette_eaten_by_exclusion_reports_unknown():
    reference = rect_mask(FRAME, 20, 100, 20, 100)
    result = rm.silhouette_agreement(
        reference, reference.copy(), view=FRONT,
        metric_input=an_input(),
        excluded=rect_mask(FRAME, 0, 120, 0, 120))
    assert result["confidence"] == Confidence.UNKNOWN.value
    assert "no subject pixels" in result["reason"]


def test_masks_in_different_frames_are_refused():
    with pytest.raises(rm.RefMetricsError):
        rm.silhouette_agreement(rect_mask(FRAME, 10, 20, 10, 20),
                                rect_mask((60, 60), 10, 20, 10, 20),
                                view=FRONT, metric_input=an_input())


# ---------------------------------------------------------------------
# THE RULE: a silhouette never detects an interior feature
# ---------------------------------------------------------------------


def test_a_region_with_no_interior_evidence_reports_unknown_not_pass():
    """The load-bearing test of this lane.

    The candidate supplies ONLY silhouette-derivable landmarks and its
    mask agrees with the reference PERFECTLY. Every silhouette family
    correctly reports agreement. That is exactly the situation in
    which a receded chin, shrunken eyes and a swollen cranium are
    invisible — so no region may be reported as agreeing.
    """
    derivable = {k: v for k, v in FRONT_POINTS.items()
                 if k in SILHOUETTE_DERIVABLE}
    reference = reference_set(derivable, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(derivable)
    shape, cranium, ear_l, ear_r = head_masks()
    mask = cranium | ear_l | ear_r

    result = rm.compare_view(
        view=FRONT, metric_input=an_input(),
        reference_landmarks=reference, candidate_landmarks=candidate,
        reference_mask=mask, candidate_mask=mask.copy(),
        candidate_region_masks={Region.CRANIUM: cranium,
                                Region.EARS: ear_l | ear_r})

    # the outline agrees perfectly...
    assert result["silhouette"]["iou"] == 1.0
    assert result["silhouette"]["boundary_mean_px"] == \
        pytest.approx(0.0)
    # ...and not one region is therefore reported as agreeing
    evidence = result["region_evidence"]
    assert evidence["measured_regions"] == []
    assert len(evidence["unknown_regions"]) == 11
    for key, entry in evidence["regions"].items():
        assert entry["confidence"] == Confidence.UNKNOWN.value, key
        assert entry["evidence"] in ("BOUNDARY_ONLY", "NONE")
        assert entry["interior_landmarks"] == []
    assert result["visibility"]["interior_regions"] == []
    assert "cranium" in result["visibility"]["boundary_only_regions"]
    # and no PASS leaked in anywhere in the whole record
    assert rm.audit_no_aggregate(result) == []


def test_interior_evidence_upgrades_a_region_and_its_absence_does_not():
    """The same view, the same masks — the only change is whether the
    candidate carries the cranium's INTERIOR landmarks."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    full = rm.region_visibility(reference,
                               candidate_set(FRONT_POINTS),
                               view=FRONT)
    assert full["regions"]["cranium"]["sees"] == rm.SEES_INTERIOR
    assert "forehead_centre.C" in \
        full["regions"]["cranium"]["interior_landmarks"]

    blinded = {k: v for k, v in FRONT_POINTS.items()
               if k not in ("forehead_centre.C", "nose_root.C")}
    thin = rm.region_visibility(reference, candidate_set(blinded),
                                view=FRONT)
    assert thin["regions"]["cranium"]["sees"] == rm.SEES_BOUNDARY_ONLY
    assert thin["regions"]["cranium"]["interior_landmarks"] == []
    assert thin["regions"]["cranium"]["interior_ratios"] == []
    assert "NOT evidence" in thin["regions"]["cranium"]["note"]


def test_the_module_states_where_the_comparator_is_blind():
    """The most useful thing this lane writes: which regions each view
    can and cannot see."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    report = rm.region_visibility(reference,
                                  candidate_set(FRONT_POINTS),
                                  view=FRONT)
    covered = (set(report["interior_regions"])
               | set(report["boundary_only_regions"])
               | set(report["blind_regions"]))
    assert covered == {r.value for r in Region}
    assert report["view_role"] == "front"


# ---------------------------------------------------------------------
# DEPTH — reference-grounded only where a view actually shows it
# ---------------------------------------------------------------------


def test_a_front_view_is_refused_reference_depth_outright():
    """Not measured at low confidence — refused. A frontal painting
    carries no front-to-back extent at all, so a number taken from it
    would not be uncertain, it would be meaningless."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    result = rm.reference_depth_evidence(
        reference, candidate_set(FRONT_POINTS), view=FRONT,
        metric_input=an_input())
    assert result["available"] is False
    assert result["confidence"] == Confidence.UNKNOWN.value
    assert "category error" in result["reason"]
    assert all(entry["confidence"] == Confidence.UNKNOWN.value
               for entry in result["regions"].values())


def test_a_profile_view_supplies_depth_ratios_at_measured_confidence():
    reference = reference_set(PROFILE_POINTS, view=PROFILE)
    shrunk = dict(PROFILE_POINTS)
    # pull the chin back by 0.05 of the crop width: invisible in front,
    # obvious here
    u, v = shrunk["chin_front.C"]
    shrunk["chin_front.C"] = (u - 0.05, v)
    result = rm.reference_depth_evidence(
        reference, candidate_set(shrunk, PROFILE), view=PROFILE,
        metric_input=an_input(PROFILE))
    assert result["available"] is True
    assert result["confidence"] == Confidence.MEASURED.value
    compared = result["comparison"]["compared"]
    assert compared["chin_projection_over_skull_depth"][
        "relative_error"] < 0.0, "a receded chin must read as receded"
    assert compared["skull_depth_over_head_height"][
        "relative_error"] == pytest.approx(0.0, abs=1e-12)
    assert result["regions"]["chin"]["confidence"] == \
        Confidence.MEASURED.value


def test_a_three_quarter_view_can_never_exceed_estimated_confidence():
    """Foreshortened by an amount only the camera fit knows."""
    reference = reference_set(PROFILE_POINTS, view=THREE_QUARTER)
    result = rm.reference_depth_evidence(
        reference, candidate_set(PROFILE_POINTS, THREE_QUARTER),
        view=THREE_QUARTER, metric_input=an_input(THREE_QUARTER))
    assert result["available"] is True
    assert result["confidence"] == Confidence.ESTIMATED.value
    assert result["confidence_ceiling"] == Confidence.ESTIMATED.value
    for entry in result["regions"].values():
        assert entry["confidence"] != Confidence.MEASURED.value


def test_af_rc1_depth_metrics_keep_their_candidate_only_labelling():
    """This lane may not quietly repurpose AF-RC1's depth family as
    reference agreement."""
    from factory.rc1 import metrics as rc1_metrics
    depth = np.full((16, 16), 0.5)
    record = rc1_metrics.depth_metrics(depth, depth.copy(), scale=1.0)
    assert record["comparison"] == ("candidate-vs-candidate only; "
                                    "depth is not reference agreement")
    assert "flat painting has no depth" in \
        rm.DEPTH_POLICY["candidate_vs_candidate"]


# ---------------------------------------------------------------------
# THE MIRROR TRAP
# ---------------------------------------------------------------------


def test_a_globally_mirrored_candidate_is_detected():
    """A mirrored correction still 'improves' a symmetric metric, so
    it will not announce itself. It has to be tested for."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    mirrored = candidate_set(swap_sides(FRONT_POINTS))
    result = rm.mirror_check(reference, mirrored, view=FRONT,
                             metric_input=an_input())
    assert result["verdict"] == "SUSPECTED_MIRROR"
    assert result["swapped_mean"] == pytest.approx(0.0)
    assert result["straight_mean"] > 0.0


def test_a_correctly_sided_candidate_is_not_flagged():
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    nudged = candidate_set(translate(FRONT_POINTS, 0.002, 0.001))
    result = rm.mirror_check(reference, nudged, view=FRONT,
                             metric_input=an_input())
    assert result["verdict"] == "NO_MIRROR_DETECTED"


def test_a_one_sided_view_reports_the_mirror_test_as_undetectable():
    """A profile carries one side only. 'I cannot test for it' is not
    'there is no mirror'."""
    reference = reference_set(PROFILE_POINTS, view=PROFILE)
    result = rm.mirror_check(reference,
                             candidate_set(PROFILE_POINTS, PROFILE),
                             view=PROFILE,
                             metric_input=an_input(PROFILE))
    assert result["verdict"] == "UNDETECTABLE"
    assert result["confidence"] == Confidence.UNKNOWN.value


# ---------------------------------------------------------------------
# EVIDENCE BINDING — an incomplete metric_input is refused
# ---------------------------------------------------------------------


def test_an_incomplete_metric_input_is_refused_by_the_contract():
    with pytest.raises(RC1GError):
        metric_input(FRONT, camera_digest="", landmarks_digest="l",
                     mask_digest="m", render_digest="r")


@pytest.mark.parametrize("field", sorted(
    ["camera_digest", "landmarks_digest", "mask_digest",
     "render_digest", "digest"]))
def test_every_metric_refuses_an_input_missing_any_field(field):
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(FRONT_POINTS)
    broken = dict(an_input())
    broken.pop(field)
    for call in (
        lambda: rm.landmark_agreement(reference, candidate,
                                      view=FRONT,
                                      metric_input=broken),
        lambda: rm.ratio_agreement(reference, candidate, view=FRONT,
                                   metric_input=broken),
        lambda: rm.mirror_check(reference, candidate, view=FRONT,
                                metric_input=broken),
        lambda: rm.reference_depth_evidence(reference, candidate,
                                            view=FRONT,
                                            metric_input=broken),
        lambda: rm.silhouette_agreement(
            rect_mask(FRAME, 10, 30, 10, 30),
            rect_mask(FRAME, 10, 30, 10, 30), view=FRONT,
            metric_input=broken),
    ):
        with pytest.raises(RC1GError):
            call()


def test_a_metric_input_naming_another_view_is_refused():
    """Clean-looking numbers about the wrong picture is the failure
    mode this whole gate exists to catch."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    with pytest.raises(RC1GError, match="names view"):
        rm.landmark_agreement(reference, candidate_set(FRONT_POINTS),
                              view=FRONT,
                              metric_input=an_input(PROFILE))


def test_a_landmark_recorded_in_another_view_is_refused():
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(FRONT_POINTS, PROFILE)
    with pytest.raises(rm.RefMetricsError, match="meaningless"):
        rm.paired_points(reference, candidate, FRONT)


def test_a_duplicated_landmark_is_refused():
    records = candidate_set(FRONT_POINTS)
    with pytest.raises(rm.RefMetricsError, match="twice"):
        rm.paired_points(reference_set(FRONT_POINTS),
                         records + [records[0]], FRONT)


def test_a_candidate_point_outside_the_frame_is_measured_not_dropped():
    """A projection that lands outside the crop is a real
    disagreement. The frozen `landmark()` rightly refuses it as an
    ANNOTATION; a projection is a different object and says so."""
    record = rm.candidate_point("ear_tip.L", FRONT, u=1.20, v=-0.05,
                                method="synthetic")
    assert record["in_frame"] is False
    assert record["u"] == 1.20
    assert record["source"] == "PROJECTION"
    with pytest.raises(RC1GError):
        landmark("ear_tip.L", FRONT, u=1.20, v=-0.05, method="x")


def test_a_non_finite_projection_is_refused():
    with pytest.raises(rm.RefMetricsError, match="non-finite"):
        rm.candidate_point("nose_tip.C", FRONT, u=float("nan"),
                           v=0.5, method="synthetic")


def test_a_landmark_outside_the_vocabulary_is_refused():
    with pytest.raises(RC1GError):
        rm.candidate_point("third_eye.C", FRONT, u=0.5, v=0.5,
                           method="synthetic")


# ---------------------------------------------------------------------
# REPEATABILITY
# ---------------------------------------------------------------------


def full_comparison(*, du: float = 0.0) -> dict:
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(translate(FRONT_POINTS, du, 0.0))
    shape, cranium, ear_l, ear_r = head_masks()
    mask = cranium | ear_l | ear_r
    shifted = np.zeros(shape, dtype=bool)
    shifted[:, 2:] = mask[:, :-2] if du else mask[:, 2:]
    return rm.compare_view(
        view=FRONT, metric_input=an_input(),
        reference_landmarks=reference, candidate_landmarks=candidate,
        reference_mask=mask, candidate_mask=shifted,
        excluded=rect_mask(shape, 30, 45, 120, 140),
        candidate_region_masks={Region.CRANIUM: cranium,
                                Region.EARS: ear_l | ear_r},
        reference_region_masks={Region.CRANIUM: cranium,
                                Region.EARS: ear_l | ear_r},
        critical=("nose_tip.C", "chin_bottom.C"))


#: The digest `full_comparison(du=0.004)` produced on CPython 3.12.10
#: with numpy at its pinned 2.2.6. Pinned rather than merely
#: self-consistent so that the determinism claim survives a fresh
#: interpreter, a different machine and a numpy bump: two runs of an
#: unstable function agreeing with EACH OTHER proves nothing if both
#: drifted together. If this test fails, the comparator's arithmetic
#: moved, and every earlier "improvement" measured with it is
#: unfalsifiable until it is explained.
PINNED_COMPARISON_DIGEST = (
    "b16bad9b743dba215eacc6663d9edc386b7027816ecab33751dc82c9e3ea023d")


def test_the_comparison_digest_is_pinned_across_interpreters():
    assert full_comparison(du=0.004)["digest"] == \
        PINNED_COMPARISON_DIGEST


def test_identical_inputs_give_an_identical_digest():
    first = full_comparison(du=0.004)
    second = full_comparison(du=0.004)
    assert first["digest"] == second["digest"]
    assert len(first["digest"]) == 64


def test_a_different_candidate_gives_a_different_digest():
    """Repeatability is only worth anything if the digest is also
    SENSITIVE — a constant would repeat perfectly too."""
    assert full_comparison(du=0.004)["digest"] != \
        full_comparison(du=0.006)["digest"]


def test_the_digest_covers_the_evidence_the_comparison_names():
    """Change only the camera the render was made with and the digest
    must move: a measurement bound to different evidence is a
    different measurement."""
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    candidate = candidate_set(FRONT_POINTS)
    kwargs = dict(view=FRONT, reference_landmarks=reference,
                  candidate_landmarks=candidate)
    first = rm.compare_view(metric_input=an_input(), **kwargs)
    second = rm.compare_view(
        metric_input=an_input(camera_digest="d" * 64), **kwargs)
    assert first["digest"] != second["digest"]


# ---------------------------------------------------------------------
# NO HIDDEN AGGREGATE
# ---------------------------------------------------------------------


def test_no_aggregate_score_appears_without_a_caller_weighting():
    result = full_comparison(du=0.004)
    assert rm.audit_no_aggregate(result) == []
    assert "aggregate" in result
    assert "no blended similarity score" in result["aggregate"]["rule"]


def test_a_roll_up_refuses_to_run_without_an_explicit_weighting():
    result = full_comparison(du=0.004)
    regional = result["silhouette_regional"]
    with pytest.raises(Exception, match="explicit"):
        rm.weighted_rollup(regional, {})
    with pytest.raises(Exception, match="explicit"):
        rm.weighted_rollup(regional, None)


def test_a_roll_up_works_when_the_caller_names_and_owns_the_weighting():
    result = full_comparison(du=0.004)
    rolled = rm.weighted_rollup(result["silhouette_regional"],
                               {Region.CRANIUM: 1.0, Region.EARS: 2.0})
    assert rolled["caller_supplied_weighting"] is True
    assert rolled["caller_named_weighting"] is True
    assert rolled["metric"] == "boundary_mean_norm"
    assert rolled["weight_used"] > 0.0


def test_the_audit_actually_catches_a_planted_aggregate():
    """A guard nobody has seen fail is not a guard."""
    assert rm.audit_no_aggregate({"a": {"score": 0.97}}) == ["a.score"]
    assert rm.audit_no_aggregate(
        {"regions": [{"verdict": "PASS"}]}) == \
        ["regions[0].verdict == 'PASS'"]


# ---------------------------------------------------------------------
# The whole-view record
# ---------------------------------------------------------------------


def test_compare_view_reports_every_family_and_names_its_evidence():
    result = full_comparison(du=0.004)
    for family in ("visibility", "landmark", "ratios", "mirror_check",
                   "reference_depth", "silhouette",
                   "silhouette_regional", "region_evidence"):
        assert result[family] is not None, family
    for family in ("landmark", "ratios", "mirror_check",
                   "reference_depth", "silhouette",
                   "silhouette_regional"):
        assert result[family]["input"]["digest"], family
        assert result[family]["view"] == FRONT.value
    assert result["refmetrics_version"] == rm.REFMETRICS_VERSION
    assert result["units"] == rm.ISOTROPIC_UNITS


def test_a_missing_mask_is_recorded_as_absence_not_as_agreement():
    reference = reference_set(FRONT_POINTS, occluded=FRONT_OCCLUDED)
    result = rm.compare_view(
        view=FRONT, metric_input=an_input(),
        reference_landmarks=reference,
        candidate_landmarks=candidate_set(FRONT_POINTS))
    assert result["silhouette"] is None
    assert "is not agreement" in result["silhouette_absent_reason"]


def test_every_threshold_this_module_introduces_is_experimental():
    """No production visual threshold exists yet, and none may be
    invented here."""
    assert rm.EXPERIMENTAL_PARAMETERS
    for name, entry in rm.EXPERIMENTAL_PARAMETERS.items():
        assert entry["state"] == "EXPERIMENTAL", name
        assert entry["evidence_needed"].strip(), name
