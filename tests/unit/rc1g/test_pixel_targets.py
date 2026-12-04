"""AF-RC1G WAVE B2 — tests for reference-pixel targets.

What these assert, in one sentence each:

  * a pixel value and an anatomy prior can sit side by side and stay
    told apart, and the prior is never written over or copied into a
    hole;
  * a millimetre is never mistaken for a pixel, and a conversion
    without a camera is refused rather than guessed;
  * the three-quarter view is reported in full and is authoritative
    nowhere;
  * an occluded dependency comes back UNKNOWN with the occluder named,
    and no skull-width target appears behind the ears;
  * two views that disagree stay disagreeing.

The interesting cases are the refusals, so most of these tests are
about what the module declines to produce.
"""

from __future__ import annotations

import copy
import math

import pytest

from factory.rc1.contracts import (
    Basis,
    BasisError,
    Confidence,
    Region,
    REGION_ORDER,
    ViewRole,
    canonical_json,
    require_comparable,
)
from factory.rc1 import camera as rc1_camera
from factory.rc1g import pixel_targets as pt
from factory.rc1g import refmetrics
from factory.rc1g.contracts import (
    CameraStatus,
    Origin,
    ViewId,
    VIEW_ORDER,
    weakest_origin,
)


# ---------------------------------------------------------------------
# Fixtures — the real committed evidence, built once
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def spec():
    return pt.build_pixel_targets()


@pytest.fixture(scope="module")
def by_name(spec):
    index = {}
    for record in spec["targets"]:
        index.setdefault(record["name"], {})[record["view_id"]] = record
    return index


def _rollup(spec, quantity, side="C"):
    for entry in spec["cross_view"]:
        if entry["quantity"] == quantity and entry["side"] == side:
            return entry
    raise AssertionError(f"no cross-view entry for {quantity}/{side}")


# ---------------------------------------------------------------------
# 1 — Every target is traceable
# ---------------------------------------------------------------------


def test_every_target_carries_origin_view_and_provenance(spec):
    assert spec["targets"], "the spec produced no targets at all"
    for record in spec["targets"]:
        assert record["origin"] in {o.value for o in Origin}
        assert record["view_id"] in {v.value for v in VIEW_ORDER}
        assert record["view"] in {r.value for r in ViewRole}
        assert record["provenance"].strip()
        assert record["source"].strip()
        assert record["region"] in {r.value for r in REGION_ORDER}
        assert record["authority"] in {a.value for a in pt.Authority}
        assert record["plane"] in {p.value for p in pt.Plane}
        assert isinstance(record["gate_eligible"], bool)
        assert record["rests_on"], (
            f"{record['name']} names no evidence it rests on")


def test_every_target_names_its_camera_and_that_camera_s_status(spec):
    frozen = {block["camera_digest"] for block in
              spec["views"].values()}
    for record in spec["targets"]:
        assert record["camera_digest"] in frozen
        assert record["camera_status"] == \
            CameraStatus.LOW_CONFIDENCE.value


def test_no_target_was_derived_through_the_rejected_wave_b_cameras(spec):
    rejected = spec["inputs"]["rejected_wave_b_cameras"]
    assert rejected["used_here"] is False
    assert "REJECTED" in rejected["status"]


def test_the_sheet_is_verified_before_a_pixel_is_read(spec):
    from factory.rc1g import views as rc1g_views
    assert spec["sheet"]["sha256"] == rc1g_views.SHEET_SHA256


# ---------------------------------------------------------------------
# 2 — Pixel and prior coexist, and the prior is never overwritten
# ---------------------------------------------------------------------


def test_a_pixel_target_and_its_prior_coexist_and_are_distinguishable(
        spec):
    ears = pt.targets_for_region(spec, Region.EARS)
    paired = [r for r in ears
              if r["name"] == "ear_h_over_w" and r["value"] is not None]
    assert paired, "no measured ear_h_over_w to compare against"
    for record in paired:
        prior = record["anatomy_prior"]
        assert record["origin"] == Origin.REFERENCE_PIXEL.value
        assert prior["origin"] == Origin.ANATOMY_PRIOR.value
        assert prior["low"] < prior["high"]
        # the pixel value is a POINT and the prior is a BAND; they are
        # not merged into one number anywhere
        assert "low" not in record and "high" not in record
        assert record["value"] != prior["low"]


def test_the_prior_is_reported_beside_every_linked_quantity(spec):
    for pixel_name, (prior_name, _) in pt.PRIOR_LINKS.items():
        assert pt.prior_band(prior_name) is not None, (
            f"{pixel_name} links to {prior_name}, which is not an "
            f"anatomy prior at all")


def test_a_prior_is_never_overwritten_by_a_pixel_value(spec):
    """`targets_for_region` attaches the prior; it must attach the
    contract's band, not the measured number dressed as one."""
    before = {name: pt.prior_band(name)
              for name in {p for p, _ in pt.PRIOR_LINKS.values()}}
    for region in REGION_ORDER:
        pt.targets_for_region(spec, region)
    after = {name: pt.prior_band(name) for name in before}
    assert after == before
    for region in REGION_ORDER:
        for record in pt.targets_for_region(spec, region):
            prior = record.get("anatomy_prior")
            if prior is None:
                continue
            reference = before[prior["name"]]
            assert prior["low"] == reference["low"]
            assert prior["high"] == reference["high"]
            assert prior["origin"] == Origin.ANATOMY_PRIOR.value


def test_an_unknown_pixel_value_is_never_backfilled_from_the_prior(
        spec):
    unknown = [r for r in spec["targets"] if r["value"] is None]
    assert unknown, "expected UNKNOWNs; this reference is full of them"
    for record in unknown:
        assert record["confidence"] == Confidence.UNKNOWN.value
        assert record["value"] is None
        assert record["blocked_by"] or record["unknown_reason"]
        assert record["gate_eligible"] is False


def test_the_priors_the_reference_cannot_supply_are_named_not_dropped(
        spec):
    cannot = spec["prior_quantities_reference_cannot_supply"]
    for name in ("face_width_mm", "jaw_width_mm", "cheek_to_jaw_ratio",
                 "muzzle_width_mm", "chin_projection_mm",
                 "rear_front_ratio"):
        assert name in cannot, (
            f"{name} silently vanished; a quantity that drops out of "
            f"the spec drops out of every error map")
        assert cannot[name]["why"].strip()


def test_cheek_to_jaw_ratio_is_unknown_rather_than_tautologous(spec):
    """jaw_side is the only lateral jaw landmark in the reference.
    Using it as both the cheek and the jaw width would return exactly
    1.000 for any head ever built."""
    reason = spec["prior_quantities_reference_cannot_supply"][
        "cheek_to_jaw_ratio"]["why"]
    assert "1.000" in reason
    assert not any(r["name"] == "cheek_to_jaw_ratio"
                   for r in spec["targets"])


# ---------------------------------------------------------------------
# 3 — weakest_origin, and the image/world firewall
# ---------------------------------------------------------------------


def test_weakest_origin_governs_a_derived_value(spec):
    assert weakest_origin(
        [Origin.REFERENCE_PIXEL, Origin.DERIVED]) is Origin.DERIVED
    assert weakest_origin(
        [Origin.REFERENCE_PIXEL, Origin.ANATOMY_PRIOR]) \
        is Origin.ANATOMY_PRIOR
    assert weakest_origin(
        [Origin.REFERENCE_PIXEL]) is Origin.REFERENCE_PIXEL


def test_a_millimetre_through_a_low_confidence_camera_is_derived(spec):
    world = [r for r in spec["targets"]
             if r["basis"] == Basis.WORLD_M.value
             and r["value"] is not None]
    assert world, "no world-unit targets were produced at all"
    for record in world:
        assert record["origin"] == Origin.DERIVED.value
        assert record["gate_eligible"] is False
        assert any("origin is DERIVED" in why for why
                   in record["not_gate_eligible_because"])


def test_a_dimensionless_ratio_keeps_reference_pixel_origin(spec):
    ratios = [r for r in spec["targets"]
              if r["basis"] == Basis.RATIO.value
              and r["value"] is not None]
    assert ratios
    assert all(r["origin"] == Origin.REFERENCE_PIXEL.value
               for r in ratios)


def test_an_image_to_world_conversion_without_a_camera_is_refused():
    with pytest.raises(BasisError):
        pt.image_to_world_m(0.5, None, ViewId.SHEET_FRONT)
    with pytest.raises(BasisError):
        pt.image_to_world_m(0.5, {}, ViewId.SHEET_FRONT)
    with pytest.raises(BasisError):
        pt.image_to_world_m(0.5, {"subject_scale": 0.0},
                            ViewId.SHEET_FRONT)
    with pytest.raises(BasisError):
        pt.image_to_world_m(0.5, {"subject_scale": float("nan")},
                            ViewId.SHEET_FRONT)


def test_image_to_world_inverts_the_camera_rather_than_repeating_it():
    """The unit direction, proved against the projection itself.

    `rc1.camera.project` uses `subject_scale` as NORMALISED IMAGE UNITS
    PER WORLD METRE, so recovering metres DIVIDES. Projecting a known
    world separation and converting the resulting image length back
    must return the separation it started from; multiplying instead
    would return it scaled by `subject_scale**2`.
    """
    view = ViewId.SHEET_FRONT
    scale = 2.5
    cam = rc1_camera.camera(ViewRole.FRONT, yaw_deg=0.0,
                            pitch_deg=0.0, roll_deg=0.0,
                            subject_scale=scale)
    right, _, _ = rc1_camera.basis(0.0, 0.0, 0.0)
    separation = 0.2
    points = [[0.0, 0.0, 0.0], [c * separation for c in right]]
    projected = rc1_camera.project(cam, points)
    square = math.hypot(projected[1][0] - projected[0][0],
                        projected[1][1] - projected[0][1])
    assert square == pytest.approx(scale * separation)
    # the module measures in refmetrics isotropic (crop-height) units
    isotropic = square * refmetrics.view_aspect(view)
    assert pt.image_to_world_m(isotropic, cam, view) == \
        pytest.approx(separation)


def test_the_basis_firewall_still_refuses_an_image_world_mix(spec):
    world = next(r for r in spec["targets"]
                 if r["basis"] == Basis.WORLD_M.value)
    ratio = next(r for r in spec["targets"]
                 if r["basis"] == Basis.RATIO.value)
    with pytest.raises(BasisError):
        require_comparable(Basis.IMAGE_NORM, Basis(world["basis"]),
                           "differencing a pixel target")
    with pytest.raises(BasisError):
        require_comparable(Basis(ratio["basis"]),
                           Basis(world["basis"]),
                           "differencing a ratio against a length")


def test_two_views_mm_conversions_are_never_compared(spec):
    """WAVE-B2-DESIGN 4.5: only dimensionless ratios cross a view
    boundary."""
    for entry in spec["cross_view"]:
        if entry["basis"] == Basis.RATIO.value:
            continue
        measured = [v for v in entry["per_view"].values()
                    if v is not None]
        if len(measured) > 1:
            assert entry["consensus"] == \
                pt.Consensus.NOT_CROSS_VIEW_COMPARABLE.value
            assert "4.5" in entry["why"]


# ---------------------------------------------------------------------
# 4 — The three-quarter restriction
# ---------------------------------------------------------------------


def test_three_quarter_is_restricted_for_every_region_without_exception():
    for region in REGION_ORDER:
        assert pt.authority_of(ViewId.SHEET_THREE_QUARTER, region) \
            is pt.Authority.RESTRICTED_DIAGNOSTIC
    assert not pt.AUTHORITY_GRANT[ViewId.SHEET_THREE_QUARTER]


def test_no_three_quarter_target_is_ever_gate_eligible(spec):
    restricted = [r for r in spec["targets"]
                  if r["view_id"] == ViewId.SHEET_THREE_QUARTER.value]
    assert restricted
    assert all(r["gate_eligible"] is False for r in restricted)
    assert all(r["authority"] ==
               pt.Authority.RESTRICTED_DIAGNOSTIC.value
               for r in restricted)


def test_three_quarter_values_are_still_reported_in_full(spec):
    """Suppressing them would hide evidence; promoting them would defy
    the gate."""
    measured = [r for r in spec["targets"]
                if r["view_id"] == ViewId.SHEET_THREE_QUARTER.value
                and r["value"] is not None]
    assert len(measured) > 10, (
        "the restricted view was silenced, not restricted")


def test_three_quarter_contributes_zero_weight_to_any_consensus(spec):
    for entry in spec["cross_view"]:
        contributors = entry.get("contributors") or []
        assert ViewId.SHEET_THREE_QUARTER.value not in {
            c["view"] for c in contributors}
        assert entry.get("sourced_from") != \
            ViewId.SHEET_THREE_QUARTER.value


def test_three_quarter_can_neither_create_nor_resolve_a_conflict(spec):
    """A quantity only the restricted view could measure is
    RESTRICTED_ONLY: it is information, never a target."""
    only_restricted = [
        entry for entry in spec["cross_view"]
        if entry["consensus"] == pt.Consensus.RESTRICTED_ONLY.value]
    for entry in only_restricted:
        assert entry["value"] is None
        assert entry["restricted_views_excluded_from_consensus"]
    for entry in spec["cross_view"]:
        if entry["consensus"] != pt.Consensus.CONFLICT.value:
            continue
        views = {c["view"] for c in entry["contributors"]}
        assert ViewId.SHEET_THREE_QUARTER.value not in views


def _synthetic(view, value, *, name="probe_ratio",
               region=Region.EYES, plane=pt.Plane.FRONTAL):
    """One target record built through the module's own builder, so a
    rule can be exercised on evidence this reference does not happen to
    contain."""
    view = ViewId(view)
    return pt._target(
        name, value, Basis.RATIO, view=view, region=region,
        origin=Origin.REFERENCE_PIXEL,
        authority=pt.authority_of(view, region),
        confidence=Confidence.MEASURED, rests_on=["canthus_inner.L"],
        camera={"camera_digest": "probe",
                "status": CameraStatus.LOW_CONFIDENCE.value},
        plane=plane, provenance="synthetic probe")


def test_a_quantity_only_the_restricted_view_saw_is_never_a_target():
    """This reference happens to contain no such quantity. The rule is
    exercised anyway, because 'we never hit that branch' is not the
    same as 'that branch is right'."""
    rolled = pt._rollup([_synthetic(ViewId.SHEET_THREE_QUARTER, 0.42)])
    entry = rolled[("probe_ratio", "C")]
    assert entry["consensus"] == pt.Consensus.RESTRICTED_ONLY.value
    assert entry["value"] is None
    assert entry["restricted_views_excluded_from_consensus"] == [
        ViewId.SHEET_THREE_QUARTER.value]
    assert entry["restriction_reason"]


def test_the_restricted_view_cannot_tip_a_disagreement_either_way():
    """Two non-restricted views disagree. Adding the restricted view —
    at a value that would make either side look like a consensus —
    changes nothing."""
    front = _synthetic(ViewId.SHEET_FRONT, 1.00)
    closeup = _synthetic(ViewId.SHEET_CLOSEUP, 1.50)
    without = pt._rollup([front, closeup])[("probe_ratio", "C")]
    assert without["consensus"] == pt.Consensus.CONFLICT.value

    for tipping_value in (1.01, 1.49, 1.25):
        with_restricted = pt._rollup([
            front, closeup,
            _synthetic(ViewId.SHEET_THREE_QUARTER, tipping_value),
        ])[("probe_ratio", "C")]
        assert with_restricted["consensus"] == \
            pt.Consensus.CONFLICT.value
        assert with_restricted["conflict_range"] == \
            without["conflict_range"]
        assert with_restricted["relative_spread"] == \
            without["relative_spread"]
        assert {c["view"] for c in with_restricted["contributors"]} == \
            {ViewId.SHEET_FRONT.value, ViewId.SHEET_CLOSEUP.value}


def test_a_supporting_view_alone_is_flagged_as_an_impermissible_source():
    """sheet_closeup is SUPPORTING for the cranium in its own words."""
    lone = _synthetic(ViewId.SHEET_CLOSEUP, 0.5, region=Region.CRANIUM)
    entry = pt._rollup([lone])[("probe_ratio", "C")]
    assert entry["consensus"] == pt.Consensus.SINGLE_VIEW.value
    assert entry["source_authority"] == pt.Authority.SUPPORTING.value
    assert entry["sole_source_permitted"] is False
    assert "SOLE source" in entry["caveat"]


def test_a_restricted_view_outside_a_prior_band_is_not_binding(spec):
    outside = [c for c in
               spec["compare_origins"]["pixel_vs_prior_conflicts"]
               if c["view"] == ViewId.SHEET_THREE_QUARTER.value]
    assert outside, ("expected the restricted view to disagree with "
                     "at least one band; that it may do so without "
                     "binding anything is the point")
    assert all(c["binding"] is False for c in outside)


# ---------------------------------------------------------------------
# 5 — The authority grant
# ---------------------------------------------------------------------


def test_the_grant_matches_the_design_contract():
    assert pt.authority_of(ViewId.SHEET_PROFILE, Region.CRANIUM) \
        is pt.Authority.PRIMARY
    assert pt.authority_of(ViewId.SHEET_PROFILE, Region.CHIN) \
        is pt.Authority.PRIMARY
    assert pt.authority_of(ViewId.SHEET_FRONT, Region.EYES) \
        is pt.Authority.PRIMARY
    assert pt.authority_of(ViewId.SHEET_CLOSEUP, Region.MOUTH) \
        is pt.Authority.PRIMARY
    # closeup is "SUPPORTING elsewhere" in its own words
    assert pt.authority_of(ViewId.SHEET_CLOSEUP, Region.CRANIUM) \
        is pt.Authority.SUPPORTING
    # the front view is not granted the mouth
    assert pt.authority_of(ViewId.SHEET_FRONT, Region.MOUTH) \
        is pt.Authority.SUPPORTING


def test_a_supporting_view_may_not_be_the_sole_source_of_a_target(spec):
    single = [e for e in spec["cross_view"]
              if e["consensus"] == pt.Consensus.SINGLE_VIEW.value]
    assert single
    for entry in single:
        if entry["source_authority"] == pt.Authority.SUPPORTING.value:
            assert entry["sole_source_permitted"] is False
            assert "SOLE source" in entry["caveat"]
        else:
            assert entry["sole_source_permitted"] is True


def test_authority_is_not_confidence(spec):
    """A RESTRICTED measurement may be numerically tight and it changes
    nothing; a PRIMARY view with an occluded landmark supplies
    nothing."""
    restricted_measured = [
        r for r in spec["targets"]
        if r["authority"] == pt.Authority.RESTRICTED_DIAGNOSTIC.value
        and r["confidence"] == Confidence.MEASURED.value]
    assert restricted_measured
    assert all(r["gate_eligible"] is False for r in restricted_measured)

    primary_unknown = [
        r for r in spec["targets"]
        if r["authority"] == pt.Authority.PRIMARY.value
        and r["confidence"] == Confidence.UNKNOWN.value]
    assert primary_unknown
    assert all(r["value"] is None for r in primary_unknown)


# ---------------------------------------------------------------------
# 6 — UNKNOWN remains UNKNOWN
# ---------------------------------------------------------------------


def test_skull_width_is_unknown_in_every_view_and_stays_unknown(
        spec, by_name):
    name = pt.SKULL_WIDTH_REFUSAL["quantity"]
    records = by_name[name]
    assert set(records) == {v.value for v in VIEW_ORDER}
    for view, record in records.items():
        assert record["value"] is None
        assert record["confidence"] == Confidence.UNKNOWN.value
        assert record["blocked_by"] == ["skull_side.L", "skull_side.R"]
        assert record["unknown_reason"].strip()


def test_no_target_reconstructs_a_skull_width(spec):
    """Section 3.2 names the reconstructions that are forbidden. The
    measurable envelope must be named so it cannot be read as one."""
    envelope = pt.ENVELOPE_QUANTITY
    assert "incl_ears" in envelope
    measured = [r for r in spec["targets"]
                if r["name"] == envelope and r["value"] is not None]
    assert measured
    for record in measured:
        assert "NOT a cranium width" in record["note"]
    assert not any(r["name"] in ("skull_width", "skull_width_mm",
                                 "cranium_width_over_head_height")
                   for r in spec["targets"])
    assert pt.SKULL_WIDTH_REFUSAL["must_not_be_reconstructed_from"]


def test_the_occluder_is_named_wherever_a_landmark_blocks_a_quantity(
        spec, by_name):
    occiput_dependent = by_name["skull_depth_over_head_height"]
    depth_views = [v for v in VIEW_ORDER
                   if v in (ViewId.SHEET_PROFILE,
                            ViewId.SHEET_THREE_QUARTER)]
    for view in depth_views:
        record = occiput_dependent[view.value]
        assert record["value"] is None
        assert "occiput.C" in record["unknown_reason"]


def test_a_profile_x_span_is_refused_as_a_depth_not_reported_as_a_width(
        spec, by_name):
    """`refmetrics.ratio_values` will happily evaluate the in-plane
    `eye_height_over_eye_width_r` against the profile, where the
    canthus separation is the eye's DEPTH. The guard refuses it."""
    raw = refmetrics.ratio_values(
        list(pt.rc1g_landmarks.landmarks_for_view(
            ViewId.SHEET_PROFILE).values()),
        ViewId.SHEET_PROFILE)
    assert "eye_height_over_eye_width_r" in raw["values"], (
        "the trap this guard exists for has gone away; re-check the "
        "guard is still needed before deleting it")

    record = by_name["eye_height_over_eye_width_r"][
        ViewId.SHEET_PROFILE.value]
    assert record["value"] is None
    assert record["refusal_kind"] == pt.AXIS_SEMANTICS


def test_a_front_view_is_never_asked_for_a_depth(spec, by_name):
    for name in ("chin_projection_over_lower_face_height",
                 "muzzle_projection_over_lower_face_height"):
        for view in (ViewId.SHEET_FRONT, ViewId.SHEET_CLOSEUP):
            record = by_name[name][view.value]
            assert record["value"] is None
            assert record["plane"] == pt.Plane.SAGITTAL.value


# ---------------------------------------------------------------------
# 7 — Do not average the views
# ---------------------------------------------------------------------


def test_a_conflict_is_never_midpointed(spec):
    conflicts = [e for e in spec["cross_view"]
                 if e["consensus"] == pt.Consensus.CONFLICT.value]
    assert conflicts, (
        "finding NO conflict would be more suspicious than finding "
        "several (WAVE-B2-DESIGN 8.6)")
    for entry in conflicts:
        assert entry["value"] is None
        lo, hi = entry["conflict_range"]
        values = [c["value"] for c in entry["contributors"]]
        assert lo == min(values) and hi == max(values)
        midpoint = (lo + hi) / 2.0
        assert midpoint not in values or lo == hi
        assert "NO midpoint" in entry["note"]


def test_a_consensus_is_a_range_carrying_its_contributors(spec):
    agreed = [e for e in spec["cross_view"]
              if e["consensus"] == pt.Consensus.CONSENSUS.value]
    assert agreed
    for entry in agreed:
        assert entry["value"] is None
        assert len(entry["contributors"]) >= 2
        assert entry["relative_spread"] <= entry["tolerance"]
        lo, hi = entry["agreed_range"]
        assert [c["value"] for c in entry["contributors"]]
        assert lo <= hi


def test_per_view_records_survive_every_rollup(spec):
    """A consumer must always be able to ask what one camera alone
    said."""
    for entry in spec["cross_view"]:
        assert entry["per_view"]
        for view, value in entry["per_view"].items():
            match = [r for r in spec["targets"]
                     if r["name"] == entry["quantity"]
                     and r["side"] == entry["side"]
                     and r["view_id"] == view]
            assert len(match) == 1
            assert match[0]["value"] == value


def test_an_oblique_appendage_length_is_not_pooled_across_views(spec):
    entry = _rollup(spec, "ear_height_over_lower_face_height_r", "C")
    assert entry["plane"] == pt.Plane.OBLIQUE_3D.value
    assert entry["consensus"] == \
        pt.Consensus.NOT_CROSS_VIEW_COMPARABLE.value
    assert entry["value"] is None


# ---------------------------------------------------------------------
# 8 — Silhouette residuals
# ---------------------------------------------------------------------


def test_silhouette_residuals_are_per_view_and_never_pooled(spec):
    residuals = spec["silhouette_residuals"]
    assert residuals["pooled"] is None
    assert residuals["why_not_pooled"].strip()
    for view in VIEW_ORDER:
        block = residuals[view.value]
        assert block["mask_digest"] and block["camera_digest"]
        assert 0.0 <= block["silhouette_iou"] <= 1.0
        assert block["decides_about_the_camera"] == "NOTHING"
    assert residuals[ViewId.SHEET_THREE_QUARTER.value]["authority"] \
        == pt.Authority.RESTRICTED_DIAGNOSTIC.value


def test_a_silhouette_residual_is_not_a_camera_metric(spec):
    for view in VIEW_ORDER:
        block = spec["silhouette_residuals"][view.value]
        assert "never converted into a geometry target" in \
            block["policy"]


# ---------------------------------------------------------------------
# 9 — The rear_front_ratio verdict
# ---------------------------------------------------------------------


def test_rear_front_ratio_verdict_is_c_with_its_evidence(spec):
    verdict = spec["rear_front_ratio_verdict"]
    assert verdict["verdict"] == "C"
    assert verdict["rests_on_view"] == ViewId.SHEET_PROFILE.value
    assert len(verdict["why"]) >= 3
    joined = " ".join(verdict["why"])
    assert "occiput.C" in joined
    assert "neck_junction" in joined
    # C may no longer be answered on the grounds that the camera was
    # excluded: the profile camera is ACCEPTED and PRIMARY
    assert "NOT because a camera was excluded" in verdict["means"]
    profile = spec["views"][ViewId.SHEET_PROFILE.value]
    assert profile["camera_status"] == CameraStatus.LOW_CONFIDENCE.value
    assert profile["camera_refusal"] is None


def test_the_ear_rear_contour_was_refused_rather_than_reported(spec):
    verdict = spec["rear_front_ratio_verdict"]
    assert "It is the EAR" in verdict["what_was_refused"]
    assert not any(r["name"] == "rear_front_ratio"
                   for r in spec["targets"])


def test_the_architecture_bound_is_kept_not_widened(spec):
    assert "bound is KEPT" in \
        spec["rear_front_ratio_verdict"]["consequence"]


# ---------------------------------------------------------------------
# 10 — An excluded camera empties the gate set for its view
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def spec_with_excluded_front():
    from factory.rc1g import landmarks as rc1g_landmarks
    from factory.rc1g import posecamera, silhouettes

    cameras = copy.deepcopy(posecamera.load_pose_cameras())
    cameras["views"][ViewId.SHEET_FRONT.value]["status"] = \
        CameraStatus.EXCLUDED_FROM_METRIC_GATE.value
    return pt.build_pixel_targets(
        landmarks=rc1g_landmarks.load_landmarks(),
        masks={v.value: silhouettes.load_masks(v) for v in VIEW_ORDER},
        cameras=cameras)


def test_an_excluded_view_contributes_nothing_to_the_gate_set(
        spec, spec_with_excluded_front):
    before = [r for r in pt.gate_set(spec)
              if r["view_id"] == ViewId.SHEET_FRONT.value]
    assert before, "the front view had nothing to lose"
    after = [r for r in pt.gate_set(spec_with_excluded_front)
             if r["view_id"] == ViewId.SHEET_FRONT.value]
    assert after == []


def test_an_excluded_camera_may_not_authorise_a_conversion(
        spec_with_excluded_front):
    world = [r for r in spec_with_excluded_front["targets"]
             if r["view_id"] == ViewId.SHEET_FRONT.value
             and r["basis"] == Basis.WORLD_M.value]
    assert world
    assert all(r["value"] is None for r in world)
    assert any("EXCLUDED_FROM_METRIC_GATE" in r["unknown_reason"]
               for r in world)


def test_the_refusal_is_recorded_rather_than_routed_around(
        spec_with_excluded_front):
    block = spec_with_excluded_front["views"][
        ViewId.SHEET_FRONT.value]
    assert "EXCLUDED_FROM_METRIC_GATE" in block["camera_refusal"]
    assert block["camera_status"] == \
        CameraStatus.EXCLUDED_FROM_METRIC_GATE.value


def test_the_other_views_are_untouched_by_one_exclusion(
        spec, spec_with_excluded_front):
    for view in (ViewId.SHEET_CLOSEUP, ViewId.SHEET_PROFILE):
        a = sorted((r["name"], r["side"], r["value"])
                   for r in spec["targets"]
                   if r["view_id"] == view.value)
        b = sorted((r["name"], r["side"], r["value"])
                   for r in spec_with_excluded_front["targets"]
                   if r["view_id"] == view.value)
        assert a == b


# ---------------------------------------------------------------------
# 11 — Determinism
# ---------------------------------------------------------------------


def test_the_spec_is_deterministic(spec):
    again = pt.build_pixel_targets()
    assert pt.pixel_targets_digest(again) == \
        pt.pixel_targets_digest(spec)
    assert canonical_json(again) == canonical_json(spec)


def test_the_digest_does_not_cover_itself(spec):
    stripped = {k: v for k, v in spec.items() if k != "digest"}
    from factory.rc1.contracts import digest as rc1_digest
    assert spec["digest"] == rc1_digest(stripped)


def test_the_digest_moves_when_a_value_moves(spec):
    tampered = copy.deepcopy(spec)
    changed = next(r for r in tampered["targets"]
                   if r["value"] is not None)
    changed["value"] = float(changed["value"]) + 1.0
    assert pt.pixel_targets_digest(tampered) != \
        pt.pixel_targets_digest(spec)


def test_write_and_load_round_trip(spec, tmp_path):
    path = pt.write_pixel_targets(spec, tmp_path / "pixel_targets.json")
    loaded = pt.load_pixel_targets(path)
    assert loaded["digest"] == spec["digest"]
    assert canonical_json(loaded) == canonical_json(spec)


def test_the_writer_emits_the_same_bytes_on_every_platform(spec,
                                                           tmp_path):
    """A CRLF translation would make a clean-room rebuild report a
    modification that is only a line ending."""
    path = pt.write_pixel_targets(spec, tmp_path / "pixel_targets.json")
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"}\n")
    assert pt.write_pixel_targets(
        spec, tmp_path / "again.json").read_bytes() == raw


def test_the_committed_file_is_byte_identical_to_a_fresh_write(
        spec, tmp_path):
    fresh = pt.write_pixel_targets(spec, tmp_path / "fresh.json")
    assert fresh.read_bytes() == pt.DATA_PATH.read_bytes()


def test_a_tampered_file_is_refused(spec, tmp_path):
    path = pt.write_pixel_targets(spec, tmp_path / "pixel_targets.json")
    payload = path.read_text(encoding="utf-8").replace(
        '"verdict":"C"', '"verdict":"B"', 1)
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(pt.PixelTargetError):
        pt.load_pixel_targets(path)


def test_the_committed_file_matches_a_fresh_build(spec):
    """The frozen product must be what this code produces from the
    frozen inputs; a stale file would be measuring a different sheet."""
    committed = pt.load_pixel_targets()
    assert committed["digest"] == spec["digest"]


# ---------------------------------------------------------------------
# 12 — Vocabulary discipline
# ---------------------------------------------------------------------


def test_the_frozen_ratio_vocabulary_is_evaluated_verbatim(spec):
    frozen = set(refmetrics.RATIO_DEFINITIONS) | set(
        refmetrics.DEPTH_RATIOS)
    emitted = {r["name"] for r in spec["targets"]
               if r.get("frozen_definition")}
    assert frozen == emitted, (
        "a frozen definition was dropped or renamed; that is the "
        "second vocabulary the brief forbids")


def test_every_supplementary_definition_names_what_it_stands_in_for(
        spec):
    for name, definition in pt.SUPPLEMENTARY.items():
        if definition["replaces"] is None:
            continue
        assert definition["blocked_by"], (
            f"{name} claims to replace {definition['replaces']} but "
            f"names no landmark that blocked it")
        assert definition["replaces"] in (
            set(refmetrics.RATIO_DEFINITIONS)
            | set(refmetrics.DEPTH_RATIOS)), (
            f"{name} replaces {definition['replaces']!r}, which is not "
            f"in the frozen vocabulary")


def test_the_dead_frozen_denominators_are_reported_not_hidden(spec):
    """12 of the 20 frozen ratios hang off skull_side, which no view
    shows. That has to be visible."""
    dead = [r for r in spec["targets"]
            if r.get("frozen_definition") and r["value"] is None
            and "skull_side" in (r["unknown_reason"] or "")]
    assert len(dead) >= 12 * len(VIEW_ORDER) - 20


def test_prior_names_are_reused_only_where_the_definition_matches():
    for pixel_name, (prior_name, relation) in pt.PRIOR_LINKS.items():
        if relation == "COMPARABLE":
            continue
        assert pixel_name != prior_name, (
            f"{pixel_name} reuses a prior name while declaring itself "
            f"{relation}; a name that means two things is worse than "
            f"two names")


def test_related_but_not_comparable_quantities_are_never_differenced(
        spec):
    rows = [row for block in
            spec["compare_origins"]["by_region"].values()
            for row in block["compared"]
            if row["relation"] == "RELATED_NOT_COMPARABLE"]
    assert rows
    for row in rows:
        assert row["verdict"] == "NOT_COMPARED"


# ---------------------------------------------------------------------
# 13 — Rights
# ---------------------------------------------------------------------


def test_the_originality_constraint_is_carried_and_never_traded_away(
        spec):
    rights = spec["rights"]
    assert rights["mode"] == "OWNED_ORIGINAL"
    assert rights["exact_reproduction"] is False
    assert rights["commercial_cleared"] is False
    assert rights["protected_character_constraint"] == "ACTIVE"
    assert "NEVER overrides" in rights["note"]
    blob = canonical_json(spec)
    assert "9eac8bff" in blob, (
        "the EXCLUDED graffiti image must be named as excluded, so a "
        "later reader cannot mistake its absence for an oversight")


def test_nothing_here_records_an_approval(spec):
    assert "unapproved work in progress" in spec["candidate_note"]
    blob = canonical_json(spec).lower()
    for word in ("approved_by", "gate_passed", "promoted"):
        assert word not in blob
