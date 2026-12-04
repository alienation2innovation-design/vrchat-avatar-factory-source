"""The AF-RC1G interface is frozen before nine lanes build on it, so
its rules have to bite rather than advise."""

from __future__ import annotations

import pytest

from factory.rc1 import contracts as C
from factory.rc1g import contracts as G
from factory.rc1g import views as V


# ---------------------------------------------------------------------
# Rule 1 — a coordinate is meaningless without its view
# ---------------------------------------------------------------------


def test_every_view_has_a_validated_crop():
    assert set(V.VIEWS) == set(G.VIEW_ORDER)
    for view, entry in V.VIEWS.items():
        box = entry["crop"]
        assert box["width"] > 0 and box["height"] > 0, view


def test_normalised_coordinates_round_trip_through_the_crop():
    box = G.crop(1020, 20, 1445, 480)
    for x, y in ((1020, 20), (1192, 244), (1444, 479)):
        u, v = G.to_normalised(box, x, y)
        back = G.to_sheet(box, u, v)
        assert back == pytest.approx((x, y))


def test_a_coordinate_outside_its_own_crop_is_refused():
    with pytest.raises(G.AnnotationError):
        G.landmark("nose_tip.C", G.ViewId.SHEET_FRONT, u=1.4, v=0.5,
                   method="test")


def test_an_empty_crop_is_refused():
    with pytest.raises(G.ViewError):
        G.crop(10, 10, 10, 20)


def test_the_crop_states_its_own_semantics():
    box = G.crop(0, 0, 10, 10)
    assert "half-open" in box["semantics"]
    assert "v DOWN" in box["semantics"]


# ---------------------------------------------------------------------
# Rule 2 — sides are anatomical, never "left of the picture"
# ---------------------------------------------------------------------


def test_the_characters_left_appears_on_the_viewers_right():
    """Getting this backwards mirrors every correction, and a mirrored
    correction still improves a symmetric metric."""
    assert G.viewer_side_of(G.Side.LEFT, G.ViewId.SHEET_CLOSEUP) == \
        "viewer-right"
    assert G.viewer_side_of(G.Side.RIGHT, G.ViewId.SHEET_FRONT) == \
        "viewer-left"


def test_a_profile_view_has_no_well_defined_viewer_side():
    assert "not-well-defined" in G.viewer_side_of(
        G.Side.LEFT, G.ViewId.SHEET_PROFILE)


def test_every_lateral_landmark_has_a_mirror_and_centres_do_not():
    for landmark_id in G.LANDMARKS:
        side = G.landmark_side(landmark_id)
        mirror = G.mirror_of(landmark_id)
        if side is G.Side.CENTRE:
            assert mirror is None, landmark_id
        else:
            assert mirror in G.LANDMARKS, landmark_id
            assert mirror != landmark_id


def test_an_id_without_an_anatomical_side_is_refused():
    for bad in ("nose_tip", "nose_tip.X", "NoseTip.C", "ab.C"):
        with pytest.raises(G.AnnotationError):
            G.landmark_side(bad)


# ---------------------------------------------------------------------
# Rule 3 — visibility is separate from confidence
# ---------------------------------------------------------------------


def test_an_occluded_landmark_may_not_carry_a_position():
    with pytest.raises(G.AnnotationError):
        G.landmark("mouth_corner.R", G.ViewId.SHEET_CLOSEUP,
                   u=0.5, v=0.6, visibility=G.Visibility.OCCLUDED,
                   method="test")


def test_an_occluded_landmark_without_a_position_is_fine():
    record = G.landmark("mouth_corner.R", G.ViewId.SHEET_CLOSEUP,
                        visibility=G.Visibility.OCCLUDED,
                        method="hidden behind the joint")
    assert record["u"] is None
    assert not G.usable_landmark(record)


def test_a_visible_landmark_must_carry_a_position():
    with pytest.raises(G.AnnotationError):
        G.landmark("nose_tip.C", G.ViewId.SHEET_FRONT, method="test")


def test_unknown_confidence_carries_no_position():
    with pytest.raises(G.AnnotationError):
        G.landmark("nose_tip.C", G.ViewId.SHEET_FRONT, u=0.5, v=0.5,
                   confidence=C.Confidence.UNKNOWN, method="test")


def test_a_partial_landmark_may_still_be_positioned():
    record = G.landmark("mouth_corner.R", G.ViewId.SHEET_CLOSEUP,
                        u=0.55, v=0.62,
                        visibility=G.Visibility.PARTIAL,
                        confidence=C.Confidence.ESTIMATED,
                        method="edge partly behind the joint")
    assert G.usable_landmark(record)


def test_a_landmark_must_state_how_it_was_obtained():
    with pytest.raises(G.AnnotationError, match="method"):
        G.landmark("nose_tip.C", G.ViewId.SHEET_FRONT, u=0.5, v=0.5,
                   method="")


# ---------------------------------------------------------------------
# Rule 4 — reference pixels and anatomy priors are never conflated
# ---------------------------------------------------------------------


def test_a_derived_value_is_only_as_grounded_as_its_weakest_input():
    assert G.weakest_origin([G.Origin.REFERENCE_PIXEL,
                             G.Origin.REFERENCE_PIXEL]) is \
        G.Origin.REFERENCE_PIXEL
    assert G.weakest_origin([G.Origin.REFERENCE_PIXEL,
                             G.Origin.ANATOMY_PRIOR]) is \
        G.Origin.ANATOMY_PRIOR
    assert G.weakest_origin([G.Origin.REFERENCE_PIXEL,
                             G.Origin.DERIVED]) is G.Origin.DERIVED


def test_combining_no_origins_is_an_error():
    with pytest.raises(G.RC1GError):
        G.weakest_origin([])


# ---------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------


def test_every_region_has_at_least_one_landmark():
    """A region with no landmark cannot be measured from pixels at
    all, and would silently fall back to the anatomy prior."""
    covered = {entry[0] for entry in G.LANDMARKS.values()}
    assert covered == set(C.Region)


def test_the_landmark_vocabulary_is_closed():
    with pytest.raises(G.AnnotationError):
        G.landmark_region("cheekbone_sparkle.C")


def test_silhouette_derivable_ids_are_all_real_landmarks():
    assert G.SILHOUETTE_DERIVABLE <= set(G.LANDMARKS)


def test_the_mission_required_categories_are_all_present():
    ids = set(G.LANDMARKS)
    for required in ("crown.C", "forehead_centre.C", "occiput.C",
                     "canthus_inner.L", "canthus_outer.R",
                     "eye_apex_upper.L", "eye_apex_lower.R",
                     "nose_root.C", "nose_bridge.C", "nose_tip.C",
                     "muzzle_side.L", "whisker_pad_centre.R",
                     "mouth_corner.L", "mouth_upper.C",
                     "jaw_angle.L", "chin_bottom.C", "chin_front.C",
                     "ear_tip.L", "ear_root_front.R", "ear_inner.L",
                     "neck_junction.L"):
        assert required in ids, required


# ---------------------------------------------------------------------
# The metric input contract
# ---------------------------------------------------------------------


def test_a_measurement_must_name_all_the_evidence_it_used():
    with pytest.raises(G.RC1GError, match="missing"):
        G.metric_input(G.ViewId.SHEET_FRONT, camera_digest="a",
                       landmarks_digest="b", mask_digest="",
                       render_digest="d")


def test_metric_input_digests_deterministically():
    kwargs = dict(camera_digest="a", landmarks_digest="b",
                  mask_digest="c", render_digest="d")
    first = G.metric_input(G.ViewId.SHEET_FRONT, **kwargs)
    second = G.metric_input(G.ViewId.SHEET_FRONT, **kwargs)
    assert first["digest"] == second["digest"]


def test_a_different_camera_changes_the_metric_input_digest():
    base = dict(camera_digest="a", landmarks_digest="b",
                mask_digest="c", render_digest="d")
    other = dict(base, camera_digest="zzz")
    assert (G.metric_input(G.ViewId.SHEET_FRONT, **base)["digest"]
            != G.metric_input(G.ViewId.SHEET_FRONT, **other)["digest"])


# ---------------------------------------------------------------------
# The sheet binding
# ---------------------------------------------------------------------


def test_the_tracked_sheet_is_present_and_unmodified():
    record = V.verify_sheet()
    assert record["sha256"] == V.SHEET_SHA256
    assert record["size"] == list(V.SHEET_SIZE)


def test_every_crop_lies_inside_the_sheet():
    width, height = V.SHEET_SIZE
    for view, entry in V.VIEWS.items():
        box = entry["crop"]
        assert box["x1"] <= width and box["y1"] <= height, view


def test_the_registry_records_what_occludes_each_view():
    for view, entry in V.VIEWS.items():
        assert entry["occluders"], view
        assert entry["what"], view


def test_only_frontal_views_claim_to_show_both_sides():
    for view, entry in V.VIEWS.items():
        if entry["shows_both_sides"]:
            assert view in G.BILATERAL_VIEWS, view


def test_the_recon_is_labelled_as_evidence_not_measurement():
    """A worker must not be able to cite the Lead's reconnaissance as
    a result."""
    assert "INPUT EVIDENCE" in V.RECON["status"]
    assert "verify" in V.RECON["status"]


def test_the_green_trap_is_recorded():
    """Eyes, gems and smoke are all green. A lane that thresholds hue
    to find eyes will find all three, and this must be warned about
    before the lane is written, not after."""
    trap = V.RECON["the_green_trap"]
    assert "NOT separable by colour" in trap["finding"]
    assert "SYMMETRY" in trap["consequence"]
