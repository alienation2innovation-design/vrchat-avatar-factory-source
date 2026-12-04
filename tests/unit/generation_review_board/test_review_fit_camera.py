"""The REVIEW-FIT camera: what it fixes, and what it must never become.

The defect is measured, not asserted from a feeling:
`builds/_review/afgen-n1-beeruz/render_manifest.json` reports
`fits_in_frame: false` for every column in every view. This suite shows
the same failure on the tracked fixture -- which is the whole reason the
fixture is tracked -- and then shows the derived camera repairing it to
exactly 100%.
"""

from __future__ import annotations

import numpy as np
import pytest

from afgen_review_board_support import RB, shrunken


VIEWS = RB.VIEW_ORDER


# ---------------------------------------------------------------------
# The defect, and the repair
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", VIEWS)
def test_the_accepted_camera_does_not_hold_the_whole_candidate(
        accepted, fixture_column, view):
    """The premise. If this ever passes, the lane's reason to exist has
    changed and the repair below is measuring nothing."""
    report = RB.framing_under(accepted[view], fixture_column["verts"])
    assert report["fits_in_frame"] is False
    assert report["vertices_in_frame_fraction"] < 1.0
    assert report["is_accepted_camera"] is True


@pytest.mark.parametrize("view", VIEWS)
def test_the_review_fit_camera_holds_all_of_it(accepted,
                                               fixture_column, view):
    """100%, not 'more'. A framing that still clips is not a fix."""
    camera = RB.review_fit_camera(accepted[view],
                                  fixture_column["verts"])
    report = RB.framing_under(camera, fixture_column["verts"])
    assert report["fits_in_frame"] is True
    assert report["vertices_in_frame_fraction"] == 1.0


@pytest.mark.parametrize("view", VIEWS)
def test_the_margin_is_actually_held_clear(accepted, fixture_column,
                                           view):
    """The declared margin is a promise about the picture, so it is
    checked in the picture's own coordinates."""
    margin = 0.07
    camera = RB.review_fit_camera(accepted[view],
                                  fixture_column["verts"],
                                  margin=margin)
    report = RB.framing_under(camera, fixture_column["verts"])
    limit = report["frame_v_limit"]
    assert report["u_range"][0] >= margin - 1e-9
    assert report["u_range"][1] <= 1.0 - margin + 1e-9
    assert report["v_range"][0] >= margin - 1e-9
    assert report["v_range"][1] <= limit - margin + 1e-9
    # ... and the fit is TIGHT: one axis touches its margin exactly, or
    # the camera has quietly zoomed further out than it claimed.
    touches = (
        abs(report["u_range"][0] - margin) < 1e-6
        or abs(report["v_range"][0] - margin) < 1e-6)
    assert touches


@pytest.mark.parametrize("view", VIEWS)
def test_the_view_direction_is_not_touched(accepted, fixture_column,
                                           view):
    """A review-fit `sheet_profile` is still the profile. Only where
    the camera looks and how much it covers may move -- changing the
    angles would make the two bands on a board answer different
    questions."""
    derived = RB.review_fit_camera(accepted[view],
                                   fixture_column["verts"])["camera"]
    original = accepted[view]["camera"]
    for key in ("yaw_deg", "pitch_deg", "roll_deg", "view_role",
                "projection"):
        assert derived[key] == original[key]
    assert derived["target"] != original["target"]
    assert derived["subject_scale"] != original["subject_scale"]


# ---------------------------------------------------------------------
# Common fit versus per-candidate fit
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", VIEWS)
def test_the_common_fit_is_one_camera_for_every_column(accepted,
                                                       columns, view):
    """`common` means one box. If each column got its own, a size
    difference on the board would mean nothing at all."""
    plan = RB.plan_cameras(columns, [view])
    band = plan[view][RB.BAND_COMMON]
    assert set(band) == {"shared"}
    shared = band["shared"]
    for column in columns:
        assert RB.camera_for(plan, view, RB.BAND_COMMON,
                             column["key"]) is shared


@pytest.mark.parametrize("view", VIEWS)
def test_the_per_candidate_fit_is_a_different_camera_per_column(
        accepted, columns, view):
    """...and it is genuinely different, by digest, for columns whose
    bounds genuinely differ."""
    plan = RB.plan_cameras(columns, [view])
    per_column = plan[view][RB.BAND_PER_CANDIDATE]["per_column"]
    assert set(per_column) == {column["key"] for column in columns}
    digests = [record["camera_digest"]
               for record in per_column.values()]
    assert len(set(digests)) == len(digests)


@pytest.mark.parametrize("view", VIEWS)
def test_the_common_fit_holds_every_whole_mesh_column(accepted,
                                                     columns, view):
    common = RB.common_fit_camera(accepted[view], columns)
    for column in columns:
        report = RB.framing_under(common, column["verts"])
        assert report["fits_in_frame"] is True
        assert report["vertices_in_frame_fraction"] == 1.0


def test_the_common_fit_preserves_relative_size(accepted,
                                                fixture_column):
    """The point of the common band: a smaller mesh must LOOK smaller.

    Under the per-candidate fit both columns fill their panels, which
    is exactly why that band carries a caveat.
    """
    small = shrunken(fixture_column, 0.5)
    common = RB.common_fit_camera(accepted["sheet_front"],
                                  [fixture_column, small])
    spans = []
    for column in (fixture_column, small):
        report = RB.framing_under(common, column["verts"])
        spans.append(report["u_range"][1] - report["u_range"][0])
    # `framing_report` rounds to five decimals, so the tolerance is the
    # reporting resolution and not a fudge factor.
    assert spans[1] == pytest.approx(spans[0] * 0.5, abs=2e-5)

    per_column = [
        RB.framing_under(
            RB.review_fit_camera(accepted["sheet_front"],
                                 column["verts"]),
            column["verts"])
        for column in (fixture_column, small)]
    per_spans = [report["u_range"][1] - report["u_range"][0]
                 for report in per_column]
    assert per_spans[1] == pytest.approx(per_spans[0], abs=2e-5)


# ---------------------------------------------------------------------
# The full-figure column, and why it is a stated rule and not a fudge
# ---------------------------------------------------------------------


def test_a_full_figure_column_contributes_only_its_head(accepted,
                                                        fixture_column):
    verts = np.asarray(fixture_column["verts"], dtype=np.float64)
    body = verts.copy()
    body[:, 2] -= 0.9                      # a torso, below the neck
    figure = np.vstack([verts, body])
    whole = RB.camera_plane_bounds(accepted["sheet_front"],
                                   RB.fit_verts(figure,
                                                RB.FIT_WHOLE_MESH))
    head = RB.camera_plane_bounds(accepted["sheet_front"],
                                  RB.fit_verts(figure,
                                               RB.FIT_HEAD_SUBSET))
    assert head["point_count"] == len(verts)
    assert whole["point_count"] == len(figure)
    assert (head["y"][1] - head["y"][0]) < (whole["y"][1] - whole["y"][0])


def test_a_column_with_no_head_is_refused_rather_than_framed(accepted,
                                                             fixture_column):
    """A fit region that selects nothing is a mistake in the column,
    not a box to invent."""
    verts = np.asarray(fixture_column["verts"], dtype=np.float64).copy()
    verts[:, 2] -= 5.0
    with pytest.raises(RB.ReviewFitRefused):
        RB.fit_verts(verts, RB.FIT_HEAD_SUBSET)


def test_an_unknown_fit_region_is_refused(fixture_column):
    with pytest.raises(RB.ReviewFitRefused):
        RB.fit_verts(fixture_column["verts"], "WHATEVER_FITS")


# ---------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------


def test_bounds_from_different_views_are_never_unioned(accepted,
                                                       fixture_column):
    """A union of two different views is not a box. A coordinate is
    meaningless without its view."""
    front = RB.camera_plane_bounds(accepted["sheet_front"],
                                   fixture_column["verts"])
    profile = RB.camera_plane_bounds(accepted["sheet_profile"],
                                     fixture_column["verts"])
    with pytest.raises(RB.ReviewFitRefused):
        RB.union_bounds([front, profile])
    assert RB.union_bounds([front, front])["x"] == front["x"]


def test_an_empty_common_fit_is_refused():
    with pytest.raises(RB.ReviewFitRefused):
        RB.union_bounds([])


@pytest.mark.parametrize("margin", [-0.01, 0.45, 0.9])
def test_a_margin_that_eats_the_frame_is_refused(accepted,
                                                 fixture_column,
                                                 margin):
    with pytest.raises(RB.ReviewFitRefused):
        RB.review_fit_camera(accepted["sheet_front"],
                             fixture_column["verts"], margin=margin)


def test_a_degenerate_box_is_refused(accepted, fixture_column):
    point = np.zeros((4, 3), dtype=np.float64)
    box = RB.camera_plane_bounds(accepted["sheet_front"], point)
    with pytest.raises(RB.ReviewFitRefused):
        RB.camera_from_bounds(accepted["sheet_front"], box)


def test_empty_points_are_refused(accepted):
    with pytest.raises(RB.ReviewFitRefused):
        RB.camera_plane_bounds(accepted["sheet_front"],
                               np.zeros((0, 3)))


# ---------------------------------------------------------------------
# A derived camera announces that it is derived
# ---------------------------------------------------------------------


@pytest.mark.parametrize("band", [RB.BAND_PER_CANDIDATE,
                                  RB.BAND_COMMON])
def test_a_derived_camera_says_so_in_its_own_record(accepted,
                                                    columns, band):
    plan = RB.plan_cameras(columns, ["sheet_front"])
    record = RB.camera_for(plan, "sheet_front", band,
                           columns[0]["key"])
    assert record["is_accepted_camera"] is False
    assert record["may_be_promoted"] is False
    assert record["provenance"] == band
    assert RB.REVIEW_FIT_LABEL in [text for _, text in record["labels"]]
    assert record["camera"]["crop"] is None


def test_the_accepted_camera_says_it_is_the_accepted_one(accepted):
    record = accepted["sheet_front"]
    assert record["is_accepted_camera"] is True
    assert record["provenance"] == RB.BAND_ACCEPTED
    assert RB.REVIEW_FIT_LABEL not in [text for _, text
                                       in record["labels"]]


def test_the_fit_is_recorded_well_enough_to_reproduce(accepted,
                                                      fixture_column):
    """"Any board can be reproduced" has to mean the numbers are here."""
    record = RB.review_fit_camera(accepted["sheet_front"],
                                  fixture_column["verts"], margin=0.05)
    fit = record["fit"]
    assert fit["margin_frame_widths"] == 0.05
    assert fit["fit_region"] == RB.FIT_WHOLE_MESH
    assert fit["accepted_camera_digest"] == \
        accepted["sheet_front"]["camera_digest"]
    assert set(fit["bounds_right_up_forward"]) == {"x", "y", "depth"}
    assert fit["limiting_axis"] in ("u", "v")

    replay = RB.camera_from_bounds(
        accepted["sheet_front"],
        {**fit["bounds_right_up_forward"], "basis": fit["basis"],
         "point_count": fit["contributing_point_count"]},
        margin=fit["margin_frame_widths"])
    assert replay["camera_digest"] == record["camera_digest"]
