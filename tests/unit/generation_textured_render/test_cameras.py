"""The accepted cameras are READ. The back camera is DERIVED and says so.

`pose_cameras.json` holds four views and no back view. LIVE-1
conditions on a real rear reference, so a board should be able to show
the back — but this lane may not fit a camera and may not touch the
measurement frame. So the back is derived from the accepted front and
is labelled NOT ACCEPTED in the pixels and in the JSON.
"""

from __future__ import annotations

import numpy as np
import pytest

import afgen_textured_support as support

TR = support.TR
ARB = support.ARB


def test_the_accepted_four_come_back_untouched():
    records = TR.camera_records(support.REPO_ROOT)
    accepted = ARB.accepted_camera_records(support.REPO_ROOT)
    for view in TR.ACCEPTED_VIEWS:
        assert records[view]["camera"] == accepted[view]["camera"]
        assert records[view]["is_accepted_camera"] is True


def test_the_back_is_the_front_turned_through_180_degrees():
    records = TR.camera_records(support.REPO_ROOT)
    front = records["sheet_front"]["camera"]
    back = records[TR.BACK_VIEW]["camera"]
    assert back["yaw_deg"] == pytest.approx(front["yaw_deg"] + 180.0)
    for key in ("pitch_deg", "roll_deg", "subject_scale", "centre_u",
                "centre_v"):
        assert back[key] == front[key]
    assert back["target"] == front["target"]


def test_the_back_never_claims_to_be_accepted():
    record = TR.camera_records(support.REPO_ROOT)[TR.BACK_VIEW]
    assert record["is_accepted_camera"] is False
    assert record["may_be_promoted"] is False
    assert record["derived_from"]["view"] == "sheet_front"
    assert "yaw_deg + 180" in record["derived_from"]["rule"]


def test_the_back_camera_actually_looks_the_other_way():
    """Turning the yaw is only a claim until the geometry agrees.

    Sides are ANATOMICAL: +X is the character's LEFT. Under the front
    camera the character's left appears on one side of the frame and
    under the back camera it must appear on the other. If it did not,
    the camera would be mislabelled and every back panel would be a
    quiet lie about which cheek Gary is looking at.
    """
    from factory.rc1.camera import basis, project

    records = TR.camera_records(support.REPO_ROOT)
    front, back = records["sheet_front"], records[TR.BACK_VIEW]

    # A point one decimetre to the CHARACTER'S LEFT of the target.
    target = np.asarray(front["camera"]["target"], dtype=np.float64)
    left = target + np.array([0.1, 0.0, 0.0])
    points = np.stack([target, left])

    front_u = project(front["camera"], points)[:, 0]
    back_u = project(back["camera"], points)[:, 0]
    front_offset = front_u[1] - front_u[0]
    back_offset = back_u[1] - back_u[0]
    assert front_offset * back_offset < 0.0
    assert abs(abs(front_offset) - abs(back_offset)) < 1e-9

    # And the view direction is genuinely reversed.
    _r, _u, front_forward = basis(front["camera"]["yaw_deg"],
                                  front["camera"]["pitch_deg"],
                                  front["camera"]["roll_deg"])
    _r, _u, back_forward = basis(back["camera"]["yaw_deg"],
                                 back["camera"]["pitch_deg"],
                                 back["camera"]["roll_deg"])
    assert float(np.dot(front_forward, back_forward)) < -0.9


def test_the_derived_back_label_reaches_the_pixels(namespace,
                                                   synthetic_column):
    shot = next(s for s in synthetic_column["shots"]
                if s["view"] == TR.BACK_VIEW)
    lines = support.drawn_lines(
        TR.panel_lines(synthetic_column, shot, flavour="TEXTURED"))
    joined = " ".join(lines)
    assert "DERIVED BACK" in joined
    assert "NOT AN ACCEPTED METRIC CAMERA" in joined


def test_every_shot_camera_is_a_review_fit_never_an_accepted_one(
        synthetic_column):
    """Panels are rendered through DERIVED cameras, always labelled.

    The accepted camera is still reported as a NUMBER beside each
    panel, which is the useful thing: "88% in frame" means two
    different things depending on which frame it was."""
    for shot in synthetic_column["shots"]:
        assert shot["provenance"] == ARB.BAND_PER_CANDIDATE
        assert shot["record"]["is_accepted_camera"] is False
        if shot["view"] in TR.ACCEPTED_VIEWS:
            assert shot["framing_under_accepted"] is not None
            assert shot["framing_under_accepted"][
                "is_accepted_camera"] is True


def test_only_target_and_scale_are_derived(synthetic_column):
    records = TR.camera_records(support.REPO_ROOT)
    for shot in synthetic_column["shots"]:
        source = records[shot["view"]]["camera"]
        for key in ("yaw_deg", "pitch_deg", "roll_deg"):
            assert shot["camera"][key] == source[key]


def test_the_accepted_camera_file_cannot_be_written(tmp_path):
    """`guard_write` refuses it. This lane derives; it never promotes."""
    with pytest.raises(ARB.ReviewBoardRefused):
        ARB.guard_write(ARB.ACCEPTED_CAMERA_PATH, tmp_path)


def test_a_missing_accepted_view_is_refused_not_replaced(monkeypatch):
    """If the measurement frame lost a view, this lane STOPS.

    Fitting a replacement would be refitting the accepted cameras,
    which is exactly what the lane was told not to do.
    """
    # Capture the real loader FIRST: calling the patched name from
    # inside the replacement would recurse forever.
    only_front = {"sheet_front": ARB.accepted_camera_records(
        support.REPO_ROOT)["sheet_front"]}
    monkeypatch.setattr(ARB, "accepted_camera_records",
                        lambda root=None: only_front)
    with pytest.raises(TR.TexturedRenderRefused):
        TR.camera_records(support.REPO_ROOT)
