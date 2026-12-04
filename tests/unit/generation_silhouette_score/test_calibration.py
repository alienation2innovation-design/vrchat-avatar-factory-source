"""The calibration test, and it is the only one that really matters.

AF-RC1G already committed a `silhouette_iou` for the procedural head
through each accepted camera, in `factory/rc1g/data/pose_cameras.json`.
If this module cannot reproduce those four numbers exactly, it is a
SECOND instrument pretending to be the first, and every candidate
number it produces is unfalsifiable.

So: bit-exact, or the lane is wrong.
"""
from __future__ import annotations

import pytest

from factory.generation import silhouette_score as ss
from factory.rc1g import refcamera
from factory.rc1g.contracts import ViewId

from .conftest import FIXTURE, FIXTURE_SHA256


@pytest.mark.parametrize("view", list(ViewId), ids=lambda v: v.value)
def test_reproduces_committed_rc1g_iou(view, camera_data, procedural):
    """Bit-exact agreement with the frozen instrument, per view."""
    want = camera_data["morphology_residual"][view.value]
    camera = ss.pose_camera(view, camera_data)
    evidence = ss.reference_evidence(view, camera=camera)
    mask = ss.candidate_grid(camera, procedural["verts"],
                             procedural["tris"])
    iou, dice, union = refcamera._iou(mask, evidence)
    assert iou == want["silhouette_iou"]
    assert dice == want["silhouette_dice"]
    assert union == want["silhouette_scored_cells"]


def test_calibration_record_says_all_exact(camera_data):
    record = ss.instrument_calibration(camera_data)
    assert record["all_exact"] is True
    assert record["mesh_digest_matches"] is True
    for view, entry in record["per_view"].items():
        assert entry["delta"] == 0.0, view
        assert entry["exact"] is True, view


def test_the_anchor_mesh_is_the_one_the_cameras_were_fitted_to(
        camera_data, procedural):
    """A calibration against a DIFFERENT mesh proves nothing."""
    assert procedural["mesh_digest"] == camera_data["mesh_digest"]


def test_scored_band_and_uncertain_exclusion_are_the_frozen_ones(
        camera_data):
    """The band and the uncertain-cell exclusion are borrowed, not
    re-derived: a lane that invents its own band is not measuring what
    AF-RC1G measured."""
    for view in ViewId:
        camera = ss.pose_camera(view, camera_data)
        evidence = ss.reference_evidence(view, camera=camera)
        from factory.rc1g import silhouettes
        masks = silhouettes.load_masks(view)
        assert evidence["scored_rows"] == refcamera._scored_band_row(
            masks["sidecar"], camera["frame"])
        assert evidence["uncertain_grid"].any()


@pytest.mark.parametrize("view", list(ViewId), ids=lambda v: v.value)
def test_crop_resolution_check_uses_the_same_band(view, camera_data):
    """The crop-resolution IoU is a RESOLUTION sensitivity check, so
    it must differ from the primary number by resolution alone. Using
    the raw neck-cut row there instead would move the band too, and
    the check would be measuring two things at once."""
    camera = ss.pose_camera(view, camera_data)
    evidence = ss.reference_evidence(view, camera=camera)
    crop_row = ss._band_row_in_crop(evidence)
    grid_h, _ = evidence["grid"]
    crop_h = evidence["crop"]["height"]
    # the same fraction of the picture, to within one row of rounding
    assert abs((crop_row + 1) / crop_h
               - (evidence["scored_rows"] + 1) / grid_h) < 1.0 / crop_h
    assert 0 <= crop_row < crop_h


def test_the_scored_band_is_not_the_neck_cut(camera_data):
    """They are different rows, so drawing or scoring one while
    calling it the other would be wrong in a way nobody would notice."""
    differ = 0
    for view in ViewId:
        camera = ss.pose_camera(view, camera_data)
        evidence = ss.reference_evidence(view, camera=camera)
        if ss._band_row_in_crop(evidence) != evidence["neck_cut"]["row"]:
            differ += 1
    assert differ, ("if these ever coincide on every view the "
                    "distinction has quietly stopped meaning anything")


def test_fixture_is_the_tracked_one():
    from factory.rc1.contracts import file_digest
    assert FIXTURE.exists()
    assert file_digest(FIXTURE) == FIXTURE_SHA256


def test_borrowed_private_names_all_resolve():
    """The declared borrowings exist. If AF-RC1G renames one, this
    fails loudly instead of the lane silently measuring something
    else."""
    from factory.rc1g import landmarks, refcamera as rc
    owners = {"refcamera": rc, "landmarks": landmarks}
    assert ss.BORROWED_PRIVATE_NAMES
    for dotted in ss.BORROWED_PRIVATE_NAMES:
        module, _, name = dotted.partition(".")
        assert hasattr(owners[module], name), dotted
