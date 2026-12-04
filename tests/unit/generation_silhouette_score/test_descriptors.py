"""The extent descriptors, and the property that makes them useful.

An IoU alone cannot tell a reader whether a candidate is too wide or
too narrow -- both read as "low". The descriptors exist to answer
that, and the one thing they must get right is that a CLIPPED
candidate still reports its TRUE width: measuring the width of a shape
inside the frame that cut it off would be circular.
"""
from __future__ import annotations

import numpy as np
import pytest

from factory.generation import silhouette_score as ss
from factory.rc1g.contracts import ViewId


def test_candidate_extent_survives_clipping(fixture_mesh):
    """The candidate's measured width must exceed one frame width when
    the candidate runs off both sides -- i.e. it is measured on the
    expanded raster, not on the clipped one."""
    record = ss.score_view(ViewId.SHEET_PROFILE, fixture_mesh)
    assert record["subject_integrity"] == ss.INTEGRITY_CLIPPED
    box = record["extent_descriptors"]["candidate"]
    edges = record["framing"]["band_edges_crossed"]
    assert edges
    if "right" in edges:
        assert box["u_max_frames"] > 1.0
    if "left" in edges:
        assert box["u_min_frames"] < 0.0


def test_an_unclipped_candidate_stays_inside_the_frame(procedural):
    record = ss.score_view(ViewId.SHEET_PROFILE, procedural)
    assert record["subject_integrity"] == ss.INTEGRITY_WHOLE
    box = record["extent_descriptors"]["candidate"]
    assert box["u_min_frames"] >= 0.0
    assert box["u_max_frames"] <= 1.0


@pytest.mark.parametrize("view", list(ViewId), ids=lambda v: v.value)
def test_reference_descriptor_is_measured_in_the_same_band(
        view, procedural, camera_data):
    """Reference and candidate must be described by the SAME band, or
    the ratio between them means nothing."""
    camera = ss.pose_camera(view, camera_data)
    evidence = ss.reference_evidence(view, camera=camera)
    record = ss.score_view(view, procedural, evidence=evidence,
                           camera=camera)
    ref = record["extent_descriptors"]["reference"]
    grid_w = evidence["grid"][1]
    band_rows = evidence["scored_rows"] + 1
    assert 0.0 < ref["height_frames"] <= band_rows / grid_w
    assert 0.0 < ref["width_frames"] <= 1.0
    assert ref["width_over_height"] == pytest.approx(
        ref["width_frames"] / ref["height_frames"])


def test_descriptor_ratios_are_consistent_with_the_extents(
        fixture_mesh):
    record = ss.score_view(ViewId.SHEET_FRONT, fixture_mesh)
    descriptors = record["extent_descriptors"]
    assert descriptors["candidate_over_reference_width"] == \
        pytest.approx(descriptors["candidate"]["width_frames"]
                      / descriptors["reference"]["width_frames"])
    assert descriptors["candidate_over_reference_height"] == \
        pytest.approx(descriptors["candidate"]["height_frames"]
                      / descriptors["reference"]["height_frames"])


def test_empty_silhouette_reports_no_ratio_rather_than_zero():
    """Absence of evidence is not a measurement of zero."""
    box = ss._band_box(np.zeros((10, 10), dtype=bool), 0, 0, 10)
    assert box["width_frames"] is None
    assert box["width_over_height"] is None
    assert "empty" in box["note"]


def test_descriptors_name_their_own_blind_spot(procedural):
    record = ss.score_view(ViewId.SHEET_FRONT, procedural)
    text = record["extent_descriptors"]["what_it_cannot_do"]
    assert "proportional scaling" in text
    assert "profile" in text
