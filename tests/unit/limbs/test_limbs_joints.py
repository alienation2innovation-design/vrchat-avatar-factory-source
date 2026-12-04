"""Joints: cues agree or the joint is AMBIGUOUS; the uncertainty is
derived from the source and never from the mesh."""
from __future__ import annotations

import math

import numpy as np
import pytest

from factory.limbs import joints


def test_uncertainty_derivation_worked_example():
    # term_a = 20/2 = 10 ; term_b = 45^2/280 = 7.2321 ; quadrature
    u = joints.anatomical_uncertainty(20.0, 45.0, 280.0)
    assert u == pytest.approx(math.sqrt(10.0 ** 2 + (45.0 ** 2 / 280.0) ** 2))
    assert u == pytest.approx(12.34, abs=0.01)


def test_uncertainty_is_monotonic_in_its_inputs():
    base = joints.anatomical_uncertainty(20.0, 45.0, 280.0)
    assert joints.anatomical_uncertainty(30.0, 45.0, 280.0) > base
    assert joints.anatomical_uncertainty(20.0, 60.0, 280.0) > base
    assert joints.anatomical_uncertainty(20.0, 45.0, 400.0) < base
    # it has NO mesh-resolution input: the signature is the derivation
    import inspect
    params = list(inspect.signature(joints.anatomical_uncertainty).parameters)
    assert params == ["feature_extent", "section_radius", "segment_length"]


@pytest.mark.parametrize("bad", [(0.0, 45.0, 280.0), (20.0, -1.0, 280.0),
                                 (20.0, 45.0, 0.0)])
def test_uncertainty_refuses_non_positive_inputs(bad):
    with pytest.raises(joints.JointError):
        joints.anatomical_uncertainty(*bad)


def cues(*alongs):
    kinds = [joints.SOURCE_LANDMARK, joints.SECTION_DEPTH_MINIMUM,
             joints.CREASE_APEX, joints.BAND_CENTROID, joints.BEND_CONSISTENCY]
    return [joints.JointCue(kinds[i], a, f"test-{i}") for i, a in enumerate(alongs)]


def test_agreeing_cues_elect_their_mean():
    r = joints.agree(cues(300.0, 304.0, 298.0, 302.0), uncertainty=12.34)
    assert r.status == joints.AGREE
    assert r.spread == pytest.approx(6.0)
    assert r.elected_along == pytest.approx(301.0)
    assert len(r.agreeing) == 4 and r.outliers == ()


def test_disagreeing_cues_are_ambiguous_and_nothing_is_elected():
    r = joints.agree(cues(300.0, 304.0, 350.0, 302.0), uncertainty=12.34)
    assert r.status == joints.AMBIGUOUS
    assert r.elected_along is None
    assert r.spread == pytest.approx(50.0)
    assert [c.kind for c in r.outliers] == [joints.CREASE_APEX]
    assert {c.kind for c in r.agreeing} == {joints.SOURCE_LANDMARK,
                                            joints.SECTION_DEPTH_MINIMUM,
                                            joints.BAND_CENTROID}
    j = r.to_json()
    assert j["elected_along"] is None and j["status"] == "AMBIGUOUS"


def test_the_recorded_elbow_case_is_ambiguous():
    """A rig elbow ~50 units proximal of the visible one, with the
    source's own uncertainty: disputed, not silently resolved."""
    u = joints.anatomical_uncertainty(20.0, 45.0, 280.0)
    r = joints.agree([joints.band_centroid_cue([200, 210, 220, 230],
                                               [0.1, 0.4, 0.4, 0.1], "rig band"),
                      joints.source_landmark_cue(265.0, "source elbow centre")],
                     u)
    assert r.status == joints.AMBIGUOUS
    assert r.elected_along is None


def test_single_cue_is_insufficient():
    r = joints.agree(cues(300.0), uncertainty=10.0)
    assert r.status == joints.INSUFFICIENT
    assert r.elected_along is None


def test_zero_uncertainty_is_refused():
    with pytest.raises(joints.JointError):
        joints.agree(cues(300.0, 301.0), uncertainty=0.0)


def test_section_depth_minimum_cue_finds_the_waist():
    alongs = np.arange(0, 301, 10.0)
    depths = 60.0 + 0.0 * alongs
    depths[np.abs(alongs - 190.0) < 1e-9] = 48.0
    c = joints.section_depth_minimum_cue(alongs, depths, "census depth")
    assert c.kind == joints.SECTION_DEPTH_MINIMUM
    assert c.along == pytest.approx(190.0)
    assert c.own_uncertainty == pytest.approx(5.0)     # half the 10-unit step
    assert c.detail["min_depth"] == 48.0
    flat = depths.copy()
    flat[np.abs(alongs - 200.0) < 1e-9] = 48.0
    c2 = joints.section_depth_minimum_cue(alongs, flat, "census depth")
    assert c2.along == pytest.approx(195.0)
    assert c2.detail["flat_stations"] == 2


def test_crease_apex_and_band_centroid_and_bend_cues():
    alongs = np.arange(0, 301, 10.0)
    curv = np.exp(-((alongs - 210.0) / 15.0) ** 2)
    c = joints.crease_apex_cue(alongs, -curv, "inner line curvature")
    assert c.along == pytest.approx(210.0)
    b = joints.band_centroid_cue([180, 190, 200, 210, 220], [1, 2, 3, 2, 1],
                                 "LowerArm weights")
    assert b.along == pytest.approx(200.0)
    assert b.own_uncertainty > 0
    k = joints.bend_consistency_cue(205.0, 215.0, "trial 90 deg")
    assert k.along == pytest.approx(210.0)
    assert k.own_uncertainty == pytest.approx(5.0)
    with pytest.raises(joints.JointError):
        joints.bend_consistency_cue(-1.0, 5.0, "x")
    with pytest.raises(joints.JointError):
        joints.band_centroid_cue([1, 2], [0, 0], "x")
    with pytest.raises(joints.JointError):
        joints.crease_apex_cue([1, 2], [0, 1], "x")
