"""Silhouette profiles: the only evidence the zones are built from."""
from __future__ import annotations

import numpy as np
import pytest

from factory.generation import defectmap as dm

from .conftest import box_points, synthetic_head


def test_profile_reports_the_four_extremes():
    points = box_points((0.0, 0.0, 1.70), (0.30, 0.26, 0.30))
    profile = dm.silhouette_profiles(points, slices=12)
    live = profile["populated"]
    assert live.all()
    assert np.allclose(profile["y_front"][live], -0.13)
    assert np.allclose(profile["y_back"][live], 0.13)
    assert np.allclose(profile["half_left"][live], 0.15)
    assert np.allclose(profile["half_right"][live], 0.15)


def test_half_right_is_returned_positive():
    """A half-width is a magnitude. A negative one would silently
    invert every comparison downstream."""
    points = box_points((-0.4, 0.0, 1.70), (0.10, 0.10, 0.30))
    profile = dm.silhouette_profiles(points, slices=8)
    live = profile["populated"]
    assert (profile["half_right"][live] > 0).all()
    assert np.allclose(profile["half_right"][live], 0.45)


def test_an_empty_slice_is_nan_not_zero():
    """A slice nobody measured has NO extreme. Zero is an extreme."""
    lower = box_points((0.0, 0.0, 1.46), (0.10, 0.10, 0.02))
    upper = box_points((0.0, 0.0, 1.90), (0.10, 0.10, 0.02))
    profile = dm.silhouette_profiles(
        np.concatenate([lower, upper], axis=0), slices=24)
    empty = ~profile["populated"]
    assert empty.any(), "the gap between the two slabs must be empty"
    assert np.isnan(profile["y_front"][empty]).all()
    assert np.isnan(profile["half_left"][empty]).all()
    assert (profile["count"][empty] == 0).all()


def test_an_unmeasured_slice_serialises_as_null_not_zero():
    """`nan` is right in memory and wrong in a file: it is not valid
    strict JSON, and `0.0` would claim the slice was measured and found
    to sit at the midplane."""
    import json

    lower = box_points((0.0, 0.0, 1.46), (0.10, 0.10, 0.02))
    upper = box_points((0.0, 0.0, 1.90), (0.10, 0.10, 0.02))
    points = np.concatenate([lower, upper], axis=0)
    profile = dm.silhouette_profiles(points, slices=24)
    serialised = dm._profile_to_json(profile)
    assert None in serialised["y_front"]
    assert 0.0 not in [v for v in serialised["y_front"] if v is not None]
    text = json.dumps(serialised, allow_nan=False)
    assert "NaN" not in text


def test_profile_records_the_axis_convention_it_used():
    points, _labels = synthetic_head()
    profile = dm.silhouette_profiles(points)
    assert profile["axes"]["up"] == "+z"
    assert profile["axes"]["front"] == "-y"
    assert "CHARACTER LEFT" in profile["axes"]["lateral"]
    assert "VIEWER'S RIGHT" in profile["axes"]["warning"]


def test_profile_refuses_too_few_points():
    with pytest.raises(dm.DefectMapError, match="at least 3 points"):
        dm.silhouette_profiles(np.zeros((2, 3)))


def test_profile_refuses_a_flat_point_set():
    points = box_points((0.0, 0.0, 1.70), (0.30, 0.26, 0.0))
    with pytest.raises(dm.DefectMapError, match="zero height"):
        dm.silhouette_profiles(points)


def test_profile_refuses_the_wrong_shape():
    with pytest.raises(dm.DefectMapError, match=r"\(N, 3\)"):
        dm.silhouette_profiles(np.zeros((10, 2)))


def test_profile_refuses_too_few_slices():
    points, _labels = synthetic_head()
    with pytest.raises(dm.DefectMapError, match="at least 4 slices"):
        dm.silhouette_profiles(points, slices=3)
