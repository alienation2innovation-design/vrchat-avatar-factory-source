"""Review cameras are DERIVED from the avatar's own geometry and cover every view the coverage check requires; an unmeasurable source raises."""
import numpy as np
import pytest

from factory.carrier import review_cameras as RC
from factory.qa import carrier_visual_coverage as V


def box(c, s, n=60000, seed=0):
    return np.random.default_rng(seed).uniform(-.5, .5, (n, 3)) * np.array(s) + np.array(c)


def humanoid(scale=1.0, shift=(0.0, 0.0, 0.0)):
    parts = [box([.1, .45, 0], [.12, .9, .12]), box([-.1, .45, 0], [.12, .9, .12]), box([0, 1.15, 0], [.34, .5, .2]), box([0, 1.45, 0], [.1, .1, .1]), box([0, 1.65, 0], [.2, .3, .2]),
             box([.35, 1.0, 0], [.1, .6, .1]), box([-.35, 1.0, 0], [.1, .6, .1])]
    return np.vstack(parts) * scale + np.array(shift)


def test_cameras_cover_every_required_view_name():
    names = {n for n, _ in RC.cameras(humanoid())}
    assert set(V.REQUIRED_CAMERAS) <= names


def test_cameras_follow_the_avatars_own_size_and_position_not_fixed_coordinates():
    a = dict(RC.cameras(humanoid(1.0)))
    b = dict(RC.cameras(humanoid(2.0, shift=(0.0, 5.0, 0.0))))
    assert b["front_full"]["ortho"] == pytest.approx(2.0 * a["front_full"]["ortho"], rel=1e-6)
    assert b["crotch_front"]["target"][1] == pytest.approx(2.0 * a["crotch_front"]["target"][1] + 5.0, abs=0.05)
    assert b["wrist_front_left"]["target"][0] == pytest.approx(2.0 * a["wrist_front_left"]["target"][0], rel=0.02)


def test_landmarks_land_where_the_synthetic_body_has_its_parts():
    L = RC.landmarks(humanoid())
    assert L["crotch_y"] == pytest.approx(0.9, abs=0.02) and L["height"] == pytest.approx(1.8, abs=0.01)
    assert L["arms"]["left"]["hand"][0] > 0 > L["arms"]["right"]["hand"][0]


def test_an_unmeasurable_source_raises_instead_of_guessing():
    with pytest.raises(RC.LandmarkError):
        RC.landmarks(box([0, 0, 0], [1, 0.2, 0.2]))                       # the tallest axis is not Y
    with pytest.raises(RC.LandmarkError):
        RC.landmarks(box([0, 0.9, 0], [0.3, 1.8, 0.2]))                   # a single column: no legs, no gap
