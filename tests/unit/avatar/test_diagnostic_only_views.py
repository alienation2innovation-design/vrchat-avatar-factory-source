"""A diagnostic-only close-up is numbers in the master frame, never a
canonical camera, and moves nothing but the aim."""
from __future__ import annotations

import numpy as np
import pytest

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import fast_preview as FP
from blender_scripts.authoring.lord_z import whole_character_boards as W

OFFSET = [0.000426, 0.134623006, 0.95015502]


def _segments():
    # rig-frame bones: floor at zero, chest around z = 1.25
    return [("Chest", "torso", np.array([0.0, 0.13, 1.20]), np.array([0.0, 0.13, 1.30])),
            ("UpperChest", "torso", np.array([0.0, 0.13, 1.30]), np.array([0.0, 0.13, 1.40])),
            ("Hips", "torso", np.array([0.0, 0.13, 0.95]), np.array([0.0, 0.13, 1.05]))]


def test_jewellery_spec_lands_in_the_master_frame():
    spec = FP.close_up_spec("jewellery", _segments(), OFFSET)
    aim = np.array(spec["look_at_m"])
    # rig z 1.20..1.40 centred at 1.30, minus the 0.95015502 offset
    assert aim[2] == pytest.approx(1.30 - 0.95015502, abs=1e-9)
    assert aim[1] == pytest.approx(0.13 - 0.134623006, abs=1e-9)
    assert spec["focal_mm"] == 85.0
    assert spec["bones"] == ["UpperChest", "Chest"]
    eye = np.array(spec["position_m"]) - aim
    assert eye[1] < 0                       # looks from the front
    assert np.linalg.norm(eye) == pytest.approx(0.2 * 3.4, abs=1e-9)


def test_a_spec_is_plain_numbers_so_two_scenes_can_share_it():
    spec = FP.close_up_spec("jewellery", _segments(), OFFSET)
    for key in ("position_m", "look_at_m"):
        assert all(isinstance(v, float) for v in spec[key]) and len(spec[key]) == 3


def test_an_unknown_close_up_is_refused():
    with pytest.raises(common.JobError):
        FP.close_up_spec("pendant-front", _segments(), OFFSET)


def test_a_close_up_without_its_bones_is_refused():
    with pytest.raises(common.JobError):
        FP.close_up_spec("jewellery", [_segments()[2]], OFFSET)


def test_no_close_up_shares_a_name_with_a_canonical_camera():
    names = {row[0] for row in FP.CLOSE_UPS}
    assert not names & set(W.CANONICAL_CAMERAS)
    assert "jewellery" in names
