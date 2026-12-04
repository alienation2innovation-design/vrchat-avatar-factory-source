"""The checked limb view frame (Codex arm-cause audit 2026-11-17: swapped inner / outer cameras and mirrored offline previews)."""
import numpy as np
import pytest

from factory.qa import limb_view_frame as VF

ELBOW_L, WRIST_L = np.array([0.4099, 0.0247, 1.129]), np.array([0.5153, -0.003, 1.0024])      # z4m left forearm joints (metres)
MIRROR = np.array([-1.0, 1.0, 1.0])
CHEST = np.array([0.0, -0.0454, 1.12])


def test_the_lateral_camera_stands_outside_the_limb_and_the_medial_camera_on_the_body_side_for_both_arms():
    for side, e, w in (("left", ELBOW_L, WRIST_L), ("right", ELBOW_L * MIRROR, WRIST_L * MIRROR)):
        lat, med = VF.to_camera("lateral", side, w - e), VF.to_camera("medial", side, w - e)
        assert (lat[0] > 0.5) == (side == "left") and np.allclose(lat, -med)
        assert abs(float(lat @ (w - e))) < 1e-9                                                   # square onto the limb
        assert VF.camera_position_problems("lateral", side, lat, CHEST, e) == [] and VF.camera_position_problems("medial", side, med, CHEST, e) == []
        assert VF.camera_position_problems("lateral", side, med, CHEST, e) and VF.camera_position_problems("medial", side, lat, CHEST, e)     # swapped cameras are caught against the body


def test_outer_and_inner_are_only_older_names_of_lateral_and_medial():
    a = WRIST_L - ELBOW_L
    assert np.allclose(VF.to_camera("outer", "left", a), VF.to_camera("lateral", "left", a)) and np.allclose(VF.to_camera("inner", "left", a), VF.to_camera("medial", "left", a))
    with pytest.raises(ValueError):
        VF.to_camera("palm", "left", a)


def test_the_round_4_and_5_outer_camera_was_on_the_body_side():
    """the old scripts took the +X side vector as a camera-to-scene look direction and then negated it for the camera: the camera called outer stood at -X"""
    a = (WRIST_L - ELBOW_L) / np.linalg.norm(WRIST_L - ELBOW_L)
    front = -VF.FORWARD - a * float(-VF.FORWARD @ a)
    side = np.cross(a, front / np.linalg.norm(front))
    old_outer_to_camera = -(side if side[0] > 0 else -side)
    assert VF.camera_position_problems("outer", "left", old_outer_to_camera, CHEST, ELBOW_L) == ["the lateral view of the left limb has its camera on the body side"]


def test_front_and_back_cameras_follow_the_way_the_avatar_faces():
    f = VF.to_camera("front", "left", WRIST_L - ELBOW_L)
    assert f[1] < -0.9 and np.allclose(VF.to_camera("back", "left", WRIST_L - ELBOW_L), -f)
    assert VF.camera_position_problems("front", "left", -f, CHEST, ELBOW_L) == ["the front view has its camera behind the avatar"]


def test_the_image_basis_is_right_handed_for_the_viewer_and_a_mirrored_one_is_refused():
    for view in VF.VIEWS:
        r, u, c = VF.screen_basis(VF.to_camera(view, "left", WRIST_L - ELBOW_L), up=-(WRIST_L - ELBOW_L))
        assert VF.check_basis(r, u, c) == [] and np.allclose(np.cross(r, u), c)
        assert VF.check_basis(-r, u, c) == ["the image is MIRRORED: right x up points away from the camera (the two conventions for the view vector were mixed)"]
    # the round-5 offline renderer: right = cross(up, toward) with `toward` pointing INTO the scene
    c = VF.to_camera("front", "left", WRIST_L - ELBOW_L)
    up = VF.screen_basis(c, up=-(WRIST_L - ELBOW_L))[1]
    assert VF.check_basis(np.cross(up, -c), up, c)


def test_what_the_viewer_sees_whole_character():
    r, u, c = VF.screen_basis(VF.to_camera("front", "left"))
    assert np.allclose(r, VF.LEFT) and np.allclose(u, VF.UP)                                      # facing the avatar, its left is on the right of the image
    r, u, c = VF.screen_basis(VF.to_camera("lateral", "left"))
    assert np.allclose(r, -VF.FORWARD)                                                            # left lateral view: the avatar faces the left of the image
    r, u, c = VF.screen_basis(VF.to_camera("lateral", "right"))
    assert np.allclose(r, VF.FORWARD)                                                             # right lateral view: it faces the right of the image


def test_the_blender_rotation_rows_are_the_same_basis():
    c = VF.to_camera("medial", "right", (WRIST_L - ELBOW_L) * MIRROR)
    rows = np.array(VF.blender_view_rotation(c, up=-(WRIST_L - ELBOW_L) * MIRROR))
    assert VF.check_basis(rows[0], rows[1], rows[2]) == [] and np.allclose(rows[2], c)
