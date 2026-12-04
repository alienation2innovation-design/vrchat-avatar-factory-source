"""The Unity -> Blender frame conversion of per-pose bone matrices: a bone rotated in the Blender frame, seen through the Unity frame map and converted back, gives the same skinning matrix; the map is a reflection."""
import numpy as np

from tools.phase import unity_pose_dump_to_npz as U


def _rot_z(deg):
    t = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    return m


def test_a_blender_frame_rotation_survives_the_round_trip_through_the_unity_frame():
    T = U.T_BLENDER_TO_UNITY
    rest_b = np.eye(4)
    rest_b[:3, 3] = [0.1, -0.2, 0.9]                                   # the bone's rest world matrix, Blender frame
    pose_b = rest_b @ _rot_z(40)                                       # the same bone after a rotation about its own z
    # the Unity world matrices of the same bones (the frame map applied)
    w_rest, w_pose = T @ rest_b @ np.linalg.inv(T), T @ pose_b @ np.linalg.inv(T)
    m = U.skinning_matrices(np.array([w_pose]), np.array([w_rest]))[0]
    expected = pose_b @ np.linalg.inv(rest_b)                          # the skinning matrix computed directly in the Blender frame
    assert np.allclose(m, expected, atol=1e-9)
    p = np.array([0.3, 0.1, 0.5, 1.0])
    assert np.allclose(m @ p, expected @ p)


def test_the_frame_map_is_a_reflection_so_winding_must_flip():
    assert np.linalg.det(U.T_BLENDER_TO_UNITY[:3, :3]) < 0


def test_unity_matrices_are_read_column_major():
    bones = {"bone_names": ["a"], "poses": {"p": [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1]]}}   # Matrix4x4 prints m[0..15] column by column: translation in the last four
    m = U.bone_matrices(bones, ["a"], "p")[0]
    assert np.allclose(m[:3, 3], [5, 6, 7])


# ----- the regression guard for the offline-vs-Editor pose mismatch
import pytest  # noqa: E402


def test_constructions_refuse_poses_that_are_not_from_the_unity_solver():
    offline = {"mats": np.zeros((1, 1, 4, 4))}
    with pytest.raises(U.OfflinePoses):
        U.require_unity_poses(offline, what="a banner construction")
    assert "allowed" in U.require_unity_poses(offline, allow_offline=True)          # an explicit, recorded opt-out
    assert U.require_unity_poses({U.SOURCE_KEY: np.array(U.SOURCE_UNITY)}) == U.SOURCE_UNITY


def test_pose_agreement_reports_how_far_two_pose_sets_put_the_same_bone():
    a = {"bone_names": np.array(["b"]), "pose_names": np.array(["sit"]), "mats": np.eye(4)[None, None].copy()}
    b = {"bone_names": np.array(["b"]), "pose_names": np.array(["sit"]), "mats": np.eye(4)[None, None].copy()}
    b["mats"][0, 0, :3, 3] = [0.0, 0.08, 0.095]                                   # the measured offline-vs-Editor sit offset was of this size
    r = U.pose_agreement(a, b)["sit"]
    assert abs(r["max_m"] - np.hypot(0.08, 0.095)) < 1e-4
    assert U.pose_agreement(a, a)["sit"]["max_m"] == 0.0
