"""th3 thumb CMC re-seat: the pure planning helpers (numpy only, no Blender)."""
import numpy as np
import pytest

from blender_scripts.authoring.hand import th3_plan as tp


def test_back_project_moves_only_along_the_bone_axis():
    head, tail = [0.0, 0.0, 0.0], [0.0, 0.02, 0.0]
    p = tp.back_project(head, tail, 45.0)
    assert np.allclose(p, [0.0, -0.045, 0.0])
    # direction of head->tail is unchanged when the head is moved along it
    d0 = tp.unit(np.array(tail) - head)
    d1 = tp.unit(np.array(tail) - p)
    assert np.allclose(d0, d1)


def test_symmetric_pair_is_an_exact_mirror_pair():
    cl, cr = np.array([25.0, 55.0, 4.0]), np.array([26.0, -58.0, 5.0])
    ml, mr = tp.symmetric_pair(cl, cr)
    assert np.allclose(mr, tp.mirrored(ml))
    assert np.allclose(ml, [25.5, 56.5, 4.5])


def test_frame_round_trip():
    frame = {"wrist": [1.0, 2.0, 3.0], "F": [1, 0, 0], "S": [0, 1, 0], "N": [0, 0, 1]}
    p = np.array([4.0, 6.0, 8.0])
    assert np.allclose(tp.from_frame(tp.to_frame(p, frame), frame), p)


def test_segment_param_clips_and_measures_distance():
    a, b = [0, 0, 0], [10, 0, 0]
    s, p, raw = tp.segment_param([[5, 3, 0], [-4, 0, 0], [15, 0, 0]], a, b)
    assert np.allclose(s, [0.5, 0.0, 1.0])
    assert np.allclose(p, [3.0, 4.0, 5.0])
    assert raw[2] > 1.0 and raw[1] < 0.0


def test_support_target_rises_along_the_metacarpal_and_fades_sideways():
    r0 = 0.015
    on_axis = [tp.support_target(s, 0.0, r0, 0.1, 0.9, 1.0) for s in (0.0, 0.3, 0.6, 1.0)]
    assert on_axis == sorted(on_axis) and on_axis[0] == 0.0 and on_axis[-1] == 1.0
    off = [tp.support_target(1.0, p, r0, 0.1, 0.9, 1.0) for p in (0.0, 1.5 * r0, 2.0 * r0, 3 * r0)]
    assert off == sorted(off, reverse=True) and off[-1] == 0.0


def test_raise_never_lowers_and_keeps_the_row_total():
    old = {"Hand": 0.7, "LeftThumbProximal": 0.2, "LeftIndexProximal": 0.1}
    assert tp.raise_bone_weight(old, "LeftThumbProximal", 0.1) is None
    new = tp.raise_bone_weight(old, "LeftThumbProximal", 0.6)
    assert new["LeftThumbProximal"] == pytest.approx(0.6)
    assert sum(new.values()) == pytest.approx(1.0)
    assert new["Hand"] / new["LeftIndexProximal"] == pytest.approx(7.0)


def test_set_can_lower_and_keeps_the_row_total():
    old = {"Hand": 0.1, "LeftThumbProximal": 0.9}
    new = tp.set_bone_weight(old, "LeftThumbProximal", 0.4)
    assert new["LeftThumbProximal"] == pytest.approx(0.4)
    assert new["Hand"] == pytest.approx(0.6)
    assert tp.set_bone_weight(old, "LeftThumbProximal", 0.9) is None


def test_rotate_about_preserves_distance_to_the_pivot():
    p = tp.rotate_about([1.0, 0.0, 0.0], [0, 0, 0], [0, 0, 1], 90.0)
    assert np.allclose(p, [0.0, 1.0, 0.0], atol=1e-9)
    q = tp.rotate_about([3.0, 4.0, 5.0], [1, 1, 1], [1, 2, 3], 37.0)
    assert np.linalg.norm(q - 1.0) == pytest.approx(np.linalg.norm(np.array([3.0, 4.0, 5.0]) - 1.0))


def test_declared_hinge_closes_toward_the_target():
    pivot, tip, target = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.0, 1.0, 0])
    H, _ = tp.declared_hinge(pivot, tip, target)
    moved = tp.rotate_about(tip, pivot, H, 30.0)
    assert np.linalg.norm(moved - target) < np.linalg.norm(tip - target)


def test_best_opposition_hinge_is_mirror_consistent_and_refuses_when_nothing_qualifies():
    pivot = np.array([0.0, 0.0, 0.0])
    tip = np.array([1.0, 0.4, 0.4])
    N, F, fd = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, -1.0, 0])
    H, st = tp.best_opposition_hinge(pivot, tip, [1.0, 0.0, 0.0], N, fd, step_deg=1.0)
    assert H is not None and abs(H @ np.array([1.0, 0, 0])) < 1e-9
    # mirror the whole scene across S (y): the hinge is the axial-vector image
    tip_m, fd_m = tip * [1, -1, 1], fd * [1, -1, 1]
    Hm, st_m = tp.best_opposition_hinge(pivot, tip_m, [1.0, 0.0, 0.0], N, fd_m, step_deg=1.0)
    assert st_m["into_mm"] == pytest.approx(st["into_mm"], rel=1e-6)
    assert st_m["finger_side_mm"] == pytest.approx(st["finger_side_mm"], rel=1e-6)
    # a tip that is already at the palm plane and cannot move palmar+side: refused
    Hn, why = tp.best_opposition_hinge(pivot, [1.0, 0, 0], [1.0, 0, 0], N, fd,
                                       min_palmar=0.99, min_side=0.99)
    assert Hn is None and isinstance(why, str)
