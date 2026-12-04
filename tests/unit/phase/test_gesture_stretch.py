"""tools/phase/gesture_stretch: the metric the left-hand criterion names, on synthetic arrays (no Unity)."""
import numpy as np

from tools.phase import gesture_stretch as GS


def _hand():
    """Two fingers of one hand as two edge chains (vertices 0-3 and 4-7) joined at the palm (8); the right hand is vertex 9-11."""
    rest = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [3, 1, 0], [-1, 0.5, 0], [10, 0, 0], [11, 0, 0], [10, 1, 0]], float) * 0.01
    tris = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [8, 0, 4], [9, 10, 11]])
    sides = np.array(["Left"] * 9 + ["Right"] * 3, dtype=object)
    return rest, tris, sides


def _poses(rest, moved=None):
    poses = {}
    for side in ("L", "R"):
        for g in GS.GESTURES:
            poses["%s_%s" % (g, side)] = rest.copy()
    for name, (v, to) in (moved or {}).items():
        poses[name][v] = to
    return poses


def test_a_clean_hand_measures_zero_and_the_gesture_set_is_the_declared_one():
    rest, tris, sides = _hand()
    res = GS.measure_arrays(rest, _poses(rest), tris, sides)
    assert res["complete"] and res["metrics"] == {"hand_edges_over_3x_max": 0} and res["missing_poses"] == []
    names = [p["name"] for p in GS.pose_spec()]
    assert names[0] == "rest" and set(names[1:]) == {"%s_%s" % (g, s) for g in ("peace", "point", "rock", "open", "fist") for s in ("L", "R")}


def test_a_vertex_that_flies_with_the_other_finger_is_counted_in_the_gestures_where_fingers_part():
    rest, tris, sides = _hand()
    res = GS.measure_arrays(rest, _poses(rest, {"peace_L": (6, [0.02, 0.08, 0.0])}), tris, sides)       # a vertex of the second finger pulled 7 cm away
    assert res["poses"]["peace_L"]["hand_edges_over_3x"] > 0 and res["metrics"]["hand_edges_over_3x_max"] == res["poses"]["peace_L"]["hand_edges_over_3x"]
    assert res["poses"]["peace_L"]["worst_edge"]["posed_mm"] > 3 * res["poses"]["peace_L"]["worst_edge"]["rest_mm"]
    fist = GS.measure_arrays(rest, _poses(rest, {"fist_L": (6, [0.02, 0.08, 0.0])}), tris, sides)       # the same stretch in a fist is reported, but the criterion is about parting fingers
    assert fist["poses"]["fist_L"]["hand_edges_over_3x"] > 0 and fist["metrics"]["hand_edges_over_3x_max"] == 0


def test_a_dump_that_lacks_a_criterion_gesture_emits_no_metric():
    rest, tris, sides = _hand()
    poses = _poses(rest)
    del poses["rock_R"]
    res = GS.measure_arrays(rest, poses, tris, sides)
    assert not res["complete"] and res["metrics"] == {} and "rock_R" in res["missing_poses"]


def test_hand_vertices_are_the_ones_a_hand_or_digit_bone_carries_most():
    bones = ["Hips", "LeftHand", {"name": "LeftIndexDistal"}, "RightRingProximal", "LeftLowerArm"]
    sides = GS.hand_sides(bones, np.array([0, 1, 2, 3, 4]))
    assert list(sides) == ["", "Left", "Left", "Right", ""]
