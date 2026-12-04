"""The wrist station is measured on the ARM's own component, by location.

Negative fixtures: a torso inside the capsule but not connected to the hand
is not the arm; a station cutting two arm contours is never chosen."""
from __future__ import annotations

import numpy as np

from blender_scripts.qa import wrist_component_sweep as S


def _strip(x0, x1, y=0.0, n=6):
    """A connected strip of triangles along x, at height y."""
    xs = np.linspace(x0, x1, n)
    pts = [(x, y, 0.0) for x in xs] + [(x, y + 0.01, 0.0) for x in xs]
    tris = []
    for i in range(n - 1):
        tris += [(i, i + 1, n + i), (i + 1, n + i + 1, n + i)]
    return np.array(pts, dtype=float), np.array(tris, dtype=np.int64)


def test_capsule_distance_is_distance_to_the_segment():
    d = S.capsule_distance([[0.5, 0.2, 0], [2.0, 0, 0], [-1.0, 0, 0]], [0, 0, 0], [1, 0, 0])
    assert np.allclose(d, [0.2, 1.0, 1.0])


def test_a_nearby_body_part_not_connected_to_the_hand_is_not_the_arm():
    arm_p, arm_t = _strip(0.0, 1.0, y=0.0)
    torso_p, torso_t = _strip(0.2, 0.8, y=0.03)         # inside the capsule, disconnected
    pts = np.vstack([arm_p, torso_p])
    tris = np.vstack([arm_t, torso_t + len(arm_p)])
    arm = S.arm_component(pts, tris, [0, 0, 0], [1, 0, 0], 0.1, seed_point=[1.0, 0.0, 0.0])
    assert set(arm.tolist()) == set(range(len(arm_t)))


def test_the_narrowest_station_is_chosen_only_among_single_ring_stations():
    rows = [
        {"station_m": -0.10, "closed_contours": 1, "ring": {"perimeter_m": 0.28}},
        {"station_m": -0.06, "closed_contours": 1, "ring": {"perimeter_m": 0.267}},
        {"station_m": -0.04, "closed_contours": 2, "ring": {"perimeter_m": 0.20}},   # a lobe: never
        {"station_m": -0.02, "closed_contours": 0, "ring": None},
    ]
    assert S.narrowest_single(rows)["station_m"] == -0.06
    assert S.narrowest_single([rows[2], rows[3]]) is None


def test_the_ring_is_picked_by_location_not_by_size():
    near = {"closed": True, "centroid": [0.0, 0.0, 0.0], "perimeter_m": 0.2}
    far_big = {"closed": True, "centroid": [0.3, 0.0, 0.0], "perimeter_m": 1.1}
    ring, closed = S.ring_at([far_big, near], np.zeros(3))
    assert ring is near and closed == 2
