"""The cavity bag's geometry: a ring becomes ring -> loops -> hub with one consistent inward orientation; every face faces a camera in front of the opening; a point in the bag has positive clearance, one outside negative; the loops keep an absolute
minimum size when the ring is nearly closed and grow with it when open."""
import numpy as np

from tools.phase import cavity_bag_geom as G

BACK = [0, 1, 0]


def _ring(n=24, w=0.02, h=0.004, y=0.0):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.1                                      # off the atan2 branch cut (a real ring never has a vertex exactly at +-pi)
    rng = np.random.default_rng(3)
    P = np.stack([w * np.cos(th), np.full(n, y), h * np.sin(th)], axis=1)
    return P[rng.permutation(n)]                                                               # unordered, as a mesh gives it


LOOPS = [{"depth_mm": 8, "width_scale": 0.95, "height_scale": 1.5, "min_half_height_mm": 8, "min_half_width_mm": 10}, {"depth_mm": 20, "width_scale": 0.8, "height_scale": 1.2, "min_half_height_mm": 6, "min_half_width_mm": 8}]


def test_the_ring_is_ordered_by_angle_and_the_bag_has_the_expected_layout():
    order, theta = G.order_ring(_ring(), BACK)
    assert len(order) == 24 and np.all(np.diff(theta) > 0)
    V, faces, meta = G.build_bag(_ring(), BACK, LOOPS, 0.034)
    assert V.shape == (24 * 3 + 1, 3) and len(faces) == 24 * 2 + 24
    assert all(len(f) == 4 for f in faces[:48]) and all(len(f) == 3 for f in faces[48:])
    assert abs(V[-1][1] - 0.034) < 1e-9                                                       # the hub sits hub_depth behind the ring plane


def test_every_judged_bag_face_faces_the_front_camera_and_the_orientation_is_inward():
    V, faces, meta = G.build_bag(_ring(), BACK, LOOPS, 0.034)
    judged = [f for f, j in zip(faces, meta["judge"]) if j]
    assert not meta["judge"][:24].any() and meta["judge"][24:].all()                            # ring -> L1 flares (taller than the ring): hidden behind the rim, not judged; L1 -> L2 narrows and the hub cone are judged
    assert G.front_facing(V, judged, meta["camera"]) == 1.0
    assert G.front_facing(V, [list(reversed(f)) for f in judged], meta["camera"]) == 0.0


def test_containment_sign_is_positive_inside_and_negative_outside():
    V, faces, meta = G.build_bag(_ring(), BACK, LOOPS, 0.034)
    inside = np.array([[0.0, 0.010, 0.0], [0.0, 0.015, 0.004], [0.003, 0.020, -0.003]])
    outside = np.array([[0.0, 0.010, 0.020], [0.0, 0.015, -0.015], [0.040, 0.010, 0.0]])
    assert (G.signed_clearance(inside, V, faces) > 0.001).all()
    assert (G.signed_clearance(outside, V, faces) < 0).all()


def test_loops_keep_a_minimum_when_the_ring_is_closed_and_grow_when_it_opens():
    closed = G.plan_loops(_ring(h=0.0008), BACK, LOOPS)
    opened = G.plan_loops(_ring(h=0.0075), BACK, LOOPS)
    hw, hh = G.ring_extent(_ring(h=0.0075), BACK)
    assert abs(closed[0]["H"] - 0.008) < 1e-9 and abs(closed[1]["H"] - 0.006) < 1e-9             # the absolute minimum rules a closed mouth
    assert abs(opened[0]["H"] - hh * 1.5) < 1e-9 and opened[0]["H"] > closed[0]["H"]            # the scale rules an open one
    assert abs(closed[0]["W"] - hw * 0.95) < 1e-9                                               # width follows the ring (10 mm minimum is below it)


def test_the_same_ring_order_is_used_for_every_key_layout():
    P = _ring()
    V1, f1, m1 = G.build_bag(P, BACK, LOOPS, 0.034)
    V2, f2, m2 = G.build_bag(P + np.array([0, 0, 0.003]), BACK, LOOPS, 0.034)                   # a translated key keeps the order and the faces
    assert list(m1["order"]) == list(m2["order"]) and f1 == f2


def test_a_zero_blend_loop_is_the_ring_shape_scaled_and_a_full_blend_is_the_ellipse():
    P = _ring()
    order, theta = G.order_ring(P, BACK)
    Ps = P[order]
    C = Ps.mean(axis=0)
    hw, hh = G.ring_extent(Ps, BACK)
    shaped = G.loop_points(theta, C, BACK, 0.004, hw * 1.2, hh * 2.0, ring_xyz=Ps, ellipse_blend=0.0)
    d = shaped - C
    assert np.allclose(d[:, 1], 0.004) and np.allclose(d[:, 0], (Ps - C)[:, 0] * 1.2) and np.allclose(d[:, 2], (Ps - C)[:, 2] * 2.0)
    ell = G.loop_points(theta, C, BACK, 0.004, hw * 1.2, hh * 2.0, ring_xyz=Ps, ellipse_blend=1.0)
    assert np.allclose(ell, G.loop_points(theta, C, BACK, 0.004, hw * 1.2, hh * 2.0))


def test_a_ring_relative_loop_steps_behind_each_ring_vertex():
    P = _ring()
    order, theta = G.order_ring(P, BACK)
    Ps = P[order] + np.outer(np.linspace(-0.003, 0.003, len(order)), np.array([0, 1, 0]))      # a tilted ring: depths vary per vertex
    V, faces, meta = G.build_bag(Ps, BACK, [{"depth_mm": 0.5, "relative_to_ring": True, "min_half_height_mm": 8, "min_half_width_mm": 10}] + LOOPS, 0.034)
    n = len(order)
    ring_depth = (V[:n] - meta["centre"]) @ np.array([0, 1, 0])
    l0_depth = (V[n:2 * n] - meta["centre"]) @ np.array([0, 1, 0])
    assert np.allclose(l0_depth - ring_depth, 0.0005)
    assert np.allclose((V[2 * n:3 * n] - meta["centre"]) @ np.array([0, 1, 0]), 0.008)         # the next loop is a plane


def test_the_floor_may_be_deeper_than_the_ceiling_without_moving_the_corners():
    P = _ring()
    order, theta = G.order_ring(P, BACK)
    Ps = P[order]
    C = Ps.mean(axis=0)
    pts = G.loop_points(theta, C, BACK, 0.004, 0.02, 0.006, H_down=0.012)
    z = (pts - C)[:, 2]
    assert abs(z.max() - 0.006 * np.sin(theta).max()) < 1e-9 and abs(z.min() - 0.012 * np.sin(theta).min()) < 1e-9     # ceiling at H, floor at H_down (the ring's angles are not evenly spaced: compare at its own angles)
    lp = G.plan_loops(Ps, BACK, [{"depth_mm": 1, "min_half_height_mm": 6, "min_half_height_down_mm": 12}])[0]
    assert abs(lp["H"] - 0.006) < 1e-9 and abs(lp["H_down"] - 0.012) < 1e-9
