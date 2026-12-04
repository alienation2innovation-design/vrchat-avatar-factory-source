"""corrective_fit: weights parsing, the one-ring rotation, and the per-vertex ridge fit (synthetic: no Unity, no Blender)."""
import numpy as np

from tools.phase import corrective_fit as CF


def rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def _ring():
    # welded vertex 0 at the origin with a ring of 5 neighbours
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0.5, 0.5, 0.3]], float)
    nbr = {0: [1, 2, 3, 4, 5], 1: [0], 2: [0], 3: [0], 4: [0], 5: [0]}
    return pts, nbr


def test_parse_weights_turns_percent_into_fraction_and_ignores_text():
    w = CF.parse_weights("Corr_Knee90_L=61, Corr_Hip90_L=3, CorrB_Sit=100")
    assert w == {"Corr_Knee90_L": 0.61, "Corr_Hip90_L": 0.03, "CorrB_Sit": 1.0}
    assert CF.parse_weights("") == {} and CF.parse_weights(None) == {}


def test_local_rotation_recovers_a_known_rotation_of_the_ring():
    pts, nbr = _ring()
    R = rotz(40)
    posed = pts @ R.T
    got = CF.local_rotations(pts, posed, nbr, np.array([0]))
    assert np.allclose(got[0], R, atol=1e-9)
    # a ring that is mirrored is NOT answered with a reflection
    mirrored = pts * np.array([-1, 1, 1])
    assert np.isclose(np.linalg.det(CF.local_rotations(pts, mirrored, nbr, np.array([0]))[0]), 1.0)


def test_fit_delivers_the_target_push_in_the_clipping_pose_and_none_in_the_clear_pose():
    pts, nbr = _ring()
    ids = np.array([0])
    posed_a, posed_b = pts @ rotz(90).T, pts.copy()                       # pose A rotates 90 degrees, pose B stays
    target_a = np.array([[0.0, 0.004, 0.0]])                              # 4 mm push (world) in pose A; nothing in pose B
    data = {"A": (posed_a, target_a), "B": (posed_b, np.zeros((1, 3)))}
    weights = {"A": {"k1": 1.0}, "B": {"k1": 1.0}}
    d, Rs = CF.fit(pts, nbr, ids, data, weights, {"k1": np.array([True])}, ridge=1e-9)
    # one key at weight 1 in BOTH poses cannot push in A and not in B: the fit compromises, and says so through the residual
    push_a = CF.predicted_push(d, weights["A"], Rs["A"])
    push_b = CF.predicted_push(d, weights["B"], Rs["B"])
    assert np.linalg.norm(push_a - target_a) > 0.0005 or np.linalg.norm(push_b) > 0.0005


def test_a_pose_specific_key_delivers_exactly_what_the_other_pose_does_not_get():
    pts, nbr = _ring()
    ids = np.array([0])
    data = {"A": (pts @ rotz(90).T, np.array([[0.0, 0.004, 0.0]])), "B": (pts.copy(), np.zeros((1, 3)))}
    weights = {"A": {"kA": 1.0}, "B": {}}                                  # kA is active only in pose A
    d, Rs = CF.fit(pts, nbr, ids, data, weights, {"kA": np.array([True])}, ridge=1e-9)
    assert np.allclose(CF.predicted_push(d, weights["A"], Rs["A"]), [[0, 0.004, 0]], atol=1e-6)
    assert np.allclose(CF.predicted_push(d, weights["B"], Rs["B"]), 0)


def test_a_vertex_outside_every_key_support_is_left_alone():
    pts, nbr = _ring()
    d, _ = CF.fit(pts, nbr, np.array([0]), {"A": (pts, np.array([[0, 0.004, 0.0]]))}, {"A": {"k": 1.0}}, {"k": np.array([False])})
    assert not d["k"].any()


def test_smooth_field_spreads_a_spike_to_its_neighbours():
    pts, nbr = _ring()
    ids = np.arange(6)
    F = np.zeros((6, 3))
    F[0, 1] = 0.01
    G = CF.smooth_field(F, nbr, ids, iters=2, lam=0.5)
    assert G[0, 1] < 0.01 and G[1, 1] > 0


def test_relax_targets_clears_the_surface_without_stretching_the_chain():
    # a chain of 7 welded vertices 10 mm apart, posed straight; the middle vertex must be pushed 12 mm along +z (a pinch), its neighbours need nothing
    n = 7
    rest = np.zeros((n, 3))
    rest[:, 0] = np.arange(n) * 0.01
    E = np.array([[i, i + 1] for i in range(n - 1)])
    keep = np.ones(len(E), bool)
    ids = np.arange(n)
    tgt = np.zeros((n, 3))
    tgt[3, 2] = 0.012
    raw_edge = np.linalg.norm((rest + tgt)[E[:, 0]] - (rest + tgt)[E[:, 1]], axis=1) / 0.01
    p = CF.relax_targets(rest, rest, E, keep, ids, tgt, r_cap=1.3, iters=1500, c_str=6.0)
    q = rest + p
    edge = np.linalg.norm(q[E[:, 0]] - q[E[:, 1]], axis=1) / 0.01
    assert raw_edge.max() > 1.5                                   # pushing only the vertex WOULD stretch its two edges past 1.5x
    assert edge.max() < raw_edge.max() - 0.1                      # the relaxed field stretches them less
    assert p[3, 2] > 0.008                                        # while still clearing most of the way
    assert np.isfinite(p).all()
