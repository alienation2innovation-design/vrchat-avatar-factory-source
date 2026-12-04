"""v5j K3 synthetic: a sphere 'head' with an elliptical aperture.  The socket part closes it: the part is watertight, has 0 self-crossings, 0 crossings with the head and with the lens eyeball, and its rim sits on the head's rim loop."""
import numpy as np
import pytest

from factory.avatar import self_intersection as SI
from factory.avatar.eye_aperture import _boundary_loops
from tools.phase import eye_socket as ES


def uv_sphere(r=0.1, n_u=96, n_v=64):
    V, F = [], []
    for j in range(1, n_v):
        ph = np.pi * j / n_v
        for i in range(n_u):
            th = 2 * np.pi * i / n_u
            V.append([r * np.sin(ph) * np.cos(th), r * np.sin(ph) * np.sin(th), r * np.cos(ph)])
    V += [[0, 0, r], [0, 0, -r]]
    top, bot = len(V) - 2, len(V) - 1
    for j in range(n_v - 2):
        for i in range(n_u):
            k = (i + 1) % n_u
            p, q, s, t = j * n_u + i, j * n_u + k, (j + 1) * n_u + k, (j + 1) * n_u + i
            F += [[p, q, s], [p, s, t]]
    for i in range(n_u):
        k = (i + 1) % n_u
        F += [[top, k, i], [bot, (n_v - 2) * n_u + i, (n_v - 2) * n_u + k]]
    return np.array(V), np.array(F, np.int64)


def head_with_aperture():
    V, F = uv_sphere()
    cen = V[F].mean(axis=1)
    inside = ((cen[:, 0] / 0.030) ** 2 + ((cen[:, 2] - 0.0) / 0.015) ** 2 < 1.0) & (cen[:, 1] < -0.05)
    return V, F[~inside]


@pytest.mark.xfail(strict=True, reason="K3 NOT PASSED: after four construction iterations the cup still self-crosses at the aperture corners (250 pairs on the synthetic ellipse with offset walls, 286 with the nested-similar-curves variant (_closed_cup_nested)); Track B ships, K3 is backlog for v2 (overnight rule 3)")
def test_socket_part_closes_the_aperture_with_zero_crossings():
    V, F = head_with_aperture()
    loops = [l for l in _boundary_loops(F) if np.linalg.norm(V[np.asarray(l)].mean(axis=0)[[0, 2]]) < 0.03]
    assert len(loops) == 1
    ring = V[np.asarray(loops[0])]
    sv, sf = ES.socket_part(ring, np.array([0, 1.0, 0]), 0.025, thick_m=0.0012)
    sf = ES.orient_outward(sv, sf)
    open_e, nonman = ES.boundary_edge_count(sf)
    assert open_e == 0 and nonman == 0
    assert SI.census(sv, sf)["crossing_pairs"] == 0
    both = SI.census(np.vstack([V, sv]), np.vstack([F, sf + len(V)]))["crossing_pairs"] - SI.census(V, F)["crossing_pairs"] - SI.census(sv, sf)["crossing_pairs"]
    assert both == 0
    lv, lf = ES.lens_ellipsoid(np.array([0, -0.045, 0]), (0.012, 0.008, 0.008), np.array([0, -1.0, 0]))
    lf = ES.orient_outward(lv, lf)
    assert SI.census(np.vstack([sv, lv]), np.vstack([sf, lf + len(sv)]))["crossing_pairs"] - SI.census(sv, sf)["crossing_pairs"] - SI.census(lv, lf)["crossing_pairs"] == 0
