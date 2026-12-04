"""S6-T profile fit and shell primitives (synthetic)."""
import numpy as np

from tools.phase import s6_profile as PR
from tools.phase import s6_shell as SH
from tools.phase import s6t_run as T


def _tube(r, z0, z1, nt=64, nz=60, cx=0.0, cy=0.0):
    V = []
    for k in range(nz + 1):
        z = z0 + (z1 - z0) * k / nz
        for i in range(nt):
            a = 2 * np.pi * i / nt
            V.append([cx + r * np.cos(a), cy + r * np.sin(a), z])
    return np.array(V)


def test_profile_fit_lifts_a_narrow_tube_off_a_wider_limb_by_shape_not_push():
    # Exercise the measured leg family directly. Two disconnected tubes are
    # not a measured pelvis ring: that old fixture left whole polar sectors
    # empty and silently fabricated 1 m radii in the unused pelvis assertion.
    body = _tube(0.05, 0.10, 0.90, nz=160, nt=192, cx=0.10)
    garment = _tube(0.04, 0.10, 0.90, nz=160, nt=192, cx=0.10)
    params = dict(z_lo=0.05, z_leg_hi=0.95, z_pel_lo=0.90, z_hi=1.06, cuff_top=0.0, cuff_m=0.004, clear_m=0.010, f_min=0.5, f_max=2.2, z_smooth=3, z_smooth_cuff=1, th_dilate=1, th_smooth=1)
    model = PR.ring_model(garment, body, 0.10, 0.91, params, 0.0)
    out = PR._lookup(model, garment)
    assert np.isfinite(out).all()
    # every garment vertex of the left tube is now at least clear_m outside the limb surface (about its axis)
    L = out[(out[:, 0] > 0.02) & (out[:, 2] > 0.2) & (out[:, 2] < 0.8)]
    r = np.hypot(L[:, 0] - 0.10, L[:, 1])
    assert r.min() >= 0.05 + 0.009
    assert r.max() <= 0.05 + 0.030                                                        # and not blown up: a shape correction of a few mm, not a wild expansion


def test_prune_peninsulas_removes_a_dangling_face():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [3, 3, 0], [2, 1, 0]], float)
    F = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 6, 3], [4, 5, 6]])                  # the last face hangs off the strip by one edge only
    keep = SH.prune_peninsulas(F, np.ones(len(F), bool), rounds=1, min_neighbours=2)
    assert not keep[4] and keep[1] and keep[2]


def test_weld_map_keeps_face_indices():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2], [3, 4, 5]])
    W, inv, G = T.weld_map(V, F)
    assert len(W) == 4 and G.shape == F.shape and G[0, 1] == G[1, 0] and G[0, 2] == G[1, 2]


def test_clean_topology_repairs_a_nonmanifold_edge():
    V = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [0.5, 0, 1], [0.5, 0, -1]], float)
    F = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])                                       # three faces on the edge (0,1)
    assert SH.census(F, expected=1)["nonmanifold_edges"] == 1
    V2, F2, rep = SH.clean_topology(V, F)
    assert SH.census(F2, expected=1)["nonmanifold_edges"] == 0 and rep["nonmanifold_faces_removed"] == 1
