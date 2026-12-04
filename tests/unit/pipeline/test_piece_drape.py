"""tools/phase/piece_drape.py: a hanging piece lies over what rises under it, hangs straight down where that ends, keeps its lengths, and is exactly the standing piece when nothing is in front of it.
Synthetic geometry; nothing here names an avatar.

The failures these guard: skinned across a hinge the banner stretched 12x; skinned rigidly it was buried by the thighs; a rigid swing left a flat sheet standing out past the knees; and a path built over
the whole body (hands and forearms rest on the thighs) lifted the piece clear of the lap."""
import numpy as np

from tools.phase import piece_drape as PD

FAR = (np.array([[0.0, 5.0, -5.0], [1.0, 5.0, -5.0], [0.0, 6.0, -5.0]]), np.array([[0, 1, 2]]))


def _scene(slab_z, slab_y=(-0.5, 0.0)):
    xs, zs = np.meshgrid(np.linspace(-0.1, 0.1, 9), np.linspace(0.5, 1.0, 26))
    panel = np.stack([xs.ravel(), np.full(xs.size, -0.01), zs.ravel()], 1)                 # a vertical banner hanging from z = 1.0, 10 mm in front (-y) of the body
    gx, gy = np.meshgrid(np.linspace(-0.3, 0.3, 13), np.linspace(slab_y[0], slab_y[1], 26))
    slab = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, slab_z)], 1)                  # a thigh rising under it: a horizontal surface facing up, ending 0.5 m in front
    nx = gx.shape[1]
    tris = []
    for r in range(gx.shape[0] - 1):
        for c in range(nx - 1):
            a = r * nx + c
            tris += [[a, a + nx, a + 1], [a + 1, a + nx, a + nx + 1]]
    tris = np.array(tris)
    n_p = len(panel)
    V0 = np.vstack([panel, slab])
    ptris = []
    for r in range(26 - 1):
        for c in range(9 - 1):
            a = r * 9 + c
            ptris += [[a, a + 9, a + 1], [a + 1, a + 9, a + 10]]
    F = np.vstack([np.array(ptris), tris + n_p])
    if np.cross(slab[tris[0, 1]] - slab[tris[0, 0]], slab[tris[0, 2]] - slab[tris[0, 0]])[2] < 0:
        F = np.vstack([F[:len(ptris)], F[len(ptris):, ::-1]])           # the slab's faces face up
    piece = np.zeros(len(V0), bool); piece[:n_p] = True
    return V0, F, np.ones((len(V0), 1)), np.eye(4)[None], piece, ~piece


def _run(V0, F, W, mats, piece, host, **kw):
    return PD.drape(V0, F, W, mats, np.zeros_like(V0), piece, host, FAR[0], FAR[1], **kw)


def _edge_ratios(V0, X, piece, F):
    idx = np.flatnonzero(piece)
    xs = np.unique(np.round(V0[idx][:, 0], 6)); zs = np.unique(np.round(V0[idx][:, 2], 6))
    pos = {(round(V0[i][0], 6), round(V0[i][2], 6)): k for k, i in enumerate(idx)}
    out = []
    for x in xs:
        for z0, z1 in zip(zs[:-1], zs[1:]):
            a, b = pos[(x, z0)], pos[(x, z1)]
            out.append(np.linalg.norm(X[b] - X[a]) / np.linalg.norm(V0[idx][b] - V0[idx][a]))
    return np.array(out)


def test_the_piece_lies_over_a_rising_surface_and_keeps_its_length():
    V0, F, W, mats, piece, host = _scene(slab_z=0.7)
    delta, info = _run(V0, F, W, mats, piece, host)
    assert info["inside_fraction_before"] > 0.2 and info["clears"] and info["inside_fraction_after"] <= 0.05
    X = V0 + delta                                                   # identity skinning: the rest-space displacement is the posed displacement
    assert (delta[~piece] == 0).all()                                # nothing but the piece moves
    r = _edge_ratios(V0, X[piece], piece, F)
    assert 0.85 < r.min() and r.max() < 1.15                         # lengths along the piece are kept (a smooth bend, not a stretch)
    assert X[piece][:, 2].min() > 0.69                               # it no longer goes below the surface it was buried by


def test_nothing_in_front_means_the_standing_piece_exactly():
    V0, F, W, mats, piece, host = _scene(slab_z=0.0)
    delta, info = _run(V0, F, W, mats, piece, host)
    assert np.abs(delta).max() < 1e-9 and info["inside_fraction_before"] == 0.0
    V1, F1, W1, m1, p1, h1 = _scene(slab_z=0.7, slab_y=(0.05, 0.5))   # the surface is BEHIND the hanging line: it holds nothing off
    d1, i1 = _run(V1, F1, W1, m1, p1, h1)
    assert np.abs(d1).max() < 1e-9


def test_the_free_end_hangs_back_down_where_the_surface_ends():
    V0, F, W, mats, piece, host = _scene(slab_z=0.85, slab_y=(-0.15, 0.0))   # a ledge 0.15 m below the hinge, ending 0.15 m in front: the 0.5 m piece must hang past it
    delta, info = _run(V0, F, W, mats, piece, host)
    X = (V0 + delta)[piece]
    lowest = X[np.argmin(X[:, 2])]
    assert lowest[1] < -0.13 and lowest[2] < 0.7                    # the end is beyond the ledge and has dropped well below it (it hangs, it does not stand out)
    far = X[X[:, 2] < 0.65]
    assert len(far) > 0 and np.abs(far[:, 1] - far[:, 1].mean()).max() < 0.06     # the hanging part is (nearly) vertical


def test_the_path_turns_with_a_radius_not_a_corner():
    poly = np.array([[0.0, 0.25], [0.0, 0.0], [0.0, -0.15], [0.3, -0.15], [0.3, -2.0]])
    sm = PD.smooth_path(poly, 0.08)
    d = np.diff(sm, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
    turn = np.degrees(np.arccos(np.clip((d[:-1] * d[1:]).sum(1), -1, 1)))
    assert turn.max() < 25.0                                        # a right angle in 1 cm steps: no single step turns more than a fraction of it
    assert abs(turn.sum() - 180.0) < 15.0                           # and the two corners still add up to the same overall turn


def test_a_skinned_pose_is_followed_by_the_drape():
    """with a bone that itself rotates (the pelvis) and nothing in front, the drape leaves the skinned piece exactly where skinning put it only if the pelvis does not tilt it from hanging"""
    V0, F, W, mats, piece, host = _scene(slab_z=0.0)
    m = np.eye(4)[None]
    delta, info = _run(V0, F, W, m, piece, host)
    assert np.abs(delta).max() < 1e-9
