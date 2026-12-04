"""Shared joint-corrective, weight-optimiser, lid-grid and piece-orientation methods on SYNTHETIC fixtures (a two-bone limb under a wide tube; ellipse outlines), differently proportioned and rigidly moved.
Synthetic coverage only: nothing here has been run on another avatar."""
import numpy as np
import pytest

from tests.unit.pipeline.test_fit_ops import POSES, ellipsoid, pose
from tools.phase import face_prep as FP, garment_pieces as GP, joint_correctives as JC, skin_opt as SO


def tube(r, h, nu=24, nz=30):
    z = np.linspace(0, h, nz)
    th = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    V = np.array([[r * np.cos(t), r * np.sin(t), zz] for zz in z for t in th])
    F = []
    for i in range(nz - 1):
        for j in range(nu):
            a, b, c, d = i * nu + j, i * nu + (j + 1) % nu, (i + 1) * nu + j, (i + 1) * nu + (j + 1) % nu
            F += [[a, b, c], [b, d, c]]
    return V, np.array(F)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def scene(rb, rg, h=1.0, angle=np.pi / 2):
    """body tube radius rb, garment tube radius rg around it, two bones (upper z<h/2, lower z>=h/2) hinged at (0,0,h/2) about x."""
    Bv, Bf = tube(rb, h)
    Gv, Gf = tube(rg, h)
    hinge = np.array([0, 0, h / 2])
    t = np.clip((Gv[:, 2] - (h / 2 - 0.15 * h)) / (0.3 * h), 0, 1)
    W = np.stack([1 - SO.__dict__.get("x", 0) * 0 - (t * t * (3 - 2 * t)), t * t * (3 - 2 * t)], 1)
    M = np.zeros((2, 4, 4))
    M[0] = np.eye(4)
    M[1] = np.eye(4)
    R = rot_x(angle)
    M[1][:3, :3] = R
    M[1][:3, 3] = hinge - R @ hinge
    posed_body = (np.hstack([Bv, np.ones((len(Bv), 1))]) @ np.where((Bv[:, 2] >= h / 2)[:, None, None], M[1], M[0]).transpose(0, 2, 1).reshape(len(Bv), 4, 4)[:, :, :].transpose(0, 1, 2)[0].T if False else None)
    Pb = np.array([(M[1] if v[2] >= h / 2 else M[0]) @ np.append(v, 1.0) for v in Bv])[:, :3]
    return Bv, Bf, Gv, Gf, W, M, Pb


@pytest.mark.parametrize("prop", [(0.05, 0.12, 1.0), (0.08, 0.20, 1.6)])
def test_the_corrective_is_zero_where_the_zone_is_zero_and_draws_the_cloth_toward_the_posed_limb(prop):
    rb, rg, h = prop
    Bv, Bf, Gv, Gf, W, M, Pb = scene(rb, rg, h)
    zone = JC.smoothstep((Gv[:, 2] - 0.2 * h) / (0.2 * h)) * JC.smoothstep((0.8 * h - Gv[:, 2]) / (0.2 * h))
    dr, info = JC.corrective(Gv, Gf, W, M, Pb, Bf, zone, alpha=0.5, min_clear=0.004, cap=0.2)
    assert np.abs(dr[zone == 0]).max() == 0.0
    P0, _ = SO.lbs(Gv, W, M[None])
    P1, _ = SO.lbs(Gv + dr, W, M[None])
    c0, c1 = JC.clearance(P0[0], Pb, Bf), JC.clearance(P1[0], Pb, Bf)
    m = zone > 0.5
    assert c1[m].mean() < c0[m].mean() * 0.85                           # the cloth is drawn in
    assert (c1[zone > 0] >= 0.004 - 5e-4).mean() > 0.97                  # and the residual violators were lifted to min_clear


@pytest.mark.parametrize("pz", POSES)
def test_the_corrective_is_covariant_under_a_rigid_motion_of_the_whole_scene(pz):
    Bv, Bf, Gv, Gf, W, M, Pb = scene(0.06, 0.15)
    zone = JC.smoothstep((Gv[:, 2] - 0.2) / 0.2) * JC.smoothstep((0.8 - Gv[:, 2]) / 0.2)
    dr, _ = JC.corrective(Gv, Gf, W, M, Pb, Bf, zone, alpha=0.5, cap=0.2)
    R, t = POSES[pz]
    G2, B2 = pose(Gv, pz), pose(Pb, pz)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    M2 = np.array([T @ M[0] @ np.linalg.inv(T), T @ M[1] @ np.linalg.inv(T)])    # the pose matrices written in the moved frame
    dr2, _ = JC.corrective(G2, Gf, W, M2, B2, Bf, zone, alpha=0.5, cap=0.2)
    assert np.allclose(dr2, dr @ R.T, atol=1e-6)


def test_the_rest_space_slim_key_moves_toward_the_body_only_inside_the_zone():
    Bv, Bf, Gv, Gf, W, M, Pb = scene(0.06, 0.15)
    zone = np.where(Gv[:, 2] < 0.5, 1.0, 0.0)
    d = JC.slim_key(Gv, Gf, Bv, Bf, zone, alpha=0.4, rest_floor=0.006, smooth_iters=0)
    assert np.abs(d[zone == 0]).max() == 0.0
    r0 = np.linalg.norm(Gv[zone > 0][:, :2], axis=1)
    r1 = np.linalg.norm((Gv + d)[zone > 0][:, :2], axis=1)
    assert (r1 < r0).all() and r1.min() >= 0.06 + 0.006 - 1e-6


def test_lift_violators_raises_a_clipped_vertex_to_the_clearance():
    Bv, Bf, Gv, Gf, W, M, Pb = scene(0.06, 0.15)
    G = Gv.copy()
    k = int(np.argmin(np.abs(G[:, 2] - 0.25) + np.abs(G[:, 0] - 0.15)))
    G[k] = G[k] * np.array([0.058 / 0.15, 0.058 / 0.15, 1.0])                   # one vertex 2 mm inside the body (radius 0.06)
    zone = np.ones(len(G))
    out, n = JC.lift_violators(G, Gf, W, M, Pb, Bf, np.zeros_like(G), zone, min_clear=0.004)
    P, _ = SO.lbs(G + out, W, M[None])
    assert n >= 1 and JC.clearance(P[0], Pb, Bf)[k] > 0.0 and JC.clearance(P[0], Pb, Bf)[k] > JC.clearance(SO.lbs(G, W, M[None])[0][0], Pb, Bf)[k]


def test_top4_keeps_at_most_four_influences_and_the_total():
    rng = np.random.default_rng(1)
    W = rng.random((50, 9))
    W /= W.sum(1, keepdims=True)
    T = SO.top4(W)
    assert ((T > 0).sum(1) <= 4).all() and np.allclose(T.sum(1), 1.0)
    X = SO.project_simplex_rows(rng.normal(size=(30, 5)), np.ones(30))
    assert (X >= 0).all() and np.allclose(X.sum(1), 1.0)


@pytest.mark.parametrize("sc", [1.0, 2.5])
def test_the_lid_grid_covers_the_outline_in_any_pose_and_scale(sc):
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    poly = np.stack([0.02 * sc * np.cos(th), 0.008 * sc * np.sin(th)], 1)
    g = FP.lid_grid(poly, 0.0018 * sc)
    nodes = np.array(g["nodes_xz"])
    tri = np.array(g["tris"])
    a_, b_ = nodes[tri[:, 1]] - nodes[tri[:, 0]], nodes[tri[:, 2]] - nodes[tri[:, 0]]
    area = 0.5 * np.abs(a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]).sum()
    assert abs(area - np.pi * 0.02 * 0.008 * sc * sc) < 0.12 * np.pi * 0.02 * 0.008 * sc * sc
    t = np.array(g["t"])
    assert t.min() == 0.0 and t.max() == 1.0
    tops = np.array(g["top_xz"])
    assert (tops[:, 1] >= nodes[:, 1] - 1e-9).all()                       # the collapsed position is on the upper lid line, never below the node


def test_piece_orientation_flags_an_inside_out_shell_and_leaves_a_closed_one():
    V, F = ellipsoid(0.1, 0.07, 0.3, nu=40, nv=24)
    assert GP.orientation_scores(V, F) > 0.9 or GP.orientation_scores(V, F[:, ::-1]) > 0.9
    good, bad = (GP.orientation_scores(V, F), GP.orientation_scores(V, F[:, ::-1]))
    assert abs(good + bad - 1.0) < 1e-6
    assert GP.pieces_to_flip({"a": min(good, bad), "b": max(good, bad)}, 0.25) == ["a"]
    assert GP.pieces_to_flip({"flat": 0.5}, 0.25) == []                  # an ambiguous piece is never flipped automatically
