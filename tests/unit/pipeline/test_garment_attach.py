"""A garment piece that rides its host (tools/phase/garment_pieces.py: piece_mask, ride_host, unintended_moves; used by tools/phase/garment_attach.py).

The failure these guard: a banner skinned on its own with no corrective was buried behind the trousers when the trouser correctives swelled them, and its edges stretched; and a correctives key must never
move a vertex of any OTHER garment piece.  Synthetic geometry, so nothing here names an avatar."""
import numpy as np
import pytest

from tools.phase import garment_pieces as GP


def _scene():
    xs, zs = np.meshgrid(np.linspace(-0.2, 0.2, 21), np.linspace(0.4, 1.0, 31))
    host = np.stack([xs.ravel(), np.zeros(xs.size), zs.ravel()], 1)               # trousers front: a plane at y = 0
    piece = np.stack([xs.ravel()[::7], np.full(xs.size, -0.01)[::7], zs.ravel()[::7]], 1)   # banner: 10 mm in front (-y), sparser
    sash = np.array([[0.0, 0.05, 1.1], [0.1, 0.05, 1.1], [-0.1, 0.05, 1.1], [0.0, 0.05, 1.12]] * 3)     # another piece, nothing to do with either
    V = np.vstack([host, piece, sash])
    n_h, n_p = len(host), len(piece)
    mh = np.zeros(len(V), bool); mh[:n_h] = True
    mp = np.zeros(len(V), bool); mp[n_h:n_h + n_p] = True
    ms = ~(mh | mp)
    W = np.zeros((len(V), 3))
    W[:n_h, 0] = np.clip(0.5 - V[:n_h, 0] * 2, 0, 1); W[:n_h, 1] = 1 - W[:n_h, 0] - 0.1; W[:n_h, 2] = 0.1
    W[n_h:n_h + n_p, 2] = 1.0                       # the banner's own, unrelated skinning
    W[n_h + n_p:, 2] = 1.0
    # one corrective: the trousers swell 30 mm toward the viewer (-y) in the middle band
    D = np.zeros((len(V), 3)); D[:n_h, 1] = -0.03 * np.exp(-((V[:n_h, 2] - 0.7) / 0.15) ** 2)
    return V, mh, mp, ms, W, D


def test_ownership_is_read_from_the_key_not_from_vertex_numbers():
    V, mh, mp, ms, W, D = _scene()
    key = V.copy(); key[mp] += np.array([0.0, 0.0, -0.3])
    assert np.array_equal(GP.piece_mask(V, key), mp)


def test_the_piece_takes_the_hosts_skin_and_corrective():
    V, mh, mp, ms, W, D = _scene()
    idx, wt, Wp, disp = GP.ride_host(V, mp, mh, W, {"Corr_x": D}, k=8)
    assert np.allclose(Wp.sum(1), 1.0) and (Wp > 1e-9).sum(1).max() <= 4
    assert Wp[:, 2].max() < 0.2                        # the old, unrelated skinning (bone 2 = 1.0) is gone; the host's own 0.1 share remains
    assert abs(disp["Corr_x"][:, 1].min() - D[mh][:, 1].min()) < 0.01     # the swell reaches the piece
    assert (disp["Corr_x"][:, [0, 2]] == 0).all()


def test_a_ridden_piece_is_not_buried_where_an_independent_one_is():
    V, mh, mp, ms, W, D = _scene()
    idx, wt, Wp, disp = GP.ride_host(V, mp, mh, W, {"Corr_x": D}, k=8)
    host_front = (V + D)[mh][:, 1]                                   # the swollen trousers' front (-y is out)
    host_xz = V[mh][:, [0, 2]]

    def buried(positions):
        n = 0
        for p in positions:
            j = np.argmin(((host_xz - p[[0, 2]]) ** 2).sum(1))
            n += p[1] > host_front[j]                                # behind the surface = larger y
        return n
    independent = V[mp]                                              # no corrective: stays at y = -0.01
    ridden = V[mp] + disp["Corr_x"]
    assert buried(independent) > 0                                   # the failure being fixed
    assert buried(ridden) == 0


def test_no_other_piece_moves():
    V, mh, mp, ms, W, D = _scene()
    idx, wt, Wp, disp = GP.ride_host(V, mp, mh, W, {"Corr_x": D}, k=8)
    before = {"Basis": V.copy(), "Corr_x": V + D}
    after = {"Basis": V.copy(), "Corr_x": (V + D).copy()}
    after["Corr_x"][mp] = V[mp] + disp["Corr_x"]
    moves = GP.unintended_moves(before, after, mp)
    assert moves["Basis"] == 0 and moves["Corr_x"] == 0
    after["Corr_x"][np.flatnonzero(ms)[0]] += 0.001                  # a sash vertex that moved by accident is reported
    assert GP.unintended_moves(before, after, mp)["Corr_x"] > 0.0009


def test_overlapping_or_tiny_inputs_are_refused():
    V, mh, mp, ms, W, D = _scene()
    with pytest.raises(ValueError):
        GP.ride_host(V, mh, mh, W, {"Corr_x": D})
    tiny = np.zeros(len(V), bool); tiny[:3] = True
    with pytest.raises(ValueError):
        GP.ride_host(V, mp, tiny, W, {"Corr_x": D}, k=8)


def test_a_hidden_piece_collapses_to_the_joints_that_carry_it_and_stays_with_them():
    """the failure: collapsed to ONE point and skinned to different bones, a hidden piece spread apart when the bones turned"""
    V = np.array([[0.0, 0, 1.0], [0.1, 0, 0.9], [-0.1, 0, 0.9], [0.0, 0, 0.5], [0.2, 0, 0.2]])
    W = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0, 1.0, 0], [0.2, 0, 0.8]])
    heads = np.array([[0.0, 0, 1.0], [0.1, 0, 0.85], [-0.1, 0, 0.85]])
    mask = np.array([True, True, True, True, False])
    out = GP.joint_collapse(V, W, mask, heads)
    assert np.allclose(out[0], heads[0]) and np.allclose(out[1], heads[1]) and np.allclose(out[2], heads[2]) and np.allclose(out[3], heads[1])
    assert np.array_equal(out[4], V[4])                                    # a vertex outside the piece is untouched

    def rot(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    # bone 1 turns 90 degrees about its own head: a vertex AT that head does not move
    p = out[1]
    moved = rot(np.pi / 2) @ (p - heads[1]) + heads[1]
    assert np.allclose(moved, p)
    # the centroid collapse is what spread: one point, three different bones turning about three different heads
    c = V[mask].mean(0)
    spread = [rot(np.pi / 2) @ (c - h) + h for h in heads]
    assert max(np.linalg.norm(a - b) for a in spread for b in spread) > 0.1
