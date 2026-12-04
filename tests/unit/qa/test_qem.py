"""Tests for the manifold / UV-seam preserving half-edge-collapse decimator (tools.relay_qem)."""
import numpy as np
import pytest

from factory.qa import face_carrier_defects as D
from tools import relay_qem as Q


def icosphere(sub=3, r=0.1):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(sub):
        cache, newF = {}, []
        V = list(V)

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = (V[a] + V[b]) / 2
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newF += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        V, F = np.array(V), np.array(newF)
    return V * r, F


def attributes(P, F):
    n = P / np.linalg.norm(P, axis=1, keepdims=True)
    uv = np.stack([0.5 + np.arctan2(P[:, 2], P[:, 0]) / (2 * np.pi), 0.5 - np.arcsin(P[:, 1] / np.linalg.norm(P, axis=1)) / np.pi], 1)
    cuv, cn = uv[F].copy(), n[F].copy()
    # make the equirect seam a real UV seam: corners of faces that straddle u = 0/1 get the wrapped coordinate
    for f in range(len(F)):
        u = cuv[f, :, 0]
        if u.max() - u.min() > 0.5:
            cuv[f, u < 0.5, 0] += 1.0
    return cuv, cn


def edge_stats(P, F):
    e, cnt, first, second, mid = D.edge_table(P, F)
    return int((cnt == 1).sum()), int((cnt > 2).sum())


def test_decimating_a_closed_sphere_keeps_it_closed_manifold_and_inside_the_error_bound():
    P, F = icosphere(4)
    cuv, cn = attributes(P, F)
    locked = Q.corner_locks(F, cuv, cn, len(P)) | Q.boundary_locks(F, len(P))
    assert edge_stats(P, F) == (0, 0)
    out = Q.decimate(P, F, cuv, cn, locked, target_faces=len(F) // 4, eps_mm=1.0)
    assert out["faces_out"] < 0.6 * len(F) and out["collapses"] > 100
    assert edge_stats(P, out["F"]) == (0, 0)
    used = np.unique(out["F"])
    r = np.linalg.norm(P[used], axis=1)
    assert np.allclose(r, 0.1, atol=1e-12)                                      # every surviving vertex is an original vertex at its original position
    cen = P[out["F"]].mean(axis=1)
    assert (0.1 - np.linalg.norm(cen, axis=1)).max() < 0.0015                    # face centroids stay close to the sphere (chord sag of the surviving triangles)
    remap = np.full(len(P), -1)
    remap[used] = np.arange(len(used))
    assert D.components(P[used], remap[out["F"]]) == 1


def test_uv_seam_vertices_and_locked_vertices_are_never_removed():
    P, F = icosphere(4)
    cuv, cn = attributes(P, F)
    locked = Q.corner_locks(F, cuv, cn, len(P)) | Q.boundary_locks(F, len(P))
    assert locked.sum() > 10
    forced = np.zeros(len(P), bool)
    forced[np.nonzero(P[:, 1] > 0.09)[0]] = True                                # a caller-locked cap
    out = Q.decimate(P, F, cuv, cn, locked | forced, target_faces=len(F) // 5, eps_mm=1.0)
    assert out["collapses"] > 50
    survivors = set(np.unique(out["F"]).tolist())
    assert set(np.nonzero(locked | forced)[0].tolist()) <= survivors


def test_corner_uv_and_normals_of_survivors_come_from_real_source_corners_and_orientation_is_kept():
    P, F = icosphere(4)
    cuv, cn = attributes(P, F)
    locked = Q.corner_locks(F, cuv, cn, len(P)) | Q.boundary_locks(F, len(P))
    out = Q.decimate(P, F, cuv, cn, locked, target_faces=len(F) // 4, eps_mm=1.0)
    assert out["collapses"] > 100
    src = {(int(v), round(float(u), 9), round(float(w), 9)) for f in range(len(F)) for v, (u, w) in zip(F[f], cuv[f])}
    for f in range(len(out["F"])):
        for k in range(3):
            assert (int(out["F"][f, k]), round(float(out["cuv"][f, k, 0]), 9), round(float(out["cuv"][f, k, 1]), 9)) in src
    n_face = np.cross(P[out["F"][:, 1]] - P[out["F"][:, 0]], P[out["F"][:, 2]] - P[out["F"][:, 0]])
    outward = (n_face * P[out["F"]].mean(axis=1)).sum(1)
    assert (outward > 0).all()                                                  # no face was flipped inside out


def test_a_zero_error_bound_removes_nothing_and_an_open_boundary_stays_open_and_fixed():
    P, F = icosphere(4)
    cuv, cn = attributes(P, F)
    locked = Q.corner_locks(F, cuv, cn, len(P)) | Q.boundary_locks(F, len(P))
    none = Q.decimate(P, F, cuv, cn, locked, target_faces=1, eps_mm=0.0)
    assert none["collapses"] == 0 and none["faces_out"] == len(F)
    keep = P[F].mean(axis=1)[:, 1] < 0.05                                       # open the sphere: a cap removed
    F2 = F[keep]
    cuv2, cn2 = cuv[keep], cn[keep]
    lk = Q.corner_locks(F2, cuv2, cn2, len(P)) | Q.boundary_locks(F2, len(P))
    b0 = edge_stats(P, F2)[0]
    out = Q.decimate(P, F2, cuv2, cn2, lk, target_faces=len(F2) // 3, eps_mm=1.0)
    assert out["collapses"] > 30
    assert edge_stats(P, out["F"])[0] == b0 and edge_stats(P, out["F"])[1] == 0
