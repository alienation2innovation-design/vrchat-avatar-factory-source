"""S5: viseme displacement fields are finite, bounded, confined to the mouth band, and a synthetic face patch shows no fold (positive-area, no triangle flips) at full weight."""
import numpy as np

from tools.phase import s5_visemes as VS


def face_patch():
    xs = np.linspace(-0.08, 0.08, 81)
    zs = np.linspace(1.46, 1.58, 61)
    V = np.array([[x, -0.12 - 0.5 * x * x, z] for z in zs for x in xs])
    F = []
    for j in range(len(zs) - 1):
        for i in range(len(xs) - 1):
            a, b, c, d = j * len(xs) + i, j * len(xs) + i + 1, (j + 1) * len(xs) + i + 1, (j + 1) * len(xs) + i
            F += [[a, b, c], [a, c, d]]
    return V, np.array(F)


def test_all_fifteen_keys_exist_and_sil_is_neutral():
    assert len(VS.ORDER) == 15 and set(VS.ORDER) == set(VS.VISEMES)
    V, _ = face_patch()
    assert np.abs(VS.viseme_delta(V, "sil")).max() == 0.0


def test_keys_are_bounded_confined_and_do_not_flip_triangles():
    V, F = face_patch()
    prim = VS.primitives(V)
    n0 = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for name in VS.ORDER[1:]:
        d = VS.viseme_delta(V, name, prim=prim)
        assert np.isfinite(d).all()
        assert np.linalg.norm(d, axis=1).max() < 0.016                        # < 16 mm at full weight
        assert np.abs(d[V[:, 2] > 1.565]).max() < 1e-9 and np.abs(d[V[:, 2] < 1.462]).max() < 1e-9      # confined to the mouth band
        P = V + d
        n1 = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        assert ((n0 * n1).sum(axis=1) > 0).all(), name                         # no flipped triangle
