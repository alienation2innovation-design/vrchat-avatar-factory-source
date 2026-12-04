# tests/unit/preserve/test_domainindex.py
import numpy as np

from tests.unit.preserve.test_mesh import _grid
from tests.unit.preserve.test_partition import RULES


def _two_domain_grid():
    from factory.preserve import partition, mesh
    V, F = _grid(7, 7)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    return V, F, partition.partition_domains("a" * 64, V, F, fc, RULES)


def test_closest_in_domain_never_leaves_the_domain():
    from factory.preserve import domainindex
    V, F, part = _two_domain_grid()
    idx = domainindex.DomainIndex(V, F, part)
    p = np.array([[0.9, 0.5, 0.0]])          # deep in domain 1 (x >= 0.5)
    d, f, b, c = idx.closest_in_domain(p, 0)   # ask domain 0 anyway
    assert part.owner_domain[f[0]] == 0
    assert np.isclose(c[0, 0], 0.5)            # domain 0 ends at the x=0.5 column edge
    other = idx.nearest_other_domain(p, 0)
    assert np.isclose(other[0], 0.0)


def test_admissible_needs_same_domain_geodesic_and_facing():
    from factory.preserve import domainindex
    V, F, part = _two_domain_grid()
    idx = domainindex.DomainIndex(V, F, part)
    origin = 0
    same_near = 1
    far = len(F) - 1
    ok = idx.admissible(np.array([same_near, far]), np.array([origin, origin]),
                        radius_m=0.3, min_normal_dot=0.0)
    assert ok.tolist() == [True, False]
