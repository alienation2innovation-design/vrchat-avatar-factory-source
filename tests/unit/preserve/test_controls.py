# tests/unit/preserve/test_controls.py
import numpy as np

from tests.unit.preserve.test_mesh import _grid
from tests.unit.preserve.test_partition import RULES


def test_round_trip_is_at_floating_point_noise_on_an_exact_surface():
    from factory.preserve import controls, partition, mesh
    V, F = _grid(9, 9)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    part = partition.partition_domains("a" * 64, V, F, fc, RULES)
    rep = controls.projection_round_trip(V, F, part, samples=500)
    assert rep["samples"] == 500 and rep["p100_m"] < 1e-12 and rep["digest"]
