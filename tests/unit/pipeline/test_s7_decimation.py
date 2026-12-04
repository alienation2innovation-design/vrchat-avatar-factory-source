"""S7 synthetic: exact point-to-surface distance, and the per-part decimation of a grooved test mesh keeps the groove (<= 0.5 mm), the surface (chamfer) and a watertight manifold mesh."""
import numpy as np

from tests.unit.pipeline.test_eye_socket import uv_sphere
from tools.phase import s7_decimate as D
from tools.phase import s7_measure as M
from tools.phase.surface_distance import MeshDistance, point_triangle_dist


def test_point_triangle_distance_cases():
    A, B, C = (np.array(x, float) for x in ([0, 0, 0], [1, 0, 0], [0, 1, 0]))
    P = np.array([[0.2, 0.2, 0.5], [0.5, -0.3, 0], [-0.3, -0.4, 0]])
    d = point_triangle_dist(P, *(np.tile(x, (3, 1)) for x in (A, B, C)))
    assert np.allclose(d, [0.5, 0.3, 0.5])


def test_mesh_distance_on_a_sphere():
    V, F = uv_sphere(1.0, 64, 48)
    md = MeshDistance(V, F, per_face=4)
    P = np.array([[1.1, 0, 0], [0, 0.9, 0], [0.3, 0.3, 1.2]])
    d = md.distance(P)
    assert abs(d[0] - 0.1) < 0.01 and abs(d[1] - 0.1) < 0.01 and abs(d[2] - (np.linalg.norm(P[2]) - 1)) < 0.02


def test_decimation_keeps_a_groove_and_stays_watertight():
    V, F = uv_sphere(0.1, 120, 80)
    r = np.linalg.norm(V, axis=1)
    groove = np.exp(-(((V[:, 2]) / 0.004) ** 2))                      # a 4 mm wide, 1 mm deep belt groove around the equator
    V = V * ((r - 0.001 * groove) / r)[:, None]
    face_part = np.array(["body"] * len(F))
    Vd, Fd, Pd = D.decimate3d(V, F, face_part, {"body": 3000})
    ob, nm = M.edges_report(Fd)
    assert ob == 0 and nm == 0 and len(Fd) <= 3000
    rng = np.random.default_rng(0)
    d1 = MeshDistance(V, F, 3).distance(M.dense(Vd, Fd, rng, 4))
    d2 = MeshDistance(Vd, Fd, 12).distance(M.dense(V, F, rng, 2))
    assert np.percentile(d1, 90) < 0.0005 and np.percentile(d2, 90) < 0.0005
    eq = np.abs(np.linalg.norm(Vd, axis=1)[np.abs(Vd[:, 2]) < 0.0015] - 0.1 + 0.001).max()    # groove floor radius is 0.099
    assert eq < 0.0005
