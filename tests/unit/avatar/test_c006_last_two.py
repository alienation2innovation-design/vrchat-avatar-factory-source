import numpy as np
import pytest

from factory.avatar import c006_last_two as L
from factory.avatar import c5_derive as D


def _ring(radius=0.043, count=12):
    angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    centre = np.array([0.01, 0.11, 0.88])
    return centre + np.column_stack((
        radius * np.cos(angle), np.zeros(count), radius * np.sin(angle)))


def test_hemispherical_cap_uses_frozen_polar_rows_and_full_radius_depth():
    ring = _ring()
    cap = L.hemispherical_tail_cap(ring, inward_normal=[0.0, 1.0, 0.0])

    points = cap["vertices"]
    rows = points[:-1].reshape(4, len(ring), 3)
    centre = ring.mean(axis=0)
    radius = 0.043
    expected_angles = np.radians([0.0, 22.5, 45.0, 67.5])

    assert np.array_equal(rows[0], ring)
    assert np.allclose(rows.mean(axis=1)[:, 1] - centre[1],
                       radius * np.sin(expected_angles))
    measured_radius = np.linalg.norm(
        rows[:, :, [0, 2]] - centre[[0, 2]], axis=2).mean(axis=1)
    assert np.allclose(measured_radius, radius * np.cos(expected_angles))
    assert np.allclose(points[-1], centre + [0.0, radius, 0.0])
    assert cap["report"]["polar_angles_deg"] == [22.5, 45.0, 67.5, 90.0]
    assert cap["report"]["depth_mm"] == pytest.approx(43.0)


def test_hemispherical_cap_is_closed_except_for_the_authority_rim():
    ring = _ring()
    cap = L.hemispherical_tail_cap(ring, inward_normal=[0.0, 1.0, 0.0])
    faces = cap["faces"]

    faults = D.directed_edge_faults(faces)
    assert faults["non_manifold_edges"] == 0
    counts = {}
    for face in faces:
        for a, b in zip(face, np.roll(face, -1)):
            edge = tuple(sorted((int(a), int(b))))
            counts[edge] = counts.get(edge, 0) + 1
    boundary = {edge for edge, count in counts.items() if count == 1}
    expected = {tuple(sorted((i, (i + 1) % len(ring))))
                for i in range(len(ring))}
    assert boundary == expected
    assert len(faces) == 3 * 2 * len(ring) + len(ring)


def test_outward_normal_is_oriented_from_torso_to_ring():
    torso = np.array([0.0, 0.0, 0.8])
    centre = np.array([0.0, 0.1, 0.9])
    normal = L.orient_outward_normal([-1.0, -1.0, 0.0], centre, torso)
    assert float(normal @ (centre - torso)) > 0.0
