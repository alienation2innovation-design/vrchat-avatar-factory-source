import numpy as np
import pytest

from factory.avatar import relief_partition as R


def test_face_classes_use_two_shared_edge_hops():
    faces = [[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5], [4, 5, 6]]
    classes, _, distance = R.face_classes(faces, [1, 0, 0, 0, 0], boundary_depth=2)
    assert classes.tolist() == ["authored", "derived_boundary_2", "derived_boundary_2", "derived_interior", "derived_interior"]
    assert distance.tolist() == [0, 1, 2, -1, -1]


def test_fold_classes_put_mixed_seam_in_boundary():
    # Two perpendicular triangles share (1, 2): one authored, one derived.
    vertices = np.array([[0., 0., 1.18], [0.01, 0., 1.18], [0., 0., 1.19], [0., 0.01, 1.18]])
    faces = [[0, 1, 2], [1, 3, 2]]
    bands = {"chest_front": (1.17, 1.245, 0., .17, "front")}
    result = R.fold_classes(vertices, faces, [1, 0], bands=bands)
    row = result["chest_front"]
    assert row["classes"]["derived_boundary_2"]["edges"] == 1
    assert row["classes"]["derived_boundary_2"]["folds"] == 1
    assert row["authored_or_boundary_fold_share"] == 1.0


def test_triangulated_samples_report_parent_polygon():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [2., 0., 0.]])
    points, parents = R.triangulated_samples(vertices, [[0, 1, 2, 3], [1, 4, 2]], 100, seed=3)
    assert points.shape == (100, 3)
    assert set(parents.tolist()) == {0, 1}


def test_threshold_loss_attributes_gate_failure_to_non_interior_classes():
    got = R.threshold_loss_attribution(full_corr=0.866, interior_corr=0.920, threshold=0.88)
    assert got["full_deficit"] == pytest.approx(0.014)
    assert got["interior_deficit"] == 0
    assert got["authored_or_boundary_share"] == 1.0


def test_declared_interface_edge_is_not_an_open_authored_defect():
    vertices = np.array([[0.0, 0.1, 1.1], [1.0, 0.1, 1.1], [0.0, 0.1, 1.2]])
    faces = np.array([[0, 1, 2]])
    bands = {"test": (1.0, 1.3, 0.0, 2.0, "back")}
    raw = R.fold_classes(vertices, faces, [1], bands=bands)
    declared = R.fold_classes(vertices, faces, [1], bands=bands,
                              declared_open_edges={(0, 1), (1, 2), (2, 0)})
    assert raw["test"]["authored_transition"]["open_authored_boundary_edges"] == 3
    assert declared["test"]["authored_transition"]["open_authored_boundary_edges"] == 0


def test_identical_source_surface_scores_unit_relief_with_area_sampling():
    # A curved strip with deliberately unequal triangle areas.  Comparing
    # source vertices to candidate area samples biases amplitude; sampling both
    # surfaces by area makes an identical surface the unit control.
    x = np.linspace(-0.08, 0.08, 9)
    z = np.array([1.07, 1.085, 1.12, 1.18])
    vertices = np.array([[xx, -0.1 - 0.004 * np.cos(35 * xx) * np.sin(30 * zz), zz]
                         for zz in z for xx in x])
    faces = []
    for j in range(len(z) - 1):
        for i in range(len(x) - 1):
            a = j * len(x) + i
            faces.extend(([a, a + 1, a + len(x) + 1],
                          [a, a + len(x) + 1, a + len(x)]))
    faces = np.asarray(faces, np.int64)
    bands = {"abdomen_front": (1.06, 1.19, 0.0, 0.09, "front")}
    result = R.correlation_classes(
        vertices, faces, np.zeros(len(faces), bool),
        vertices, np.zeros_like(vertices), np.arange(len(vertices)),
        source_faces=faces, bands=bands, n_samples=30000, max_pts=4000,
        thresholds={"abdomen_front": 0.88},
    )["abdomen_front"]["classes"]["derived_interior"]
    assert result["corr"] == pytest.approx(1.0, abs=0.02)
    assert result["rms_ratio"] == pytest.approx(1.0, abs=0.05)

