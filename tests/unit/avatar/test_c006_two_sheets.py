import numpy as np

from factory.avatar import c5_derive
from factory.avatar import c006_two_sheets as T


def _two_sheet_source():
    vertices = np.asarray([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.002], [0.0, 1.0, 0.002], [1.0, 0.0, 0.002],
    ])
    # The upper sheet faces +Z; the tucked-under sheet faces -Z.
    faces = np.asarray([[0, 1, 2], [3, 4, 5]], np.int64)
    return c5_derive.SourceSurface(vertices, faces, spacing=0.1, seed=1)


def test_sheet_report_detects_off_surface_centroid_and_opposed_vertex():
    source = _two_sheet_source()
    candidate = np.asarray([
        [0.1, 0.1, 0.0],
        [0.8, 0.1, 0.0],
        [0.1, 0.8, 0.002],
    ])
    report = T.measure_faces(
        candidate, np.asarray([[0, 1, 2]], np.int64), [0], source,
        rim_normals=np.asarray([[0.0, 0.0, 1.0]] * 3))

    assert report["faces"]["0"]["centroid_distance_mm"] >= 0.5
    assert report["band_centroid_max_mm"] >= 0.5
    assert report["band_sheet_violations"] == [2]
    assert report["vertices"]["2"]["source_normal_dot"] < 0.5


def test_reproject_sheet_violators_uses_only_normal_agreeing_faces():
    source = _two_sheet_source()
    candidate = np.asarray([
        [0.1, 0.1, 0.0],
        [0.8, 0.1, 0.0],
        [0.1, 0.8, 0.002],
    ])
    corrected, receipt = T.reproject_sheet_violators(
        candidate, [0, 1, 2], source,
        rim_normals=np.asarray([[0.0, 0.0, 1.0]] * 3), min_dot=0.5)

    assert receipt["band_sheet_violations"] == [2]
    assert receipt["reprojected_count"] == 1
    assert abs(corrected[2, 2]) < 1e-12
    assert receipt["after_source_normal_dot_min"] > 0.5
    np.testing.assert_array_equal(corrected[:2], candidate[:2])
