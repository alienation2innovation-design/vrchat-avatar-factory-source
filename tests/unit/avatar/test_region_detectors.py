import numpy as np
import pytest

from factory.avatar import region_detectors as R
from factory.avatar import torso_source_parameters as T


def _source():
    x, y, z = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-.6, .8, 9),
                          np.linspace(0, 2, 13), indexing="ij")
    vertices = np.c_[x.ravel(), y.ravel(), z.ravel()]
    faces = np.asarray([[i, i + 1, i + 2] for i in range(0, len(vertices) - 2, 3)])
    return vertices, faces


@pytest.mark.parametrize("region", R.REGIONS)
def test_region_detector_positive_has_source_measurements(region):
    vertices, faces = _source()
    row = R.detect_region(vertices, faces, region)
    assert row["vertex_count"] >= 8
    assert row["stretch_reference"]["edge_count"] > 0
    assert row["shared_interface"]["vertex_ids_sha256"]


@pytest.mark.parametrize("region", R.REGIONS)
def test_region_detector_negative_refuses_degenerate_source(region):
    vertices = np.zeros((12, 3))
    faces = np.asarray([[0, 1, 2], [3, 4, 5]])
    with pytest.raises(R.RegionDetectionRefused):
        R.detect_region(vertices, faces, region)


def test_garment_detector_positive_and_negative():
    angle = np.linspace(0, 2 * np.pi, 33, endpoint=False)
    vertices = np.vstack([[0, 0, .5], np.c_[np.cos(angle), np.sin(angle),
                                             np.full(len(angle), .5)]])
    faces = np.asarray([[0, i + 1, ((i + 1) % len(angle)) + 1]
                        for i in range(len(angle))])
    skin = np.zeros(len(vertices), bool)
    row = R.detect_garments(vertices, faces, skin)
    assert row["component_count"] >= 1
    with pytest.raises(R.RegionDetectionRefused):
        R.detect_garments(vertices, faces, np.ones(len(vertices), bool))


def test_generated_contract_shape_accepts_measured_leaf_groups():
    source = "a" * 64
    leaf = {"value": {"kind": T.STRETCH_KIND}, "source_sha256": source,
            "origin": "synthetic detector", "method": R.DETECTOR_VERSION}
    document = {"schema": T.SCHEMA, "source_sha256": source,
                "parameters": {name: dict(leaf) for name in (
                    "registration", "cut_planes", "ring_heights",
                    "shoulder_planes", "extraction", "midline_box",
                    "refinement_zone", "relief_bands_3d",
                    "relief_rectangles_rendered", "review_views",
                    "stretch_reference")}}
    assert T.binding_problems(document, source) == []
