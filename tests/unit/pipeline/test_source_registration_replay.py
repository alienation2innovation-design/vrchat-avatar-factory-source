"""The source witness must use the writer's full recorded registration."""
import hashlib

import numpy as np
import pytest
import trimesh
from PIL import Image

from tools.phase import trousers_instruments as TI


@pytest.fixture
def source(tmp_path):
    # Native GLB is y-up. The loader turns these into (x, -z, y).
    mesh = trimesh.Trimesh(vertices=[[2, 10, -4], [4, 11, -6], [6, 12, -8]],
                           faces=[[0, 1, 2]], process=False)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=[[0, 0], [1, 0], [0, 1]],
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (2, 2))))
    path = tmp_path / "source.glb"
    path.write_bytes(mesh.export(file_type="glb"))
    return {"source_path": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "registration": {"centre_src": [1, 2], "zmin_src": 10, "y0": 0.25,
                             "s0": 2, "anchors": {"z_bottom": 0.5}}}


def test_piecewise_map_preserves_interior_registration_not_only_endpoints(source):
    source["registration"]["piecewise"] = {"u": [0, 1, 2], "z": [0.5, 1.5, 4.5], "s_xy": [2, 3, 4]}
    vertices, faces = TI.aligned_raw_source(source)
    np.testing.assert_allclose(vertices, [[2, 4.25, 0.5], [9, 12.25, 1.5], [20, 24.25, 4.5]])
    np.testing.assert_array_equal(faces, [[0, 1, 2]])


def test_distinct_horizontal_and_vertical_scales_are_not_replaced_by_s0(source):
    source["registration"].update(s_xy=3, s_z=4)
    vertices, _ = TI.aligned_raw_source(source)
    np.testing.assert_allclose(vertices, [[3, 6.25, 0.5], [9, 12.25, 4.5], [15, 18.25, 8.5]])


def test_legacy_uniform_registration_stays_supported(source):
    vertices, _ = TI.aligned_raw_source(source)
    np.testing.assert_allclose(vertices, [[2, 4.25, 0.5], [6, 8.25, 2.5], [10, 12.25, 4.5]])


def test_changed_source_bytes_never_get_a_registration_witness(source):
    source["source_sha256"] = "f" * 64
    assert TI.aligned_raw_source(source) is None


@pytest.mark.parametrize("registration", [
    {"piecewise": {}},
    {"piecewise": {"u": [0, 2, 1], "z": [0.5, 1.5, 4.5], "s_xy": [2, 3, 4]}},
    {"s_xy": 3},
])
def test_incomplete_or_nonmonotone_registration_does_not_fall_back_to_uniform(source, registration):
    source["registration"].update(registration)
    assert TI.aligned_raw_source(source) is None
