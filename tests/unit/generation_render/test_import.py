"""Reading an arbitrary .glb: what is refused, and what is REPORTED.

The refusals exist because a neural provider will eventually hand this
lane something malformed, and limping through it produces a plausible
picture of nothing. The reports exist because component count and
watertightness are two different questions and neither may be inferred
from the other.
"""

from __future__ import annotations

import numpy as np
import pytest

from afgen_render_support import box, join, simple_glb, uv_sphere


# ---------------------------------------------------------------------
# The import path resolves to THIS worktree
# ---------------------------------------------------------------------


def test_no_test_file_imports_conftest_by_name():
    """Several directories in this repo have a `conftest.py`, so
    importing one BY NAME resolves to whichever was imported first when
    more than one is collected. That passes when this directory is run
    alone and fails under the whole suite, which is the worst possible
    way for it to fail. Shared helpers live in
    `afgen_render_support.py`, which nothing else can shadow."""
    from pathlib import Path

    # The tokens are assembled rather than written out, so this file
    # does not fail its own check.
    name = "conftest"
    forbidden = (f"from {name} import", f"import {name}")
    here = Path(__file__).resolve().parent
    for path in sorted(here.glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path.name}: {token}"


def test_factory_import_comes_from_this_worktree():
    """An editable install pointing at the main repo would mean this
    whole suite tested somebody else's code."""
    from pathlib import Path

    import factory

    from afgen_render_support import REPO_ROOT
    assert Path(factory.__file__).resolve().is_relative_to(REPO_ROOT)


# ---------------------------------------------------------------------
# The fixture, read without Blender
# ---------------------------------------------------------------------


def test_fixture_reads_to_its_declared_counts(fixture_mesh,
                                              fixture_facts):
    inspection = fixture_mesh["inspection"]
    assert inspection["vertices"] == fixture_facts["vertices"]
    assert inspection["faces"] == fixture_facts["faces"]


def test_component_count_and_watertightness_are_separate_facts(
        fixture_mesh, fixture_facts):
    """The fixture is FOUR components while every edge is shared by
    exactly two faces. An importer that reads `is_watertight` as "one
    solid" is wrong here, which is the entire point of the fixture."""
    inspection = fixture_mesh["inspection"]
    assert inspection["component_count"] == fixture_facts[
        "component_count"] == 4
    assert inspection["is_watertight"] is fixture_facts[
        "is_watertight"] is True
    assert inspection["boundary_edges"] == 0
    assert inspection["non_manifold_edges"] == 0
    # Both statements hold at once, which is why neither may be
    # inferred from the other.
    assert inspection["component_count"] > 1
    assert inspection["is_watertight"] is True


def test_component_sizes_match_the_fixtures_four_parts(fixture_mesh):
    sizes = fixture_mesh["inspection"]["component_vertex_counts"]
    assert sizes == [642, 26, 8, 8]


def test_blender_axis_conversion_is_applied_by_default(module,
                                                       fixture_path):
    """Blender's own glTF importer converts +Y up to +Z up. The pure
    reader must agree with it or every downstream measurement is taken
    in a frame the render does not use."""
    blender = module.read_glb(fixture_path)
    raw = module.read_glb(fixture_path, axis_convention="RAW")
    expected = raw["verts"] @ module.GLTF_TO_BLENDER[:3, :3].T
    assert np.allclose(blender["verts"], expected)
    # the fixture is authored +Z up, so the Blender frame is NOT the
    # file's frame -- which is exactly why normalization has work to do
    assert not np.allclose(blender["verts"], raw["verts"])


def test_watertight_is_false_for_an_open_surface(module):
    verts, faces = uv_sphere()
    open_faces = faces[:-8]
    report = module.inspect_mesh(verts, open_faces)
    assert report["is_watertight"] is False
    assert report["boundary_edges"] > 0


# ---------------------------------------------------------------------
# Refusals -- loud, and specific about what was dropped
# ---------------------------------------------------------------------


def test_zero_mesh_file_is_refused(module, tmp_path):
    path = tmp_path / "empty.glb"
    from afgen_render_support import write_glb
    write_glb(path, {"asset": {"version": "2.0"}, "scene": 0,
                     "scenes": [{"nodes": [0]}],
                     "nodes": [{"name": "just_an_empty"}],
                     "meshes": [], "accessors": [], "bufferViews": [],
                     "buffers": [{"byteLength": 0}]}, b"")
    with pytest.raises(module.CandidateRefused) as excinfo:
        module.read_glb(path)
    assert "no triangle mesh" in str(excinfo.value)


def test_non_mesh_node_is_named_in_the_refusal(module, tmp_path):
    path = tmp_path / "camera_only.glb"
    from afgen_render_support import write_glb
    write_glb(path, {"asset": {"version": "2.0"}, "scene": 0,
                     "scenes": [{"nodes": [0]}],
                     "nodes": [{"name": "a_camera", "camera": 0}],
                     "cameras": [{"type": "orthographic",
                                  "orthographic": {"xmag": 1, "ymag": 1,
                                                   "zfar": 2,
                                                   "znear": 0}}],
                     "meshes": [], "accessors": [], "bufferViews": [],
                     "buffers": [{"byteLength": 0}]}, b"")
    with pytest.raises(module.CandidateRefused) as excinfo:
        module.read_glb(path)
    assert "a_camera" in str(excinfo.value)


def test_non_finite_coordinate_is_refused(module, tmp_path):
    verts, faces = uv_sphere()
    verts = verts.copy()
    verts[3, 1] = np.nan
    path = simple_glb(tmp_path / "nan.glb", verts, faces)
    with pytest.raises(module.CandidateRefused) as excinfo:
        module.read_glb(path)
    assert "non-finite" in str(excinfo.value)


def test_non_triangle_primitive_is_dropped_and_reported(module,
                                                        tmp_path):
    """A POINTS primitive is not a surface. It is dropped with a
    reason, and if nothing survives the whole file is refused."""
    verts, faces = uv_sphere()
    path = simple_glb(tmp_path / "points.glb", verts, faces, mode=0)
    with pytest.raises(module.CandidateRefused):
        module.read_glb(path)


def test_primitive_without_position_is_dropped(module, tmp_path):
    verts, faces = uv_sphere()
    path = simple_glb(tmp_path / "nopos.glb", verts, faces,
                      drop_position=True)
    with pytest.raises(module.CandidateRefused):
        module.read_glb(path)


def test_mirrored_node_transform_is_refused(module, tmp_path):
    """A node whose transform has a negative determinant is a mirrored
    character. It is silent unless someone looks, so it is refused at
    the door rather than normalized away."""
    verts, faces = uv_sphere()
    path = simple_glb(tmp_path / "mirror_node.glb", verts, faces,
                      node_extra={"scale": [-1.0, 1.0, 1.0]})
    with pytest.raises(module.CandidateRefused) as excinfo:
        module.read_glb(path)
    assert "NEGATIVE determinant" in str(excinfo.value)


def test_a_proper_node_transform_is_applied_not_refused(module,
                                                        tmp_path):
    verts, faces = uv_sphere()
    path = simple_glb(tmp_path / "scaled.glb", verts, faces,
                      node_extra={"scale": [2.0, 2.0, 2.0],
                                  "translation": [1.0, 0.0, 0.0]})
    mesh = module.read_glb(path, axis_convention="RAW")
    assert np.isclose(mesh["verts"][:, 0].max(), 3.0)


def test_vertex_ceiling_is_enforced(module, tmp_path, monkeypatch):
    verts, faces = uv_sphere()
    path = simple_glb(tmp_path / "big.glb", verts, faces)
    monkeypatch.setattr(module, "MAX_VERTICES", 10)
    with pytest.raises(module.CandidateRefused) as excinfo:
        module.read_glb(path)
    assert "vertex ceiling" in str(excinfo.value)


def test_face_ceiling_is_enforced(module, tmp_path, monkeypatch):
    verts, faces = uv_sphere()
    path = simple_glb(tmp_path / "many_faces.glb", verts, faces)
    monkeypatch.setattr(module, "MAX_FACES", 4)
    with pytest.raises(module.CandidateRefused) as excinfo:
        module.read_glb(path)
    assert "face ceiling" in str(excinfo.value)


def test_a_multi_part_file_is_flattened_not_reduced(module, tmp_path):
    """Loose parts are kept. Real neural output arrives with them, and
    dropping everything but the biggest component would quietly delete
    the ears."""
    mesh = join(uv_sphere(radius=1.0),
                box((-0.2, -0.2, 1.2), (0.2, 0.2, 1.9)))
    path = simple_glb(tmp_path / "two_parts.glb", *mesh)
    loaded = module.load_candidate(path, axis_convention="RAW")
    assert loaded["inspection"]["component_count"] == 2
    assert loaded["inspection"]["vertices"] == len(mesh[0])


def test_not_a_glb_is_refused_clearly(module, tmp_path):
    path = tmp_path / "hello.glb"
    path.write_bytes(b"this is not a GLB at all, not even close")
    with pytest.raises(module.CandidateImportError) as excinfo:
        module.read_glb(path)
    assert "not a GLB" in str(excinfo.value)
