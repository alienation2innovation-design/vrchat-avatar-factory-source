"""The synthetic textured GLB — the only textured thing in the repo.

Every committed mesh here is UNTEXTURED, so a textured path cannot be
proved on one. This lane builds its own textured subject. These tests
say what it is and, just as importantly, what it is not.
"""

from __future__ import annotations

import numpy as np

import afgen_textured_support as support

TR = support.TR
AR = support.AR


def test_the_fixture_is_byte_deterministic(tmp_path):
    """Same bytes every time, or it is not a fixture."""
    first = TR.build_synthetic_textured_glb(tmp_path / "a.glb")
    second = TR.build_synthetic_textured_glb(tmp_path / "b.glb")
    assert first["sha256"] == second["sha256"]
    assert (tmp_path / "a.glb").read_bytes() == \
        (tmp_path / "b.glb").read_bytes()


def test_it_round_trips_through_the_frozen_reader(tmp_path):
    """What is written is what `read_glb` reads back.

    The file is authored in the WORLD frame and inverted on write, so
    the +Y-up to +Z-up conversion that `read_glb` and Blender's own
    importer both apply lands it exactly where it was authored. That is
    what lets this column need no placement matrix at all.
    """
    record = TR.build_synthetic_textured_glb(tmp_path / "s.glb")
    loaded = AR.read_glb(tmp_path / "s.glb")
    assert len(loaded["verts"]) == record["vertices"]
    assert len(loaded["faces"]) == record["faces"]

    authored = TR.synthetic_mesh()["verts"]
    # Positions are stored as float32, so the round trip is exact only
    # to single precision. That is a storage fact, not a mutation.
    assert np.abs(loaded["verts"] - authored).max() < 1e-6


def test_it_sits_at_the_accepted_head_datum(tmp_path):
    TR.build_synthetic_textured_glb(tmp_path / "s.glb")
    verts = AR.read_glb(tmp_path / "s.glb")["verts"]
    assert verts[:, 2].min() > float(
        AR.WORLD_HEAD_DATUM["neck_plane_z"])


def test_every_face_winds_outward():
    """A closed surface whose normals point out.

    An inward-wound face renders as a hole in EEVEE with backface
    culling and as a dark patch without it, and either would be read as
    a defect in whatever is reviewed beside it.
    """
    mesh = TR.synthetic_mesh()
    corners = mesh["verts"][mesh["faces"]]
    normals = np.cross(corners[:, 1] - corners[:, 0],
                       corners[:, 2] - corners[:, 0])
    outward = corners.mean(axis=1) - np.asarray(TR.SYNTHETIC_CENTRE)
    assert ((normals * outward).sum(axis=1) > 0.0).all()


def test_the_poles_are_shared_vertices_not_a_hole():
    """The only boundary edges are the UV seam.

    A vertex cannot carry u=0 and u=1 at once, so the seam column is
    split -- exactly as in any UV-mapped textured asset. The POLES are
    single shared vertices, so the surface is not open at the ends.
    """
    mesh = TR.synthetic_mesh()
    counts: dict = {}
    for triangle in mesh["faces"]:
        for start, end in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((int(triangle[start]),
                                 int(triangle[end]))))
            counts[edge] = counts.get(edge, 0) + 1
    boundary = [edge for edge, count in counts.items() if count == 1]
    assert len(boundary) == TR.SYNTHETIC_RINGS * 2

    # The seam runs pole to pole, so its two endpoints ARE the poles.
    # Every other boundary vertex sits on the seam meridian, where u is
    # 0 on one side and 1 on the other.
    poles = {0, len(mesh["verts"]) - 1}
    for index in {i for edge in boundary for i in edge} - poles:
        u = float(mesh["uvs"][index][0])
        assert abs(u - round(u)) < 1e-9
    for pole in poles:
        assert np.isclose(np.abs(mesh["verts"][pole][:2]
                                 - np.asarray(TR.SYNTHETIC_CENTRE)[:2]
                                 ).max(), 0.0, atol=1e-9)


def test_the_four_directions_are_four_different_pictures():
    """The muzzle is on -Y, so FRONT and BACK cannot be the same.

    A back view identical to the front would prove nothing about
    whether the camera turned around.
    """
    verts = TR.synthetic_mesh()["verts"]
    centre = np.asarray(TR.SYNTHETIC_CENTRE)
    forward_extent = centre[1] - verts[:, 1].min()
    rear_extent = verts[:, 1].max() - centre[1]
    assert forward_extent > rear_extent * 1.2


def test_the_record_says_plainly_that_it_is_not_beeruz(tmp_path):
    record = TR.build_synthetic_textured_glb(tmp_path / "s.glb")
    what = record["what_it_is"].lower()
    assert "not beeruz" in what
    assert "not a candidate" in what
    assert "fixture" in what
    assert record["maps_deliberately_absent"]
