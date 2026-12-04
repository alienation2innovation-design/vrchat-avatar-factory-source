"""The one cull rule: conservative, reversible, idempotent, and never
allowed near the largest component."""
from __future__ import annotations

import numpy as np
import pytest

from factory.generation import meshclean as mc

from .conftest import FIXTURE_COMPONENTS, join, unit_box


def triangle_set(verts, faces):
    """Every face as a canonical, sortable coordinate triple.

    Compares GEOMETRY, not indices, so vertex compaction cannot make a
    changed mesh look unchanged or an unchanged one look changed.
    """
    out = []
    for face in np.asarray(faces, dtype=np.int64).reshape(-1, 3):
        corners = sorted(tuple(np.round(verts[i], 12)) for i in face)
        out.append(tuple(corners))
    return sorted(out)


# ---------------------------------------------------------------------
# What it must never do
# ---------------------------------------------------------------------

def test_cull_never_removes_the_largest_component(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    before = mc.component_report(verts, faces)
    largest = before[0]

    result = mc.cull_loose_shells(verts, faces)

    after = mc.component_report(result["verts"], result["faces"])
    assert after[0]["surface_area"] == pytest.approx(
        largest["surface_area"])
    assert after[0]["faces"] == largest["faces"]
    assert after[0]["vertices"] == largest["vertices"]
    assert result["kept"][0]["decision"].startswith(
        "KEPT: largest component")


def test_cull_leaves_the_fixture_completely_alone(fixture_verts_faces):
    """The fixture's small parts are a muzzle and two ears -- anatomy,
    not debris. The smallest is 8.9% of the largest by area, which is
    ~18x the threshold, and a rule that touches any of them is wrong on
    the fixture before it is ever wrong on a candidate."""
    verts, faces = fixture_verts_faces
    result = mc.cull_loose_shells(verts, faces)

    assert result["components_removed"] == 0
    assert result["removed_faces"] == 0
    assert result["removed_vertices"] == 0
    assert result["removed_area"] == 0.0
    assert len(result["kept"]) == FIXTURE_COMPONENTS
    assert triangle_set(result["verts"], result["faces"]) == \
        triangle_set(verts, faces)


def test_a_vertex_attached_piece_is_not_loose():
    """Attached by ONE vertex is attached. No area test may override
    that: removing it would be a repair decision, not a cull."""
    body = unit_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    speck = unit_box((0.5, 0.5, 0.5), (0.004, 0.004, 0.004))
    verts, faces = join(body, speck)
    faces = np.where(faces == 8 + 7, 7, faces)   # weld speck corner

    assert len(mc.component_report(verts, faces)) == 1
    result = mc.cull_loose_shells(verts, faces)
    assert result["components_removed"] == 0
    assert triangle_set(result["verts"], result["faces"]) == \
        triangle_set(verts, faces)


# ---------------------------------------------------------------------
# What it must do
# ---------------------------------------------------------------------

def test_cull_removes_free_floating_debris():
    body = unit_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    debris = unit_box((0.9, 0.9, 0.9), (0.01, 0.01, 0.01))
    verts, faces = join(body, debris)

    assert len(mc.component_report(verts, faces)) == 2
    result = mc.cull_loose_shells(verts, faces)

    assert result["components_removed"] == 1
    assert result["removed_faces"] == 12
    assert result["removed_vertices"] == 8
    assert len(mc.component_report(result["verts"],
                                   result["faces"])) == 1
    # and it says exactly what it took, with a bounding box
    record = result["removed"][0]
    assert record["faces"] == 12
    assert record["vertices"] == 8
    assert record["surface_area"] == pytest.approx(6 * 0.01 ** 2)
    assert len(record["bounds"]) == 2
    assert record["decision"].startswith("REMOVED:")


def test_before_and_after_differ_only_by_whole_components():
    body = unit_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    debris = unit_box((0.9, 0.9, 0.9), (0.01, 0.01, 0.01))
    verts, faces = join(body, debris)

    result = mc.cull_loose_shells(verts, faces)

    kept = triangle_set(result["verts"], result["faces"])
    body_only = triangle_set(*body)
    assert kept == body_only
    # nothing moved: every surviving coordinate is bit-identical
    survivors = {tuple(np.round(v, 12)) for v in result["verts"]}
    originals = {tuple(np.round(v, 12)) for v in verts}
    assert survivors <= originals


def test_cull_is_idempotent():
    body = unit_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    verts, faces = join(body,
                        unit_box((0.9, 0.9, 0.9), (0.01, 0.01, 0.01)),
                        unit_box((-0.9, 0.9, 0.9), (0.006, 0.006, 0.006)))

    first = mc.cull_loose_shells(verts, faces)
    assert first["components_removed"] == 2

    second = mc.cull_loose_shells(first["verts"], first["faces"])
    assert second["components_removed"] == 0
    assert np.array_equal(second["verts"], first["verts"])
    assert np.array_equal(second["faces"], first["faces"])

    third = mc.cull_loose_shells(second["verts"], second["faces"])
    assert np.array_equal(third["verts"], first["verts"])
    assert np.array_equal(third["faces"], first["faces"])


def test_idempotent_on_the_fixture_too(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    first = mc.cull_loose_shells(verts, faces)
    second = mc.cull_loose_shells(first["verts"], first["faces"])
    assert np.array_equal(second["verts"], first["verts"])
    assert np.array_equal(second["faces"], first["faces"])


# ---------------------------------------------------------------------
# The ambiguity guard -- the worst outcome available to this lane
# ---------------------------------------------------------------------

def test_large_but_low_area_component_is_kept_and_flagged():
    """A torn ear is SMALL IN AREA and LARGE IN EXTENT. The rule must
    report the ambiguity and retain it, never widen to swallow it."""
    body = unit_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    # a long thin spar: 0.4 long (40% of the mesh extent) but tiny area
    spar = unit_box((0.0, 0.0, 0.9), (0.4, 0.0006, 0.0006))
    verts, faces = join(body, spar)

    result = mc.cull_loose_shells(verts, faces)

    assert result["components_removed"] == 0
    assert len(result["ambiguous"]) == 1
    flagged = result["ambiguous"][0]
    assert flagged["ambiguous"] is True
    assert "AMBIGUOUS" in flagged["decision"]
    # it survives into the output mesh
    assert len(mc.component_report(result["verts"],
                                   result["faces"])) == 2


def test_the_rule_states_itself():
    verts, faces = unit_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    result = mc.cull_loose_shells(verts, faces)
    assert "VERTEX-CONNECTIVITY" in result["rule"]
    assert "AMBIGUOUS" in result["rule"]
    assert result["area_fraction"] == mc.DEFAULT_CULL_AREA_FRACTION
    assert result["area_threshold"] == pytest.approx(
        mc.DEFAULT_CULL_AREA_FRACTION * result["largest_component_area"])
    assert "NOTHING" in result["approves"]


def test_threshold_sits_between_the_two_known_populations(
        fixture_verts_faces):
    """The justification for 0.005, asserted rather than asserted-in-
    prose: the fixture's smallest legitimate part must be far above it."""
    verts, faces = fixture_verts_faces
    records = mc.component_report(verts, faces)
    largest = records[0]["surface_area"]
    smallest_legitimate = records[-1]["surface_area"] / largest

    assert smallest_legitimate > 10 * mc.DEFAULT_CULL_AREA_FRACTION


def test_cull_refuses_an_empty_mesh():
    verts, _faces = unit_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    with pytest.raises(mc.MeshCleanError):
        mc.cull_loose_shells(verts, np.zeros((0, 3), dtype=np.int64))
