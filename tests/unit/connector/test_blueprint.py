"""The blueprint must show what the ARTIFACT says.

Its whole value is that a disagreement between the connector and the
geometry becomes visible. A picture rendered from the mesh would show
the mesh and agree with itself no matter what the connector recorded,
so these tests check that the numbers on the drawing are the numbers in
the JSON.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from factory.connector import blueprint

# pytest puts this directory on sys.path (there is no package
# __init__ here), so the shared fixture builder imports plainly.
from test_canonical_connector import _connector  # noqa: F401


@pytest.fixture()
def svg():
    return blueprint.render(_connector())


def test_it_is_well_formed_svg(svg):
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")


def test_it_names_the_connector_and_its_digests(svg):
    """The digests it records, read through the guard."""
    connector = _connector()
    assert connector["connector_id"] in svg
    assert connector["content_digest"][:16] in svg
    assert connector["source_body"]["sha256"][:16] in svg


def test_an_unbound_authority_is_drawn_as_unbound_not_left_blank():
    """An empty cell where a digest belongs reads as "none was needed"."""
    from factory.connector import blueprint

    connector = _connector()
    del connector["source_body"]
    svg = blueprint.render(connector)
    assert "UNBOUND" in svg


def test_it_carries_the_measured_numbers_not_round_ones(svg):
    connector = _connector()
    assert "%.3f mm" % connector["dimensions"]["circumference_mm"] in svg
    assert str(connector["seam_loop"]["vertex_count"]) in svg
    assert "%.1f mm" % connector["collar"]["overlap_depth_mm"] in svg


def test_it_marks_vertex_zero(svg):
    # The anchor is drawn larger and in its own colour, and the rule is
    # written on the drawing: a numbered ring with no stated anchor rule
    # cannot be checked against the part's.
    assert "#ffd166" in svg
    assert "closest to +u" in svg
    assert "rotates every correspondence by a constant" in svg


def test_it_draws_one_marker_per_seam_vertex(svg):
    root = ET.fromstring(svg)
    circles = [c for c in root.iter()
               if c.tag.endswith("circle") and c.get("r") in ("5", "2.6")]
    assert len(circles) == _connector()["seam_loop"]["vertex_count"]


def test_it_names_the_frozen_regions_and_the_only_changeable_one(svg):
    assert "BODY, FROZEN" in svg
    assert "APPROVED HAND, FROZEN" in svg
    assert "COLLAR / ADAPTER" in svg
    assert "CANONICAL SEAM" in svg


def test_it_survives_a_connector_with_no_anatomy():
    """A tail root or a garment opening has no thumb to draw."""
    connector = _connector()
    connector["frame"].pop("anatomy", None)
    out = blueprint.render(connector)
    assert ET.fromstring(out).tag.endswith("svg")
    assert "thumb" not in out


def test_it_escapes_text_rather_than_breaking_the_document():
    connector = _connector()
    connector["bones"]["parent"] = 'Left<Lower&Arm>"'
    out = blueprint.render(connector)
    assert ET.fromstring(out).tag.endswith("svg")
    assert "&amp;" in out
