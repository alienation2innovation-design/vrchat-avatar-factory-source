"""The whole instrument, on the tracked fixture.

No candidate under `builds/` is read here. A lane worktree is a fresh
checkout of `base_sha` and `builds/` is gitignored in its entirety, so
a test that needed a neural candidate would be a test that cannot run.
"""
from __future__ import annotations

import numpy as np
import pytest

import afgen_candidate_render as acr
from factory.generation import defectmap as dm
from factory.generation import meshclean as mc

from .conftest import FIXTURE_SHA256


def test_the_fixture_is_the_fixture_we_think_it_is(fixture_record):
    assert fixture_record["source_sha256"] == FIXTURE_SHA256


def test_every_zone_name_is_answered(fixture_record):
    assert set(fixture_record["zones"]) == set(dm.ZONE_NAMES)
    assert set(fixture_record["zone_report"]["zones"]) == \
        set(dm.ZONE_NAMES)


def test_an_unlocated_zone_reports_none_not_zero(fixture_record):
    """`0 detached components` and `we could not find this region` are
    different answers and must not share a representation."""
    neck = fixture_record["zone_report"]["zones"]["neck_cut"]
    assert neck["located"] is False
    assert neck["detached_component_count"] is None
    assert neck["area"] is None
    assert neck["thin_share"] is None
    assert neck["unknown_reason"]


def test_a_located_empty_zone_reports_zero_not_none(fixture_record):
    muzzle = fixture_record["zone_report"]["zones"]["muzzle"]
    assert muzzle["located"] is True
    assert muzzle["detached_component_count"] == 0
    assert muzzle["area"] > 0


def test_zone_areas_do_not_sum_to_the_surface(fixture_record):
    """The proof that these are named regions, not a partition."""
    report = fixture_record["zone_report"]
    located = [z["area"] for z in report["zones"].values()
               if z["located"]]
    assert sum(located) < report["total_area"]
    assert report["unzoned"]["area"] > 0
    assert report["unzoned"]["face_count"] > 0


def test_the_legacy_bands_are_published_beside_the_new_zones(
        fixture_record):
    """Replacing a vocabulary without publishing the old one makes the
    swap unauditable."""
    bands = fixture_record["legacy_bands"]["bands"]
    assert set(dm.LEGACY_BAND_NAMES) == {"crown", "upper_head",
                                         "mid_head", "lower_head",
                                         "neck_cut", "ear_band",
                                         "anterior"}
    assert set(bands) == set(dm.LEGACY_BAND_NAMES)
    assert "auditable" in fixture_record["legacy_bands"]["definition"]
    assert "NOT measured anatomy" in \
        fixture_record["legacy_bands"]["bands_are"]


def test_the_legacy_ear_band_is_unchanged_by_this_lane(
        fixture_outcome, fixture_record):
    """The N2 band numbers this wave's table rests on must still be the
    numbers `meshclean.region_of` produces."""
    world = fixture_outcome["world"]
    faces = fixture_outcome["faces"]
    centroids = fixture_outcome["centroids"]
    direct = mc.region_of(centroids, world)
    areas = fixture_outcome["areas"]
    for name, mask in direct.items():
        assert fixture_record["legacy_bands"]["bands"][name][
            "face_count"] == int(mask.sum()), name
        assert fixture_record["legacy_bands"]["bands"][name]["area"] == \
            pytest.approx(float(areas[mask].sum())), name
    assert len(faces) == len(centroids)


def test_the_gate_inside_the_map_is_the_gate_on_its_own(
        fixture_outcome, fixture_record):
    verts, faces = fixture_outcome["verts"], fixture_outcome["faces"]
    alone = mc.solidity_gate(verts=verts, faces=faces)
    embedded = fixture_record["solidity_gate"]
    for key in ("mean_wall_from_volume", "thin_area_fraction",
                "median_thickness", "signed_volume", "total_area"):
        assert embedded[key] == alone[key], key


def test_defect_map_moves_no_vertex(fixture_path, fixture_outcome):
    """Nothing in this lane welds, remeshes, smooths or repairs."""
    reloaded = acr.load_candidate(fixture_path)
    assert np.array_equal(fixture_outcome["verts"], reloaded["verts"])
    assert np.array_equal(fixture_outcome["faces"], reloaded["faces"])


def test_every_detached_component_carries_a_cull_decision(
        fixture_record):
    detached = fixture_record["detached_components"]
    assert detached["count"] == len(detached["components"])
    for entry in detached["components"]:
        assert entry["cull_decision"]
        assert isinstance(entry["zones"], list)
        assert entry["area_rank"] >= 1     # never the largest


def test_the_largest_component_is_never_in_the_detached_list(
        fixture_outcome, fixture_record):
    largest = fixture_outcome["components"][0]
    ranks = {entry["area_rank"]
             for entry in
             fixture_record["detached_components"]["components"]}
    assert largest["area_rank"] == 0
    assert 0 not in ranks


def test_unaddressed_fragments_are_reported_not_rounded(fixture_record):
    """A fragment that neither sits in nor crosses a zone is listed as
    unaddressed. It must not quietly vanish, and it must not be rounded
    to the nearest zone."""
    detached = fixture_record["detached_components"]
    assert detached["unaddressed"] == [
        entry["area_rank"] for entry in detached["components"]
        if not entry["zones"] and not entry["zones_touched"]]
    assert "not rounded to the nearest zone" in \
        detached["components"][0]["zone_assignment_rule"]


def test_every_fragment_reports_both_zone_relations(fixture_record):
    """Centroid membership and bounding-box intersection are different
    questions, and a near-miss is only visible if both are published."""
    for entry in fixture_record["detached_components"]["components"]:
        assert set(entry["zones"]) <= set(entry["zones_touched"])
        assert set(entry["zones_touched"]) <= set(dm.ZONE_NAMES)


def test_a_refused_frame_makes_every_zone_unknown(fixture_path):
    """The fixture measures its own axes; stating contradicting ones is
    refused, and then there is no frame in which a zone means
    anything."""
    outcome = dm.defect_map(fixture_path, stated_front="-Y",
                            stated_up="+Z", label="REFUSED",
                            measure_thickness=False)
    record = outcome["record"]
    assert record["head_frame"]["resolved"] is False
    assert outcome["world"] is None
    for name in dm.ZONE_NAMES:
        assert record["zones"][name]["located"] is False
        assert "no head frame resolved" in \
            record["zones"][name]["unknown_reason"]
    assert record["thresholds"]["verdict"] == "UNKNOWN"


def test_overlay_columns_refuse_without_a_frame(fixture_path):
    outcome = dm.defect_map(fixture_path, stated_front="-Y",
                            stated_up="+Z", measure_thickness=False)
    with pytest.raises(dm.DefectMapError, match="without a head frame"):
        dm.overlay_columns(outcome)


def test_overlay_columns_cover_the_mesh_zones_fragments_and_markers(
        fixture_outcome):
    columns = dm.overlay_columns(fixture_outcome)
    layers = [column["layer"] for column in columns]
    assert layers[0] == "MESH"
    assert "FRAGMENT" in layers and "MARKER" in layers
    zone_keys = {column["zone"] for column in columns
                 if column["layer"] == "ZONE"}
    located = {name for name, entry
               in fixture_outcome["record"]["zones"].items()
               if entry["located"]}
    assert zone_keys <= located
    # Every column is drawn in the SAME world frame, or the composite
    # would not line up.
    for column in columns:
        if column["layer"] != "MARKER":
            assert column["verts"] is fixture_outcome["world"]


def test_the_record_approves_nothing(fixture_record):
    """No similarity score, no ranking, no champion pick, no aggregate.

    The banned strings are the OUTPUTS this lane refuses to produce.
    `champion` on its own is not one of them -- the frame's scale basis
    legitimately names the procedural champion's head height, which is
    the assumption every mm figure inherits.
    """
    assert fixture_record["approves"].startswith("NOTHING")
    blob = repr(fixture_record).lower()
    for banned in ("similarity_score", "similarity score", "ranking",
                   "champion_pick", "overall_score", "'pass'",
                   "commercial_use_cleared': true"):
        assert banned not in blob, banned
    assert "no blended solidity score" in \
        fixture_record["thresholds"]["no_aggregate"]


def test_thickness_can_be_skipped_and_says_so(fixture_path):
    outcome = dm.defect_map(fixture_path, measure_thickness=False,
                            label="NO-THICKNESS")
    record = outcome["record"]
    assert record["solidity_gate"]["thin_area_fraction"] is None
    for zone in record["zone_report"]["zones"].values():
        if zone["located"]:
            assert zone["thin_share"] is None
            assert "UNKNOWN" in zone["thin_share_is"]


@pytest.mark.blender
def test_overlays_render_and_carry_a_legend(fixture_outcome, tmp_path):
    """The picture is a required output, not prose. This is the test
    that proves the whole overlay path runs end to end."""
    from factory.rc1 import pngio

    produced = dm.render_overlays(fixture_outcome, tmp_path)
    assert set(produced["overlays"]) == {"front", "profile"}
    for view, entry in produced["overlays"].items():
        image = pngio.read_png(entry["path"])
        assert image.shape[0] > 400 and image.shape[1] >= dm.OVERLAY_WIDTH
        # Something was actually drawn: the canvas is not one colour.
        assert len(np.unique(image.reshape(-1, image.shape[2]),
                             axis=0)) > 20
        assert any("rule:" in line for line in entry["legend"])
        assert any("UNKNOWN" in line for line in entry["legend"])
    assert "no renderer is written in this module" in \
        produced["rasteriser"].lower()
