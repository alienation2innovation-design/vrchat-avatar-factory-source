"""Reversibility, the head frame, and the honesty rules the split has
to satisfy."""
from __future__ import annotations

import json

import numpy as np
import pytest

from factory.generation import meshclean as mc

from .conftest import join, unit_box


# ---------------------------------------------------------------------
# Reversible: before AND after, and never an overwrite
# ---------------------------------------------------------------------

def test_glb_round_trips_the_fixture_exactly(tmp_path, fixture_path,
                                             fixture_verts_faces):
    import afgen_candidate_render as acr
    verts, faces = fixture_verts_faces

    out = mc.write_glb(tmp_path / "round.glb", verts, faces)
    back = acr.read_glb(out)

    assert np.array_equal(back["faces"], faces)
    # POSITION is float32 in glTF both ways, so this is EXACT, not close
    assert np.array_equal(back["verts"], verts)


def test_written_glb_survives_the_full_importer(tmp_path,
                                                fixture_verts_faces):
    import afgen_candidate_render as acr
    verts, faces = fixture_verts_faces
    out = mc.write_glb(tmp_path / "round.glb", verts, faces)

    loaded = acr.load_candidate(out)
    assert loaded["inspection"]["component_count"] == 4
    assert loaded["inspection"]["is_watertight"] is True
    assert loaded["inspection"]["faces"] == len(faces)


def test_glb_writer_is_deterministic(tmp_path, fixture_verts_faces):
    verts, faces = fixture_verts_faces
    first = mc.write_glb(tmp_path / "a.glb", verts, faces, name="m")
    second = mc.write_glb(tmp_path / "b.glb", verts, faces, name="m")
    assert first.read_bytes() == second.read_bytes()


def test_glb_writer_refuses_a_bad_index(tmp_path, fixture_verts_faces):
    verts, faces = fixture_verts_faces
    broken = faces.copy()
    broken[0, 0] = len(verts)
    with pytest.raises(mc.MeshCleanError):
        mc.write_glb(tmp_path / "bad.glb", verts, broken)


def test_glb_writer_refuses_an_empty_mesh(tmp_path):
    with pytest.raises(mc.MeshCleanError):
        mc.write_glb(tmp_path / "empty.glb",
                     np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))


def test_before_and_after_are_both_emitted(tmp_path, fixture_path):
    out_dir = tmp_path / "ns"
    assert mc.main([str(fixture_path), "--label", "fixture",
                    "--out-dir", str(out_dir), "--no-thickness"]) == 0

    before = out_dir / "meshes" / "fixture_before.glb"
    after = out_dir / "meshes" / "fixture_after.glb"
    assert before.exists() and after.exists()
    # the fixture is culled to nothing, so the pair is byte-identical --
    # which is itself the evidence that nothing was removed
    assert before.read_bytes() == after.read_bytes()
    # the source is never written to, and never overwritten
    assert before.resolve() != fixture_path.resolve()
    assert after.resolve() != fixture_path.resolve()


# ---------------------------------------------------------------------
# The head frame is reported, never assumed
# ---------------------------------------------------------------------

def test_head_frame_refusal_is_reported_not_papered_over():
    """A sphere is symmetric about every axis, so the lateral axis is
    UNRESOLVED. The frame must come back refused with world=None, not
    with a confident wrong matrix."""
    phi = np.linspace(0.01, np.pi - 0.01, 24)
    theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    p, t = np.meshgrid(phi, theta, indexing="ij")
    pts = np.stack([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t),
                    np.cos(p)], axis=-1).reshape(-1, 3)
    faces = np.array([[0, 1, 2]], dtype=np.int64)

    frame = mc.place_in_head_frame(pts, faces)
    assert frame["world"] is None
    assert frame["refused"]


def test_head_frame_resolves_on_the_fixture_by_measurement(
        fixture_verts_faces):
    verts, faces = fixture_verts_faces
    frame = mc.place_in_head_frame(verts, faces)
    assert frame["world"] is not None
    # ESTIMATED because a head-only candidate has no stature evidence,
    # so SCALE is the procedural datum by assumption. The ORIENTATION
    # is measured, and the two are not the same claim.
    assert frame["placement"]["normalization_confidence"] == "ESTIMATED"
    assert "HEAD_HEIGHT" in frame["placement"]["scale_basis"]


def test_a_stated_axis_that_contradicts_measurement_is_refused(
        fixture_verts_faces):
    """A stated axis fills a GAP; it never overrules the instrument.
    The fixture's front and up ARE measured, so stating different ones
    must refuse rather than quietly prefer the human."""
    verts, faces = fixture_verts_faces
    frame = mc.place_in_head_frame(verts, faces, stated_front="-y",
                                   stated_up="+z")
    assert frame["world"] is None
    assert "conflicts with measurement" in frame["refused"]


def test_region_bands_partition_and_tags_overlap(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    frame = mc.place_in_head_frame(verts, faces)
    world = frame["world"]
    assert world is not None

    masks = mc.region_of(world, world)
    band_names = [name for name, _lo, _hi in mc.REGION_BANDS]
    stacked = np.stack([masks[n] for n in band_names])
    # the z-bands are a partition: every point in exactly one
    assert np.array_equal(stacked.sum(axis=0),
                          np.ones(len(world), dtype=int))
    # the tags are not bands
    assert "ear_band" in masks and "anterior" in masks


# ---------------------------------------------------------------------
# The split refuses to invent a number
# ---------------------------------------------------------------------

def test_split_is_undefined_when_nothing_fired():
    areas = np.array([1.0, 2.0])
    thin = {"thin_area": 0.0}
    out = mc._split(0.0, {"loop_count": 0, "total_length": 0.0},
                    thin, areas)
    assert out["loose_fraction_lower_bound"] is None
    assert out["verdict"].startswith("UNDEFINED")
    assert "1.0" in out["verdict"]        # says what it refuses to say


def test_split_is_unknown_without_a_thickness_measurement():
    areas = np.array([1.0])
    out = mc._split(0.0, {"loop_count": 0, "total_length": 0.0},
                    None, areas)
    assert out["loose_fraction_lower_bound"] is None
    assert out["verdict"].startswith("UNKNOWN")


def test_split_is_a_lower_bound_and_says_so():
    areas = np.array([10.0])
    out = mc._split(1.0, {"loop_count": 0, "total_length": 0.0},
                    {"thin_area": 3.0}, areas)
    assert out["loose_fraction_lower_bound"] == pytest.approx(0.25)
    assert "LOWER BOUND" in out["uncertainty"]
    assert "UPPER BOUND" in out["method"]


# ---------------------------------------------------------------------
# End to end on the tracked fixture, with no GPU and no Blender
# ---------------------------------------------------------------------

def test_analyse_end_to_end_on_the_fixture(fixture_path):
    outcome = mc.analyse(fixture_path, wall_fraction=0.09)
    record = outcome["record"]

    assert record["inspection"]["is_watertight"] is True
    assert record["connectivity"]["vertex_components"] == 4
    assert record["connectivity"]["manifold_edge_shells"] == 4
    assert record["connectivity"]["definitions_differ"] is False
    assert record["connectivity"]["degenerate_faces"] == 0
    assert len(record["components"]) == 4
    assert record["largest_component_boundary_loops"]["loop_count"] == 0
    assert record["cull"]["components_removed"] == 0
    assert record["thin_sheet"]["total_area"] > 0
    assert "NOTHING" in record["approves"]

    # the whole record must survive being written down
    json.dumps(record)


def test_cli_writes_the_required_report(tmp_path, fixture_path):
    out_dir = tmp_path / "ns"
    assert mc.main([str(fixture_path), "--label", "fixture_head",
                    "--out-dir", str(out_dir), "--no-thickness"]) == 0

    report = json.loads((out_dir / "shell_report.json").read_text())
    assert report["meshclean_version"] == mc.MESHCLEAN_VERSION
    assert "fixture_head" in report["meshes"]
    entry = report["meshes"]["fixture_head"]
    assert entry["meshes"]["identical"] is True
    assert entry["cull"]["components_removed"] == 0


def test_no_provider_name_leaks_into_the_module():
    """`factory/` is scanned for provider names; a hard-coded candidate
    path would smuggle one in. Paths are CLI arguments for that
    reason."""
    source = (mc.__file__)
    text = open(source, encoding="utf-8").read().lower()
    for name in ("hunyuan", "trellis", "sf3d", "tencent"):
        assert name not in text
