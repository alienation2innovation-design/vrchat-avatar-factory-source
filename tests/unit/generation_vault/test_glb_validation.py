"""GLB validation: what is wrong, in the file's own terms, bytes kept.

The shared reader in ``blender_scripts/authoring/afgen_candidate_render.py``
*refuses* a malformed GLB, which is right for a reader and wrong for a
validator. A validator has to answer "what is wrong with it?", and the
file has to survive being answered — bad output is evidence.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from factory.generation import vault as V

from . import support

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_GLB = REPO_ROOT / "tests" / "fixtures" / "afgen" / "fixture_head.glb"


def _write(tmp_path: Path, raw: bytes, name: str = "model.glb") -> Path:
    path = tmp_path / name
    path.write_bytes(raw)
    return path


# ---------------------------------------------------------------------
# The reader is REUSED, not reimplemented
# ---------------------------------------------------------------------


def test_the_shared_reader_is_loaded_by_path_from_where_it_lives():
    module = V.candidate_render()
    assert Path(module.__file__).resolve() == \
        (REPO_ROOT / V.CANDIDATE_RENDER_RELATIVE).resolve()
    assert module.AFGEN_RENDER_VERSION == "afgen-candidate-render-0.1.0"
    # The vault carries no copy of it.
    assert not (REPO_ROOT / "factory" / "generation"
                / "afgen_candidate_render.py").exists()


def test_the_committed_fixture_validates():
    report = V.validate_glb(FIXTURE_GLB)
    assert report["valid"] is True, report["reasons"]
    assert report["vertices"] == 684
    assert report["faces"] == 1352
    assert report["all_primitives_triangles"] is True
    assert len(report["bbox"]) == 2 and len(report["bbox"][0]) == 3
    assert report["approves"].startswith("NOTHING")


def test_a_synthesised_box_validates(tmp_path):
    report = V.validate_glb(_write(tmp_path, support.build_glb()))
    assert report["valid"] is True, report["reasons"]
    assert report["vertices"] == 8
    assert report["faces"] == 12
    assert report["extents"] == [1.0, 1.0, 1.0]


# ---------------------------------------------------------------------
# Corruption, each described exactly
# ---------------------------------------------------------------------


def test_a_wrong_magic_is_reported_and_the_bytes_are_kept(tmp_path):
    path = _write(tmp_path, support.build_glb(magic=0xDEADBEEF))
    report = V.validate_glb(path)
    assert report["valid"] is False
    assert report["header"]["magic_ok"] is False
    assert any("magic" in r for r in report["reasons"])
    assert path.exists(), "a file that failed validation must be KEPT"


def test_gltf_version_one_is_refused(tmp_path):
    report = V.validate_glb(_write(tmp_path, support.build_glb(version=1)))
    assert report["valid"] is False
    assert report["header"]["gltf_version"] == 1
    assert any("only glTF 2.0" in r for r in report["reasons"])


def test_a_header_claiming_more_bytes_than_the_file_holds(tmp_path):
    raw = support.build_glb()
    report = V.validate_glb(_write(tmp_path, raw[:-64]))
    assert report["valid"] is False
    assert report["header"]["length_matches"] is False
    assert any("truncated" in r for r in report["reasons"]), report["reasons"]


def test_trailing_bytes_are_reported_not_ignored(tmp_path):
    raw = support.build_glb(trailing=b"\x00" * 32)
    report = V.validate_glb(_write(tmp_path, raw))
    assert report["header"]["length_matches"] is False
    assert any("trailing bytes are unaccounted for" in r
               for r in report["reasons"])
    assert report["valid"] is False


def test_a_json_chunk_that_does_not_parse(tmp_path):
    raw = support.build_glb(json_payload=b"{not json at all")
    report = V.validate_glb(_write(tmp_path, raw))
    assert report["valid"] is False
    assert report["header"]["json_chunk_parses"] is False
    assert any("does not parse" in r for r in report["reasons"])


def test_a_glb_with_no_json_chunk(tmp_path):
    raw = struct.pack("<III", 0x46546C67, 2, 12)
    report = V.validate_glb(_write(tmp_path, raw))
    assert report["valid"] is False
    assert any("carries no JSON chunk" in r for r in report["reasons"])


def test_a_file_that_is_not_a_glb_at_all(tmp_path):
    report = V.validate_glb(_write(tmp_path, b"<html>404</html>"))
    assert report["valid"] is False
    assert any("magic" in r for r in report["reasons"])


def test_a_missing_file_says_so(tmp_path):
    report = V.validate_glb(tmp_path / "absent.glb")
    assert report["exists"] is False
    assert report["valid"] is False


# ---------------------------------------------------------------------
# Non-triangle primitives: REPORTED, never silently dropped
# ---------------------------------------------------------------------


def test_a_non_triangle_primitive_is_reported_by_name_and_mode(tmp_path):
    raw = support.build_glb(extra_primitive_mode=1)          # LINES
    report = V.validate_glb(_write(tmp_path, raw))

    assert report["all_primitives_triangles"] is False
    assert len(report["dropped_primitives"]) == 1
    assert "mode 1" in report["dropped_primitives"][0]["why"]
    assert any("REPORTED here rather than silently dropped" in r
               for r in report["reasons"])
    # The triangles that WERE read are still the surface we paid for, so
    # the file is not failed for this -- the note travels with it.
    assert report["valid"] is True
    assert report["structural_reasons"] == []
    assert report["faces"] == 12


def test_a_glb_that_is_ENTIRELY_non_triangles_has_no_surface(tmp_path):
    verts, faces = support.box_mesh()
    position = verts.tobytes()
    indices = faces.astype("<u4").tobytes()
    binary = position + indices
    document = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0},
                                    "indices": 1, "mode": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8,
             "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125,
             "count": int(faces.size), "type": "SCALAR"}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(position)},
            {"buffer": 0, "byteOffset": len(position),
             "byteLength": len(indices)}],
        "buffers": [{"byteLength": len(binary)}],
    }
    raw = support.assemble_glb(document, binary)
    report = V.validate_glb(_write(tmp_path, raw))
    assert report["valid"] is False
    assert any("no triangle mesh" in r for r in report["reasons"])


# ---------------------------------------------------------------------
# Embedded vs separate textures: a FACT, recorded either way
# ---------------------------------------------------------------------


def test_embedded_textures_are_recorded_as_embedded(tmp_path):
    report = V.validate_glb(_write(tmp_path,
                                   support.build_glb(embedded_image=True)))
    assert report["textures"]["delivery"] == "EMBEDDED"
    assert report["textures"]["embedded_images"] == 1
    assert report["textures"]["external_images"] == 0
    assert report["valid"] is True


def test_separately_served_textures_are_recorded_as_separate(tmp_path):
    report = V.validate_glb(_write(tmp_path,
                                   support.build_glb(external_image=True)))
    assert report["textures"]["delivery"] == "SEPARATE"
    assert report["textures"]["external_images"] == 1
    assert report["valid"] is True


def test_both_deliveries_at_once_are_recorded_as_both(tmp_path):
    raw = support.build_glb(embedded_image=True, external_image=True)
    report = V.validate_glb(_write(tmp_path, raw))
    assert report["textures"]["delivery"] == "BOTH"


def test_an_untextured_mesh_is_NONE_and_not_a_defect(tmp_path):
    report = V.validate_glb(_write(tmp_path, support.build_glb()))
    assert report["textures"]["delivery"] == "NONE"
    assert report["valid"] is True


def test_the_report_is_json_serialisable(tmp_path):
    """It is written beside the artifacts, so it has to survive dumping."""
    report = V.validate_glb(_write(tmp_path, support.build_glb()))
    json.dumps(report)
