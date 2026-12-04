from __future__ import annotations

import hashlib
import json

import pytest
import numpy as np

from factory.avatar import torso_board as TB


def test_board_refuses_a_black_normal_row_before_visual_prescreen():
    geo = np.full((20, 20, 4), 255, np.uint8)
    normal = geo.copy()
    normal[..., :3] = 20
    with pytest.raises(RuntimeError, match="cand_normal luminance"):
        TB.require_visible_normal_row(geo, normal)

    normal[..., :3] = 200
    ratio = TB.require_visible_normal_row(geo, normal)
    assert ratio > 0.15


def _write(path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _contract(tmp_path):
    region = tmp_path / "extracted-skin.npz"
    region_sha = _write(region, b"skin-only")
    receipt = tmp_path / "derivation-receipt.json"
    receipt_doc = {
        "schema": "af-source-surface-derivation/1",
        "method": "SOURCE_SURFACE_RETOPOLOGY",
        "source_master_sha256": "a" * 64,
        "extracted_skin_npz": str(region),
        "extracted_skin_npz_sha256": region_sha,
        "face_ids_sha256": "b" * 64,
    }
    receipt.write_text(json.dumps(receipt_doc), encoding="utf-8")
    return {
        "kind": "EXTRACTED_EXPOSED_SKIN",
        "path": str(region),
        "sha256": region_sha,
        "source_master_sha256": "a" * 64,
        "face_ids_sha256": "b" * 64,
        "derivation_receipt": str(receipt),
        "derivation_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
    }


def _authority(contract):
    return lambda *_a, **_k: {"glb_sha256": contract["source_master_sha256"]}


def _source_parameters():
    names = {"full_center_z_m": .98, "chest_center_z_m": 1.20,
             "abdomen_center_z_m": 1.09, "oblique_center_z_m": 1.11,
             "back_center_z_m": 1.00, "pelvis_center_z_m": .80}
    return {"parameters": {"review_views": {
        name: {"value": value, "origin": "test", "source_sha256": "a" * 64}
        for name, value in names.items()
    }}}


def test_board_source_row_is_the_exact_extracted_skin_region(tmp_path, monkeypatch):
    contract = _contract(tmp_path)
    seen = {}
    monkeypatch.setattr(TB, "render_rows", lambda repo, work, source, blend, views: seen.setdefault("source", str(source)))
    monkeypatch.setattr(TB, "compose", lambda work, views, out, label: {"BOARD.png": {"sha256": "c" * 64}})
    monkeypatch.setattr(TB, "relief_image_gate_inputs", lambda work, views, **_kw: {})
    out = tmp_path / "board"
    out.mkdir()
    manifest = TB.build_board(tmp_path, tmp_path / "work", contract, tmp_path / "c.blend", [0, 0, 1], out, "c001", authority_resolver=_authority(contract), source_parameters=_source_parameters())
    assert seen["source"] == contract["path"]
    assert manifest["source_region"]["sha256"] == contract["sha256"]
    assert manifest["source_region"]["face_ids_sha256"] == contract["face_ids_sha256"]
    assert "same extracted exposed-skin region" in manifest["gate_source_row"]


def test_board_refuses_full_master_or_unverified_source_region(tmp_path, monkeypatch):
    full = tmp_path / "master.npz"
    _write(full, b"full clothed source")
    out = tmp_path / "board"
    out.mkdir()
    with pytest.raises(TB.BoardSourceRefused):
        TB.build_board(tmp_path, tmp_path / "work", str(full), tmp_path / "c.blend", [0, 0, 1], out, "c001", authority_resolver=lambda *_a, **_k: {"glb_sha256": "a" * 64})
    bad = _contract(tmp_path)
    bad["sha256"] = "0" * 64
    with pytest.raises(TB.BoardSourceRefused, match="sha256"):
        TB.build_board(tmp_path, tmp_path / "work", bad, tmp_path / "c.blend", [0, 0, 1], out, "c001", authority_resolver=_authority(bad))


def test_board_refuses_source_region_from_non_authoritative_glb(tmp_path):
    contract = _contract(tmp_path)
    with pytest.raises(TB.BoardSourceRefused, match="resolved source authority"):
        TB.validate_source_region(contract, repo_root=tmp_path,
                                  authority_resolver=lambda *_a, **_k: {"glb_sha256": "f" * 64})


def test_board_refuses_literal_fallbacks_without_source_parameters():
    with pytest.raises(TB.BoardSourceRefused, match="relief rectangles"):
        TB.relief_rects(None)
    with pytest.raises(TB.BoardSourceRefused, match="review views"):
        TB.view_list([0, 0, 1], None)

