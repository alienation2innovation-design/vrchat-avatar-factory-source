"""Manifest content, artifact hashing, and provenance hard-failure."""

from __future__ import annotations

import hashlib
import json

import pytest

from factory.blender_locator import BlenderInfo
from factory.manifest import ManifestError, git_provenance, sha256_bytes, write_manifest

BLENDER = BlenderInfo(exe="C:/fake/blender.exe", version="4.5.12", build_hash="84afd5f785f7")


def test_git_provenance_records_commit_and_dirty_flag():
    prov = git_provenance()
    assert len(prov["commit"]) == 40
    int(prov["commit"], 16)
    assert isinstance(prov["dirty"], bool)


def test_git_provenance_outside_a_repo_is_a_hard_error(tmp_path):
    with pytest.raises(ManifestError):
        git_provenance(tmp_path)


def test_manifest_hashes_every_artifact_except_itself(tmp_path):
    (tmp_path / "spec.json").write_bytes(b"{}")
    (tmp_path / "build.log").write_bytes(b"log")
    manifest = write_manifest(
        tmp_path,
        status="PASS",
        avatar_id="robot-buddy",
        spec_sha256=sha256_bytes(b"{}"),
        blender=BLENDER,
        structural_fingerprint="abc123",
    )
    assert set(manifest["files"]) == {"spec.json", "build.log"}
    assert manifest["files"]["spec.json"] == hashlib.sha256(b"{}").hexdigest()
    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert on_disk["status"] == "PASS"
    assert on_disk["blender"]["version"] == "4.5.12"
    assert on_disk["structural_fingerprint"] == "abc123"


def test_manifest_refuses_to_overwrite_itself(tmp_path):
    (tmp_path / "manifest.json").write_bytes(b"{}")
    with pytest.raises(FileExistsError):
        write_manifest(
            tmp_path,
            status="FAILED",
            avatar_id="x",
            spec_sha256="0" * 64,
            blender=BLENDER,
            structural_fingerprint=None,
        )


def test_manifest_rejects_invented_statuses(tmp_path):
    with pytest.raises(ManifestError):
        write_manifest(
            tmp_path,
            status="MAYBE",
            avatar_id="x",
            spec_sha256="0" * 64,
            blender=BLENDER,
            structural_fingerprint=None,
        )
