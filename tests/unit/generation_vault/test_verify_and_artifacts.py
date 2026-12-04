"""Verifying a finished vault, and deriving the artifacts block from it.

Two integration hazards this lane can close from inside, and did:

  * a checksum manifest nobody ever checks is a comment, so
    :func:`verify_vault` is the call anything downstream makes before it
    trusts a vault directory it did not write;
  * a provenance ``artifacts`` block hand-assembled from the download
    list silently omits the files the vault wrote itself, so
    :func:`artifacts_block` derives it from the manifest and the two
    files agree by construction rather than by discipline.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from factory.generation import vault as V
from factory.generation.remote_contract import RemoteState

from .provenance_support import make_provenance_factory
from .support import RecordingDriver, Served, item, loopback_server, snapshot


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def vaulted(layout, fetcher, mesh_glb):
    routes = {"/model.glb": Served(mesh_glb),
              "/base_color.png": Served(b"px" * 200)}
    with loopback_server(routes) as base:
        plan = [
            item(base, "/model.glb", name="candidate.glb", kind="mesh",
                 expected_sha256=_sha(mesh_glb)),
            item(base, "/base_color.png", name="base_color.png", kind="pbr",
                 expected_sha256=_sha(b"px" * 200)),
        ]
        driver = RecordingDriver(snapshots=[snapshot()], plans=[plan])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())
    assert outcome.state is RemoteState.VAULTED, outcome.reasons
    return outcome


# ---------------------------------------------------------------------
# verify_vault
# ---------------------------------------------------------------------


def test_a_clean_vault_verifies(vaulted, layout):
    report = V.verify_vault(layout)
    assert report["verified"] is True, report["reasons"]
    assert report["checked"] >= 3
    assert report["mismatched"] == []
    assert report["missing"] == []
    assert report["unlisted"] == []


def test_a_corrupted_artifact_is_reported_as_a_MISMATCH(vaulted, layout):
    path = layout.vault_dir / "model.glb"
    raw = bytearray(path.read_bytes())
    raw[40] ^= 0xFF
    path.write_bytes(bytes(raw))

    report = V.verify_vault(layout)
    assert report["verified"] is False
    assert [m["path"] for m in report["mismatched"]] == ["model.glb"]
    assert "the bytes changed after they were promoted" in \
        " ".join(report["reasons"])


def test_a_deleted_artifact_is_reported_as_MISSING_not_a_mismatch(vaulted,
                                                                  layout):
    (layout.vault_dir / "textures" / "base_color.png").unlink()
    report = V.verify_vault(layout)
    assert report["missing"] == ["textures/base_color.png"]
    assert report["mismatched"] == []


def test_a_file_that_appeared_afterwards_is_reported_as_UNLISTED(vaulted,
                                                                 layout):
    """A completed vault is immutable, so this should be impossible --
    which is exactly why it is worth reporting rather than ignoring."""
    (layout.vault_dir / "someone_elses_file.txt").write_bytes(b"hello")
    report = V.verify_vault(layout)
    assert report["unlisted"] == ["someone_elses_file.txt"]
    assert "something wrote into it afterwards" in " ".join(report["reasons"])


def test_the_two_files_the_manifest_excludes_are_not_reported_as_unlisted(
        vaulted, layout):
    report = V.verify_vault(layout)
    assert "provenance.json" not in report["unlisted"]
    assert "checksums.json" not in report["unlisted"]


def test_an_incomplete_directory_says_so_rather_than_verifying(layout):
    layout.vault_dir.mkdir(parents=True)
    report = V.verify_vault(layout)
    assert report["verified"] is False
    assert "never completed" in report["reasons"][0]


# ---------------------------------------------------------------------
# artifacts_block
# ---------------------------------------------------------------------


def test_the_artifacts_block_covers_exactly_what_the_manifest_covers(
        vaulted, layout):
    block = V.artifacts_block(vaulted)
    checksums = json.loads(layout.checksums_path.read_text(encoding="utf-8"))
    assert {f["name"] for f in block["files"]} == set(checksums["files"])
    for entry in block["files"]:
        recorded = checksums["files"][entry["name"]]
        assert entry["sha256"] == recorded["sha256"]
        assert entry["bytes"] == recorded["bytes"]


def test_the_file_the_vault_wrote_itself_is_included_as_metadata(vaulted):
    block = V.artifacts_block(vaulted)
    report = next(f for f in block["files"]
                  if f["name"] == V.GLB_VALIDATION_FILENAME)
    assert report["kind"] == "metadata"
    # It had no download, so it has no source URL.
    assert "source_url" not in report


def test_a_downloaded_file_keeps_its_kind_and_its_redacted_url(vaulted):
    block = V.artifacts_block(vaulted)
    mesh = next(f for f in block["files"] if f["name"] == "model.glb")
    assert mesh["kind"] == "mesh"
    assert set(mesh["source_url"]) == {"host", "path_sha256",
                                       "query_present"}


def test_the_mesh_summary_matches_the_validation_that_ran(vaulted):
    block = V.artifacts_block(vaulted)
    assert block["mesh_validated"] is True
    assert block["mesh_vertices"] == vaulted.glb_validation["vertices"]
    assert block["mesh_faces"] == vaulted.glb_validation["faces"]
    assert block["mesh_sha256"] == next(
        d.sha256 for d in vaulted.downloads if d.kind == "mesh")


def test_the_block_refuses_to_be_built_from_memory(layout):
    outcome = V.VaultOutcome(state=RemoteState.SUCCEEDED_DOWNLOAD_PENDING,
                             entry_state=RemoteState.SUCCEEDED_REMOTE,
                             layout=layout)
    with pytest.raises(V.VaultRefused) as excinfo:
        V.artifacts_block(outcome)
    assert "not from what a caller remembers downloading" in str(excinfo.value)


def test_provenance_and_checksums_agree_by_construction(vaulted, layout):
    """The invariant the two helpers exist to guarantee."""
    record = json.loads(layout.provenance_path.read_text(encoding="utf-8"))
    checksums = json.loads(layout.checksums_path.read_text(encoding="utf-8"))
    recorded = {f["name"]: (f["sha256"], f["bytes"])
                for f in record["artifacts"]["files"]}
    manifest = {name: (e["sha256"], e["bytes"])
                for name, e in checksums["files"].items()}
    assert recorded == manifest
