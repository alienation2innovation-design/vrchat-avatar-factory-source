"""Worktree-probe wiring: the committed probe task stays coherent with
the contract it exists to prove."""

from __future__ import annotations

import json
from pathlib import Path

import manifest as af
import worktree_probe as probe

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def load_probe_manifest() -> dict:
    return af.load_manifest(REPO_ROOT / "agents" / "tasks"
                            / f"{probe.TASK_ID}.json")


def test_probe_manifest_is_valid_and_never_canonical():
    m = load_probe_manifest()
    assert af.validate_manifest(m) == []
    assert m["canonical_write"] is False
    assert m["role"] == "candidate-worker"


def test_probe_witnesses_are_canonical_protected_paths():
    for rel in probe.CANONICAL_WITNESSES:
        assert af._hits(rel, af.NEVER_OWNABLE), rel
        assert (REPO_ROOT / rel).is_file(), rel


def test_probe_witness_hashes_pinned_in_manifest():
    m = load_probe_manifest()
    assert set(m["input_artifact_hashes"]) == set(probe.CANONICAL_WITNESSES)
    for rel, expected in m["input_artifact_hashes"].items():
        assert probe._sha256(REPO_ROOT / rel) == expected, (
            f"{rel} drifted from the hash the probe manifest pinned — "
            "canonical data changed, or the manifest is stale")


def test_probe_cleanup_targets_are_all_owned():
    m = load_probe_manifest()
    for res in m["created_resources"]:
        allowed, why = af.cleanup_allowed(m, res)
        assert allowed, (res, why)


def test_worktrees_root_is_gitignored():
    ignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "worktrees/" in ignore.splitlines()


def test_schema_file_is_a_valid_draft2020_schema():
    schema = json.loads((REPO_ROOT / "agents" / "tasks"
                         / f"{af.SCHEMA_VERSION}.schema.json")
                        .read_text(encoding="utf-8"))
    assert schema["properties"]["schema_version"]["const"] \
        == af.SCHEMA_VERSION
    af.load_schema()  # check_schema raises on an invalid schema
