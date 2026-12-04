"""Immutable component packages: publish once, never replace, rehash.

A candidate is built under a same-volume `.incoming/<run-id>/` staging
directory, every member is hashed, the canonical package manifest is
written LAST, and the directory is published with one exclusive
`os.rename` to its digest-addressed path. A byte-identical package
already at that path is ALREADY_PUBLISHED; a divergent one refuses and
touches neither. Pins are exclusive-created version documents plus a
small CAS selector; a stale CAS refuses and both old package and old
pin survive.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from factory.components import catalog, store
from factory.components.store import (
    StoreError,
    begin_iteration,
    candidate_id_for,
    freeze_component,
    publish_component,
    resolve_component,
    verify_pin,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stage(ctx, files):
    for rel, data in files.items():
        p = ctx.output_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


@pytest.fixture
def root(tmp_path):
    return tmp_path


def test_retry_uses_a_new_namespace(tmp_path):
    first = begin_iteration(tmp_path, "hands-digits", 1, "a" * 64)
    with pytest.raises(StoreError, match="already exists"):
        begin_iteration(tmp_path, "hands-digits", 1, "a" * 64)
    assert begin_iteration(tmp_path, "hands-digits", 2, "a" * 64).path != first.path
    assert first.path.parent.name == ".incoming"
    assert first.output_dir == first.path


def test_candidate_id_is_derived_from_the_projection_not_a_timestamp():
    projection = {"component_id": "tail", "sequence": 0, "input_sha256": "b" * 64,
                  "members": {"candidate.blend": {"sha256": "c" * 64, "bytes": 3}}}
    a = candidate_id_for("tail", 0, projection)
    b = candidate_id_for("tail", 0, dict(projection, candidate_id="ignored"))
    assert a == b
    assert a.startswith("lord-z-tail-i000-") and len(a.split("-")[-1]) == 8
    assert candidate_id_for("tail", 0, dict(projection, input_sha256="d" * 64)) != a


def test_publish_writes_the_manifest_last_and_renames_to_the_digest(root):
    ctx = begin_iteration(root, "tail", 0, "a" * 64)
    _stage(ctx, {"candidate.blend": b"BLEND", "review/front.png": b"PNG"})
    package = {"component_id": "tail", "sequence": 0, "input_sha256": "a" * 64,
               "foundation_sha256": "f" * 64}
    published = publish_component(ctx.output_dir, repo_root=root, package=package)
    assert published.status == "PUBLISHED"
    assert published.path.parent == root / Path(*catalog.PACKAGE_ROOT.split("/")) / "tail"
    assert published.path.name == published.package_digest
    assert not ctx.output_dir.exists()
    manifest = json.loads((published.path / "package.json").read_text("utf-8"))
    assert manifest["schema"] == store.MANIFEST_SCHEMA
    assert set(manifest["members"]) == {"candidate.blend", "review/front.png"}
    assert manifest["members"]["candidate.blend"]["sha256"] == hashlib.sha256(b"BLEND").hexdigest()
    assert manifest["candidate_id"] == published.candidate_id
    assert manifest["candidate_id"].startswith("lord-z-tail-i000-")
    # the digest covers members and identity, never the manifest itself
    assert "package.json" not in manifest["members"]
    for rel, row in manifest["members"].items():
        assert _sha(published.path / rel) == row["sha256"]


def test_identical_republish_reports_already_published(root):
    package = {"component_id": "tail", "sequence": 0, "input_sha256": "a" * 64,
               "foundation_sha256": "f" * 64}
    ctx = begin_iteration(root, "tail", 0, "a" * 64)
    _stage(ctx, {"candidate.blend": b"BLEND"})
    first = publish_component(ctx.output_dir, repo_root=root, package=package)
    ctx2 = begin_iteration(root, "tail", 0, "a" * 64, run_id="retry")
    _stage(ctx2, {"candidate.blend": b"BLEND"})
    again = publish_component(ctx2.output_dir, repo_root=root, package=package)
    assert again.status == "ALREADY_PUBLISHED"
    assert again.path == first.path
    assert not ctx2.output_dir.exists()


def test_divergent_collision_refuses_without_changing_either(root):
    package = {"component_id": "tail", "sequence": 0, "input_sha256": "a" * 64,
               "foundation_sha256": "f" * 64}
    ctx = begin_iteration(root, "tail", 0, "a" * 64)
    _stage(ctx, {"candidate.blend": b"BLEND"})
    first = publish_component(ctx.output_dir, repo_root=root, package=package)
    # forge a divergent directory at the same digest path
    forged = first.path.parent / ("0" * 64)
    forged.mkdir()
    (forged / "candidate.blend").write_bytes(b"OTHER")
    ctx2 = begin_iteration(root, "tail", 0, "a" * 64, run_id="retry")
    _stage(ctx2, {"candidate.blend": b"BLEND"})
    before = (first.path / "candidate.blend").read_bytes()
    with pytest.raises(StoreError, match="divergent"):
        store.publish_component(ctx2.output_dir, repo_root=root, package=package,
                                _digest_override="0" * 64)
    assert (forged / "candidate.blend").read_bytes() == b"OTHER"
    assert (first.path / "candidate.blend").read_bytes() == before
    assert ctx2.output_dir.exists()


def test_members_are_rehashed_after_publication(root, monkeypatch):
    package = {"component_id": "tail", "sequence": 0, "input_sha256": "a" * 64,
               "foundation_sha256": "f" * 64}
    ctx = begin_iteration(root, "tail", 0, "a" * 64)
    _stage(ctx, {"candidate.blend": b"BLEND"})
    real_rename = os.rename

    def tamper_then_rename(src, dst):
        real_rename(src, dst)
        (Path(dst) / "candidate.blend").write_bytes(b"TAMPERED")
    monkeypatch.setattr(store.os, "rename", tamper_then_rename)
    with pytest.raises(StoreError, match="rehash"):
        publish_component(ctx.output_dir, repo_root=root, package=package)


# --- pins ---------------------------------------------------------------------

def _published(root, data=b"BLEND", seq=0, input_sha="a" * 64, run_id=None):
    package = {"component_id": "tail", "sequence": seq, "input_sha256": input_sha,
               "foundation_sha256": "f" * 64}
    ctx = begin_iteration(root, "tail", seq, input_sha, run_id=run_id)
    _stage(ctx, {"candidate.blend": data})
    return publish_component(ctx.output_dir, repo_root=root, package=package)


def test_first_freeze_creates_the_version_pin_and_selector(root):
    published = _published(root)
    frozen = freeze_component(published, repo_root=root, receipt_sha256="9" * 64,
                              visual_decision_event_id="evt-1")
    pins = root / "contracts" / "components" / "lord-z" / "packages"
    assert frozen.version_pin_path == pins / "tail" / f"{published.candidate_id}.json"
    assert frozen.selector_path == pins / "tail.json"
    selector = json.loads(frozen.selector_path.read_text("utf-8"))
    assert selector["schema"] == store.SELECTOR_SCHEMA
    assert selector["version_pin_path"] == (
        f"contracts/components/lord-z/packages/tail/{published.candidate_id}.json")
    assert selector["version_pin_sha256"] == _sha(frozen.version_pin_path)
    assert selector["supersedes"] is None
    pin = json.loads(frozen.version_pin_path.read_text("utf-8"))
    assert pin["schema"] == catalog.PACKAGE_SCHEMA
    assert pin["candidate_sha256"] == published.candidate_sha256
    assert pin["package_digest"] == published.package_digest
    assert pin["visual_decision_event_id"] == "evt-1"
    assert pin["decision_by"] == "Gary"


def test_automated_freeze_requires_two_judges_and_rehashed_evidence(root):
    evidence = {}
    for key in ("gate_table", "prescreen_log", "known_bad_control"):
        path = root / key
        path.write_text(key)
        evidence[key] = {"path": str(path), "sha256": _sha(path)}
    published = _published(root)
    decision = {"state": "APPROVED", "evidence": evidence,
                "judges": [{"family": "anthropic", "verdict": "PASS"},
                            {"family": "xai", "verdict": "PASS"}]}
    frozen = freeze_component(
        published, repo_root=root, receipt_sha256="9" * 64,
        visual_decision_event_id="judge-event-1",
        decision_by="automated_judge", decision_evidence=decision)
    pin = json.loads(frozen.version_pin_path.read_text("utf-8"))
    assert pin["decision_by"] == "automated_judge"
    assert pin["decision_evidence"]["judges"][0]["family"] == "anthropic"


def test_automated_freeze_never_masquerades_as_gary(root):
    published = _published(root)
    with pytest.raises(StoreError, match="automated freeze refused"):
        freeze_component(
            published, repo_root=root, receipt_sha256="9" * 64,
            visual_decision_event_id="judge-event-1",
            decision_by="automated_judge",
            decision_evidence={"state": "APPROVED", "judges": []})


def test_verify_pin_and_resolve_rehash_the_package(root):
    published = _published(root)
    frozen = freeze_component(published, repo_root=root, receipt_sha256="9" * 64,
                              visual_decision_event_id="evt-1")
    resolved = resolve_component(frozen.selector_path, repo_root=root)
    assert resolved.candidate_sha256 == published.candidate_sha256
    assert resolved.visual_decision_event_id == "evt-1"
    assert verify_pin(frozen.selector_path, repo_root=root)["result"] == "VERIFIED"
    os.chmod(published.path / "candidate.blend", 0o644)
    (published.path / "candidate.blend").write_bytes(b"MOVED")
    with pytest.raises(StoreError, match="sha256"):
        resolve_component(frozen.selector_path, repo_root=root)


def test_resolve_component_refuses_a_superseded_source_contract(root):
    contract = root / "old-source.json"
    contract.write_text(json.dumps({
        "schema": store.SELECTOR_SCHEMA,
        "source_status": "SUPERSEDED_SOURCE_NOT_FOR_ASSEMBLY",
        "source_supersession_event_id": "13d123f1-a247-5b32-838c-b797587b5056",
    }), encoding="utf-8")
    with pytest.raises(StoreError, match="SUPERSEDED_SOURCE_NOT_FOR_ASSEMBLY"):
        resolve_component(contract, repo_root=root)


def test_a_second_first_freeze_refuses(root):
    published = _published(root)
    freeze_component(published, repo_root=root, receipt_sha256="9" * 64,
                     visual_decision_event_id="evt-1")
    with pytest.raises(StoreError, match="selector"):
        freeze_component(published, repo_root=root, receipt_sha256="9" * 64,
                         visual_decision_event_id="evt-1")


def test_corrected_selection_is_cas_against_the_prior_selector(root):
    first = _published(root)
    frozen1 = freeze_component(first, repo_root=root, receipt_sha256="9" * 64,
                               visual_decision_event_id="evt-1")
    prior_digest = _sha(frozen1.selector_path)
    second = _published(root, data=b"CORRECTED", seq=1,
                        input_sha=first.candidate_sha256)
    frozen2 = freeze_component(second, repo_root=root, receipt_sha256="8" * 64,
                               visual_decision_event_id="evt-2",
                               expected_selector_sha256=prior_digest)
    selector = json.loads(frozen2.selector_path.read_text("utf-8"))
    assert selector["version_pin_path"].endswith(f"{second.candidate_id}.json")
    assert selector["supersedes"]["selector_sha256"] == prior_digest
    assert selector["supersedes"]["version_pin_path"].endswith(
        f"{first.candidate_id}.json")
    # both old package and old version pin survive byte for byte
    assert frozen1.version_pin_path.is_file()
    assert (first.path / "candidate.blend").read_bytes() == b"BLEND"
    # a stale CAS refuses
    third = _published(root, data=b"THIRD", seq=2, input_sha=second.candidate_sha256)
    with pytest.raises(StoreError, match="stale"):
        freeze_component(third, repo_root=root, receipt_sha256="7" * 64,
                         visual_decision_event_id="evt-3",
                         expected_selector_sha256=prior_digest)
    assert resolve_component(frozen2.selector_path, repo_root=root
                             ).candidate_sha256 == second.candidate_sha256


def test_reassembly_consumes_the_corrected_version_not_the_fixed_pathname(root):
    first = _published(root)
    frozen1 = freeze_component(first, repo_root=root, receipt_sha256="9" * 64,
                               visual_decision_event_id="evt-1")
    second = _published(root, data=b"CORRECTED", seq=1,
                        input_sha=first.candidate_sha256)
    freeze_component(second, repo_root=root, receipt_sha256="8" * 64,
                     visual_decision_event_id="evt-2",
                     expected_selector_sha256=_sha(frozen1.selector_path))
    resolved = resolve_component(frozen1.selector_path, repo_root=root)
    assert resolved.candidate_sha256 == second.candidate_sha256
    assert resolved.candidate_sha256 != first.candidate_sha256
