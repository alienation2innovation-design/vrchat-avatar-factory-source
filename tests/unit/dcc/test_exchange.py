"""The immutable exchange package.

Every test here is a REFUSAL fixture or an IMMUTABILITY fixture. The
builder's job is not to produce a directory -- any `shutil.copytree`
does that. Its job is to make three specific lies impossible:

* a HALF-WRITTEN package readable as a complete one;
* a package whose declared digests no longer describe its bytes;
* a "comparison" in which the target and the candidate are secretly the
  same file, which is how an external tool gets told it already matched.

The source candidate is hashed before and after every build, because an
export that edits what it exports has destroyed the thing it was
supposed to hand over.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.dcc.model import Artifact, DccContractError
from factory.dcc.exchange import (
    DISTINCT_SUBJECT_GROUPS,
    ExchangeRecord,
    build_exchange,
    read_exchange_record,
    sha256_file,
    verify_exchange,
)

DESTINATION = Path("builds/_dcc/op-1/exchange")


# --------------------------------------------------------------- helpers


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def operation(**overrides) -> dict:
    """The scalar half of an exchange manifest, as a caller declares it.

    The builder owns `artifacts` and `review_images`; nothing here may
    name a file.
    """
    document = {
        "schema": "af-dcc-exchange/1",
        "operation_id": "op-1",
        "avatar_id": "lord-z",
        "mission_id": "lord-z-phase-2",
        "lineage_id": "lord-z-full-rebuild-v1",
        "candidate_id": "lord-z-dcc-pilot-candidate",
        "parent_candidate_sha256": "b" * 64,
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": "TOPOLOGY_TRANSFER",
        "tool_version_required": "unpinned-evaluation",
        "permitted_changes": ["VERTEX_POSITIONS"],
        "frozen_properties": ["VERTEX_ORDER", "OBJECT_OWNERSHIP"],
    }
    document.update(overrides)
    return document


def write_source(tmp_path: Path, name: str, payload: bytes) -> Path:
    path = tmp_path / "builds" / "_work" / "sources" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def source_set(tmp_path: Path) -> list[dict]:
    """Five distinct subjects: the plan's minimum handoff."""
    return [
        {"role": "target_mesh",
         "source": write_source(tmp_path, "target.obj", b"v 0 0 0\n")},
        {"role": "base_mesh",
         "source": write_source(tmp_path, "base.obj", b"v 1 0 0\n")},
        {"role": "landmarks",
         "source": write_source(tmp_path, "landmarks.json", b'{"L":[1]}')},
        {"role": "cameras",
         "source": write_source(tmp_path, "cameras.json", b'{"front":1}')},
        {"role": "target_board",
         "source": write_source(tmp_path, "target-front.png", b"\x89PNG-t"),
         "filename": "boards/target-front.png",
         "review": True},
    ]


def built_exchange(tmp_path: Path, **kwargs) -> ExchangeRecord:
    return build_exchange(tmp_path, operation(), source_set(tmp_path),
                          DESTINATION, **kwargs)


def artifact_path(record: ExchangeRecord, role: str) -> Path:
    """The real file on disk backing one declared role."""
    for row in record.artifacts:
        if row.role == role:
            return record.repo_root / row.path
    raise AssertionError(f"no artifact with role {role!r}")


def fingerprint(paths) -> dict:
    return {str(p): (sha256_file(p), p.stat().st_size, p.stat().st_mtime_ns)
            for p in paths}


# ------------------------------------------------------------- the build


def test_exchange_copies_and_hashes_every_source(tmp_path: Path):
    record = build_exchange(tmp_path, operation(), source_set(tmp_path),
                            DESTINATION)
    assert {a.role for a in record.artifacts} == {
        "target_mesh", "base_mesh", "landmarks", "cameras", "target_board"}
    assert verify_exchange(tmp_path, record.manifest_path)["operation_id"] \
        == "op-1"


def test_every_declared_digest_and_size_describes_the_real_bytes(
        tmp_path: Path):
    record = built_exchange(tmp_path)
    assert len(record.artifacts) == 5
    for row in record.artifacts:
        on_disk = record.repo_root / row.path
        assert on_disk.is_file()
        assert row.sha256 == digest(on_disk.read_bytes())
        assert row.bytes == on_disk.stat().st_size


def test_every_declared_path_is_repository_relative_and_inside_the_package(
        tmp_path: Path):
    record = built_exchange(tmp_path)
    assert len(record.artifacts) == 5
    package = DESTINATION.as_posix()
    for row in record.artifacts:
        assert not Path(row.path).is_absolute()
        assert ".." not in Path(row.path).parts
        assert row.path.startswith(package + "/")
    for image in record.review_images:
        assert image.startswith(package + "/")


def test_the_manifest_satisfies_the_exchange_contract(tmp_path: Path):
    record = built_exchange(tmp_path)
    # load_and_validate is what verify_exchange runs; an invalid manifest
    # would refuse here rather than round-trip.
    assert verify_exchange(tmp_path, record.manifest_path)["schema"] \
        == "af-dcc-exchange/1"


def test_the_manifest_is_written_with_lf_newlines(tmp_path: Path):
    record = built_exchange(tmp_path)
    raw = record.manifest_path.read_bytes()
    assert b"\r\n" not in raw
    assert b"\n" in raw


def test_review_images_are_declared_and_are_also_artifacts(tmp_path: Path):
    record = built_exchange(tmp_path)
    assert record.review_images
    declared = {row.path for row in record.artifacts}
    assert set(record.review_images) <= declared


def test_the_manifest_does_not_declare_itself_as_an_artifact(tmp_path: Path):
    record = built_exchange(tmp_path)
    assert len(record.artifacts) == 5
    assert all(not row.path.endswith("exchange.json")
               for row in record.artifacts)
    assert record.manifest_path.name == "exchange.json"


def test_the_record_round_trips_through_read_exchange_record(tmp_path: Path):
    record = built_exchange(tmp_path)
    again = read_exchange_record(tmp_path, record.manifest_path)
    assert len(again.artifacts) == 5
    assert again.artifacts == record.artifacts
    assert again.review_images == record.review_images
    assert again.root == record.root


def test_artifacts_are_immutable_values(tmp_path: Path):
    record = built_exchange(tmp_path)
    assert len(record.artifacts) == 5
    assert all(isinstance(row, Artifact) for row in record.artifacts)
    row = next(a for a in record.artifacts if a.role == "target_mesh")
    with pytest.raises(Exception):
        row.path = "elsewhere.obj"


# --------------------------------------- the export does not touch source


def test_the_export_does_not_modify_the_source_candidate(tmp_path: Path):
    sources = source_set(tmp_path)
    paths = [row["source"] for row in sources]
    before = fingerprint(paths)
    record = build_exchange(tmp_path, operation(), sources, DESTINATION)
    assert len(record.artifacts) == 5
    assert verify_exchange(tmp_path, record.manifest_path)
    assert fingerprint(paths) == before


def test_a_refused_export_does_not_modify_the_source_candidate(
        tmp_path: Path):
    sources = source_set(tmp_path)
    sources.append({"role": "extra", "source": tmp_path / "absent.obj"})
    paths = [row["source"] for row in sources[:-1]]
    before = fingerprint(paths)
    with pytest.raises(DccContractError):
        build_exchange(tmp_path, operation(), sources, DESTINATION)
    assert fingerprint(paths) == before


# ------------------------------------------------- atomicity and reuse


def test_existing_exchange_directory_is_never_reused(tmp_path: Path):
    destination = tmp_path / "builds/_dcc/op-1/exchange"
    destination.mkdir(parents=True)
    with pytest.raises(DccContractError, match="already exists"):
        build_exchange(tmp_path, operation(), source_set(tmp_path),
                       destination)


def test_an_unfinished_package_is_refused_rather_than_resumed(
        tmp_path: Path):
    unfinished = tmp_path / "builds/_dcc/op-1/exchange.building"
    unfinished.mkdir(parents=True)
    with pytest.raises(DccContractError, match="unfinished"):
        build_exchange(tmp_path, operation(), source_set(tmp_path),
                       DESTINATION)


def test_a_failed_build_leaves_no_package_and_no_temporary(tmp_path: Path):
    sources = source_set(tmp_path)
    sources.append({"role": "sculpt", "source": tmp_path / "never-made.obj"})
    with pytest.raises(DccContractError):
        build_exchange(tmp_path, operation(), sources, DESTINATION)
    final = tmp_path / DESTINATION
    assert not final.exists()
    assert not final.with_name(final.name + ".building").exists()
    assert list((tmp_path / "builds/_dcc/op-1").glob("**/exchange.json")) == []


def test_a_build_that_fails_while_writing_the_manifest_leaves_nothing(
        tmp_path: Path, monkeypatch):
    from factory.dcc import exchange as module

    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(module, "write_json_exclusive", explode)
    with pytest.raises(OSError):
        build_exchange(tmp_path, operation(), source_set(tmp_path),
                       DESTINATION)
    final = tmp_path / DESTINATION
    assert not final.exists()
    assert not final.with_name(final.name + ".building").exists()


def test_the_destination_never_exists_until_the_package_is_complete(
        tmp_path: Path, monkeypatch):
    """The atomicity claim, observed DURING the build rather than after.

    A builder that assembles in place passes every after-the-fact test,
    because its cleanup removes the evidence. This one watches.
    """
    from factory.dcc import exchange as module

    final = tmp_path / DESTINATION
    seen: list[tuple[str, bool]] = []
    real_copy = module.copy_and_hash
    real_write = module.write_json_exclusive

    def watched_copy(repo_root, package, row):
        seen.append(("copy", final.exists()))
        return real_copy(repo_root, package, row)

    def watched_write(path, document):
        seen.append(("manifest", final.exists()))
        return real_write(path, document)

    monkeypatch.setattr(module, "copy_and_hash", watched_copy)
    monkeypatch.setattr(module, "write_json_exclusive", watched_write)

    record = build_exchange(tmp_path, operation(), source_set(tmp_path),
                            DESTINATION)
    assert [step for step, _ in seen] == ["copy"] * 5 + ["manifest"]
    assert not any(existed for _, existed in seen)
    assert final.exists()
    assert verify_exchange(tmp_path, record.manifest_path)


def test_the_package_is_assembled_in_a_sibling_building_directory(
        tmp_path: Path, monkeypatch):
    from factory.dcc import exchange as module

    final = tmp_path / DESTINATION
    building = final.with_name(final.name + ".building")
    observed: list[Path] = []
    real_copy = module.copy_and_hash

    def watched_copy(repo_root, package, row):
        observed.append(Path(package))
        return real_copy(repo_root, package, row)

    monkeypatch.setattr(module, "copy_and_hash", watched_copy)
    build_exchange(tmp_path, operation(), source_set(tmp_path), DESTINATION)
    assert observed
    assert set(observed) == {building}
    assert not building.exists()


def test_the_manifest_is_the_last_byte_written(tmp_path: Path, monkeypatch):
    """A package that exists without a manifest is not a package.

    If the manifest were written before the artifacts, a reader that
    arrived mid-build would find a complete-looking manifest describing
    files that were not there yet.
    """
    from factory.dcc import exchange as module

    order: list[str] = []
    real_copy = module.copy_and_hash
    real_write = module.write_json_exclusive

    def watched_copy(repo_root, package, row):
        result = real_copy(repo_root, package, row)
        order.append(f"copy:{row['role']}")
        return result

    def watched_write(path, document):
        order.append(f"write:{Path(path).name}")
        return real_write(path, document)

    monkeypatch.setattr(module, "copy_and_hash", watched_copy)
    monkeypatch.setattr(module, "write_json_exclusive", watched_write)
    build_exchange(tmp_path, operation(), source_set(tmp_path), DESTINATION)
    assert order[-1] == "write:exchange.json"
    assert sum(1 for step in order if step.startswith("write:")) == 1


def test_a_rebuild_after_a_cleaned_failure_succeeds(tmp_path: Path):
    sources = source_set(tmp_path)
    sources.append({"role": "sculpt", "source": tmp_path / "never-made.obj"})
    with pytest.raises(DccContractError):
        build_exchange(tmp_path, operation(), sources, DESTINATION)
    record = built_exchange(tmp_path)
    assert verify_exchange(tmp_path, record.manifest_path)


def test_a_sealed_package_is_not_rebuilt_over(tmp_path: Path):
    built_exchange(tmp_path)
    with pytest.raises(DccContractError, match="already exists"):
        built_exchange(tmp_path)


# ------------------------------------------------------ path containment


def test_a_destination_outside_the_repository_is_refused(tmp_path: Path):
    outside = tmp_path.parent / "elsewhere" / "exchange"
    with pytest.raises(DccContractError, match="outside the repository"):
        build_exchange(tmp_path, operation(), source_set(tmp_path), outside)


def test_a_destination_escaping_by_dotdot_is_refused(tmp_path: Path):
    with pytest.raises(DccContractError, match="outside the repository"):
        build_exchange(tmp_path, operation(), source_set(tmp_path),
                       Path("builds/../../escaped/exchange"))


def test_an_absolute_artifact_filename_is_refused(tmp_path: Path):
    sources = source_set(tmp_path)
    sources[0]["filename"] = str(tmp_path / "target.obj")
    with pytest.raises(DccContractError, match="relative"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_an_artifact_filename_escaping_the_package_is_refused(
        tmp_path: Path):
    sources = source_set(tmp_path)
    sources[0]["filename"] = "../target.obj"
    with pytest.raises(DccContractError, match="relative"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


# ------------------------------------------------------- source hygiene


def test_a_missing_source_is_refused(tmp_path: Path):
    sources = source_set(tmp_path)
    sources[1]["source"] = tmp_path / "builds" / "_work" / "gone.obj"
    with pytest.raises(DccContractError, match="does not exist"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_a_directory_source_is_refused(tmp_path: Path):
    sources = source_set(tmp_path)
    folder = tmp_path / "builds" / "_work" / "a-folder"
    folder.mkdir(parents=True)
    sources[1]["source"] = folder
    with pytest.raises(DccContractError, match="not a file"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_an_empty_source_is_refused(tmp_path: Path):
    sources = source_set(tmp_path)
    sources[1]["source"] = write_source(tmp_path, "empty.obj", b"")
    with pytest.raises(DccContractError, match="empty"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_an_exchange_with_no_sources_is_refused(tmp_path: Path):
    with pytest.raises(DccContractError, match="at least one"):
        build_exchange(tmp_path, operation(), [], DESTINATION)


def test_an_exchange_with_no_review_image_is_refused(tmp_path: Path):
    sources = [row for row in source_set(tmp_path)
               if row["role"] != "target_board"]
    with pytest.raises(DccContractError, match="review image"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_a_duplicate_role_is_refused(tmp_path: Path):
    sources = source_set(tmp_path)
    sources.append({"role": "base_mesh",
                    "source": write_source(tmp_path, "base2.obj",
                                           b"v 2 0 0\n")})
    with pytest.raises(DccContractError, match="duplicate role"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_two_sources_landing_on_one_filename_are_refused(tmp_path: Path):
    sources = source_set(tmp_path)
    sources.append({"role": "sculpt_mesh",
                    "source": write_source(tmp_path, "other.obj",
                                           b"v 3 0 0\n"),
                    "filename": "target.obj"})
    with pytest.raises(DccContractError, match="duplicate path"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_a_role_without_a_source_is_refused(tmp_path: Path):
    sources = source_set(tmp_path)
    sources.append({"role": "sculpt_mesh"})
    with pytest.raises(DccContractError, match="source"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_an_operation_may_not_declare_the_artifacts(tmp_path: Path):
    payload = operation(artifacts=[{"role": "target_mesh",
                                    "path": "builds/x.obj",
                                    "sha256": "a" * 64, "bytes": 1}])
    with pytest.raises(DccContractError, match="builder owns"):
        build_exchange(tmp_path, payload, source_set(tmp_path), DESTINATION)


def test_an_operation_may_not_declare_the_review_images(tmp_path: Path):
    payload = operation(review_images=["builds/x.png"])
    with pytest.raises(DccContractError, match="builder owns"):
        build_exchange(tmp_path, payload, source_set(tmp_path), DESTINATION)


def test_an_invalid_operation_is_refused_by_the_contract(tmp_path: Path):
    payload = operation(units="FURLONGS")
    with pytest.raises(DccContractError):
        build_exchange(tmp_path, payload, source_set(tmp_path), DESTINATION)


# ------------------------------------------- comparison contamination


def test_target_and_base_pointing_at_the_same_bytes_is_refused(
        tmp_path: Path):
    sources = source_set(tmp_path)
    same = write_source(tmp_path, "identical.obj", b"v 9 9 9\n")
    sources[0]["source"] = same
    sources[1]["source"] = same
    sources[1]["filename"] = "base.obj"
    with pytest.raises(DccContractError, match="distinct subjects"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_target_and_base_with_equal_bytes_in_two_files_is_refused(
        tmp_path: Path):
    """Two different FILES carrying the same bytes is the same lie."""
    sources = source_set(tmp_path)
    sources[0]["source"] = write_source(tmp_path, "a.obj", b"v 9 9 9\n")
    sources[1]["source"] = write_source(tmp_path, "b.obj", b"v 9 9 9\n")
    with pytest.raises(DccContractError, match="distinct subjects"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_target_and_candidate_boards_sharing_bytes_is_refused(
        tmp_path: Path):
    sources = source_set(tmp_path)
    sources.append({"role": "candidate_board",
                    "source": write_source(tmp_path, "cand-front.png",
                                           b"\x89PNG-t"),
                    "filename": "boards/candidate-front.png",
                    "review": True})
    with pytest.raises(DccContractError, match="distinct subjects"):
        build_exchange(tmp_path, operation(), sources, DESTINATION)


def test_roles_outside_a_distinct_group_may_share_bytes(tmp_path: Path):
    """The refusal is scoped, not a blanket ban on equal files."""
    sources = source_set(tmp_path)
    sources.append({"role": "seams",
                    "source": write_source(tmp_path, "seams.json",
                                           b'{"L":[1]}')})
    record = build_exchange(tmp_path, operation(), sources, DESTINATION)
    assert verify_exchange(tmp_path, record.manifest_path)


def test_the_distinct_groups_are_declared_and_non_trivial():
    assert DISTINCT_SUBJECT_GROUPS
    for group in DISTINCT_SUBJECT_GROUPS:
        assert len(group) >= 2
    flat = {role for group in DISTINCT_SUBJECT_GROUPS for role in group}
    assert {"target_mesh", "base_mesh"} <= flat


# ------------------------------------------------------------- verify


def test_changed_artifact_invalidates_exchange(tmp_path: Path):
    record = built_exchange(tmp_path)
    artifact_path(record, "base_mesh").write_bytes(b"changed")
    with pytest.raises(DccContractError, match="digest"):
        verify_exchange(tmp_path, record.manifest_path)


def test_a_same_length_edit_invalidates_exchange(tmp_path: Path):
    record = built_exchange(tmp_path)
    target = artifact_path(record, "target_mesh")
    original = target.read_bytes()
    target.write_bytes(b"v 0 0 1" + original[7:])
    with pytest.raises(DccContractError, match="digest"):
        verify_exchange(tmp_path, record.manifest_path)


def test_a_truncated_artifact_invalidates_exchange(tmp_path: Path):
    record = built_exchange(tmp_path)
    path = artifact_path(record, "cameras")
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(DccContractError, match="byte count|digest"):
        verify_exchange(tmp_path, record.manifest_path)


def test_a_deleted_artifact_invalidates_exchange(tmp_path: Path):
    record = built_exchange(tmp_path)
    artifact_path(record, "landmarks").unlink()
    with pytest.raises(DccContractError, match="missing"):
        verify_exchange(tmp_path, record.manifest_path)


def test_a_deleted_review_image_invalidates_exchange(tmp_path: Path):
    record = built_exchange(tmp_path)
    artifact_path(record, "target_board").unlink()
    with pytest.raises(DccContractError, match="missing"):
        verify_exchange(tmp_path, record.manifest_path)


def test_an_undeclared_file_added_to_the_package_is_refused(tmp_path: Path):
    record = built_exchange(tmp_path)
    (record.root / "smuggled.obj").write_bytes(b"v 7 7 7\n")
    with pytest.raises(DccContractError, match="undeclared file"):
        verify_exchange(tmp_path, record.manifest_path)


def test_a_manifest_naming_a_file_outside_its_package_is_refused(
        tmp_path: Path):
    record = built_exchange(tmp_path)
    outside = tmp_path / "builds" / "_work" / "sources" / "target.obj"
    document = json.loads(record.manifest_path.read_text(encoding="utf-8"))
    document["artifacts"][0]["path"] = \
        outside.relative_to(tmp_path).as_posix()
    document["artifacts"][0]["sha256"] = sha256_file(outside)
    document["artifacts"][0]["bytes"] = outside.stat().st_size
    record.manifest_path.write_text(json.dumps(document, indent=2),
                                    encoding="utf-8", newline="\n")
    with pytest.raises(DccContractError, match="escapes the exchange"):
        verify_exchange(tmp_path, record.manifest_path)


def test_verifying_a_missing_manifest_is_refused(tmp_path: Path):
    with pytest.raises(DccContractError, match="does not exist"):
        verify_exchange(tmp_path, tmp_path / "builds/_dcc/nope/exchange.json")


def test_verifying_a_manifest_outside_the_repository_is_refused(
        tmp_path: Path):
    outside = tmp_path.parent / "stray-exchange.json"
    outside.write_text("{}", encoding="utf-8", newline="\n")
    try:
        with pytest.raises(DccContractError, match="outside the repository"):
            verify_exchange(tmp_path, outside)
    finally:
        outside.unlink()


def test_verify_never_trusts_the_stored_size(tmp_path: Path):
    """A manifest that lies about size is caught by re-reading bytes."""
    record = built_exchange(tmp_path)
    document = json.loads(record.manifest_path.read_text(encoding="utf-8"))
    document["artifacts"][0]["bytes"] = 999999
    record.manifest_path.write_text(json.dumps(document, indent=2),
                                    encoding="utf-8", newline="\n")
    with pytest.raises(DccContractError, match="byte count"):
        verify_exchange(tmp_path, record.manifest_path)


def test_verify_accepts_an_untouched_package_repeatedly(tmp_path: Path):
    record = built_exchange(tmp_path)
    first = verify_exchange(tmp_path, record.manifest_path)
    second = verify_exchange(tmp_path, record.manifest_path)
    assert first["operation_id"] == "op-1"
    assert len(first["artifacts"]) == 5
    assert first == second


def test_verify_accepts_a_repository_relative_manifest_path(tmp_path: Path):
    record = built_exchange(tmp_path)
    relative = record.manifest_path.relative_to(tmp_path)
    assert verify_exchange(tmp_path, relative)["operation_id"] == "op-1"
