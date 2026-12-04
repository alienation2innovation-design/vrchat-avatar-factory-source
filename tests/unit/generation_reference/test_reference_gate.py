"""The one legal door, and the proof that the excluded image never
came through it."""

from __future__ import annotations

import json

import pytest

from factory.generation import reference as R
from factory.rc1.contracts import RightsMode
from factory.rc1g import views as VIEWREG


# ---------------------------------------------------------------------
# The sheet is hash-bound and the pack refuses without it
# ---------------------------------------------------------------------


def test_pack_refuses_when_the_sheet_bytes_changed(tmp_path,
                                                   reference_copy):
    """A campaign that starts against one image and finishes against
    another has measured nothing."""
    manifest, registry = reference_copy
    sheet = manifest.parent / VIEWREG.SHEET_RELATIVE.rsplit("/", 1)[-1]
    assert sheet.exists()
    sheet.write_bytes(sheet.read_bytes()[:-1] + b"\x00")

    with pytest.raises(R.ReferencePackError) as error:
        R.build_pack(tmp_path / "out", manifest_path=manifest,
                     registry_path=registry)
    assert "changed on disk" in str(error.value)
    assert not (tmp_path / "out" / "reference_pack.json").exists()


def test_pack_refuses_when_no_target_carries_the_frozen_sheet_hash(
        reference_copy):
    """The sheet is identified by HASH, never by filename."""
    manifest, registry = reference_copy
    record = json.loads(manifest.read_text(encoding="utf-8"))
    name = VIEWREG.SHEET_RELATIVE.rsplit("/", 1)[-1]
    record["files"][name]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(R.ReferencePackError) as error:
        R.open_reference(manifest_path=manifest, registry_path=registry)
    assert "frozen concept-sheet hash" in str(error.value)


def test_open_reference_verifies_the_sheet_against_both_records():
    opened = R.open_reference()
    assert opened["sheet_entry"]["sha256"] == VIEWREG.SHEET_SHA256
    assert (opened["sheet_entry"]["width"],
            opened["sheet_entry"]["height"]) == VIEWREG.SHEET_SIZE
    assert opened["sheet_entry"]["classification"] == "PRIMARY"


# ---------------------------------------------------------------------
# 9eac8bff... is never an input, under any call
# ---------------------------------------------------------------------


def test_excluded_image_is_not_a_design_target():
    opened = R.open_reference()
    targets = {entry["sha256"] for entry in opened["targets"]}
    assert R.EXCLUDED_SHA256 not in targets
    excluded = {entry["sha256"] for entry in opened["excluded"]}
    assert R.EXCLUDED_SHA256 in excluded


def test_pack_proves_the_excluded_image_was_absent(pack):
    proof = pack["excluded_views_proven_absent"]
    assert proof, "the pack must PROVE the exclusion, not assume it"
    entry = next(item for item in proof
                 if item["sha256"] == R.EXCLUDED_SHA256)
    assert entry["appears_in_design_targets"] is False
    assert entry["appears_as_any_view_source"] is False
    assert entry["exclusion_reason"]
    assert entry["on_disk_sha256"] == R.EXCLUDED_SHA256


def test_every_view_sources_only_the_primary_sheet(pack):
    assert pack["reference_gate"]["view_source_hashes"] == [
        VIEWREG.SHEET_SHA256]
    assert R.EXCLUDED_SHA256 not in \
        pack["reference_gate"]["view_source_hashes"]
    assert R.EXCLUDED_SHA256 not in \
        pack["reference_gate"]["design_target_hashes"]


def test_excluded_image_never_appears_anywhere_in_the_pack(pack_dir):
    """Not in the JSON as a source, not in a filename, not in a hash of
    anything emitted."""
    text = (pack_dir / "reference_pack.json").read_text(encoding="utf-8")
    assert text.count(R.EXCLUDED_SHA256) == 2, (
        "the excluded hash must appear exactly twice: once as the "
        "declared hash of the excluded entry and once as its verified "
        "on-disk hash. Any other occurrence would be it being used.")
    for path in sorted(pack_dir.glob("*.png")):
        from factory.rc1.contracts import file_digest
        assert file_digest(path) != R.EXCLUDED_SHA256


def test_pack_refuses_if_the_exclusion_gate_ever_leaked(monkeypatch):
    """Belt and braces: even if `design_target_views` handed the
    excluded entry back, nothing may be built from it."""
    from factory.rc1 import reference as REF

    real = REF.design_target_views

    def leaky(package):
        return real(package) + REF.excluded_views(package)

    monkeypatch.setattr(REF, "design_target_views", leaky)
    with pytest.raises(R.ReferencePackError) as error:
        R.open_reference()
    assert "exclusion gate did not hold" in str(error.value)


# ---------------------------------------------------------------------
# Rights: two gates, never compressed into one
# ---------------------------------------------------------------------


def test_rights_block_is_recorded_verbatim(pack):
    assert pack["rights_block_verbatim"] == list(R.RIGHTS_BLOCK)
    joined = "\n".join(pack["rights_block_verbatim"])
    assert "OWNED_ORIGINAL" in joined
    assert "EXACT REPRODUCTION .................  false" in joined
    assert "NEURAL RECONSTRUCTION AUTHORIZATION" in joined
    assert "COMMERCIAL CLEARANCE" in joined
    assert "PENDING" in joined and "LB-17" in joined


def test_the_two_gates_are_separate_lines(pack):
    """Authorisation to generate is not clearance to sell."""
    block = pack["rights_block_verbatim"]
    authorisation = [line for line in block
                     if "NEURAL RECONSTRUCTION AUTHORIZATION" in line]
    clearance = [line for line in block if "COMMERCIAL CLEARANCE" in line]
    assert len(authorisation) == 1 and len(clearance) == 1
    assert authorisation[0] is not clearance[0]
    assert "PENDING" not in authorisation[0]
    assert "allowed" not in clearance[0]


def test_rights_record_matches_the_block(pack):
    rights = pack["rights"]
    assert rights["mode"] == RightsMode.OWNED_ORIGINAL.value
    assert rights["exact_reproduction"] is False
    assert rights["commercial_use_cleared"] is False
    assert rights["originality_constraint"]


def test_pack_refuses_if_the_block_stops_describing_the_record(
        monkeypatch):
    """A verbatim block that drifted from its record is worse than no
    block at all."""
    from factory.rc1 import reference as REF

    real = REF.derive_rights_from_registry

    def cleared(registry, key, record_paths):
        record = real(registry, key, record_paths)
        record["commercial_use_cleared"] = True
        return record

    monkeypatch.setattr(REF, "derive_rights_from_registry", cleared)
    with pytest.raises(R.ReferencePackError) as error:
        R.open_reference()
    assert "no longer describes the tracked record" in str(error.value)


def test_pack_never_claims_a_similarity_score_overrides_originality(pack):
    text = json.dumps(pack).lower()
    assert "never overrides the originality constraint" in text
    assert "originality_constraint" in text
    for banned in ("similarity overrides", "override the originality",
                   "originality waived"):
        assert banned not in text
