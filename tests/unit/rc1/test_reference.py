"""The reference contract decides what we are allowed to converge
toward. These tests are the evidence that it binds to real bytes, that
the excluded reference can never become a target, and that no code
path silently upgrades the Beeruz campaign into a reproduction
licence.
"""

from __future__ import annotations

import json

import pytest

from factory.rc1 import contracts as C
from factory.rc1 import reference as REF

REPO_MANIFEST_KEY = "lord-beeruz-references"
EXCLUDED_SHA = ("9eac8bfff422355f8a9bb8c599680ac5e9b60a18632679d"
                "4142985cf732cdf2c")
PRIMARY_SHEET_SHA = ("a3fe17f08a18e0435b25213ff3daea7a81093d00"
                     "acb8f43e66d8055406add27d")


@pytest.fixture(scope="module")
def registry(repo_root):
    return json.loads((repo_root / "assets" / "REGISTRY.json")
                      .read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def beeruz_rights(registry):
    return REF.derive_rights_from_registry(
        registry, REPO_MANIFEST_KEY,
        ["assets/REGISTRY.json",
         "assets/reference/lord-beeruz/MANIFEST.json"])


@pytest.fixture(scope="module")
def beeruz_package(beeruz_manifest, beeruz_rights):
    return REF.build_package_from_manifest(
        beeruz_manifest, beeruz_rights,
        campaign="beeruz-head-rc1-proof")


# ---------------------------------------------------------------------
# The real tracked package
# ---------------------------------------------------------------------


def test_the_tracked_beeruz_manifest_ingests_cleanly(beeruz_package):
    assert beeruz_package["schema_version"] == \
        REF.REFERENCE_SCHEMA_VERSION
    assert len(beeruz_package["entries"]) == 6


def test_ingestion_does_not_modify_the_tracked_provenance(
        beeruz_manifest, beeruz_rights):
    """`assets/` is NEVER_OWNABLE. Reading it must leave it byte
    identical."""
    before = C.file_digest(beeruz_manifest)
    REF.build_package_from_manifest(beeruz_manifest, beeruz_rights,
                                    campaign="probe")
    assert C.file_digest(beeruz_manifest) == before


def test_every_tracked_reference_binds_to_its_real_bytes(
        beeruz_package, beeruz_reference_dir):
    assert REF.verify_bindings(beeruz_package,
                               root=beeruz_reference_dir) == []


def test_dimensions_are_read_from_the_files_not_the_manifest(
        beeruz_package):
    sheet = next(e for e in beeruz_package["entries"]
                 if e["sha256"] == PRIMARY_SHEET_SHA)
    assert (sheet["width"], sheet["height"]) == (1448, 1086)


# ---------------------------------------------------------------------
# Hash binding
# ---------------------------------------------------------------------


def test_a_tampered_file_is_caught(beeruz_package, rc1_tmp,
                                   beeruz_reference_dir):
    staged = rc1_tmp / "refs"
    staged.mkdir()
    for entry in beeruz_package["entries"]:
        (staged / entry["path"]).write_bytes(
            (beeruz_reference_dir / entry["path"]).read_bytes())
    victim = beeruz_package["entries"][0]["path"]
    (staged / victim).write_bytes(b"\x89PNG\r\n\x1a\n" + b"tampered")
    failures = REF.verify_bindings(beeruz_package, root=staged)
    assert [f["path"] for f in failures] == [victim]
    assert failures[0]["problem"] in ("hash mismatch", "size mismatch")


def test_a_missing_file_is_caught(beeruz_package, rc1_tmp):
    failures = REF.verify_bindings(beeruz_package, root=rc1_tmp)
    assert len(failures) == len(beeruz_package["entries"])
    assert all(f["problem"] == "missing" for f in failures)


# ---------------------------------------------------------------------
# The exclusion is absolute
# ---------------------------------------------------------------------


def test_the_excluded_reference_is_present_but_classified(
        beeruz_package):
    excluded = REF.excluded_views(beeruz_package)
    assert [e["sha256"] for e in excluded] == [EXCLUDED_SHA]
    assert excluded[0]["exclusion_reason"]


def test_the_excluded_reference_is_never_a_design_target(
        beeruz_package):
    targets = REF.design_target_views(beeruz_package)
    assert EXCLUDED_SHA not in {e["sha256"] for e in targets}
    assert all(e["classification"] == "PRIMARY" for e in targets)


def test_reclassifying_the_excluded_file_still_needs_a_reason():
    package = _minimal_package()
    package["entries"].append({
        "path": "bad.png", "sha256": "0" * 64, "bytes": 10,
        "width": 4, "height": 4,
        "classification": REF.EXCLUDED, "view_role": None,
        "role": "excluded", "source_provenance": "test",
        "confidence": C.Confidence.UNKNOWN.value,
        "exclusion_reason": None,
    })
    with pytest.raises(REF.ReferenceError, match="reason"):
        REF.validate_package(package)


def test_byte_duplicate_downloads_are_not_double_counted(
        beeruz_package):
    """Six files resolve to four unique images; a duplicate must not
    weight one image twice."""
    targets = REF.design_target_views(beeruz_package)
    hashes = [e["sha256"] for e in targets]
    assert len(hashes) == len(set(hashes))


def test_a_package_with_no_surviving_primary_is_refused():
    package = _minimal_package()
    package["entries"][0]["classification"] = REF.EXCLUDED
    package["entries"][0]["exclusion_reason"] = "test"
    with pytest.raises(REF.ReferenceError):
        REF.validate_package(package)


# ---------------------------------------------------------------------
# Rights are fail-closed
# ---------------------------------------------------------------------


def test_beeruz_derives_owned_original_not_a_licence(beeruz_rights):
    assert beeruz_rights["mode"] == C.RightsMode.OWNED_ORIGINAL.value
    assert beeruz_rights["exact_reproduction"] is False


def test_beeruz_is_not_commercially_cleared(beeruz_rights):
    """The registry says NOT YET CLEARED; deriving otherwise would
    quietly clear a character for sale."""
    assert beeruz_rights["commercial_use_cleared"] is False


def test_beeruz_carries_the_protected_character_constraint(
        beeruz_rights):
    constraint = beeruz_rights["originality_constraint"]
    assert constraint and "similarity" in constraint.lower()


def test_likeness_convergence_is_refused_for_beeruz(beeruz_package):
    with pytest.raises(C.RightsError):
        REF.assert_convergence_permitted(beeruz_package, likeness=True)


def test_art_direction_convergence_is_permitted_but_carries_the_constraint(
        beeruz_package):
    permit = REF.assert_convergence_permitted(beeruz_package)
    assert permit["likeness_convergence"] is False
    assert permit["originality_constraint"]


def test_the_registry_can_never_derive_a_reproduction_licence(
        registry):
    """Every entry in the tracked registry, run through derivation,
    must come out short of LICENSED_EXACT_REPRODUCTION."""
    assets = registry.get("assets", registry)
    for key in assets:
        derived = REF.derive_rights_from_registry(registry, key,
                                                  ["assets/REGISTRY.json"])
        assert derived["mode"] != \
            C.RightsMode.LICENSED_EXACT_REPRODUCTION.value
        assert derived["exact_reproduction"] is False


def test_exact_reproduction_is_refused_under_owned_original():
    with pytest.raises(C.RightsError):
        REF.rights_record(C.RightsMode.OWNED_ORIGINAL,
                          exact_reproduction=True,
                          record_paths=["x"])


def test_rights_without_provenance_are_refused():
    with pytest.raises(C.RightsError):
        REF.rights_record(C.RightsMode.OWNED_ORIGINAL,
                          record_paths=[])


def test_an_unknown_registry_key_is_an_error(registry):
    with pytest.raises(REF.ReferenceError):
        REF.derive_rights_from_registry(registry, "no-such-asset",
                                        ["assets/REGISTRY.json"])


def test_an_unknown_rights_mode_is_refused():
    package = _minimal_package()
    package["rights"]["mode"] = "WHATEVER"
    with pytest.raises(REF.ReferenceError):
        REF.validate_package(package)


def test_licensed_exact_reproduction_needs_an_explicit_caller():
    """It is reachable, but only by a caller asserting it with
    records — never by derivation."""
    record = REF.rights_record(
        C.RightsMode.LICENSED_EXACT_REPRODUCTION,
        exact_reproduction=True,
        record_paths=["contracts/licence-2026.pdf"])
    assert record["exact_reproduction"] is True
    C.require_likeness_convergence(
        C.RightsMode(record["mode"]), record["exact_reproduction"])


# ---------------------------------------------------------------------
# Confidence is never invented
# ---------------------------------------------------------------------


def test_a_multi_view_sheet_gets_no_single_view_role(beeruz_package):
    """The concept sheet contains front/side/back/three-quarter. Any
    single view role assigned to it would mis-target every downstream
    comparison."""
    sheet = next(e for e in beeruz_package["entries"]
                 if e["sha256"] == PRIMARY_SHEET_SHA)
    assert sheet["view_role"] is None
    assert sheet["confidence"] == C.Confidence.UNKNOWN.value


def test_an_unknown_confidence_may_not_carry_a_view_role():
    package = _minimal_package()
    package["entries"][0]["view_role"] = C.ViewRole.FRONT.value
    package["entries"][0]["confidence"] = C.Confidence.UNKNOWN.value
    with pytest.raises(REF.ReferenceError):
        REF.validate_package(package)


def test_an_unrecognised_classification_is_refused(rc1_tmp,
                                                   beeruz_rights):
    manifest = rc1_tmp / "MANIFEST.json"
    from factory.rc1 import pngio
    import numpy as np
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    pngio.write_png(rc1_tmp / "a.png", image)
    manifest.write_text(json.dumps({"files": {"a.png": {
        "classification": "MAYBE", "sha256": "0" * 64, "bytes": 1,
    }}}), encoding="utf-8")
    with pytest.raises(REF.ReferenceError, match="classification"):
        REF.build_package_from_manifest(manifest, beeruz_rights,
                                        campaign="x")


# ---------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------


def test_package_digest_is_deterministic(beeruz_manifest,
                                         beeruz_rights):
    a = REF.build_package_from_manifest(beeruz_manifest, beeruz_rights,
                                        campaign="c")
    b = REF.build_package_from_manifest(beeruz_manifest, beeruz_rights,
                                        campaign="c")
    assert REF.package_digest(a) == REF.package_digest(b)


def test_package_round_trips_through_disk(beeruz_package, rc1_tmp):
    path = rc1_tmp / "package.json"
    path.write_text(C.canonical_json(beeruz_package), encoding="utf-8")
    loaded = REF.load_package(path)
    assert REF.package_digest(loaded) == \
        REF.package_digest(beeruz_package)


def test_a_different_campaign_digests_differently(beeruz_manifest,
                                                  beeruz_rights):
    a = REF.build_package_from_manifest(beeruz_manifest, beeruz_rights,
                                        campaign="one")
    b = REF.build_package_from_manifest(beeruz_manifest, beeruz_rights,
                                        campaign="two")
    assert REF.package_digest(a) != REF.package_digest(b)


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------


def _minimal_package() -> dict:
    return {
        "schema_version": REF.REFERENCE_SCHEMA_VERSION,
        "campaign": "test",
        "root": ".",
        "source_record": None,
        "rights": REF.rights_record(C.RightsMode.OWNED_ORIGINAL,
                                    record_paths=["test"]),
        "entries": [{
            "path": "a.png", "sha256": "a" * 64, "bytes": 10,
            "width": 4, "height": 4, "classification": "PRIMARY",
            "view_role": None, "role": "sheet",
            "source_provenance": "test",
            "confidence": C.Confidence.UNKNOWN.value,
        }],
    }
