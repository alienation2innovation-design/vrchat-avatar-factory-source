"""The three evidence holes on the Unity side, closed.

Read as a compiler would rather than as grep does: `cshelpers` strips
comments first, because every scan of this bridge for a forbidden word
has at least once found the comment explaining why the word is
forbidden.
"""
from pathlib import Path

import cshelpers

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"


def verify() -> str:
    return cshelpers.code_only(BRIDGE / "Verify.cs")


def assemble() -> str:
    return cshelpers.code_only(BRIDGE / "Assemble.cs")


# --- hole 1: the fields Verify.cs already held and discarded ---------

def test_every_package_field_vrchat_exposes_is_recorded():
    """`platform`, `unity_version` and `has_asset` are identical for a
    current bundle and one four generations old. These are what tell
    two packages apart, and they were already in hand."""
    code = verify()
    for field in ("pkg.ID", "pkg.AssetVersion", "pkg.CreatedAt",
                  "pkg.UnitySortNumber", "pkg.Variant"):
        assert field in code, field
    for key in ("\"id\"", "\"asset_version\"", "\"created_at\"",
                "\"unity_sort_number\"", "\"variant\""):
        assert key in code, key


def test_the_false_green_sentence_is_gone():
    """The exact sentence that was printed over a Windows package four
    generations behind, while the wearer was under the floor."""
    code = verify()
    assert ("cross-platform: PC and standalone "
            not in code)
    assert "clients can both load it" not in code


def test_presence_is_reported_as_undecidable_rather_than_as_parity():
    code = verify()
    assert "\"parity\"" in code
    assert "UNKNOWN from this report alone" in code
    assert "NOT decidable here" in code


def test_the_absent_bundle_hash_is_stated_not_worked_around():
    """VRChat exposes no content hash. Inventing one would be worse
    than admitting the limit."""
    code = verify()
    assert "no_bundle_hash" in code
    assert "exposes no content hash" in code
    assert "correlation, not identity" in code


def test_relative_age_is_measured_and_labelled_as_observation():
    code = verify()
    assert "PackageAges" in code
    assert "skew_hours" in code
    # A staged recovery and a stale platform look identical from here,
    # so this must not pretend to diagnose.
    assert "observation only" in code


def test_verify_still_uploads_nothing():
    code = verify()
    assert "BuildAndUpload" not in code
    assert "UpdateAvatarInfo" not in code


# --- hole 3: a build that can prove which bytes it used --------------

def test_assembly_records_a_digest_for_every_staged_asset():
    code = assemble()
    assert "StagedDigests" in code
    assert "\"digests\"" in code
    assert "SHA256.Create()" in code


def test_the_digests_are_read_off_disk_not_from_the_importer():
    """The question is which BYTES went in. Unity's cached
    representation answers a different one."""
    code = assemble()
    assert "File.OpenRead" in code


def test_a_texture_is_digested_as_well_as_the_model():
    code = assemble()
    assert "StagedDigests(fbxAsset, textureAssets)" in code


def test_an_unreadable_asset_records_null_rather_than_vanishing():
    """A missing key would read as a file that was never asked for."""
    code = assemble()
    assert "if (!File.Exists(full)) return null;" in code
