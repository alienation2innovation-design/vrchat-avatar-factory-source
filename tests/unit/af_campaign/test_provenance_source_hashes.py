"""A pack without a concept sheet must still vault.

WHAT THIS COST. zyvrax-hand-4 generated successfully and consumed 30
credits, and then `vault` refused:

    provenance does not validate against
    generation-provenance-0.1.0.schema.json:
    $['reference']['source_hashes']['concept_sheet']: ''
    does not match '^[0-9a-f]{64}$'

The mesh sat on the provider with an expiry on it while the money was
already spent. Nothing was wrong with the generation, the request or
the images -- the record we wanted to WRITE ABOUT the success was
invalid.

THE CAUSE. `campaign.py` hardcoded a single `concept_sheet` key and
filled it with `references.sheet_sha256` unconditionally. That is right
for a pack whose views are CROPS OF ONE SHEET, which is what every
earlier campaign used. For a pack of independently rendered views there
is no sheet, `sheet_sha256` is "", and an empty string is both
schema-invalid and false.

WHAT MAY NOT BE DONE ABOUT IT: invent a sheet hash. `sheet_sha256`
feeds `reference_digest()`, so a value there changes the request
fingerprint already recorded in the ledger for a submitted slot.
"""
from __future__ import annotations

import json
import pathlib

import jsonschema
import pytest

from tools.af.campaign import _source_hashes

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SCHEMA = json.loads(
    (REPO_ROOT / "schema" / "generation-provenance-0.1.0.schema.json")
    .read_text(encoding="utf-8"))
REFERENCE_SCHEMA = SCHEMA["properties"]["reference"]
SHEET = "c7448a93ba89fac7d9e68b64901ae3ec18463539b3584a5c777edd8938111055"


class _Refs:
    def __init__(self, sheet="", views=()):
        self.sheet_sha256 = sheet
        self.views = views


class _View:
    def __init__(self, sha256, source_path="", source_sha256=""):
        self.sha256 = sha256
        self.source_path = source_path
        self.source_sha256 = source_sha256


def _reference_block(refs, digests):
    return {"pack_id": "test", "pack_digest": "a" * 64,
            "ordered_view_ids": [f"v{i}" for i in range(len(digests))],
            "ordered_view_digests": list(digests),
            "source_hashes": _source_hashes(refs),
            "excluded_view_digests": [], "exclusion_proven": False}


# =====================================================================
# the defect
# =====================================================================

def test_an_empty_sheet_hash_is_omitted_not_written_as_empty():
    """THE NEGATIVE FIXTURE. This exact value stranded a paid mesh."""
    assert _source_hashes(_Refs(sheet="")) == {}
    assert _source_hashes(_Refs(sheet=None)) == {}


def test_a_pack_with_no_sheet_produces_a_valid_reference_block():
    refs = _Refs(sheet="", views=(_View("b" * 64), _View("c" * 64)))
    jsonschema.validate(_reference_block(refs, ["b" * 64, "c" * 64]),
                        REFERENCE_SCHEMA)


def test_the_old_behaviour_would_still_fail_the_schema():
    """Proof the fixture is aimed at something real.

    If an empty concept_sheet validated, the test above would pass
    against the unfixed code and guard nothing.
    """
    block = _reference_block(_Refs(sheet=""), ["b" * 64])
    block["source_hashes"] = {"concept_sheet": ""}     # the old output
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(block, REFERENCE_SCHEMA)


# =====================================================================
# and the sheet-based packs must be unaffected
# =====================================================================

def test_a_real_sheet_hash_is_still_recorded():
    """Every earlier campaign crops one sheet. That must keep working."""
    assert _source_hashes(_Refs(sheet=SHEET)) == {"concept_sheet": SHEET}
    jsonschema.validate(_reference_block(_Refs(sheet=SHEET), ["b" * 64]),
                        REFERENCE_SCHEMA)


def test_a_malformed_sheet_hash_is_omitted_rather_than_passed_through():
    """Not-64-hex is not a digest, whatever it is."""
    for bad in ("", "  ", "nope", SHEET[:-1], SHEET.upper(), "0x" + SHEET):
        assert _source_hashes(_Refs(sheet=bad)) == {}, bad


def test_view_source_paths_are_recorded_when_a_pack_declares_them():
    """The schema asks for source art BY REPO-RELATIVE PATH.

    Packs that declare where each view came from get it recorded; packs
    that do not are not penalised, because `ordered_view_digests` in the
    same block already pins every image sent.
    """
    refs = _Refs(sheet="", views=(
        _View("b" * 64, "docs/r14/evidence/h4/right_palm_front.png", "1" * 64),
        _View("c" * 64, "docs/r14/evidence/h4/right_dorsal_back.png", "2" * 64),
        _View("d" * 64),                      # no path -> omitted
    ))
    got = _source_hashes(refs)
    assert got == {"docs/r14/evidence/h4/right_palm_front.png": "1" * 64,
                   "docs/r14/evidence/h4/right_dorsal_back.png": "2" * 64}
    jsonschema.validate(
        _reference_block(refs, ["b" * 64, "c" * 64, "d" * 64]),
        REFERENCE_SCHEMA)


def test_a_source_path_alone_never_relabels_the_payload_hash_as_original():
    refs = _Refs(views=(_View("b" * 64, "source-sheet.png"),))
    assert _source_hashes(refs) == {}


# =====================================================================
# the fingerprint must not move
# =====================================================================

def test_the_live_reference_digest_is_unchanged_by_this_fix():
    """LIVE, and the reason a sheet hash may not simply be invented.

    `sheet_sha256` feeds `reference_digest()`, which is the slot's
    recorded request fingerprint. hand4-a is already SUBMITTED against
    b0b7d265..., so anything that moved this number would break the
    reconciliation of a paid slot.
    """
    from factory.generation.campaign_refs import (load_campaign,
                                                  resolve_references)
    import tempfile

    campaign = REPO_ROOT / "agents" / "campaigns" / "zyvrax-hand-4.json"
    if not campaign.is_file():
        pytest.skip("zyvrax-hand-4 is not in this checkout")
    with tempfile.TemporaryDirectory() as tmp:
        refs = resolve_references(load_campaign("zyvrax-hand-4"),
                                  pathlib.Path(tmp) / "pack")
    assert refs.reference_digest() == (
        "b0b7d2650876d3368626a2956658417807283def9a2eaabb62c5de5e1165134f")
    assert refs.sheet_sha256 == "", (
        "this pack has no concept sheet, and inventing one would move "
        "the fingerprint above")
