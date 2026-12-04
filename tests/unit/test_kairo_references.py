"""K1 battery: KAIRO reference ingestion + provenance.

Proves: all seven reference sheets exist in the project at the
pinned SHA-256, size and pixel dimensions (and, where the Downloads
original is still on this machine, that source and copy match
byte-exactly through the case normalisation); the manifest
validates against ``schema/af-reference-manifest-1.schema.json``;
the PRIMARY / SECONDARY classification is exactly the recorded one;
the reference GENERATION id is recomputable from the manifest's own
hashes, which is the whole point of it -- an id nobody can
recompute cannot make a stale receipt visible; the registry and the
licensing ledger carry the review posture verbatim; the canon
record cites the generation id and the primary hashes; and the
lord-beeruz ingestion next door was not disturbed.

There is no geometry assertion here because K1 produced no
geometry. A test that pretended otherwise would be asserting a
property this slice does not have.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REF_DIR = REPO_ROOT / "assets" / "reference" / "kairo"
MANIFEST = REF_DIR / "MANIFEST.json"
SCHEMA = REPO_ROOT / "schema" / "af-reference-manifest-1.schema.json"
REGISTRY = REPO_ROOT / "assets" / "REGISTRY.json"
LEDGER = REPO_ROOT / "docs" / "product" / "LICENSING-LEDGER.md"
BRIEF = REPO_ROOT / "briefs" / "kairo.md"
BEERUZ_MANIFEST = (REPO_ROOT / "assets" / "reference" / "lord-beeruz"
                   / "MANIFEST.json")
DOWNLOADS = Path(r"C:\Users\developer\Downloads")

#: The K1 ingestion pins (frozen). `original` is the name as it was
#: spelled in Downloads; the key is the normalised stored name.
EXPECTED = {
    "Kairo1.png": {
        "original": "Kairo1.png",
        "sha256": "766c2b470e336192c8048835b71a507f8c7ba94cbfb8b190"
                  "e525e86b50be827b",
        "bytes": 2090226, "dims": (1122, 1402),
        "classification": "PRIMARY",
        "role_word": "IDENTITY POSTER",
    },
    "Kairo2.png": {
        "original": "Kairo2.png",
        "sha256": "05c8b0aeb9d3e36fe5332ac3340c766edeb275c632f9e902"
                  "e37ae541211ed303",
        "bytes": 2312359, "dims": (1122, 1402),
        "classification": "PRIMARY",
        "role_word": "PORTRAIT",
    },
    "Kairo3.png": {
        "original": "kairo3.png",
        "sha256": "6cd076a47d677f24085e7642b0d768e32d4a88b543ac3850"
                  "a49a6fecc050e780",
        "bytes": 2515355, "dims": (1122, 1402),
        "classification": "SECONDARY",
        "role_word": "ACTION",
    },
    "Kairo4.png": {
        "original": "Kairo4.png",
        "sha256": "c15ea9f38f5b9eefac75468330031cb4a812857ed07e8109"
                  "1ee05f454e34c9a8",
        "bytes": 2347592, "dims": (1122, 1402),
        "classification": "PRIMARY",
        "role_word": "CANON",
    },
    "Kairo5.png": {
        "original": "Kairo5.png",
        "sha256": "6126481d81cb24f0fb744ff93c4db3aba50c06868bd8a537"
                  "d83a3e8eefd91977",
        "bytes": 2224541, "dims": (1122, 1402),
        "classification": "PRIMARY",
        "role_word": "TURNAROUND",
    },
    "Kairo6.png": {
        "original": "Kairo6.png",
        "sha256": "55b777b969f595c97a1c2a02490896d80309e2a95c50095b"
                  "1eb3174b84ee5eab",
        "bytes": 2285054, "dims": (1122, 1402),
        "classification": "PRIMARY",
        "role_word": "COSTUME",
    },
    "Kairo7.png": {
        "original": "Kairo7.png",
        "sha256": "3da3b638f1ab80bbf911d335fb13520be7a3970e33ebfa9b"
                  "b3db61b22cfbad4e",
        "bytes": 2411756, "dims": (1122, 1402),
        "classification": "PRIMARY",
        "role_word": "VRCHAT BUILD SPECIFICATION",
    },
}

GENERATION_ID = "kairo-ref-f282bfcbb5d452b9"
GENERATION_DIGEST = ("f282bfcbb5d452b91abf9946300cbc051ee6ec27bf25"
                     "234a218618a69a9189a2")

#: The two sheets that answer the same question. Recorded as a fact,
#: not silently resolved.
SHARED_CANON_ROLE = ("Kairo1.png", "Kairo4.png")

#: The palette is stated twice, identically, on two different PRIMARY
#: sheets. If a future edit "tidies" one of them the canon record
#: stops matching the images.
PALETTE_HEX = ("#0A0B0F", "#20222A", "#777C89", "#E6E1D7", "#B7FF2A")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _png_dims(path: Path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_all_seven_references_ingested_with_pinned_hashes():
    for name, exp in EXPECTED.items():
        p = REF_DIR / name
        assert p.exists(), name
        assert p.stat().st_size == exp["bytes"], name
        assert _sha256(p) == exp["sha256"], name
        assert _png_dims(p) == exp["dims"], name


def test_every_sheet_is_a_distinct_image():
    """Seven files, seven images. The lord-beeruz set contained
    byte-duplicate downloads; this one does not, and the manifest
    says so, so a duplicate appearing later is a real change."""
    digests = {exp["sha256"] for exp in EXPECTED.values()}
    assert len(digests) == 7


def test_copies_match_downloads_originals_where_present():
    """Byte-proof against the untouched source files, across the
    case normalisation. Skipping a missing original is NOT allowed
    on this machine (the originals are recorded as present); on
    another machine the pinned hashes above remain the authority."""
    checked = 0
    for name, exp in EXPECTED.items():
        src = DOWNLOADS / exp["original"]
        if src.exists():
            assert _sha256(src) == exp["sha256"], name
            assert _sha256(REF_DIR / name) == _sha256(src), name
            checked += 1
    if DOWNLOADS.exists():
        assert checked == len(EXPECTED)


def test_manifest_validates_against_its_schema():
    import jsonschema
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.validate(_manifest(), schema)


def test_classification_and_role_are_exactly_the_recorded_ones():
    doc = _manifest()
    assert doc["schema"] == "af-reference-manifest/1"
    assert doc["avatar_id"] == "kairo"
    files = doc["files"]
    assert sorted(files) == sorted(EXPECTED)
    for name, exp in EXPECTED.items():
        rec = files[name]
        assert rec["classification"] == exp["classification"], name
        assert rec["sha256"] == exp["sha256"], name
        assert rec["bytes"] == exp["bytes"], name
        assert rec["dimensions"] == "%dx%d" % exp["dims"], name
        assert rec["original_name"] == exp["original"], name
        assert rec["project_path"].endswith(name), name
        assert "Downloads" in rec["source_path"], name
        assert exp["role_word"] in rec["role"], name
        # a role call without evidence is an opinion
        assert rec["visual_evidence"], name


def test_the_one_normalised_filename_is_recorded_not_inferred():
    doc = _manifest()
    assert doc["files"]["Kairo3.png"]["original_name"] == "kairo3.png"
    assert "kairo3.png -> Kairo3.png" in doc["normalisation_note"]
    renamed = [n for n, r in doc["files"].items()
               if r["original_name"] != n]
    assert renamed == ["Kairo3.png"]


def test_shared_canon_role_is_declared_on_both_sheets():
    """Two sheets answer the canon question. That is a property of
    the material Gary supplied, and the manifest states it in both
    directions rather than quietly promoting one."""
    files = _manifest()["files"]
    a, b = SHARED_CANON_ROLE
    assert files[a]["shares_role_with"] == [b]
    assert files[b]["shares_role_with"] == [a]
    assert files[a]["classification"] == "PRIMARY"
    assert files[b]["classification"] == "PRIMARY"


def test_the_effects_render_can_never_be_a_modeling_source():
    rec = _manifest()["files"]["Kairo3.png"]
    assert rec["classification"] == "SECONDARY"
    assert rec["classification"] != "PRIMARY"
    assert "effects_language_only" in _manifest()["authority"]


def test_generation_id_is_recomputable_from_the_manifest_itself():
    """The id exists so a downstream receipt can name which
    reference set it was built against. An id that cannot be
    recomputed from the record proves nothing, so recompute it here
    exactly as the manifest's own `recipe` field describes."""
    doc = _manifest()
    files = doc["files"]
    recipe = "".join("%s %s\n" % (n, files[n]["sha256"])
                     for n in sorted(files))
    digest = hashlib.sha256(recipe.encode("ascii")).hexdigest()
    gen = doc["generation"]
    assert digest == GENERATION_DIGEST
    assert gen["digest"] == digest
    assert gen["id"] == "kairo-ref-" + digest[:16] == GENERATION_ID
    assert gen["file_count"] == len(files) == 7


def test_changing_one_reference_would_change_the_generation_id():
    """The staleness property, proved rather than asserted."""
    files = _manifest()["files"]
    names = sorted(files)
    base = "".join("%s %s\n" % (n, files[n]["sha256"]) for n in names)
    mutated = base.replace(files["Kairo5.png"]["sha256"],
                           "0" * 64)
    assert mutated != base
    assert (hashlib.sha256(mutated.encode("ascii")).hexdigest()
            != GENERATION_DIGEST)


def test_registry_entry_records_the_review_posture():
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entry = reg["assets"]["kairo-references"]
    assert entry["license"] == "internal-reference"
    assert "NOT YET CLEARED" in entry["commercial_use"]
    assert "naming review" in entry["commercial_use"]
    assert "similarity review" in entry["commercial_use"]
    assert "not a purchased" in entry["creator"].lower()
    assert "MANIFEST.json" in entry["record"]
    assert GENERATION_ID in entry["asset"]
    assert entry["date"] == "2026-09-03"
    # the ingestion did not disturb the other avatar's entry
    assert "lord-beeruz-references" in reg["assets"]


def test_licensing_ledger_carries_the_row_and_the_blocker():
    text = LEDGER.read_text(encoding="utf-8")
    assert "kairo-references" in text
    assert GENERATION_ID in text
    assert "trademark-screened" in text
    # the row is in the table AND the blocker list, not just one
    assert text.count("kairo-references") >= 3
    assert "## UNRESOLVED" in text
    assert text.split("## UNRESOLVED", 1)[1].count("kairo-references") >= 1


def test_canon_record_cites_the_generation_and_the_primaries():
    text = BRIEF.read_text(encoding="utf-8")
    squashed = text.replace("\n", "")
    assert GENERATION_ID in text
    assert GENERATION_DIGEST in squashed
    for name, exp in EXPECTED.items():
        if exp["classification"] == "PRIMARY":
            assert name in text, name
    # the canon record must carry the exact palette, both feature
    # systems, the stated proportion and the ambiguity list
    for hex_value in PALETTE_HEX:
        assert hex_value in text, hex_value
    assert "VOID AWAKENING" in text
    assert "VOID LINK" in text
    assert "7.5 heads tall" in text
    assert "187.5" in text
    assert "GARY DECIDES" in text
    assert "Ambiguity list" in text
    # NOT a design document: K1 asserts it built nothing
    assert "NO GEOMETRY, NO RIG, NO SPEC" in text


def test_lord_beeruz_ingestion_was_not_disturbed():
    doc = json.loads(BEERUZ_MANIFEST.read_text(encoding="utf-8"))
    assert len(doc["files"]) == 6
    excluded = [n for n, r in doc["files"].items()
                if r["classification"] == "EXCLUDED_FROM_DESIGN_TARGET"]
    assert len(excluded) == 1
